"""
Streamlit web interface for the Multi-Agent Customer Support Assistant.

Provides a minimal unified frontend for both the CrewAI and Google ADK
implementations. Supports entering a customer complaint, selecting the target
framework, running the workflow lazily, displaying intermediate agent outputs
and the final validated support report, and surfacing execution errors clearly.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from app.config import get_gemini_model, get_google_api_key
from common.schemas import WorkflowResult

SUPPORTED_FRAMEWORKS = ("CrewAI", "Google ADK")
SAMPLE_COMPLAINT = (
    "Customer ID: C101\n"
    "Order ID: ORD1023\n\n"
    "I ordered a laptop accessory, and it was delivered four days late. "
    "I want compensation for the inconvenience caused."
)


# Execute the selected multi-agent framework using lazy imports for fast UI startup.
def execute_workflow(framework: str, complaint: str) -> WorkflowResult:
    cleaned_complaint = (complaint or "").strip()
    if not cleaned_complaint:
        raise ValueError("Please enter a customer complaint before submitting.")
    if framework not in SUPPORTED_FRAMEWORKS:
        raise ValueError(f"Unsupported framework '{framework}'. Choose one of {SUPPORTED_FRAMEWORKS}.")

    get_google_api_key(required=True)

    if framework == "CrewAI":
        from crewai_implementation.crew import run_support_crew

        return run_support_crew(cleaned_complaint)

    from adk_implementation.agent import run_support_adk

    return run_support_adk(cleaned_complaint)


# Build a display-ready dictionary of final support report fields.
def format_report_summary(result: WorkflowResult) -> dict[str, Any]:
    report = result.final_report
    return {
        "Issue category": report.issue_category,
        "Sentiment": report.sentiment,
        "Priority": report.priority,
        "Policy reference": report.policy_reference,
        "Resolution": report.resolution,
        "Escalation required": "Yes" if report.escalation_required else "No",
        "Customer response": report.customer_response,
    }


# Render the final support report metrics, response, and intermediate agent outputs.
def render_workflow_result(result: WorkflowResult) -> None:
    report = result.final_report
    st.subheader(f"Result ({result.framework} — `{result.model}`)")

    st.markdown(
        """
        <style>
        div[data-testid="stMetricLabel"] p {
            font-size: 0.85rem;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.1rem;
            line-height: 1.3;
            white-space: normal;
            overflow-wrap: anywhere;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns([1.8, 1, 1, 0.9])
    col1.metric("Issue Category", report.issue_category)
    col2.metric("Sentiment", report.sentiment)
    col3.metric("Priority", report.priority)
    col4.metric("Escalation", "Yes" if report.escalation_required else "No")

    st.markdown(f"**Policy reference:** {report.policy_reference}")
    st.markdown(f"**Recommended resolution:** {report.resolution}")
    st.markdown("**Suggested customer response:**")
    st.info(report.customer_response)

    with st.expander("Agent 1 — Ticket Analysis Output"):
        if result.ticket_analysis is not None:
            st.json(result.ticket_analysis.model_dump())
        else:
            st.write(result.raw_outputs.get("ticket_analysis", "No output captured."))

    with st.expander("Agent 2 — Policy Research Output"):
        if result.policy_research is not None:
            st.json(result.policy_research.model_dump())
        else:
            st.write(result.raw_outputs.get("policy_research", "No output captured."))

    with st.expander("Agent 3 — Final Structured Support Report (JSON)"):
        st.json(report.model_dump())


# Configure and render the Streamlit Customer Support Assistant application.
def main() -> None:
    st.set_page_config(
        page_title="Multi-Agent Customer Support Assistant",
        layout="centered",
    )
    st.title("Customer Support Assistant")
    st.caption(
        f"Compare CrewAI and Google ADK sequential multi-agent workflows powered by `{get_gemini_model()}`."
    )

    complaint = st.text_area(
        "Customer complaint",
        value=SAMPLE_COMPLAINT,
        height=160,
        placeholder="Describe the customer issue, including customer/order IDs if available.",
    )
    framework = st.radio(
        "Framework",
        options=SUPPORTED_FRAMEWORKS,
        horizontal=True,
    )

    if st.button("Analyze Complaint", type="primary"):
        with st.spinner(f"Running {framework} workflow..."):
            try:
                result = execute_workflow(framework=framework, complaint=complaint)
            except Exception as exc:
                st.error(f"Execution failed ({type(exc).__name__}): {exc}")
            else:
                render_workflow_result(result)


if __name__ == "__main__":
    main()
