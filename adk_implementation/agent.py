"""
Google ADK agent hierarchy and orchestration for the Customer Support Assistant.

Implements deterministic sequential orchestration using `SequentialAgent` with
three specialized sub-agents sharing session state (`ticket_analysis`,
`policy_research`, `final_report`) and the same Gemini model configured in
`app/config.py`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import uuid
from typing import Any, TypeVar

from google.adk.agents import Agent, SequentialAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic import BaseModel

from adk_implementation.tools import search_policy
from app.config import get_gemini_model, get_google_api_key
from common.schemas import (
    PolicyResearchResult,
    SupportReport,
    TicketAnalysis,
    WorkflowResult,
)

ModelT = TypeVar("ModelT", bound=BaseModel)

APP_NAME = "customer_support_assistant"
DEFAULT_USER_ID = "support_user"

SAMPLE_COMPLAINT = (
    "Customer ID: C101\n"
    "Order ID: ORD1023\n\n"
    "I ordered a laptop accessory, and it was delivered four days late. "
    "I want compensation for the inconvenience caused."
)


# Create the Ticket Analysis sub-agent that writes TicketAnalysis to session state.
def create_ticket_analysis_agent(model: str) -> Agent:
    return Agent(
        name="ticket_analysis_agent",
        model=model,
        description=(
            "Classifies the customer complaint category, sentiment, priority, "
            "and extracts customer/order identifiers into session state."
        ),
        instruction=(
            "Analyze the customer complaint message and extract structured triage fields.\n"
            "Rules:\n"
            "1. issue_category: choose the best fit from 'Delivery Delay', 'Damaged Product', "
            "'Refund', 'Missing Item', 'Order Cancellation', or 'General / Needs clarification'.\n"
            "2. sentiment: 'Negative', 'Neutral', or 'Positive'.\n"
            "3. priority: 'Low', 'Medium', or 'High'.\n"
            "4. customer_id and order_id if explicitly present, otherwise null.\n"
            "5. issue_summary: concise factual summary using only information from the complaint.\n"
            "Do not invent facts that are not in the message."
        ),
        output_schema=TicketAnalysis,
        output_key="ticket_analysis",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
    )


# Create the Policy Research sub-agent equipped with the custom search_policy tool.
def create_policy_research_agent(model: str) -> Agent:
    return Agent(
        name="policy_research_agent",
        model=model,
        description=(
            "Searches company policies using search_policy and stores grounded "
            "PolicyResearchResult JSON in session state."
        ),
        instruction=(
            "You are a meticulous support policy researcher.\n"
            "Review the ticket analysis stored in session state:\n"
            "{ticket_analysis}\n\n"
            "Call the `search_policy` tool with the identified `issue_category` "
            "(and a short issue term if helpful) to check data/policies.json.\n"
            "Return ONLY a valid JSON object (no markdown fences or extra prose) with keys:\n"
            "- policy_found (bool)\n"
            "- policy_key (string or null)\n"
            "- policy_reference (official policy_name or 'No matching policy found')\n"
            "- conditions (list of strings from the tool output, or [])\n"
            "- eligibility_status (string grounded strictly in the tool output)\n"
            "- recommended_action (exact tool action, or manual review/clarification if unmapped)\n"
            "- notes (short grounding note)\n\n"
            "Rules:\n"
            "- Always rely strictly on the search_policy tool output.\n"
            "- If policy_found is false, set policy_reference to 'No matching policy found', "
            "conditions to [], and do not invent refund, replacement, or compensation eligibility."
        ),
        tools=[search_policy],
        output_key="policy_research",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
    )


# Create the Response Generation sub-agent that writes SupportReport to session state.
def create_response_generation_agent(model: str) -> Agent:
    return Agent(
        name="response_generation_agent",
        model=model,
        description=(
            "Synthesizes ticket analysis and policy research from session state into "
            "the final structured SupportReport."
        ),
        instruction=(
            "Produce the final structured customer support report using the session state below.\n\n"
            "Ticket Analysis:\n"
            "{ticket_analysis}\n\n"
            "Policy Research:\n"
            "{policy_research}\n\n"
            "Rules:\n"
            "- Preserve issue_category, sentiment, and priority from the Ticket Analysis.\n"
            "- Use the exact policy_reference and policy-grounded recommended_action as resolution.\n"
            "- Draft a polite, empathetic customer_response explaining clear next steps.\n"
            "- NEVER invent or promise refund or compensation eligibility when the policy does "
            "not establish it; state that eligibility must be checked or verified.\n"
            "- Set escalation_required=true if no matching policy was found, the complaint is "
            "unclear, or urgent manual intervention is needed; otherwise false when a standard "
            "policy workflow applies."
        ),
        output_schema=SupportReport,
        output_key="final_report",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
    )


# Build the deterministic SequentialAgent root orchestrator with three sub-agents.
def build_root_agent(model: str | None = None) -> SequentialAgent:
    resolved_model = model or get_gemini_model()
    ticket_agent = create_ticket_analysis_agent(resolved_model)
    policy_agent = create_policy_research_agent(resolved_model)
    response_agent = create_response_generation_agent(resolved_model)
    return SequentialAgent(
        name="customer_support_root_agent",
        description=(
            "Orchestrates ticket analysis, policy research, and response generation "
            "sequentially using shared session state."
        ),
        sub_agents=[ticket_agent, policy_agent, response_agent],
    )


root_agent = build_root_agent()


# Extract a JSON object from raw LLM text output when structured parsing is unavailable.
def parse_json_payload(raw_text: str) -> dict[str, Any] | None:
    text = (raw_text or "").strip()
    if not text:
        return None
    fenced_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidate = fenced_match.group(1) if fenced_match else text
    try:
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        brace_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not brace_match:
            return None
        try:
            parsed = json.loads(brace_match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


# Validate a session state entry into its typed Pydantic model when present.
def parse_state_model(value: Any, model_cls: type[ModelT]) -> ModelT | None:
    if value is None:
        return None
    if isinstance(value, model_cls):
        return value
    if isinstance(value, dict):
        return model_cls.model_validate(value)
    if isinstance(value, str):
        parsed = parse_json_payload(value)
        if parsed is not None:
            return model_cls.model_validate(parsed)
    return None


# Extract concatenated text content from an ADK Event object if present.
def extract_event_text(event: Any) -> str:
    content = getattr(event, "content", None)
    parts = getattr(content, "parts", None) or []
    texts = [str(part.text) for part in parts if getattr(part, "text", None)]
    return "\n".join(texts).strip()


# Execute the sequential Google ADK workflow asynchronously for one complaint.
async def run_support_adk_async(
    complaint: str,
    model: str | None = None,
    session_service: InMemorySessionService | None = None,
    runner_cls: type[Runner] = Runner,
    validate_api_key: bool = True,
) -> WorkflowResult:
    cleaned_complaint = (complaint or "").strip()
    if not cleaned_complaint:
        raise ValueError("Customer complaint text cannot be empty.")

    if validate_api_key:
        get_google_api_key(required=True)

    resolved_model = model or get_gemini_model()
    orchestrator = build_root_agent(model=resolved_model)
    service = session_service or InMemorySessionService()
    session_id = f"session_{uuid.uuid4().hex}"

    await service.create_session(
        app_name=APP_NAME,
        user_id=DEFAULT_USER_ID,
        session_id=session_id,
    )

    runner = runner_cls(
        agent=orchestrator,
        app_name=APP_NAME,
        session_service=service,
    )

    user_message = types.Content(
        role="user",
        parts=[types.Part(text=cleaned_complaint)],
    )

    stage_texts: dict[str, str] = {}
    async for event in runner.run_async(
        user_id=DEFAULT_USER_ID,
        session_id=session_id,
        new_message=user_message,
    ):
        author = str(getattr(event, "author", "") or "")
        text = extract_event_text(event)
        if author and text:
            stage_texts[author] = text

    session = await service.get_session(
        app_name=APP_NAME,
        user_id=DEFAULT_USER_ID,
        session_id=session_id,
    )
    state = getattr(session, "state", {}) if session is not None else {}

    ticket_analysis = parse_state_model(
        state.get("ticket_analysis", stage_texts.get("ticket_analysis_agent")),
        TicketAnalysis,
    )
    policy_research = parse_state_model(
        state.get("policy_research", stage_texts.get("policy_research_agent")),
        PolicyResearchResult,
    )
    final_report = parse_state_model(
        state.get("final_report", stage_texts.get("response_generation_agent")),
        SupportReport,
    )

    if final_report is None:
        raise RuntimeError(
            "Google ADK workflow completed without producing a valid SupportReport output."
        )

    raw_outputs = {
        "ticket_analysis": str(state.get("ticket_analysis", stage_texts.get("ticket_analysis_agent", ""))),
        "policy_research": str(state.get("policy_research", stage_texts.get("policy_research_agent", ""))),
        "response_generation": str(state.get("final_report", stage_texts.get("response_generation_agent", ""))),
    }

    return WorkflowResult(
        framework="Google ADK",
        model=resolved_model,
        ticket_analysis=ticket_analysis,
        policy_research=policy_research,
        final_report=final_report,
        raw_outputs=raw_outputs,
    )


# Execute the sequential Google ADK workflow synchronously for one complaint.
def run_support_adk(
    complaint: str,
    model: str | None = None,
) -> WorkflowResult:
    return asyncio.run(run_support_adk_async(complaint=complaint, model=model))


# Parse CLI arguments and run the Google ADK customer support workflow.
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Google ADK Multi-Agent Customer Support Assistant."
    )
    parser.add_argument(
        "--complaint",
        type=str,
        default=SAMPLE_COMPLAINT,
        help="Customer complaint text to analyze (defaults to the project brief sample).",
    )
    args = parser.parse_args()

    result = run_support_adk(complaint=args.complaint)
    print(json.dumps(result.model_dump(), indent=2))


if __name__ == "__main__":
    main()
