"""
Shared Pydantic schemas for the Multi-Agent Customer Support Assistant.

Defines the structured contracts exchanged between agents and returned by both
the CrewAI and Google ADK implementations so outputs remain identical and
validated across frameworks and the Streamlit interface.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

IssueCategory = Literal[
    "Delivery Delay",
    "Damaged Product",
    "Refund",
    "Missing Item",
    "Order Cancellation",
    "General / Needs clarification",
]
Sentiment = Literal["Negative", "Neutral", "Positive"]
Priority = Literal["Low", "Medium", "High"]


class TicketAnalysis(BaseModel):
    """Structured output produced by the Ticket Analysis Agent."""

    issue_category: str = Field(
        ...,
        description=(
            "Complaint category such as 'Delivery Delay', 'Damaged Product', "
            "'Refund', 'Missing Item', 'Order Cancellation', or 'General / Needs clarification'."
        ),
    )
    sentiment: Sentiment = Field(
        ...,
        description="Customer sentiment: Negative, Neutral, or Positive.",
    )
    priority: Priority = Field(
        ...,
        description="Complaint urgency level: Low, Medium, or High.",
    )
    customer_id: str | None = Field(
        default=None,
        description="Extracted customer identifier if provided in the complaint.",
    )
    order_id: str | None = Field(
        default=None,
        description="Extracted order identifier if provided in the complaint.",
    )
    issue_summary: str = Field(
        ...,
        description="Concise summary of the customer's issue based only on the complaint text.",
    )


class PolicyResearchResult(BaseModel):
    """Structured output produced by the Policy Research Agent."""

    policy_found: bool = Field(
        ...,
        description="Whether a matching company policy was found in policies.json.",
    )
    policy_key: str | None = Field(
        default=None,
        description="Key of the matched policy in policies.json, or null if no policy matches.",
    )
    policy_reference: str = Field(
        ...,
        description="Official policy name, or 'No matching policy found' when absent.",
    )
    conditions: list[str] = Field(
        default_factory=list,
        description="Applicable policy conditions returned by the policy search tool.",
    )
    eligibility_status: str = Field(
        ...,
        description=(
            "Eligibility state strictly supported by the policy, without inventing "
            "guaranteed refunds or compensation."
        ),
    )
    recommended_action: str = Field(
        ...,
        description="Action recommended by policy, or manual review / clarification when unmapped.",
    )
    notes: str = Field(
        default="",
        description="Additional policy grounding notes or reason escalation is advised.",
    )


class SupportReport(BaseModel):
    """Final structured customer support report matching the project brief."""

    issue_category: str = Field(
        ...,
        description="Classified complaint category.",
    )
    sentiment: Sentiment = Field(
        ...,
        description="Customer sentiment: Negative, Neutral, or Positive.",
    )
    priority: Priority = Field(
        ...,
        description="Assigned complaint priority: Low, Medium, or High.",
    )
    policy_reference: str = Field(
        ...,
        description="Matched policy name, or 'No matching policy found' when none applies.",
    )
    resolution: str = Field(
        ...,
        description="Policy-grounded recommended resolution step.",
    )
    customer_response: str = Field(
        ...,
        description=(
            "Empathetic, clear customer-facing reply that never promises unsupported "
            "refunds or compensation."
        ),
    )
    escalation_required: bool = Field(
        ...,
        description="Whether the complaint requires escalation to a human support specialist.",
    )


class WorkflowResult(BaseModel):
    """Normalized execution result shared by both CrewAI and Google ADK runners."""

    framework: Literal["CrewAI", "Google ADK"] = Field(
        ...,
        description="Framework that produced the result.",
    )
    model: str = Field(
        ...,
        description="Gemini model identifier used for execution.",
    )
    ticket_analysis: TicketAnalysis | None = Field(
        default=None,
        description="Intermediate output from the Ticket Analysis Agent.",
    )
    policy_research: PolicyResearchResult | None = Field(
        default=None,
        description="Intermediate output from the Policy Research Agent.",
    )
    final_report: SupportReport = Field(
        ...,
        description="Validated final customer support report.",
    )
    raw_outputs: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional raw outputs captured from each stage for inspection.",
    )
