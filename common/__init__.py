"""
Common schemas package for the Multi-Agent Customer Support Assistant.

Houses the shared Pydantic data models used across CrewAI, Google ADK, and
the Streamlit interface to keep input/output contracts consistent.
"""

from common.schemas import (
    PolicyResearchResult,
    SupportReport,
    TicketAnalysis,
    WorkflowResult,
)

__all__ = [
    "PolicyResearchResult",
    "SupportReport",
    "TicketAnalysis",
    "WorkflowResult",
]
