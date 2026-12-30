"""
CrewAI agent definitions for the Multi-Agent Customer Support Assistant.

Defines the three role-based agents using the shared Google Gemini model from
`app/config.py`:
1. Ticket Analysis Agent
2. Policy Research Agent (equipped with the custom policy search tool)
3. Response Generation Agent
"""

from __future__ import annotations

from crewai import LLM, Agent
from crewai.tools import BaseTool

from app.config import get_gemini_model, get_google_api_key
from crewai_implementation.tools import PolicySearchTool


# Create the shared native Gemini LLM client configured for CrewAI.
def build_gemini_llm(
    temperature: float = 0.2,
    api_key: str | None = None,
) -> LLM:
    resolved_key = api_key if api_key is not None else get_google_api_key(required=True)
    return LLM(
        model=get_gemini_model(),
        provider="gemini",
        api_key=resolved_key,
        temperature=temperature,
    )


# Create the Ticket Analysis Agent responsible for classifying incoming complaints.
def create_ticket_analysis_agent(llm: LLM) -> Agent:
    return Agent(
        role="Ticket Analysis Specialist",
        goal=(
            "Accurately classify customer complaints, determine sentiment and priority, "
            "and extract any customer or order identifiers without inventing missing facts."
        ),
        backstory=(
            "You are an experienced retail customer support triage analyst who carefully "
            "reads customer messages, identifies the core complaint category, assesses "
            "emotional tone and urgency, and flags unclear complaints for clarification."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )


# Create the Policy Research Agent equipped with the custom JSON policy search tool.
def create_policy_research_agent(
    llm: LLM,
    policy_tool: BaseTool | None = None,
) -> Agent:
    tool = policy_tool or PolicySearchTool()
    return Agent(
        role="Policy Research Specialist",
        goal=(
            "Look up applicable company policies using the policy_search_tool, verify "
            "conditions and recommended actions, and clearly report when no matching policy exists."
        ),
        backstory=(
            "You are a meticulous support policy researcher. You always ground your findings "
            "in the official policies.json tool output and never invent refund, replacement, "
            "or compensation eligibility that is not stated in the policy."
        ),
        tools=[tool],
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )


# Create the Response Generation Agent responsible for the final customer report.
def create_response_generation_agent(llm: LLM) -> Agent:
    return Agent(
        role="Customer Response Specialist",
        goal=(
            "Write an empathetic, concise, policy-compliant customer response, summarize "
            "the recommended resolution, determine escalation requirements, and return a "
            "structured support report."
        ),
        backstory=(
            "You are a senior customer communications specialist who crafts helpful, polite "
            "responses while strictly adhering to verified policy findings. When a policy is "
            "missing or verification is required, you never make unsupported promises and you "
            "escalate appropriately."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )


# Instantiate all three specialized CrewAI agents sharing the same Gemini LLM.
def create_support_agents(
    llm: LLM,
    policy_tool: BaseTool | None = None,
) -> tuple[Agent, Agent, Agent]:
    ticket_agent = create_ticket_analysis_agent(llm)
    policy_agent = create_policy_research_agent(llm, policy_tool=policy_tool)
    response_agent = create_response_generation_agent(llm)
    return ticket_agent, policy_agent, response_agent
