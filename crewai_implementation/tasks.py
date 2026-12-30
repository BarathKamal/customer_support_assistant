"""
CrewAI task definitions for the Multi-Agent Customer Support Assistant.

Creates the three sequential tasks with explicit `context` chaining and Pydantic
structured outputs so each stage builds cleanly on the previous stage's findings.
"""

from __future__ import annotations

from crewai import Agent, Task

from common.schemas import PolicyResearchResult, SupportReport, TicketAnalysis


# Create the Ticket Analysis task that parses the raw customer complaint.
def create_ticket_analysis_task(agent: Agent) -> Task:
    return Task(
        description=(
            "Analyze the following customer complaint:\n\n"
            "{complaint}\n\n"
            "Extract and determine:\n"
            "1. issue_category: choose the best fit from 'Delivery Delay', 'Damaged Product', "
            "'Refund', 'Missing Item', 'Order Cancellation', or 'General / Needs clarification'.\n"
            "2. sentiment: 'Negative', 'Neutral', or 'Positive'.\n"
            "3. priority: 'Low', 'Medium', or 'High'.\n"
            "4. customer_id and order_id if explicitly present, otherwise null.\n"
            "5. issue_summary: concise factual summary using only information from the complaint."
        ),
        expected_output=(
            "A JSON object matching TicketAnalysis with issue_category, sentiment, priority, "
            "customer_id, order_id, and issue_summary."
        ),
        agent=agent,
        output_pydantic=TicketAnalysis,
    )


# Create the Policy Research task chained to the Ticket Analysis output.
def create_policy_research_task(agent: Agent, context: list[Task]) -> Task:
    return Task(
        description=(
            "Using the Ticket Analysis result provided in context, call the `policy_search_tool` "
            "with the identified issue_category (and key complaint term if helpful) to look up "
            "the matching policy in data/policies.json.\n\n"
            "Rules:\n"
            "- Always rely strictly on the tool output.\n"
            "- If policy_found is true, copy the exact policy_name, conditions, and action.\n"
            "- If policy_found is false (for example, Missing Item, Order Cancellation, or "
            "General / Needs clarification), set policy_found=false, "
            "policy_reference='No matching policy found', conditions=[], and recommend manual "
            "review or asking the customer for clarification.\n"
            "- Never invent refund, replacement, or compensation eligibility."
        ),
        expected_output=(
            "A JSON object matching PolicyResearchResult with policy_found, policy_key, "
            "policy_reference, conditions, eligibility_status, recommended_action, and notes."
        ),
        agent=agent,
        context=context,
        output_pydantic=PolicyResearchResult,
    )


# Create the Response Generation task chained to analysis and policy research outputs.
def create_response_generation_task(agent: Agent, context: list[Task]) -> Task:
    return Task(
        description=(
            "Using the Ticket Analysis and Policy Research results in context, produce the "
            "final customer support report for the customer complaint.\n\n"
            "Rules:\n"
            "- Preserve issue_category, sentiment, and priority from the Ticket Analysis.\n"
            "- Use the exact policy_reference and policy-grounded recommended_action as resolution.\n"
            "- Draft a polite, empathetic customer_response that explains next steps clearly.\n"
            "- NEVER invent or promise refund or compensation eligibility when policy does not "
            "establish it; state that eligibility must be checked or verified.\n"
            "- Set escalation_required=true if no matching policy was found, the complaint is "
            "unclear, or urgent manual intervention is needed; otherwise set false when a "
            "standard policy workflow applies (such as checking late-delivery compensation eligibility)."
        ),
        expected_output=(
            "A JSON object matching SupportReport with issue_category, sentiment, priority, "
            "policy_reference, resolution, customer_response, and escalation_required."
        ),
        agent=agent,
        context=context,
        output_pydantic=SupportReport,
    )


# Create the ordered list of three sequentially chained CrewAI tasks.
def create_support_tasks(
    ticket_agent: Agent,
    policy_agent: Agent,
    response_agent: Agent,
) -> tuple[Task, Task, Task]:
    ticket_task = create_ticket_analysis_task(ticket_agent)
    policy_task = create_policy_research_task(policy_agent, context=[ticket_task])
    response_task = create_response_generation_task(
        response_agent,
        context=[ticket_task, policy_task],
    )
    return ticket_task, policy_task, response_task
