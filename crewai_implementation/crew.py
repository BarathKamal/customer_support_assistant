"""
CrewAI orchestration entrypoint for the Multi-Agent Customer Support Assistant.

Builds a sequential Crew combining the Ticket Analysis, Policy Research, and
Response Generation agents, executes a complaint workflow, and returns a
validated `WorkflowResult` containing intermediate and final structured outputs.
"""

from __future__ import annotations

import argparse
import json
import re
from typing import Any, TypeVar

from crewai import LLM, Crew, Process, Task
from pydantic import BaseModel

from app.config import get_gemini_model
from common.schemas import PolicyResearchResult, SupportReport, TicketAnalysis, WorkflowResult
from crewai_implementation.agents import build_gemini_llm, create_support_agents
from crewai_implementation.tasks import create_support_tasks

ModelT = TypeVar("ModelT", bound=BaseModel)

SAMPLE_COMPLAINT = (
    "Customer ID: C101\n"
    "Order ID: ORD1023\n\n"
    "I ordered a laptop accessory, and it was delivered four days late. "
    "I want compensation for the inconvenience caused."
)


# Assemble the sequential Crew and return it together with its three ordered tasks.
def build_support_crew(
    llm: LLM | None = None,
    verbose: bool = False,
) -> tuple[Crew, tuple[Task, Task, Task]]:
    resolved_llm = llm or build_gemini_llm()
    ticket_agent, policy_agent, response_agent = create_support_agents(resolved_llm)
    ticket_task, policy_task, response_task = create_support_tasks(
        ticket_agent,
        policy_agent,
        response_agent,
    )
    crew = Crew(
        agents=[ticket_agent, policy_agent, response_agent],
        tasks=[ticket_task, policy_task, response_task],
        process=Process.sequential,
        verbose=verbose,
    )
    return crew, (ticket_task, policy_task, response_task)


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


# Validate and extract a typed Pydantic model from a completed CrewAI Task output.
def extract_task_model(task: Task, model_cls: type[ModelT]) -> ModelT | None:
    task_output = getattr(task, "output", None)
    if task_output is None:
        return None
    pydantic_value = getattr(task_output, "pydantic", None)
    if isinstance(pydantic_value, model_cls):
        return pydantic_value
    json_dict = getattr(task_output, "json_dict", None)
    if isinstance(json_dict, dict):
        return model_cls.model_validate(json_dict)
    parsed = parse_json_payload(str(getattr(task_output, "raw", "")))
    if parsed is not None:
        return model_cls.model_validate(parsed)
    return None


# Execute the sequential CrewAI workflow for a single customer complaint.
def run_support_crew(
    complaint: str,
    verbose: bool = False,
    llm: LLM | None = None,
) -> WorkflowResult:
    cleaned_complaint = (complaint or "").strip()
    if not cleaned_complaint:
        raise ValueError("Customer complaint text cannot be empty.")

    crew, (ticket_task, policy_task, response_task) = build_support_crew(
        llm=llm,
        verbose=verbose,
    )
    crew_output = crew.kickoff(inputs={"complaint": cleaned_complaint})

    ticket_analysis = extract_task_model(ticket_task, TicketAnalysis)
    policy_research = extract_task_model(policy_task, PolicyResearchResult)
    final_report = extract_task_model(response_task, SupportReport)

    if final_report is None:
        fallback_pydantic = getattr(crew_output, "pydantic", None)
        if isinstance(fallback_pydantic, SupportReport):
            final_report = fallback_pydantic
        else:
            fallback_json = parse_json_payload(str(getattr(crew_output, "raw", "")))
            if fallback_json is not None:
                final_report = SupportReport.model_validate(fallback_json)

    if final_report is None:
        raise RuntimeError(
            "CrewAI workflow completed without producing a valid SupportReport output."
        )

    raw_outputs = {
        "ticket_analysis": str(getattr(getattr(ticket_task, "output", None), "raw", "")),
        "policy_research": str(getattr(getattr(policy_task, "output", None), "raw", "")),
        "response_generation": str(getattr(getattr(response_task, "output", None), "raw", "")),
    }

    return WorkflowResult(
        framework="CrewAI",
        model=get_gemini_model(),
        ticket_analysis=ticket_analysis,
        policy_research=policy_research,
        final_report=final_report,
        raw_outputs=raw_outputs,
    )


# Parse CLI arguments and run the CrewAI customer support workflow.
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the CrewAI Multi-Agent Customer Support Assistant."
    )
    parser.add_argument(
        "--complaint",
        type=str,
        default=SAMPLE_COMPLAINT,
        help="Customer complaint text to analyze (defaults to the project brief sample).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose CrewAI execution logs.",
    )
    args = parser.parse_args()

    result = run_support_crew(complaint=args.complaint, verbose=args.verbose)
    print(json.dumps(result.model_dump(), indent=2))


if __name__ == "__main__":
    main()
