"""
Minimum test scenarios for the Multi-Agent Customer Support Assistant.

Defines the five benchmark complaints (TC01-TC05) from the project brief and
provides a CLI runner to execute them against either the CrewAI or Google ADK
implementation and print JSON results for comparison.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

TEST_CASES: list[dict[str, str]] = [
    {
        "id": "TC01",
        "scenario": "Late delivery complaint",
        "expected_category": "Delivery Delay",
        "complaint": (
            "Customer ID: C101\n"
            "Order ID: ORD1023\n\n"
            "I ordered a laptop accessory, and it was delivered four days late. "
            "I want compensation for the inconvenience caused."
        ),
    },
    {
        "id": "TC02",
        "scenario": "Damaged product received",
        "expected_category": "Damaged Product",
        "complaint": (
            "Customer ID: C102\n"
            "Order ID: ORD1045\n\n"
            "The wireless headphones I received arrived with a cracked headband "
            "and damaged packaging."
        ),
    },
    {
        "id": "TC03",
        "scenario": "Customer requesting refund",
        "expected_category": "Refund",
        "complaint": (
            "Customer ID: C103\n"
            "Order ID: ORD1078\n\n"
            "I no longer need this keyboard and would like to request a refund "
            "for my order."
        ),
    },
    {
        "id": "TC04",
        "scenario": "Missing item in order",
        "expected_category": "Missing Item",
        "complaint": (
            "Customer ID: C104\n"
            "Order ID: ORD1092\n\n"
            "My package arrived today, but the USB-C charging cable I ordered "
            "was missing from the box."
        ),
    },
    {
        "id": "TC05",
        "scenario": "Unclear customer complaint",
        "expected_category": "General / Needs clarification",
        "complaint": "Something is wrong with my recent purchase. Please help.",
    },
]


# Return all five benchmark test cases defined in the project specification.
def get_test_cases() -> list[dict[str, str]]:
    return [dict(case) for case in TEST_CASES]


# Execute one or more benchmark test cases with the selected agent framework.
def run_test_cases(
    framework: str,
    case_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    selected_ids = {cid.upper() for cid in case_ids} if case_ids else None
    cases = [
        case for case in TEST_CASES
        if selected_ids is None or case["id"] in selected_ids
    ]

    if framework == "CrewAI":
        from crewai_implementation.crew import run_support_crew

        runner = run_support_crew
    elif framework == "Google ADK":
        from adk_implementation.agent import run_support_adk

        runner = run_support_adk
    else:
        raise ValueError("framework must be 'CrewAI' or 'Google ADK'.")

    results: list[dict[str, Any]] = []
    for case in cases:
        outcome = runner(case["complaint"])
        results.append(
            {
                "id": case["id"],
                "scenario": case["scenario"],
                "expected_category": case["expected_category"],
                "result": outcome.model_dump(),
            }
        )
    return results


# Parse CLI arguments and execute the selected benchmark test cases.
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run benchmark support test cases (TC01-TC05)."
    )
    parser.add_argument(
        "--framework",
        choices=("CrewAI", "Google ADK"),
        default="CrewAI",
        help="Target framework to evaluate.",
    )
    parser.add_argument(
        "--cases",
        nargs="*",
        default=None,
        help="Optional subset of test case IDs (for example: TC01 TC04).",
    )
    args = parser.parse_args()

    outputs = run_test_cases(framework=args.framework, case_ids=args.cases)
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
