"""
Unit tests for Phase 2 (policy data, Pydantic schemas, and CrewAI orchestration).

Validates the policy JSON dataset, shared Pydantic output contracts, custom
policy search tool behavior across all five test scenarios (TC01-TC05), and
CrewAI sequential wiring without requiring live Gemini API calls.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from crewai import Process
from crewai.llms.base_llm import BaseLLM
from crewai.llms.providers.gemini.completion import GeminiCompletion

from common.schemas import PolicyResearchResult, SupportReport, TicketAnalysis, WorkflowResult
from crewai_implementation.agents import build_gemini_llm
from crewai_implementation.crew import (
    SAMPLE_COMPLAINT,
    build_support_crew,
    extract_task_model,
    parse_json_payload,
    run_support_crew,
)
from crewai_implementation.tools import PolicySearchTool, load_policies, search_company_policy


class TestPolicyDatasetAndTool(unittest.TestCase):
    """Tests covering data/policies.json and custom policy lookup behavior."""

    # Verify policies.json contains the three policies specified in the brief.
    def test_policies_json_matches_expected_keys(self) -> None:
        policies = load_policies()
        self.assertEqual(set(policies.keys()), {"delivery_delay", "damaged_product", "refund"})
        self.assertEqual(policies["delivery_delay"]["policy_name"], "Late Delivery Policy")
        self.assertEqual(policies["damaged_product"]["policy_name"], "Damaged Product Policy")
        self.assertEqual(policies["refund"]["policy_name"], "Refund Policy")

    # Verify TC01 delivery delay resolves to Late Delivery Policy.
    def test_tc01_delivery_delay_policy_lookup(self) -> None:
        result = search_company_policy("Delivery Delay")
        self.assertTrue(result["policy_found"])
        self.assertEqual(result["policy_key"], "delivery_delay")
        self.assertEqual(result["policy_name"], "Late Delivery Policy")
        self.assertEqual(result["action"], "Check compensation eligibility")

    # Verify TC02 damaged product resolves to Damaged Product Policy.
    def test_tc02_damaged_product_policy_lookup(self) -> None:
        result = search_company_policy("Damaged product received")
        self.assertTrue(result["policy_found"])
        self.assertEqual(result["policy_key"], "damaged_product")
        self.assertEqual(result["policy_name"], "Damaged Product Policy")

    # Verify TC03 refund request resolves to Refund Policy.
    def test_tc03_refund_policy_lookup(self) -> None:
        result = search_company_policy("Customer requesting refund")
        self.assertTrue(result["policy_found"])
        self.assertEqual(result["policy_key"], "refund")
        self.assertEqual(result["policy_name"], "Refund Policy")

    # Verify TC04 missing item returns policy_found=False without inventing a policy.
    def test_tc04_missing_item_has_no_policy(self) -> None:
        result = search_company_policy("Missing Item")
        self.assertFalse(result["policy_found"])
        self.assertIsNone(result["policy_key"])
        self.assertEqual(result["policy_name"], "No matching policy found")
        self.assertEqual(result["conditions"], [])

    # Verify TC05 unclear complaint returns policy_found=False.
    def test_tc05_general_unclear_has_no_policy(self) -> None:
        result = search_company_policy("General / Needs clarification")
        self.assertFalse(result["policy_found"])
        self.assertIsNone(result["policy_key"])
        self.assertEqual(result["policy_name"], "No matching policy found")

    # Verify missing policy file errors are handled cleanly instead of crashing.
    def test_missing_policies_file_handled_gracefully(self) -> None:
        result = search_company_policy(
            "Delivery Delay",
            policies_path=Path("data/does_not_exist.json"),
        )
        self.assertFalse(result["policy_found"])
        self.assertIn("error", result)

    # Verify the CrewAI PolicySearchTool returns valid JSON output.
    def test_crewai_policy_search_tool_run(self) -> None:
        tool = PolicySearchTool()
        raw_output = tool._run(issue_query="Delivery Delay")
        parsed = json.loads(raw_output)
        self.assertTrue(parsed["policy_found"])
        self.assertEqual(parsed["policy_name"], "Late Delivery Policy")


class TestSchemasAndCrewAIWiring(unittest.TestCase):
    """Tests covering Pydantic schemas, CrewAI wiring, and output extraction."""

    # Verify SupportReport accepts the exact example payload from the project brief.
    def test_support_report_schema_matches_brief(self) -> None:
        report = SupportReport(
            issue_category="Delivery Delay",
            sentiment="Negative",
            priority="Medium",
            policy_reference="Late Delivery Policy",
            resolution="Check compensation eligibility",
            customer_response="We apologise for the delay...",
            escalation_required=False,
        )
        self.assertFalse(report.escalation_required)
        self.assertEqual(report.policy_reference, "Late Delivery Policy")

    # Verify native Gemini LLM construction uses the shared gemini/ model prefix.
    def test_build_gemini_llm_uses_native_gemini_provider(self) -> None:
        llm = build_gemini_llm(api_key="unit-test-placeholder-key")
        self.assertIsInstance(llm, BaseLLM)
        self.assertIsInstance(llm, GeminiCompletion)
        self.assertEqual(llm.provider, "gemini")
        self.assertEqual(llm.model, "gemini-3.5-flash-lite")

    # Verify CrewAI builds three sequential agents with proper tool and context wiring.
    def test_build_support_crew_sequential_wiring(self) -> None:
        llm = build_gemini_llm(api_key="unit-test-placeholder-key")
        crew, (ticket_task, policy_task, response_task) = build_support_crew(llm=llm)

        self.assertEqual(crew.process, Process.sequential)
        self.assertEqual(len(crew.agents), 3)
        self.assertEqual(len(crew.tasks), 3)

        ticket_agent, policy_agent, response_agent = crew.agents
        self.assertFalse(ticket_agent.allow_delegation)
        self.assertFalse(policy_agent.allow_delegation)
        self.assertFalse(response_agent.allow_delegation)

        self.assertEqual(len(ticket_agent.tools), 0)
        self.assertEqual(len(policy_agent.tools), 1)
        self.assertEqual(policy_agent.tools[0].name, "policy_search_tool")
        self.assertEqual(len(response_agent.tools), 0)

        self.assertIs(ticket_task.output_pydantic, TicketAnalysis)
        self.assertIs(policy_task.output_pydantic, PolicyResearchResult)
        self.assertIs(response_task.output_pydantic, SupportReport)

        self.assertEqual(policy_task.context, [ticket_task])
        self.assertEqual(response_task.context, [ticket_task, policy_task])

    # Verify parse_json_payload extracts fenced and raw JSON objects safely.
    def test_parse_json_payload_handles_code_fence(self) -> None:
        payload = '```json\n{"issue_category": "Refund"}\n```'
        self.assertEqual(parse_json_payload(payload), {"issue_category": "Refund"})
        self.assertIsNone(parse_json_payload("not json"))

    # Verify extract_task_model supports Pydantic, json_dict, and raw JSON fallbacks.
    def test_extract_task_model_fallbacks(self) -> None:
        sample = {
            "issue_category": "Delivery Delay",
            "sentiment": "Negative",
            "priority": "Medium",
            "customer_id": "C101",
            "order_id": "ORD1023",
            "issue_summary": "Delivered four days late.",
        }
        task_with_pydantic = SimpleNamespace(
            output=SimpleNamespace(pydantic=TicketAnalysis(**sample), json_dict=None, raw="")
        )
        task_with_json_dict = SimpleNamespace(
            output=SimpleNamespace(pydantic=None, json_dict=sample, raw="")
        )
        task_with_raw = SimpleNamespace(
            output=SimpleNamespace(pydantic=None, json_dict=None, raw=json.dumps(sample))
        )

        self.assertEqual(extract_task_model(task_with_pydantic, TicketAnalysis).order_id, "ORD1023")
        self.assertEqual(extract_task_model(task_with_json_dict, TicketAnalysis).order_id, "ORD1023")
        self.assertEqual(extract_task_model(task_with_raw, TicketAnalysis).order_id, "ORD1023")

    # Verify empty customer complaints raise ValueError before invoking the crew.
    def test_run_support_crew_rejects_empty_complaint(self) -> None:
        with self.assertRaises(ValueError):
            run_support_crew("   ")

    # Verify run_support_crew returns a validated WorkflowResult using a mocked kickoff.
    def test_run_support_crew_returns_workflow_result(self) -> None:
        llm = build_gemini_llm(api_key="unit-test-placeholder-key")
        analysis = TicketAnalysis(
            issue_category="Delivery Delay",
            sentiment="Negative",
            priority="Medium",
            customer_id="C101",
            order_id="ORD1023",
            issue_summary="Laptop accessory delivered four days late.",
        )
        policy = PolicyResearchResult(
            policy_found=True,
            policy_key="delivery_delay",
            policy_reference="Late Delivery Policy",
            conditions=[
                "Delivery delay must be verified",
                "Compensation depends on eligibility",
            ],
            eligibility_status="Pending verification",
            recommended_action="Check compensation eligibility",
            notes="Do not promise compensation before verification.",
        )
        report = SupportReport(
            issue_category="Delivery Delay",
            sentiment="Negative",
            priority="Medium",
            policy_reference="Late Delivery Policy",
            resolution="Check compensation eligibility",
            customer_response=(
                "We apologise for the four-day delivery delay on order ORD1023. "
                "We will verify the delay and check your compensation eligibility."
            ),
            escalation_required=False,
        )

        # Simulate Crew.kickoff populating outputs on all three tasks sequentially.
        def fake_kickoff(self, inputs: dict[str, str]):
            self.tasks[0].output = SimpleNamespace(pydantic=analysis, raw=analysis.model_dump_json())
            self.tasks[1].output = SimpleNamespace(pydantic=policy, raw=policy.model_dump_json())
            self.tasks[2].output = SimpleNamespace(pydantic=report, raw=report.model_dump_json())
            return SimpleNamespace(pydantic=report, raw=report.model_dump_json())

        with patch("crewai.Crew.kickoff", new=fake_kickoff):
            result = run_support_crew(SAMPLE_COMPLAINT, llm=llm)

        self.assertIsInstance(result, WorkflowResult)
        self.assertEqual(result.framework, "CrewAI")
        self.assertEqual(result.ticket_analysis.order_id, "ORD1023")
        self.assertEqual(result.policy_research.policy_reference, "Late Delivery Policy")
        self.assertEqual(result.final_report.resolution, "Check compensation eligibility")
        self.assertFalse(result.final_report.escalation_required)


if __name__ == "__main__":
    unittest.main()
