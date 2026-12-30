"""
Unit tests for Phase 3 (Google ADK sequential workflow implementation).

Validates the independent policy search tool across TC01-TC05, the
`SequentialAgent` hierarchy and session-state configuration, JSON/Pydantic state
parsing helpers, and mocked end-to-end execution returning `WorkflowResult`.
"""

from __future__ import annotations

import asyncio
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from google.adk.agents import SequentialAgent
from google.adk.sessions import InMemorySessionService

from adk_implementation.agent import (
    SAMPLE_COMPLAINT,
    build_root_agent,
    parse_json_payload,
    parse_state_model,
    run_support_adk_async,
)
from adk_implementation.tools import search_policy, search_policy_from_path
from app.config import get_gemini_model
from common.schemas import (
    PolicyResearchResult,
    SupportReport,
    TicketAnalysis,
    WorkflowResult,
)


class TestADKPolicyTool(unittest.TestCase):
    """Tests covering the independent Google ADK policy search tool."""

    # Verify TC01 delivery delay resolves to Late Delivery Policy.
    def test_tc01_delivery_delay(self) -> None:
        result = search_policy("Delivery Delay")
        self.assertTrue(result["policy_found"])
        self.assertEqual(result["policy_key"], "delivery_delay")
        self.assertEqual(result["policy_name"], "Late Delivery Policy")

    # Verify TC02 damaged product resolves to Damaged Product Policy.
    def test_tc02_damaged_product(self) -> None:
        result = search_policy("Damaged product received")
        self.assertTrue(result["policy_found"])
        self.assertEqual(result["policy_key"], "damaged_product")

    # Verify TC03 refund request resolves to Refund Policy.
    def test_tc03_refund(self) -> None:
        result = search_policy("Customer requesting refund")
        self.assertTrue(result["policy_found"])
        self.assertEqual(result["policy_key"], "refund")

    # Verify TC04 missing item returns policy_found=False without inventing eligibility.
    def test_tc04_missing_item_unmapped(self) -> None:
        result = search_policy("Missing Item")
        self.assertFalse(result["policy_found"])
        self.assertIsNone(result["policy_key"])
        self.assertEqual(result["policy_name"], "No matching policy found")

    # Verify TC05 general unclear complaint returns policy_found=False.
    def test_tc05_general_unclear_unmapped(self) -> None:
        result = search_policy("General / Needs clarification")
        self.assertFalse(result["policy_found"])
        self.assertEqual(result["policy_name"], "No matching policy found")

    # Verify missing policy dataset file returns a structured error payload.
    def test_missing_policies_file_handled_gracefully(self) -> None:
        result = search_policy_from_path(
            "Delivery Delay",
            policies_path=Path("data/does_not_exist.json"),
        )
        self.assertFalse(result["policy_found"])
        self.assertIn("error", result)


class TestADKAgentHierarchyAndRunner(unittest.TestCase):
    """Tests covering ADK SequentialAgent wiring and mocked async execution."""

    # Verify root_agent is a SequentialAgent with three properly configured sub-agents.
    def test_build_root_agent_structure(self) -> None:
        expected_model = get_gemini_model()
        root = build_root_agent()

        self.assertIsInstance(root, SequentialAgent)
        self.assertEqual(root.name, "customer_support_root_agent")
        self.assertEqual(len(root.sub_agents), 3)

        ticket_agent, policy_agent, response_agent = root.sub_agents
        self.assertEqual(ticket_agent.name, "ticket_analysis_agent")
        self.assertEqual(policy_agent.name, "policy_research_agent")
        self.assertEqual(response_agent.name, "response_generation_agent")

        for sub_agent in root.sub_agents:
            self.assertEqual(sub_agent.model, expected_model)
            self.assertTrue(sub_agent.disallow_transfer_to_parent)
            self.assertTrue(sub_agent.disallow_transfer_to_peers)

        self.assertEqual(ticket_agent.output_key, "ticket_analysis")
        self.assertIs(ticket_agent.output_schema, TicketAnalysis)
        self.assertEqual(len(ticket_agent.tools), 0)

        self.assertEqual(policy_agent.output_key, "policy_research")
        self.assertIsNone(policy_agent.output_schema)
        self.assertEqual(policy_agent.tools, [search_policy])

        self.assertEqual(response_agent.output_key, "final_report")
        self.assertIs(response_agent.output_schema, SupportReport)
        self.assertEqual(len(response_agent.tools), 0)

    # Verify JSON extraction and Pydantic state parsing handle dicts and code fences.
    def test_parse_json_and_state_model_helpers(self) -> None:
        fenced = '```json\n{"policy_found": false, "policy_key": null, "policy_reference": "No matching policy found", "conditions": [], "eligibility_status": "Unknown", "recommended_action": "Escalate"}\n```'
        parsed = parse_json_payload(fenced)
        self.assertIsInstance(parsed, dict)

        model = parse_state_model(fenced, PolicyResearchResult)
        self.assertIsInstance(model, PolicyResearchResult)
        self.assertFalse(model.policy_found)

    # Verify empty customer complaints raise ValueError before session creation.
    def test_run_support_adk_rejects_empty_complaint(self) -> None:
        with self.assertRaises(ValueError):
            asyncio.run(run_support_adk_async("   ", validate_api_key=False))

    # Verify run_support_adk_async returns a validated WorkflowResult with a fake runner.
    def test_run_support_adk_async_returns_workflow_result(self) -> None:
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
            notes="Grounded in policies.json.",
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

        class FakeRunner:
            """Minimal fake ADK Runner that populates session state sequentially."""

            # Initialize the fake runner with the injected session service.
            def __init__(self, *, agent, app_name: str, session_service: InMemorySessionService) -> None:
                self.agent = agent
                self.app_name = app_name
                self.session_service = session_service

            # Yield fake ADK stage events and populate session state outputs.
            async def run_async(self, *, user_id: str, session_id: str, new_message):
                session = await self.session_service.get_session(
                    app_name=self.app_name,
                    user_id=user_id,
                    session_id=session_id,
                )
                session.state["ticket_analysis"] = analysis.model_dump()
                session.state["policy_research"] = json.dumps(policy.model_dump())
                session.state["final_report"] = report.model_dump()
                yield SimpleNamespace(
                    author="ticket_analysis_agent",
                    content=SimpleNamespace(parts=[SimpleNamespace(text=analysis.model_dump_json())]),
                )
                yield SimpleNamespace(
                    author="policy_research_agent",
                    content=SimpleNamespace(parts=[SimpleNamespace(text=policy.model_dump_json())]),
                )
                yield SimpleNamespace(
                    author="response_generation_agent",
                    content=SimpleNamespace(parts=[SimpleNamespace(text=report.model_dump_json())]),
                )

        result = asyncio.run(
            run_support_adk_async(
                complaint=SAMPLE_COMPLAINT,
                session_service=InMemorySessionService(),
                runner_cls=FakeRunner,
                validate_api_key=False,
            )
        )

        self.assertIsInstance(result, WorkflowResult)
        self.assertEqual(result.framework, "Google ADK")
        self.assertEqual(result.ticket_analysis.order_id, "ORD1023")
        self.assertEqual(result.policy_research.policy_reference, "Late Delivery Policy")
        self.assertEqual(result.final_report.resolution, "Check compensation eligibility")
        self.assertFalse(result.final_report.escalation_required)


if __name__ == "__main__":
    unittest.main()
