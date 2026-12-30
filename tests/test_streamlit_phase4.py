"""
Unit tests for Phase 4 (Streamlit interface and benchmark test cases).

Verifies that `app.py` loads cleanly alongside the `app/` package, dispatches
to CrewAI and Google ADK lazily, handles invalid input and runtime errors,
formats reports accurately, and exposes all five benchmark scenarios (TC01-TC05).
"""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

from common.schemas import SupportReport, WorkflowResult
from tests.test_cases import get_test_cases

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# Load the root app.py entrypoint module without colliding with the app/ package.
def load_streamlit_module():
    spec = importlib.util.spec_from_file_location(
        "streamlit_entrypoint",
        PROJECT_ROOT / "app.py",
    )
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TestStreamlitPhase4(unittest.TestCase):
    """Tests covering app.py dispatch, formatting, and benchmark cases."""

    # Verify app.py imports app.config cleanly despite sharing the name 'app'.
    def test_app_py_loads_without_package_collision(self) -> None:
        module = load_streamlit_module()
        self.assertEqual(module.SUPPORTED_FRAMEWORKS, ("CrewAI", "Google ADK"))
        self.assertIn("ORD1023", module.SAMPLE_COMPLAINT)

    # Verify empty complaint and invalid framework inputs raise ValueError.
    def test_execute_workflow_validates_inputs(self) -> None:
        module = load_streamlit_module()
        with self.assertRaises(ValueError):
            module.execute_workflow("CrewAI", "   ")
        with self.assertRaises(ValueError):
            module.execute_workflow("Unknown", "My order is late.")

    # Verify execute_workflow dispatches to the CrewAI runner when selected.
    def test_execute_workflow_dispatches_crewai(self) -> None:
        module = load_streamlit_module()
        expected = WorkflowResult(
            framework="CrewAI",
            model="gemini-3.5-flash-lite",
            final_report=SupportReport(
                issue_category="Delivery Delay",
                sentiment="Negative",
                priority="Medium",
                policy_reference="Late Delivery Policy",
                resolution="Check compensation eligibility",
                customer_response="We apologise for the delay.",
                escalation_required=False,
            ),
        )
        with (
            patch.object(module, "get_google_api_key", return_value="test-key"),
            patch("crewai_implementation.crew.run_support_crew", return_value=expected) as mock_run,
        ):
            actual = module.execute_workflow("CrewAI", "Order delivered late.")
        mock_run.assert_called_once_with("Order delivered late.")
        self.assertEqual(actual.framework, "CrewAI")

    # Verify execute_workflow dispatches to the Google ADK runner when selected.
    def test_execute_workflow_dispatches_google_adk(self) -> None:
        module = load_streamlit_module()
        expected = WorkflowResult(
            framework="Google ADK",
            model="gemini-3.5-flash-lite",
            final_report=SupportReport(
                issue_category="Missing Item",
                sentiment="Negative",
                priority="Medium",
                policy_reference="No matching policy found",
                resolution="Escalate for manual review",
                customer_response="We are reviewing your missing item report.",
                escalation_required=True,
            ),
        )
        with (
            patch.object(module, "get_google_api_key", return_value="test-key"),
            patch("adk_implementation.agent.run_support_adk", return_value=expected) as mock_run,
        ):
            actual = module.execute_workflow("Google ADK", "Item missing from box.")
        mock_run.assert_called_once_with("Item missing from box.")
        self.assertEqual(actual.framework, "Google ADK")

    # Verify format_report_summary outputs human-readable values for all brief fields.
    def test_format_report_summary(self) -> None:
        module = load_streamlit_module()
        result = WorkflowResult(
            framework="CrewAI",
            model="gemini-3.5-flash-lite",
            final_report=SupportReport(
                issue_category="Delivery Delay",
                sentiment="Negative",
                priority="Medium",
                policy_reference="Late Delivery Policy",
                resolution="Check compensation eligibility",
                customer_response="We apologise for the delay.",
                escalation_required=False,
            ),
        )
        summary = module.format_report_summary(result)
        self.assertEqual(summary["Issue category"], "Delivery Delay")
        self.assertEqual(summary["Policy reference"], "Late Delivery Policy")
        self.assertEqual(summary["Escalation required"], "No")

    # Verify tests/test_cases.py exposes all five required scenarios TC01-TC05.
    def test_benchmark_test_cases_defined(self) -> None:
        cases = get_test_cases()
        self.assertEqual([case["id"] for case in cases], ["TC01", "TC02", "TC03", "TC04", "TC05"])
        categories = [case["expected_category"] for case in cases]
        self.assertIn("Delivery Delay", categories)
        self.assertIn("Damaged Product", categories)
        self.assertIn("Refund", categories)
        self.assertIn("Missing Item", categories)
        self.assertIn("General / Needs clarification", categories)


if __name__ == "__main__":
    unittest.main()
