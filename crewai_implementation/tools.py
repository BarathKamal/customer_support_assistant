"""
Custom policy lookup utilities and CrewAI tool for the Customer Support Assistant.

Reads company policy definitions from `data/policies.json` and returns grounded
matches without inventing policies for unmapped categories such as missing items
or unclear general complaints.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from app.config import PROJECT_ROOT

DEFAULT_POLICIES_PATH = PROJECT_ROOT / "data" / "policies.json"

POLICY_KEYWORD_MAP: dict[str, tuple[str, ...]] = {
    "delivery_delay": (
        "delivery delay",
        "delivery_delay",
        "late delivery",
        "delayed delivery",
        "delivered late",
        "late order",
        "delay",
        "late",
        "shipping delay",
    ),
    "damaged_product": (
        "damaged product",
        "damaged_product",
        "damaged",
        "broken",
        "defective",
        "cracked",
        "scratched",
        "damage",
    ),
    "refund": (
        "refund",
        "money back",
        "reimburse",
        "reimbursement",
        "return for refund",
    ),
}

UNMAPPED_INDICATORS: tuple[str, ...] = (
    "missing item",
    "missing_item",
    "missing",
    "item not in box",
    "not included",
    "incomplete order",
    "order cancellation",
    "cancel order",
    "cancellation",
    "general",
    "needs clarification",
    "unclear",
)


# Load policy records from the JSON dataset file.
def load_policies(policies_path: Path | None = None) -> dict[str, dict[str, Any]]:
    path = policies_path or DEFAULT_POLICIES_PATH
    if not path.exists():
        raise FileNotFoundError(f"Policy dataset not found at: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in policy dataset: {path}")
    return data


# Normalize free-text query strings to lowercase single-spaced text.
def normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_\s]", " ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


# Match an issue category or complaint query to a policy key in policies.json.
def match_policy_key(issue_query: str, policies: dict[str, dict[str, Any]]) -> str | None:
    normalized = normalize_text(issue_query)
    if not normalized:
        return None

    # Direct exact key match takes highest priority.
    underscored = normalized.replace(" ", "_")
    if underscored in policies:
        return underscored

    # Explicitly treat missing-item, cancellation, or unclear complaints as unmapped
    # when no direct policy key matches them.
    for indicator in UNMAPPED_INDICATORS:
        if indicator in normalized and not any(
            keyword in normalized
            for key, keywords in POLICY_KEYWORD_MAP.items()
            if key in policies
            for keyword in keywords
        ):
            return None

    # Match against known policy keywords and official policy names.
    for policy_key, policy_data in policies.items():
        policy_name = normalize_text(str(policy_data.get("policy_name", "")))
        if policy_name and policy_name in normalized:
            return policy_key

    for policy_key, keywords in POLICY_KEYWORD_MAP.items():
        if policy_key not in policies:
            continue
        for keyword in keywords:
            pattern = rf"\b{re.escape(keyword)}\b"
            if re.search(pattern, normalized):
                return policy_key

    return None


# Search company policies and return a grounded dictionary result.
def search_company_policy(
    issue_query: str,
    policies_path: Path | None = None,
) -> dict[str, Any]:
    try:
        policies = load_policies(policies_path)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        return {
            "policy_found": False,
            "policy_key": None,
            "policy_name": "No matching policy found",
            "conditions": [],
            "action": "Escalate for manual policy lookup due to policy data error",
            "error": str(exc),
        }

    matched_key = match_policy_key(issue_query, policies)
    if matched_key is None:
        return {
            "policy_found": False,
            "policy_key": None,
            "policy_name": "No matching policy found",
            "conditions": [],
            "action": (
                "No matching policy exists in policies.json. Do not invent refund or "
                "compensation eligibility; request clarification or escalate for manual review."
            ),
            "query": issue_query,
        }

    policy = policies[matched_key]
    return {
        "policy_found": True,
        "policy_key": matched_key,
        "policy_name": policy.get("policy_name", matched_key),
        "conditions": list(policy.get("conditions", [])),
        "action": policy.get("action", "Review manually"),
        "query": issue_query,
    }


class PolicySearchInput(BaseModel):
    """Input schema for the CrewAI policy search tool."""

    issue_query: str = Field(
        ...,
        description=(
            "The complaint category or short issue description to look up in policies.json "
            "(for example: 'Delivery Delay', 'Damaged Product', 'Refund', 'Missing Item')."
        ),
    )


class PolicySearchTool(BaseTool):
    """CrewAI tool that searches company support policies in data/policies.json."""

    name: str = "policy_search_tool"
    description: str = (
        "Search company customer support policies stored in data/policies.json for a given "
        "complaint category or issue description. Returns policy_name, conditions, and action, "
        "or policy_found=false when no policy exists."
    )
    args_schema: type[BaseModel] = PolicySearchInput

    # Execute the policy search tool and serialize the grounded result as JSON.
    def _run(self, issue_query: str) -> str:
        result = search_company_policy(issue_query)
        return json.dumps(result, indent=2)
