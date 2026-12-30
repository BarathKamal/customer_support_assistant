"""
Google ADK implementation package for the Multi-Agent Customer Support Assistant.

Provides workflow-based sequential multi-agent orchestration using Google ADK's
`SequentialAgent`, shared session state, Google Gemini, and a custom JSON-backed
policy search tool.
"""

from adk_implementation.agent import build_root_agent, root_agent, run_support_adk

__all__ = ["build_root_agent", "root_agent", "run_support_adk"]
