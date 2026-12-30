"""
CrewAI implementation package for the Multi-Agent Customer Support Assistant.

Provides role-based sequential multi-agent orchestration using Google Gemini
and a custom JSON-backed policy search tool.
"""

from crewai_implementation.crew import build_support_crew, run_support_crew

__all__ = ["build_support_crew", "run_support_crew"]
