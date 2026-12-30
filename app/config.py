"""
Environment and Gemini configuration module for the Multi-Agent Customer Support Assistant.

Loads variables from the project root `.env` file, validates that the required
Google AI API key is configured without hardcoding secrets, and exposes a single
shared Gemini model configuration for both CrewAI and Google ADK frameworks.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
PLACEHOLDER_API_KEYS = {
    "",
    "your_google_api_key",
    "your_google_api_key_here",
}
REQUIRED_PACKAGES = (
    "crewai",
    "google.adk",
    "google.genai",
    "streamlit",
    "pydantic",
    "dotenv",
)


# Load environment variables from the project root .env file.
def load_environment() -> Path:
    env_path = PROJECT_ROOT / ".env"
    load_dotenv(dotenv_path=env_path, override=False)
    return env_path


# Retrieve the Google API key and optionally reject missing or placeholder values.
def get_google_api_key(required: bool = True) -> str:
    load_environment()
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if required and api_key.lower() in PLACEHOLDER_API_KEYS:
        raise ValueError(
            "GOOGLE_API_KEY is not configured. Copy .env.example to .env and set your real API key."
        )
    return api_key


# Return the shared Gemini model identifier configured for both frameworks.
def get_gemini_model() -> str:
    load_environment()
    model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
    return model or DEFAULT_GEMINI_MODEL


# Return the Gemini model string formatted with the provider prefix expected by CrewAI.
def get_crewai_model_name() -> str:
    model = get_gemini_model()
    return model if "/" in model else f"gemini/{model}"


# Check whether each required Python package can be imported in the active environment.
def check_required_packages() -> dict[str, bool]:
    return {
        package_name: importlib.util.find_spec(package_name) is not None
        for package_name in REQUIRED_PACKAGES
    }


# Summarize environment file presence, API key readiness, model choice, and package checks.
def verify_environment() -> dict[str, object]:
    env_path = load_environment()
    api_key = get_google_api_key(required=False)
    return {
        "env_file_exists": env_path.exists(),
        "google_api_key_configured": api_key.lower() not in PLACEHOLDER_API_KEYS,
        "gemini_model": get_gemini_model(),
        "crewai_model_name": get_crewai_model_name(),
        "packages": check_required_packages(),
    }


# Print a non-secret Phase 1 environment verification report to the console.
def main() -> None:
    report = verify_environment()
    print(f"env_file_exists: {report['env_file_exists']}")
    print(f"google_api_key_configured: {report['google_api_key_configured']}")
    print(f"gemini_model: {report['gemini_model']}")
    print(f"crewai_model_name: {report['crewai_model_name']}")
    print("packages:")
    for package_name, is_available in report["packages"].items():
        status = "OK" if is_available else "MISSING"
        print(f"  - {package_name}: {status}")


if __name__ == "__main__":
    main()
