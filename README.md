# Multi-Agent Customer Support Assistant

An AI-assisted retail complaint workflow that will classify customer issues, check policy guidance, recommend a resolution, and draft a customer response. The project brief calls for equivalent CrewAI and Google ADK implementations using Gemini, a Streamlit interface, JSON policy data, and Pydantic output validation.

## Phase 1: Environment setup

This phase creates the Python virtual environment, installs the required dependencies, configures local secret handling, and defines the shared Gemini model configuration in `app/config.py`. Later phases will add the agent implementations, policy data, Pydantic output schemas, tests, and Streamlit interface.

### Requirements

- Python 3.10 or newer
- A Google AI API key for Gemini-backed phases

### Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GOOGLE_API_KEY` in `.env` before running a Gemini-backed workflow. `GEMINI_MODEL` defaults to `gemini-2.5-flash` so both CrewAI and Google ADK use the same Gemini model. `.env` is excluded from Git; do not commit real credentials.

### Verify environment

```powershell
.\.venv\Scripts\python.exe -m app.config
```

## Planned project phases

1. Environment setup (`feature/phase-1/environment-setup`)
2. CrewAI implementation (`feature/phase-2/crewai-implementation`)
3. Google ADK implementation (`feature/phase-3/google-adk-implementation`)
4. Streamlit integration (`feature/phase-4/streamlit-integration`)

The project brief also specifies JSON policy data, structured output validation, tests, and setup documentation as implementation deliverables.
