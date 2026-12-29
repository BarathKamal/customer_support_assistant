# Multi-Agent Customer Support Assistant

An AI-assisted retail complaint workflow that will classify customer issues, check policy guidance, recommend a resolution, and draft a customer response. The project brief calls for equivalent CrewAI and Google ADK implementations using Gemini, a Streamlit interface, JSON policy data, and Pydantic output validation.

## Phase 1: Environment setup

This phase defines the Python dependencies and local secret handling. Later phases will add the agent implementations, policy data, and application interface.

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

Set `GOOGLE_API_KEY` in `.env` before running a Gemini-backed workflow. `.env` is excluded from Git; do not commit real credentials.

## Planned project phases

1. Environment setup
2. CrewAI implementation
3. Google ADK implementation
4. Streamlit integration

The project brief also specifies JSON policy data, structured output validation, tests, and setup documentation as implementation deliverables.
