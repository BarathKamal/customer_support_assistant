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

Set `GOOGLE_API_KEY` in `.env` before running a Gemini-backed workflow. `GEMINI_MODEL` defaults to `gemini-3.5-flash-lite` so both CrewAI and Google ADK use the same Gemini model. `.env` is excluded from Git; do not commit real credentials.

### Verify environment

```powershell
.\.venv\Scripts\python.exe -m app.config
```

## Phase 2: CrewAI implementation

Implements the three-agent sequential workflow using CrewAI with Google Gemini (`gemini-3.5-flash-lite` via CrewAI's native Gemini provider):

- [data/policies.json](data/policies.json) — company policy dataset (`delivery_delay`, `damaged_product`, `refund`).
- [common/schemas.py](common/schemas.py) — shared Pydantic schemas (`TicketAnalysis`, `PolicyResearchResult`, `SupportReport`, `WorkflowResult`).
- [crewai_implementation/tools.py](crewai_implementation/tools.py) — custom `PolicySearchTool` backed by `data/policies.json` (handles missing policies honestly without inventing eligibility).
- [crewai_implementation/agents.py](crewai_implementation/agents.py) — Ticket Analysis, Policy Research, and Response Generation agents.
- [crewai_implementation/tasks.py](crewai_implementation/tasks.py) — sequentially chained tasks with `context` and `output_pydantic`.
- [crewai_implementation/crew.py](crewai_implementation/crew.py) — `Process.sequential` Crew orchestration and CLI entrypoint.

### Run CrewAI CLI

Ensure `GOOGLE_API_KEY` is set in `.env`, then run:

```powershell
.\.venv\Scripts\python.exe -m crewai_implementation.crew
```

Or pass a custom complaint:

```powershell
.\.venv\Scripts\python.exe -m crewai_implementation.crew --complaint "An item is missing from my order."
```

### Run Phase 2 unit tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Phase 3: Google ADK implementation

Implements the same three-agent sequential workflow independently using Google ADK (`SequentialAgent` + shared `InMemorySessionService` state) and the exact same Gemini model (`gemini-3.5-flash-lite`), policy data, and Pydantic schemas:

- [adk_implementation/tools.py](adk_implementation/tools.py) — independent `search_policy` function tool backed by `data/policies.json` (handles missing policies honestly without inventing eligibility).
- [adk_implementation/agent.py](adk_implementation/agent.py) — `ticket_analysis_agent`, `policy_research_agent`, `response_generation_agent`, deterministic `SequentialAgent` `root_agent`, and CLI entrypoint.
- [tests/test_adk_phase3.py](tests/test_adk_phase3.py) — unit tests for ADK policy lookup, `SequentialAgent` hierarchy, state parsing, and mocked async runner execution.

### Run Google ADK CLI

Ensure `GOOGLE_API_KEY` is set in `.env`, then run:

```powershell
.\.venv\Scripts\python.exe -m adk_implementation.agent
```

Or pass a custom complaint:

```powershell
.\.venv\Scripts\python.exe -m adk_implementation.agent --complaint "An item is missing from my order."
```

### Run Phase 3 unit tests

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_adk_phase3 -v
```

## Phase 4: Streamlit integration

Provides a single minimal frontend ([app.py](app.py)) to run and compare both frameworks side by side:

- Text area for customer complaints (prefilled with the project brief sample).
- Framework radio selector: `CrewAI` or `Google ADK`.
- Lazy framework imports so the UI launches immediately.
- Displays metrics, policy reference, recommended resolution, suggested response, and expandable JSON views for all three agent stages.
- Surfaces validation and execution errors clearly.

### Launch Streamlit UI

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

### Benchmark test cases (TC01–TC05)

Run the five benchmark complaints defined in [tests/test_cases.py](tests/test_cases.py) against either framework:

```powershell
.\.venv\Scripts\python.exe -m tests.test_cases --framework CrewAI --cases TC01 TC04
.\.venv\Scripts\python.exe -m tests.test_cases --framework "Google ADK" --cases TC01 TC04
```

### CrewAI vs Google ADK comparison

| Aspect | CrewAI (`crewai_implementation/`) | Google ADK (`adk_implementation/`) |
| --- | --- | --- |
| Orchestration | `Crew` + `Process.sequential` | `SequentialAgent` + `sub_agents` |
| Intermediate state | Task `context` chaining | Shared `InMemorySessionService` state (`output_key`) |
| Tool definition | `BaseTool` subclass (`PolicySearchTool`) | Python function tool (`search_policy`) |
| Structured output | `output_pydantic` on all 3 tasks | `output_schema` on ticket & response agents; JSON output on tool agent |
| Shared contract | `app/config.py`, `common/schemas.py`, `data/policies.json` | `app/config.py`, `common/schemas.py`, `data/policies.json` |

## Completed project phases

1. Environment setup (`feature/phase-1/environment-setup`)
2. CrewAI implementation (`feature/phase-2/crewai-implementation`)
3. Google ADK implementation (`feature/phase-3/google-adk-implementation`)
4. Streamlit integration (`feature/phase-4/streamlit-integration`)
