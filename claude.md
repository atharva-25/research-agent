# Research Agent — Project Context

## What this project is
A ReAct-style LangGraph agent that autonomously researches any topic.
The agent decides which tools to call based on what it finds — it is
NOT a chain. This distinction is architecturally important and must
be preserved in all implementations.

## Tech stack
- Python 3.11
- LangGraph >= 0.2.0 with create_react_agent from langgraph.prebuilt
- Groq API — model: deepseek-r1-distill-llama-70b
- langchain-groq (separate package, not included in base langchain)
- Tavily API for web search
- httpx + BeautifulSoup4 for URL reading
- arxiv Python library for academic search
- Instructor + Pydantic v2 for structured outputs
- SQLite via stdlib sqlite3 for persistence
- Streamlit for UI
- python-dotenv for env vars
- pip + venv (no uv, no poetry)
- ruff for linting and formatting
- pytest + pytest-mock for testing
- GitHub Actions for CI
- HuggingFace Spaces for deployment

## Project structure
research-agent/
├── .github/workflows/ci.yml
├── app/
│   ├── agent/
│   │   ├── graph.py       # LangGraph ReAct graph
│   │   ├── tools.py       # web_search, search_arxiv, read_url
│   │   └── prompts.py     # SYSTEM_PROMPT, FINAL_ANSWER_PROMPT
│   ├── schemas/
│   │   └── models.py      # Pydantic models
│   ├── database/
│   │   └── storage.py     # NoteStorage class (SQLite)
│   └── utils/
│       └── helpers.py     # truncate_text, format_datetime, etc.
├── tests/
├── main.py                # Streamlit UI entry point
├── app.py                 # Identical to main.py (HF Spaces)
├── requirements.txt
├── pyproject.toml         # ruff + pytest config only
├── .env.example
└── README.md

## Key architectural rules — never violate these
- create_react_agent from langgraph.prebuilt handles the ReAct loop
- ChatGroq from langchain_groq (not langchain_community)
- All Pydantic models use model_dump() not .dict() (v2 syntax)
- All API keys via os.getenv() — never hardcoded
- DB_PATH = Path.home() / ".research_agent" / "notes.db"
- Tools list must be: tools = [web_search, search_arxiv, read_url]

## Code style rules
- Type hints on every function and method
- Docstring on every function and class
- ruff line-length: 88
- No TODO comments — implement fully or raise NotImplementedError
- Tests must mock all external API calls — no real network calls

## Environment variables required
GROQ_API_KEY=
TAVILY_API_KEY=

## Commands
- Run app: streamlit run main.py
- Run tests: pytest tests/ -v
- Lint: ruff check app/ tests/ main.py
- Format: ruff format app/ tests/ main.py
- Setup: python -m venv venv && source venv/bin/activate && pip install -r requirements.txt