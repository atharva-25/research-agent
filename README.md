# 🔬 Research Assistant

A ReAct-style LangGraph agent that autonomously researches any topic — searching
the web, academic papers, and individual pages — then synthesizes findings into a
structured, exportable note.

![Python](https://img.shields.io/badge/python-3.11-blue?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2-4B8BBE)
![Groq](https://img.shields.io/badge/Groq-DeepSeek_R1-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.44-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)
![CI](https://github.com/your-username/research-agent/actions/workflows/ci.yml/badge.svg)

---

## Features

- **Autonomous research** — the agent decides which tools to call based on what
  it finds; it is not a hardcoded chain
- **Three research tools** — `web_search` (Tavily), `search_arxiv` (academic
  papers), `read_url` (full page content via httpx + BeautifulSoup)
- **Structured output** — every research session produces a validated
  `ResearchNote` with a summary, key facts with confidence levels, sources, and
  follow-up questions
- **Persistent storage** — notes are saved to SQLite and searchable by keyword
- **Streamlit UI** — two-column layout with live streaming status, tabbed results,
  and a saved-notes sidebar
- **JSON export** — download any note as a formatted JSON file

---

## Architecture

```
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
├── pyproject.toml
└── .env.example
```

---

## Local Setup

```bash
git clone <repo-url>
cd research-agent
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Fill in API keys in .env
streamlit run main.py
```

The app will open at `http://localhost:8501`.

---

## HuggingFace Spaces Deployment

1. Push this repo to GitHub
2. Go to [huggingface.co/new-space](https://huggingface.co/new-space) and create
   a new Space
3. Select **Streamlit** as the SDK
4. Connect your GitHub repo under **Source repository**
5. Go to **Settings → Variables and Secrets**
6. Add `GROQ_API_KEY` and `TAVILY_API_KEY` as **secrets**
7. The Space auto-deploys on every push to `main`

> `app.py` at the repo root is the HuggingFace Spaces entry point
> (identical to `main.py`).

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | API key from [console.groq.com](https://console.groq.com) |
| `TAVILY_API_KEY` | Yes | API key from [tavily.com](https://tavily.com) |

Copy `.env.example` to `.env` and fill in both keys for local development.

---

## How It Works

The agent follows a **ReAct** (Reason + Act) loop:

1. **Query** — you submit a research question
2. **Reason** — the LLM inspects what it knows and decides which tool to call
   next (`web_search`, `search_arxiv`, or `read_url`)
3. **Act** — the chosen tool fetches real-time data (web results, arXiv papers,
   or full page content)
4. **Observe** — the agent reads the tool output and updates its understanding
5. **Repeat** — steps 2–4 repeat (typically 3–6 rounds) until the agent has
   enough information
6. **Synthesize** — a second LLM call with Instructor extracts a validated
   `ResearchNote` (Pydantic v2) from the accumulated findings

The ReAct loop is implemented with `create_react_agent` from
`langgraph.prebuilt` — the agent is **not** a hardcoded chain.

---

## Tech Stack

| Component | Library / Service |
|---|---|
| Agent framework | [LangGraph](https://github.com/langchain-ai/langgraph) ≥ 0.2 |
| LLM | DeepSeek R1 Distill 70B via [Groq](https://groq.com) |
| LLM client | [langchain-groq](https://pypi.org/project/langchain-groq/) |
| Web search | [Tavily](https://tavily.com) |
| HTTP + scraping | [httpx](https://www.python-httpx.org) + [BeautifulSoup4](https://www.crummy.com/software/BeautifulSoup/) |
| Academic search | [arxiv](https://pypi.org/project/arxiv/) Python library |
| Structured output | [Instructor](https://python.useinstructor.com) + Pydantic v2 |
| Persistence | SQLite (stdlib `sqlite3`) |
| UI | [Streamlit](https://streamlit.io) |
| Linting / formatting | [ruff](https://docs.astral.sh/ruff/) |
| Testing | pytest + pytest-mock |
| CI | GitHub Actions |
| Deployment | HuggingFace Spaces |

---

## Contributing

1. Fork the repo and create a feature branch
2. Run `ruff check app/ tests/ main.py app.py` and fix any issues
3. Add or update tests — all external API calls must be mocked
4. Run `pytest tests/ -v` and ensure everything passes
5. Open a pull request against `main`

Please follow the code style rules in `CLAUDE.md`.
