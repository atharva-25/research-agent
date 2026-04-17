"""Pytest configuration — set required environment variables before any imports."""

import os

# These must be set at module level so they are in place before test files
# import app.agent.graph (which initialises ChatGroq at module level).
os.environ.setdefault("GROQ_API_KEY", "test-groq-key")
os.environ.setdefault("TAVILY_API_KEY", "test-tavily-key")
