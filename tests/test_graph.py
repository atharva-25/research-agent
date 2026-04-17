"""Tests for app/agent/graph.py — all LLM and instructor calls are mocked."""

from __future__ import annotations

import uuid
from datetime import datetime
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, ToolMessage

from app.schemas.models import KeyFact, ResearchNote, ResearchSource

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_tool_call(name: str = "web_search", call_id: str | None = None) -> dict:
    """Return a minimal tool-call dict matching LangChain's format."""
    return {
        "name": name,
        "args": {"query": "test"},
        "id": call_id or str(uuid.uuid4()),
        "type": "tool_call",
    }


def _fake_note(tool_calls_made: int = 3) -> ResearchNote:
    """Build a minimal valid ResearchNote for test assertions."""
    return ResearchNote(
        query="test query",
        summary="A comprehensive summary of the findings.",
        key_facts=[
            KeyFact(fact=f"Fact {i}", confidence="high", source_url="https://ex.com")
            for i in range(5)
        ],
        sources=[
            ResearchSource(
                url="https://example.com",
                title="Example",
                snippet="Snippet.",
                source_type="web",
            )
        ],
        follow_up_questions=["Q1?", "Q2?", "Q3?"],
        tool_calls_made=tool_calls_made,
        model_used="deepseek-r1-distill-llama-70b",
        created_at=datetime(2026, 4, 12, 14, 0),
    )


def _make_stream(*chunks: dict):
    """Return an iterable that yields the given chunk dicts."""
    return iter(chunks)


# ---------------------------------------------------------------------------
# run_research
# ---------------------------------------------------------------------------


class TestRunResearch:
    """run_research returns (str, int) and counts tool-call AIMessages."""

    def test_returns_tuple_of_str_and_int(self) -> None:
        """Return type is (str, int)."""
        ai_final = AIMessage(content="Final research answer.")
        stream_chunks = [{"agent": {"messages": [ai_final]}}]

        with patch("app.agent.graph.compiled_graph") as mock_graph:
            mock_graph.stream.return_value = iter(stream_chunks)
            from app.agent.graph import run_research

            content, count = run_research("What is LangGraph?")

        assert isinstance(content, str)
        assert isinstance(count, int)

    def test_returns_last_ai_message_content(self) -> None:
        """Content returned is from the final AIMessage."""
        first_ai = AIMessage(content="Intermediate thought.")
        final_ai = AIMessage(content="The definitive final answer.")
        stream_chunks = [
            {"agent": {"messages": [first_ai]}},
            {"agent": {"messages": [final_ai]}},
        ]

        with patch("app.agent.graph.compiled_graph") as mock_graph:
            mock_graph.stream.return_value = iter(stream_chunks)
            from app.agent.graph import run_research

            content, _ = run_research("test")

        assert content == "The definitive final answer."

    def test_tool_call_count_correctly_counted(self) -> None:
        """Each AIMessage with tool_calls increments the counter by 1."""
        tc1 = _make_tool_call("web_search")
        tc2 = _make_tool_call("search_arxiv")

        ai_call_1 = AIMessage(content="", tool_calls=[tc1])
        tool_result_1 = ToolMessage(content="result 1", tool_call_id=tc1["id"])

        ai_call_2 = AIMessage(content="", tool_calls=[tc2])
        tool_result_2 = ToolMessage(content="result 2", tool_call_id=tc2["id"])

        ai_final = AIMessage(content="Final answer after two rounds.")

        stream_chunks = [
            {"agent": {"messages": [ai_call_1]}},
            {"tools": {"messages": [tool_result_1]}},
            {"agent": {"messages": [ai_call_2]}},
            {"tools": {"messages": [tool_result_2]}},
            {"agent": {"messages": [ai_final]}},
        ]

        with patch("app.agent.graph.compiled_graph") as mock_graph:
            mock_graph.stream.return_value = iter(stream_chunks)
            from app.agent.graph import run_research

            _, count = run_research("test")

        assert count == 2

    def test_zero_tool_calls_when_no_tool_messages(self) -> None:
        """Count is 0 when the agent answers without using any tools."""
        ai_final = AIMessage(content="Direct answer, no tools needed.")
        stream_chunks = [{"agent": {"messages": [ai_final]}}]

        with patch("app.agent.graph.compiled_graph") as mock_graph:
            mock_graph.stream.return_value = iter(stream_chunks)
            from app.agent.graph import run_research

            _, count = run_research("simple question")

        assert count == 0

    def test_single_ai_message_with_multiple_tool_calls_counts_as_one(self) -> None:
        """An AIMessage with 2 tool calls still counts as 1, not 2."""
        tc1 = _make_tool_call("web_search", "id-1")
        tc2 = _make_tool_call("search_arxiv", "id-2")

        ai_multi = AIMessage(content="", tool_calls=[tc1, tc2])
        ai_final = AIMessage(content="Done.")

        stream_chunks = [
            {"agent": {"messages": [ai_multi]}},
            {"agent": {"messages": [ai_final]}},
        ]

        with patch("app.agent.graph.compiled_graph") as mock_graph:
            mock_graph.stream.return_value = iter(stream_chunks)
            from app.agent.graph import run_research

            _, count = run_research("multi-tool test")

        assert count == 1


# ---------------------------------------------------------------------------
# synthesize_note
# ---------------------------------------------------------------------------


class TestSynthesizeNote:
    """synthesize_note returns a ResearchNote with correct fields."""

    def test_returns_research_note(self) -> None:
        """Return type is ResearchNote."""
        fake_note = _fake_note(tool_calls_made=0)

        with (
            patch("app.agent.graph.instructor") as mock_instructor,
            patch("app.agent.graph.Groq"),
        ):
            mock_client = MagicMock()
            mock_instructor.from_groq.return_value = mock_client
            mock_instructor.Mode.JSON = "json"
            mock_client.chat.completions.create.return_value = fake_note

            from app.agent.graph import synthesize_note

            result = synthesize_note("test query", "raw research text", 4)

        assert isinstance(result, ResearchNote)

    def test_tool_calls_made_is_set(self) -> None:
        """tool_calls_made on the returned note equals the argument passed in."""
        fake_note = _fake_note(tool_calls_made=0)

        with (
            patch("app.agent.graph.instructor") as mock_instructor,
            patch("app.agent.graph.Groq"),
        ):
            mock_client = MagicMock()
            mock_instructor.from_groq.return_value = mock_client
            mock_instructor.Mode.JSON = "json"
            mock_client.chat.completions.create.return_value = fake_note

            from app.agent.graph import synthesize_note

            result = synthesize_note("query", "raw", 7)

        assert result.tool_calls_made == 7

    def test_model_used_is_set(self) -> None:
        """model_used is always set to the expected model name."""
        fake_note = _fake_note()
        fake_note.model_used = "some-other-model"

        with (
            patch("app.agent.graph.instructor") as mock_instructor,
            patch("app.agent.graph.Groq"),
        ):
            mock_client = MagicMock()
            mock_instructor.from_groq.return_value = mock_client
            mock_instructor.Mode.JSON = "json"
            mock_client.chat.completions.create.return_value = fake_note

            from app.agent.graph import synthesize_note

            result = synthesize_note("query", "raw", 3)

        assert result.model_used == "deepseek-r1-distill-llama-70b"

    def test_prompt_contains_query_and_raw_research(self) -> None:
        """The prompt passed to the LLM includes both query and raw_research."""
        fake_note = _fake_note()

        with (
            patch("app.agent.graph.instructor") as mock_instructor,
            patch("app.agent.graph.Groq"),
        ):
            mock_client = MagicMock()
            mock_instructor.from_groq.return_value = mock_client
            mock_instructor.Mode.JSON = "json"
            mock_client.chat.completions.create.return_value = fake_note

            from app.agent.graph import synthesize_note

            synthesize_note("my special query", "important raw findings", 2)

        call_kwargs = mock_client.chat.completions.create.call_args
        messages = call_kwargs.kwargs.get("messages") or call_kwargs.args[0]
        if isinstance(messages, dict):
            # called as positional
            all_text = str(call_kwargs)
        else:
            all_text = str(messages)

        assert "my special query" in all_text
        assert "important raw findings" in all_text
