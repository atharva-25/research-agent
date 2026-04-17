"""Tests for app/database/storage.py — uses tmp_path for isolation."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from app.database.storage import NoteStorage
from app.schemas.models import KeyFact, ResearchNote, ResearchSource

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def db(tmp_path: Path) -> NoteStorage:
    """Return a NoteStorage backed by a temporary database file."""
    return NoteStorage(db_path=tmp_path / "test.db")


def _make_note(
    query: str = "test query",
    summary: str = "A detailed summary of the research findings.",
    created_at: datetime | None = None,
) -> ResearchNote:
    """Build a minimal valid ResearchNote."""
    return ResearchNote(
        query=query,
        summary=summary,
        key_facts=[
            KeyFact(fact=f"Fact {i}", confidence="high", source_url="https://ex.com")
            for i in range(5)
        ],
        sources=[
            ResearchSource(
                url="https://example.com",
                title="Example Page",
                snippet="A useful snippet.",
                source_type="web",
            )
        ],
        follow_up_questions=["Q1?", "Q2?", "Q3?"],
        tool_calls_made=3,
        model_used="deepseek-r1-distill-llama-70b",
        **({"created_at": created_at} if created_at else {}),
    )


# ---------------------------------------------------------------------------
# Roundtrip
# ---------------------------------------------------------------------------


class TestSaveAndGetById:
    """save_note + get_note_by_id roundtrip preserves all fields."""

    def test_roundtrip_query(self, db: NoteStorage) -> None:
        note = _make_note(query="what is quantum computing?")
        db.save_note(note)
        retrieved = db.get_note_by_id(note.id)
        assert retrieved is not None
        assert retrieved.query == note.query

    def test_roundtrip_summary(self, db: NoteStorage) -> None:
        note = _make_note(summary="Quantum computing uses qubits.")
        db.save_note(note)
        retrieved = db.get_note_by_id(note.id)
        assert retrieved is not None
        assert retrieved.summary == note.summary

    def test_roundtrip_key_facts(self, db: NoteStorage) -> None:
        note = _make_note()
        db.save_note(note)
        retrieved = db.get_note_by_id(note.id)
        assert retrieved is not None
        assert len(retrieved.key_facts) == len(note.key_facts)
        assert retrieved.key_facts[0].fact == note.key_facts[0].fact
        assert retrieved.key_facts[0].confidence == note.key_facts[0].confidence

    def test_roundtrip_sources(self, db: NoteStorage) -> None:
        note = _make_note()
        db.save_note(note)
        retrieved = db.get_note_by_id(note.id)
        assert retrieved is not None
        assert len(retrieved.sources) == 1
        assert retrieved.sources[0].url == "https://example.com"
        assert retrieved.sources[0].source_type == "web"

    def test_roundtrip_follow_up_questions(self, db: NoteStorage) -> None:
        note = _make_note()
        db.save_note(note)
        retrieved = db.get_note_by_id(note.id)
        assert retrieved is not None
        assert retrieved.follow_up_questions == note.follow_up_questions

    def test_roundtrip_tool_calls_made(self, db: NoteStorage) -> None:
        note = _make_note()
        note.tool_calls_made = 6
        db.save_note(note)
        retrieved = db.get_note_by_id(note.id)
        assert retrieved is not None
        assert retrieved.tool_calls_made == 6

    def test_returns_none_for_missing_id(self, db: NoteStorage) -> None:
        result = db.get_note_by_id("00000000-0000-0000-0000-000000000000")
        assert result is None


# ---------------------------------------------------------------------------
# get_all_notes ordering
# ---------------------------------------------------------------------------


class TestGetAllNotes:
    """get_all_notes returns notes sorted newest first."""

    def test_returns_most_recent_first(self, db: NoteStorage) -> None:
        older = _make_note(query="older", created_at=datetime(2026, 1, 1, 0, 0))
        newer = _make_note(query="newer", created_at=datetime(2026, 6, 1, 0, 0))
        db.save_note(older)
        db.save_note(newer)

        items = db.get_all_notes()

        assert len(items) == 2
        assert items[0].query == "newer"
        assert items[1].query == "older"

    def test_returns_empty_list_when_no_notes(self, db: NoteStorage) -> None:
        assert db.get_all_notes() == []

    def test_list_item_has_correct_source_count(self, db: NoteStorage) -> None:
        note = _make_note()
        db.save_note(note)
        items = db.get_all_notes()
        assert items[0].source_count == 1

    def test_list_item_summary_preview_is_truncated(self, db: NoteStorage) -> None:
        long_summary = "x" * 300
        note = _make_note(summary=long_summary)
        db.save_note(note)
        items = db.get_all_notes()
        assert len(items[0].summary_preview) == 150


# ---------------------------------------------------------------------------
# delete_note
# ---------------------------------------------------------------------------


class TestDeleteNote:
    """delete_note removes the note from the database."""

    def test_deleted_note_not_retrievable(self, db: NoteStorage) -> None:
        note = _make_note()
        db.save_note(note)
        db.delete_note(note.id)
        assert db.get_note_by_id(note.id) is None

    def test_deleted_note_not_in_get_all(self, db: NoteStorage) -> None:
        note = _make_note()
        db.save_note(note)
        db.delete_note(note.id)
        assert db.get_all_notes() == []

    def test_delete_nonexistent_does_not_raise(self, db: NoteStorage) -> None:
        db.delete_note("nonexistent-id")  # should not raise


# ---------------------------------------------------------------------------
# search_notes
# ---------------------------------------------------------------------------


class TestSearchNotes:
    """search_notes finds notes by keyword in query or summary."""

    def test_finds_by_keyword_in_query(self, db: NoteStorage) -> None:
        note = _make_note(query="What is machine learning?")
        other = _make_note(query="History of Rome")
        db.save_note(note)
        db.save_note(other)

        results = db.search_notes("machine learning")

        assert len(results) == 1
        assert results[0].query == "What is machine learning?"

    def test_finds_by_keyword_in_summary(self, db: NoteStorage) -> None:
        note = _make_note(
            query="AI topic",
            summary="Neural networks are a key component of deep learning.",
        )
        other = _make_note(query="unrelated", summary="A generic summary.")
        db.save_note(note)
        db.save_note(other)

        results = db.search_notes("deep learning")

        assert len(results) == 1
        assert results[0].query == "AI topic"

    def test_returns_empty_list_when_no_match(self, db: NoteStorage) -> None:
        note = _make_note(query="quantum physics")
        db.save_note(note)

        results = db.search_notes("cooking recipes")

        assert results == []

    def test_search_is_case_insensitive(self, db: NoteStorage) -> None:
        note = _make_note(query="Python Programming Language")
        db.save_note(note)

        results = db.search_notes("python")

        assert len(results) == 1

    def test_search_returns_multiple_matches(self, db: NoteStorage) -> None:
        note1 = _make_note(query="Python web frameworks")
        note2 = _make_note(query="Python data science")
        other = _make_note(query="Ruby on Rails")
        db.save_note(note1)
        db.save_note(note2)
        db.save_note(other)

        results = db.search_notes("Python")

        assert len(results) == 2
