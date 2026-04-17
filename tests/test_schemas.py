"""Tests for app/schemas/models.py."""

from __future__ import annotations

from datetime import datetime

import pytest
from pydantic import ValidationError

from app.schemas.models import (
    KeyFact,
    NoteListItem,
    ResearchNote,
    ResearchSource,
)


def _make_key_facts(n: int = 5) -> list[dict]:
    return [
        {"fact": f"Fact {i}", "confidence": "high", "source_url": "https://example.com"}
        for i in range(n)
    ]


def _make_sources(n: int = 1) -> list[dict]:
    return [
        {
            "url": "https://example.com",
            "title": "Example",
            "snippet": "A short snippet.",
            "source_type": "web",
        }
        for _ in range(n)
    ]


def _make_note(**overrides) -> dict:
    base = {
        "query": "test query",
        "summary": "A test summary.",
        "key_facts": _make_key_facts(5),
        "sources": _make_sources(1),
        "follow_up_questions": ["Q1?", "Q2?", "Q3?"],
        "tool_calls_made": 3,
    }
    base.update(overrides)
    return base


class TestResearchNoteAutoFields:
    """ResearchNote generates id and created_at automatically."""

    def test_auto_uuid_id(self) -> None:
        note = ResearchNote(**_make_note())
        assert isinstance(note.id, str)
        assert len(note.id) == 36  # standard UUID4 string length

    def test_two_notes_have_different_ids(self) -> None:
        note1 = ResearchNote(**_make_note())
        note2 = ResearchNote(**_make_note())
        assert note1.id != note2.id

    def test_auto_created_at(self) -> None:
        before = datetime.utcnow()
        note = ResearchNote(**_make_note())
        after = datetime.utcnow()
        assert before <= note.created_at <= after

    def test_created_at_is_datetime(self) -> None:
        note = ResearchNote(**_make_note())
        assert isinstance(note.created_at, datetime)


class TestKeyFactValidation:
    """KeyFact rejects invalid confidence values."""

    def test_valid_confidence_values(self) -> None:
        for confidence in ("high", "medium", "low"):
            kf = KeyFact(fact="test", confidence=confidence, source_url="https://x.com")
            assert kf.confidence == confidence

    def test_invalid_confidence_raises(self) -> None:
        with pytest.raises(ValidationError):
            KeyFact(fact="test", confidence="very_high", source_url="https://x.com")

    def test_missing_confidence_raises(self) -> None:
        with pytest.raises(ValidationError):
            KeyFact(fact="test", source_url="https://x.com")


class TestResearchSourceValidation:
    """ResearchSource rejects invalid source_type."""

    def test_valid_source_types(self) -> None:
        for st in ("web", "arxiv", "url_content"):
            src = ResearchSource(
                url="https://x.com",
                title="T",
                snippet="S",
                source_type=st,
            )
            assert src.source_type == st

    def test_invalid_source_type_raises(self) -> None:
        with pytest.raises(ValidationError):
            ResearchSource(
                url="https://x.com",
                title="T",
                snippet="S",
                source_type="rss",
            )


class TestNoteListItem:
    """NoteListItem accepts valid data."""

    def test_accepts_valid_data(self) -> None:
        item = NoteListItem(
            id="abc123",
            query="test",
            summary_preview="A short preview.",
            created_at=datetime(2026, 4, 12, 14, 32),
            source_count=3,
        )
        assert item.id == "abc123"
        assert item.source_count == 3
        assert item.summary_preview == "A short preview."

    def test_created_at_stored_correctly(self) -> None:
        dt = datetime(2026, 1, 1, 0, 0)
        item = NoteListItem(
            id="x",
            query="q",
            summary_preview="p",
            created_at=dt,
            source_count=0,
        )
        assert item.created_at == dt
