"""Pydantic v2 models for the research agent."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class ResearchSource(BaseModel):
    """A single source consulted during a research session."""

    url: str
    title: str
    snippet: str
    source_type: Literal["web", "arxiv", "url_content"]


class KeyFact(BaseModel):
    """A discrete fact extracted from research sources."""

    fact: str
    confidence: Literal["high", "medium", "low"]
    source_url: str


class ResearchNote(BaseModel):
    """Full research result for a single query."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    query: str
    summary: str
    key_facts: list[KeyFact] = Field(..., min_length=5, max_length=10)
    sources: list[ResearchSource]
    follow_up_questions: list[str] = Field(..., min_length=3, max_length=5)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    model_used: str = "deepseek-r1-distill-llama-70b"
    tool_calls_made: int


class NoteListItem(BaseModel):
    """Lightweight summary of a ResearchNote for list views."""

    id: str
    query: str
    summary_preview: str
    created_at: datetime
    source_count: int
