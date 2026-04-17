"""SQLite persistence for research notes."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

from app.schemas.models import KeyFact, NoteListItem, ResearchNote, ResearchSource

DB_PATH = Path.home() / ".research_agent" / "notes.db"

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS research_notes (
    id                  TEXT PRIMARY KEY,
    query               TEXT NOT NULL,
    summary             TEXT NOT NULL,
    key_facts           TEXT NOT NULL,
    sources             TEXT NOT NULL,
    follow_up_questions TEXT NOT NULL,
    created_at          TEXT NOT NULL,
    model_used          TEXT NOT NULL,
    tool_calls_made     INTEGER NOT NULL
)
"""


class NoteStorage:
    """Persist and retrieve :class:`~app.schemas.models.ResearchNote` objects.

    All list-typed fields are stored as JSON strings in the database and
    deserialised back to Pydantic objects on read.

    Args:
        db_path: Path to the SQLite database file.  Defaults to
            ``~/.research_agent/notes.db``.
    """

    def __init__(self, db_path: Path = DB_PATH) -> None:
        """Initialise storage and create the schema if it does not exist."""
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        """Create the ``research_notes`` table if it does not already exist."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(_CREATE_TABLE)
            conn.commit()

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def save_note(self, note: ResearchNote) -> None:
        """Persist *note* to the database, replacing any existing row with the same id.

        List fields are serialised to JSON strings.

        Args:
            note: The note to save.
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO research_notes
                    (id, query, summary, key_facts, sources,
                     follow_up_questions, created_at, model_used, tool_calls_made)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    note.id,
                    note.query,
                    note.summary,
                    json.dumps([kf.model_dump() for kf in note.key_facts]),
                    json.dumps([s.model_dump() for s in note.sources]),
                    json.dumps(note.follow_up_questions),
                    note.created_at.isoformat(),
                    note.model_used,
                    note.tool_calls_made,
                ),
            )
            conn.commit()

    def delete_note(self, note_id: str) -> None:
        """Delete the note identified by *note_id*.

        Args:
            note_id: The UUID string of the note to remove.
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM research_notes WHERE id = ?", (note_id,))
            conn.commit()

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def get_note_by_id(self, note_id: str) -> ResearchNote | None:
        """Return a single note by its id, or ``None`` if not found.

        Args:
            note_id: The UUID string of the note.

        Returns:
            The deserialised :class:`~app.schemas.models.ResearchNote`, or
            ``None`` if no row matches.
        """
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM research_notes WHERE id = ?", (note_id,)
            ).fetchone()
        if row is None:
            return None
        return self._row_to_note(row)

    def get_all_notes(self) -> list[NoteListItem]:
        """Return lightweight summaries of all notes, newest first.

        Returns:
            A list of :class:`~app.schemas.models.NoteListItem` sorted by
            ``created_at`` descending.
        """
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM research_notes ORDER BY created_at DESC"
            ).fetchall()
        return [self._row_to_list_item(row) for row in rows]

    def search_notes(self, keyword: str) -> list[NoteListItem]:
        """Return notes whose *query* or *summary* contains *keyword*.

        The search is case-insensitive and uses a SQL LIKE pattern.

        Args:
            keyword: The substring to search for.

        Returns:
            A list of :class:`~app.schemas.models.NoteListItem` sorted by
            ``created_at`` descending.
        """
        pattern = f"%{keyword}%"
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT * FROM research_notes
                WHERE query LIKE ? OR summary LIKE ?
                ORDER BY created_at DESC
                """,
                (pattern, pattern),
            ).fetchall()
        return [self._row_to_list_item(row) for row in rows]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_note(row: tuple) -> ResearchNote:
        """Deserialise a raw database row into a ResearchNote.

        Args:
            row: A tuple in the order returned by ``SELECT *``.

        Returns:
            A fully validated :class:`~app.schemas.models.ResearchNote`.
        """
        (
            id_,
            query,
            summary,
            key_facts_json,
            sources_json,
            follow_up_json,
            created_at_str,
            model_used,
            tool_calls_made,
        ) = row

        return ResearchNote(
            id=id_,
            query=query,
            summary=summary,
            key_facts=[KeyFact(**kf) for kf in json.loads(key_facts_json)],
            sources=[ResearchSource(**s) for s in json.loads(sources_json)],
            follow_up_questions=json.loads(follow_up_json),
            created_at=datetime.fromisoformat(created_at_str),
            model_used=model_used,
            tool_calls_made=tool_calls_made,
        )

    @staticmethod
    def _row_to_list_item(row: tuple) -> NoteListItem:
        """Deserialise a raw database row into a NoteListItem.

        Args:
            row: A tuple in the order returned by ``SELECT *``.

        Returns:
            A :class:`~app.schemas.models.NoteListItem`.
        """
        (
            id_,
            query,
            summary,
            _key_facts_json,
            sources_json,
            _follow_up_json,
            created_at_str,
            _model_used,
            _tool_calls_made,
        ) = row

        sources = json.loads(sources_json)
        return NoteListItem(
            id=id_,
            query=query,
            summary_preview=summary[:150],
            created_at=datetime.fromisoformat(created_at_str),
            source_count=len(sources),
        )
