"""Utility helpers for the research agent."""

from __future__ import annotations

import re
from datetime import datetime


def truncate_text(text: str, max_chars: int) -> str:
    """Truncate *text* to at most *max_chars* characters.

    If truncation is needed, an ellipsis is appended so the caller
    can tell the text was cut.

    Args:
        text: The string to potentially truncate.
        max_chars: Maximum number of characters to keep.

    Returns:
        The original string if it fits, otherwise a truncated copy
        ending with ``"…"``.
    """
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1] + "…"


def format_datetime(dt: datetime) -> str:
    """Format a datetime as a human-readable string.

    Example output: ``"Apr 12, 2026 14:32"``

    Args:
        dt: The datetime to format.

    Returns:
        A string formatted as ``"Mon DD, YYYY HH:MM"``.
    """
    return dt.strftime("%b %-d, %Y %H:%M")


def count_tool_calls(messages: list) -> int:
    """Count how many tool-call messages exist in a LangChain message list.

    Inspects each message for a ``tool_calls`` attribute or a
    ``type`` of ``"tool"`` to determine whether it represents a
    tool invocation.

    Args:
        messages: A list of LangChain message objects (or any objects
            with a ``type`` or ``tool_calls`` attribute).

    Returns:
        The total number of tool-call messages found.
    """
    count = 0
    for msg in messages:
        msg_type = getattr(msg, "type", None)
        tool_calls = getattr(msg, "tool_calls", None)
        if msg_type == "tool" or (tool_calls and len(tool_calls) > 0):
            count += 1
    return count


def clean_url_text(text: str) -> str:
    """Collapse runs of whitespace and strip leading/trailing space.

    Removes redundant blank lines and normalises internal whitespace
    so scraped HTML text is easier to read and tokenise.

    Args:
        text: Raw text extracted from an HTML page.

    Returns:
        Cleaned text with normalised whitespace.
    """
    # Replace all whitespace sequences (tabs, newlines, etc.) with a
    # single space, then strip outer whitespace.
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3+ consecutive newlines to two (preserve paragraph breaks)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
