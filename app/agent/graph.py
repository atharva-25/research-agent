"""LangGraph ReAct agent graph and synthesis helpers."""

from __future__ import annotations

import os

import instructor
from groq import Groq
from langchain_core.messages import AIMessage
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent

from app.agent.prompts import FINAL_ANSWER_PROMPT, SYSTEM_PROMPT
from app.agent.tools import tools
from app.schemas.models import ResearchNote

# ---------------------------------------------------------------------------
# Module-level singletons — initialised once at import time.
# Both require GROQ_API_KEY to be present in the environment.
# ---------------------------------------------------------------------------

llm = ChatGroq(
    model="deepseek-r1-distill-llama-70b",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY"),
)

compiled_graph = create_react_agent(llm, tools, state_modifier=SYSTEM_PROMPT)


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def run_research(query: str) -> tuple[str, int]:
    """Run the ReAct agent for *query* and return the final answer.

    Streams the compiled LangGraph agent, counts every AIMessage that
    contains at least one tool call, and returns the content of the last
    AIMessage alongside the tool-call count.

    Args:
        query: The research question to investigate.

    Returns:
        A ``(content, tool_call_count)`` tuple where *content* is the
        last non-empty AIMessage content produced by the agent and
        *tool_call_count* is the number of AIMessage objects that had
        at least one tool call.
    """
    tool_call_count: int = 0
    last_content: str = ""

    for chunk in compiled_graph.stream({"messages": [("user", query)]}):
        for node_output in chunk.values():
            messages = node_output.get("messages", [])
            for msg in messages:
                if isinstance(msg, AIMessage):
                    if msg.tool_calls:
                        tool_call_count += 1
                    if msg.content:
                        last_content = str(msg.content)

    return (last_content, tool_call_count)


def synthesize_note(
    query: str,
    raw_research: str,
    tool_calls_made: int,
) -> ResearchNote:
    """Synthesize a structured ResearchNote from raw research text.

    Calls the Groq API via the *instructor* library to extract a
    validated ``ResearchNote`` from the agent's accumulated research,
    then stamps it with the actual tool-call count and model name.

    Args:
        query: The original research question.
        raw_research: The concatenated tool outputs and agent reasoning
            collected during the research phase.
        tool_calls_made: Number of tool calls the agent made; stored on
            the returned note.

    Returns:
        A fully validated :class:`~app.schemas.models.ResearchNote`.
    """
    client = instructor.from_groq(
        Groq(api_key=os.getenv("GROQ_API_KEY")),
        mode=instructor.Mode.JSON,
    )

    prompt = FINAL_ANSWER_PROMPT.format(
        query=query,
        raw_research=raw_research,
    )

    note: ResearchNote = client.chat.completions.create(
        model="deepseek-r1-distill-llama-70b",
        response_model=ResearchNote,
        messages=[{"role": "user", "content": prompt}],
    )

    note.tool_calls_made = tool_calls_made
    note.model_used = "deepseek-r1-distill-llama-70b"
    return note
