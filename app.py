"""Streamlit UI entry point for the Research Assistant."""

from dotenv import load_dotenv

load_dotenv()

import streamlit as st
from langchain_core.messages import AIMessage

from app.agent.graph import compiled_graph, synthesize_note
from app.database.storage import NoteStorage
from app.utils.helpers import format_datetime, truncate_text

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Research Assistant",
    page_icon="🔬",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Session state — initialise before any rendering
# ---------------------------------------------------------------------------

if "research_running" not in st.session_state:
    st.session_state.research_running = False
if "current_note" not in st.session_state:
    st.session_state.current_note = None
if "storage" not in st.session_state:
    st.session_state.storage = NoteStorage()
if "query_input" not in st.session_state:
    st.session_state.query_input = ""

storage: NoteStorage = st.session_state.storage

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

col_left, col_right = st.columns([5, 3])

# ── LEFT COLUMN ─────────────────────────────────────────────────────────────
with col_left:
    st.header("🔬 Research Assistant")
    st.caption("Powered by LangGraph ReAct + DeepSeek R1 via Groq")

    query: str = st.text_area(
        "Research question",
        height=100,
        key="query_input",
        placeholder=(
            "e.g. 'Latest advances in protein folding 2024'\n"
            "or 'How does RLHF work in LLM training?'"
        ),
    )

    research_btn = st.button(
        "🔍 Research",
        type="primary",
        use_container_width=True,
        disabled=not bool(query) or st.session_state.research_running,
    )

    # ── Research execution ───────────────────────────────────────────────────
    if research_btn:
        st.session_state.research_running = True
        raw_parts: list[str] = []
        tool_call_count: int = 0

        with st.status("🔍 Researching...", expanded=True) as status:
            for chunk in compiled_graph.stream({"messages": [("user", query)]}):
                for node_output in chunk.values():
                    messages = node_output.get("messages", [])
                    for msg in messages:
                        if isinstance(msg, AIMessage):
                            if msg.tool_calls:
                                tool_call_count += 1
                                tool_name = msg.tool_calls[0]["name"]
                                status.update(
                                    label=f"Calling {tool_name}...",
                                    state="running",
                                )
                            if msg.content:
                                raw_parts.append(str(msg.content))
                        else:
                            # ToolMessage — capture search / fetch results
                            content = getattr(msg, "content", "")
                            if content:
                                raw_parts.append(str(content))

            status.update(label="Synthesizing notes...", state="running")
            raw_research = "\n\n".join(raw_parts)
            note = synthesize_note(query, raw_research, tool_call_count)
            storage.save_note(note)
            status.update(label="✅ Research complete!", state="complete")

        st.session_state.current_note = note
        st.session_state.research_running = False
        st.rerun()

    # ── Results tabs ─────────────────────────────────────────────────────────
    note = st.session_state.current_note
    if note is not None:
        tab_summary, tab_facts, tab_sources, tab_followup = st.tabs(
            ["📋 Summary", "💡 Key Facts", "🔗 Sources", "❓ Follow-up"]
        )

        # Summary tab
        with tab_summary:
            st.markdown(note.summary)
            c1, c2, c3 = st.columns(3)
            c1.metric("Sources", len(note.sources))
            c2.metric("Tool Calls", note.tool_calls_made)
            c3.metric("Created", format_datetime(note.created_at))
            st.caption(f"Model: {note.model_used}")

        # Key facts tab
        with tab_facts:
            _badge_color = {"high": "#2e7d32", "medium": "#e65100", "low": "#757575"}
            for kf in note.key_facts:
                color = _badge_color[kf.confidence]
                badge = (
                    f'<span style="background:{color};color:white;'
                    f"padding:2px 8px;border-radius:4px;"
                    f'font-size:0.75em;font-weight:bold;">'
                    f"{kf.confidence.upper()}</span>"
                )
                st.markdown(f"{badge}&nbsp; {kf.fact}", unsafe_allow_html=True)
                st.caption(f"Source: [{kf.source_url}]({kf.source_url})")

        # Sources tab
        with tab_sources:
            _type_label = {
                "web": "🌐 Web",
                "arxiv": "📄 arXiv",
                "url_content": "🔗 URL Content",
            }
            grouped: dict[str, list] = {}
            for src in note.sources:
                grouped.setdefault(src.source_type, []).append(src)

            for src_type, sources in grouped.items():
                st.subheader(_type_label.get(src_type, src_type))
                for src in sources:
                    with st.container(border=True):
                        type_badge = (
                            f'<span style="background:#546e7a;color:white;'
                            f"padding:1px 6px;border-radius:3px;"
                            f'font-size:0.7em;">{src.source_type}</span>'
                        )
                        st.markdown(
                            f"**{src.title}** &nbsp;{type_badge}",
                            unsafe_allow_html=True,
                        )
                        st.caption(f"[{src.url}]({src.url})")
                        st.write(src.snippet)

        # Follow-up tab
        with tab_followup:
            for i, question in enumerate(note.follow_up_questions):
                if st.button(question, key=f"followup_{i}"):
                    st.session_state.query_input = question
                    st.rerun()

        # Export button (below tabs)
        st.download_button(
            "⬇️ Export as JSON",
            data=note.model_dump_json(indent=2),
            file_name="research_note.json",
            mime="application/json",
        )

# ── RIGHT COLUMN ─────────────────────────────────────────────────────────────
with col_right:
    st.header("📚 Saved Notes")

    search_query: str = st.text_input("Search notes...", key="search_query")

    notes_list = (
        storage.search_notes(search_query) if search_query else storage.get_all_notes()
    )

    if not notes_list:
        st.info("No saved notes yet. Run your first research!")
    else:
        for item in notes_list:
            with st.container(border=True):
                st.markdown(f"**{truncate_text(item.query, 60)}**")
                st.caption(item.summary_preview)
                st.caption(format_datetime(item.created_at))

                btn_col1, btn_col2 = st.columns(2)
                with btn_col1:
                    if st.button("View", key=f"view_{item.id}"):
                        full_note = storage.get_note_by_id(item.id)
                        if full_note:
                            st.session_state.current_note = full_note
                        st.rerun()
                with btn_col2:
                    if st.button("🗑 Delete", key=f"delete_{item.id}"):
                        storage.delete_note(item.id)
                        current = st.session_state.current_note
                        if current is not None and current.id == item.id:
                            st.session_state.current_note = None
                        st.rerun()

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("About")
    st.write(
        "Research Assistant uses a ReAct agent to autonomously search "
        "the web, academic papers, and individual pages to answer your "
        "questions — then synthesizes everything into a structured note."
    )

    with st.expander("How it works"):
        st.markdown(
            """
- **Query** — you type a research question and hit Research
- **Reason** — the agent inspects what it knows and decides which
  tool to use next
- **Tool call** — it calls `web_search`, `search_arxiv`, or
  `read_url` to gather information
- **Observe** — the agent reads the result and updates its
  understanding of the topic
- **Repeat** — it keeps reasoning and calling tools until it has
  enough information, then synthesizes a structured ResearchNote
"""
        )

    st.divider()
    st.caption("Built with LangGraph · Groq · Tavily")
    st.caption(
        "[GitHub](https://github.com/your-username/research-agent) · "
        "[HuggingFace Space](https://huggingface.co/spaces/your-username/research-agent)"
    )
