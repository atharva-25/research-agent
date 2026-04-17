"""Tests for app/agent/tools.py — all external calls are mocked."""

from __future__ import annotations

from datetime import datetime
from unittest.mock import MagicMock, patch

from app.agent.tools import read_url, search_arxiv, web_search

# ---------------------------------------------------------------------------
# web_search
# ---------------------------------------------------------------------------


class TestWebSearch:
    """web_search returns formatted string and handles errors."""

    def _fake_tavily_response(self) -> dict:
        return {
            "results": [
                {
                    "title": "LangGraph Overview",
                    "url": "https://example.com/langgraph",
                    "content": "LangGraph is a library for building stateful agents.",
                },
                {
                    "title": "ReAct Paper",
                    "url": "https://arxiv.org/abs/2210.03629",
                    "content": "ReAct combines reasoning and acting in language models.",
                },
            ]
        }

    def test_returns_formatted_string(self) -> None:
        mock_client = MagicMock()
        mock_client.search.return_value = self._fake_tavily_response()

        with patch("app.agent.tools.TavilyClient", return_value=mock_client):
            result = web_search.invoke({"query": "LangGraph tutorial"})

        assert "Result 1:" in result
        assert "LangGraph Overview" in result
        assert "URL: https://example.com/langgraph" in result
        assert "Result 2:" in result
        assert "ReAct Paper" in result

    def test_numbered_results_format(self) -> None:
        mock_client = MagicMock()
        mock_client.search.return_value = self._fake_tavily_response()

        with patch("app.agent.tools.TavilyClient", return_value=mock_client):
            result = web_search.invoke({"query": "test"})

        lines = result.split("\n\n")
        assert len(lines) == 2

    def test_handles_api_error_gracefully(self) -> None:
        mock_client = MagicMock()
        mock_client.search.side_effect = Exception("API key invalid")

        with patch("app.agent.tools.TavilyClient", return_value=mock_client):
            result = web_search.invoke({"query": "anything"})

        assert "web_search error" in result
        assert "API key invalid" in result

    def test_empty_results_returns_no_results_message(self) -> None:
        mock_client = MagicMock()
        mock_client.search.return_value = {"results": []}

        with patch("app.agent.tools.TavilyClient", return_value=mock_client):
            result = web_search.invoke({"query": "obscure query"})

        assert result == "No results found."


# ---------------------------------------------------------------------------
# search_arxiv
# ---------------------------------------------------------------------------


class TestSearchArxiv:
    """search_arxiv returns formatted string and handles errors."""

    def _fake_author(self, name: str) -> MagicMock:
        author = MagicMock()
        author.name = name
        return author

    def _fake_paper(self, title: str = "Test Paper") -> MagicMock:
        paper = MagicMock()
        paper.title = title
        paper.authors = [
            self._fake_author("Alice Smith"),
            self._fake_author("Bob Jones"),
        ]
        paper.published = datetime(2024, 3, 15)
        paper.summary = "This paper presents a novel approach to NLP tasks. " * 10
        paper.entry_id = "https://arxiv.org/abs/2403.12345"
        return paper

    def test_returns_formatted_string(self) -> None:
        fake_paper = self._fake_paper("Attention Is All You Need")
        mock_search_instance = MagicMock()
        mock_search_instance.results.return_value = [fake_paper]

        with patch("app.agent.tools.arxiv.Search", return_value=mock_search_instance):
            result = search_arxiv.invoke({"query": "transformers"})

        assert "Attention Is All You Need" in result
        assert "Title:" in result
        assert "Authors:" in result
        assert "Date: 2024-03-15" in result
        assert "Abstract:" in result
        assert "URL: https://arxiv.org/abs/2403.12345" in result

    def test_abstract_truncated_to_300_chars(self) -> None:
        fake_paper = self._fake_paper()
        fake_paper.summary = "A" * 500
        mock_search_instance = MagicMock()
        mock_search_instance.results.return_value = [fake_paper]

        with patch("app.agent.tools.arxiv.Search", return_value=mock_search_instance):
            result = search_arxiv.invoke({"query": "test"})

        # The abstract line should not exceed 300 chars (plus ellipsis)
        abstract_line = [
            line for line in result.split("\n") if line.startswith("Abstract:")
        ][0]
        abstract_text = abstract_line[len("Abstract: ") :]
        assert len(abstract_text) <= 300

    def test_handles_error_gracefully(self) -> None:
        with patch(
            "app.agent.tools.arxiv.Search", side_effect=Exception("network failure")
        ):
            result = search_arxiv.invoke({"query": "test"})

        assert "search_arxiv error" in result
        assert "network failure" in result

    def test_no_results_returns_message(self) -> None:
        mock_search_instance = MagicMock()
        mock_search_instance.results.return_value = []

        with patch("app.agent.tools.arxiv.Search", return_value=mock_search_instance):
            result = search_arxiv.invoke({"query": "xyzzy12345"})

        assert result == "No arXiv results found."


# ---------------------------------------------------------------------------
# read_url
# ---------------------------------------------------------------------------

_FAKE_HTML = """
<html>
<head><title>Test Page</title></head>
<body>
  <nav>Skip this nav content</nav>
  <h1>Main Heading</h1>
  <p>First paragraph with useful content.</p>
  <h2>Sub-heading</h2>
  <p>Second paragraph with more details.</p>
  <li>List item one</li>
  <li>List item two</li>
  <footer>Footer noise</footer>
  <script>alert('skip me')</script>
</body>
</html>
"""


class TestReadUrl:
    """read_url extracts text, truncates, and handles errors."""

    def _mock_response(self, html: str = _FAKE_HTML, status: int = 200) -> MagicMock:
        resp = MagicMock()
        resp.text = html
        resp.status_code = status
        resp.raise_for_status = MagicMock()
        return resp

    def test_extracts_text_from_html(self) -> None:
        with patch("app.agent.tools.httpx.get", return_value=self._mock_response()):
            result = read_url.invoke({"url": "https://example.com"})

        assert result.startswith("Content from https://example.com:\n")
        assert "Main Heading" in result
        assert "First paragraph with useful content." in result
        assert "List item one" in result

    def test_skips_nav_footer_script_style(self) -> None:
        with patch("app.agent.tools.httpx.get", return_value=self._mock_response()):
            result = read_url.invoke({"url": "https://example.com"})

        assert "Skip this nav content" not in result
        assert "Footer noise" not in result
        assert "alert" not in result

    def test_truncates_to_3000_chars(self) -> None:
        long_html = "<html><body>" + "<p>" + "x" * 200 + "</p>" * 50 + "</body></html>"
        with patch(
            "app.agent.tools.httpx.get",
            return_value=self._mock_response(html=long_html),
        ):
            result = read_url.invoke({"url": "https://example.com"})

        # Prefix is ~30 chars; total should not exceed 3030 chars
        assert len(result) <= 3050

    def test_prefixes_output_with_url(self) -> None:
        url = "https://docs.python.org/3/"
        with patch("app.agent.tools.httpx.get", return_value=self._mock_response()):
            result = read_url.invoke({"url": url})

        assert result.startswith(f"Content from {url}:\n")

    def test_handles_connection_error(self) -> None:
        import httpx as _httpx

        with patch(
            "app.agent.tools.httpx.get",
            side_effect=_httpx.ConnectError("connection refused"),
        ):
            result = read_url.invoke({"url": "https://unreachable.example"})

        assert "read_url error" in result

    def test_handles_timeout_error(self) -> None:
        import httpx as _httpx

        with patch(
            "app.agent.tools.httpx.get",
            side_effect=_httpx.TimeoutException("timed out"),
        ):
            result = read_url.invoke({"url": "https://slow.example"})

        assert "read_url error" in result
        assert "timed out" in result
