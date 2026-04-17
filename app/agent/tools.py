"""LangChain tools for the research agent.

Exports:
    tools: list[BaseTool] — ordered as [web_search, search_arxiv, read_url]
"""

from __future__ import annotations

import os

import arxiv
import httpx
from bs4 import BeautifulSoup
from langchain_core.tools import tool
from tavily import TavilyClient

from app.utils.helpers import clean_url_text, truncate_text

_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)


@tool
def web_search(query: str) -> str:
    """Search the web for up-to-date information on *query*.

    Uses the Tavily search API with advanced depth to retrieve the
    five most relevant results.

    Args:
        query: The search query string.

    Returns:
        A newline-separated string of numbered results, each containing
        a title, URL, and snippet.  Returns an error message string if
        the request fails.
    """
    try:
        client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
        response = client.search(
            query=query,
            max_results=5,
            search_depth="advanced",
        )
        results = response.get("results", [])
        parts: list[str] = []
        for i, result in enumerate(results, start=1):
            title = result.get("title", "No title")
            url = result.get("url", "")
            snippet = result.get("content", "")
            parts.append(f"Result {i}: {title}\nURL: {url}\nSnippet: {snippet}")
        return "\n\n".join(parts) if parts else "No results found."
    except Exception as exc:  # noqa: BLE001
        return f"web_search error: {exc}"


@tool
def search_arxiv(query: str, max_results: int = 3) -> str:
    """Search arXiv for academic papers related to *query*.

    Args:
        query: The search query string.
        max_results: Maximum number of papers to return (default 3).

    Returns:
        A newline-separated string of paper summaries, each including
        title, authors (first three), publication date, abstract excerpt,
        and arXiv URL.  Returns an error message string if the request
        fails.
    """
    try:
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )
        parts: list[str] = []
        for paper in search.results():
            authors = [a.name for a in paper.authors[:3]]
            author_str = ", ".join(authors)
            if len(paper.authors) > 3:
                author_str += " et al."
            date_str = paper.published.strftime("%Y-%m-%d")
            abstract_excerpt = truncate_text(paper.summary.replace("\n", " "), 300)
            url = paper.entry_id
            parts.append(
                f"Title: {paper.title}\n"
                f"Authors: {author_str}\n"
                f"Date: {date_str}\n"
                f"Abstract: {abstract_excerpt}\n"
                f"URL: {url}"
            )
        return "\n\n".join(parts) if parts else "No arXiv results found."
    except Exception as exc:  # noqa: BLE001
        return f"search_arxiv error: {exc}"


@tool
def read_url(url: str) -> str:
    """Fetch and extract readable text from *url*.

    Retrieves the page with httpx, parses it with BeautifulSoup, and
    extracts text from ``<p>``, ``<h1>``–``<h3>``, and ``<li>`` tags
    while skipping navigation, footer, script, and style elements.

    Args:
        url: The URL to fetch.

    Returns:
        A string prefixed with ``"Content from [url]:\\n"`` followed by
        up to 3 000 characters of cleaned page text.  Returns an error
        message string if the connection or timeout fails.
    """
    try:
        headers = {"User-Agent": _USER_AGENT}
        response = httpx.get(url, headers=headers, timeout=10, follow_redirects=True)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "lxml")

        # Remove noisy elements before extraction
        for tag in soup(["nav", "footer", "script", "style"]):
            tag.decompose()

        texts: list[str] = []
        for element in soup.find_all(["p", "h1", "h2", "h3", "li"]):
            text = element.get_text(separator=" ", strip=True)
            if text:
                texts.append(text)

        joined = clean_url_text("\n".join(texts))
        truncated = truncate_text(joined, 3000)
        return f"Content from {url}:\n{truncated}"

    except httpx.TimeoutException:
        return f"read_url error: request to {url} timed out"
    except httpx.ConnectError as exc:
        return f"read_url error: could not connect to {url} — {exc}"
    except Exception as exc:  # noqa: BLE001
        return f"read_url error: {exc}"


tools = [web_search, search_arxiv, read_url]
