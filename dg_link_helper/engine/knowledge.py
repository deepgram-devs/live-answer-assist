"""Startup knowledge loading: fetch approved sources, summarize (cached), build the knowledge block.

Run once at engine startup, never per utterance (latency budget). No env reads, no module-level
paths, no global state: the cache directory and LLM client are constructor arguments.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

from bs4 import BeautifulSoup

from dg_link_helper.engine.llm import LlmClient

log = logging.getLogger(__name__)

DEFAULT_SUMMARY_MODEL = "claude-haiku-5-5"
CACHE_VERSION = "v1"
MAX_PAGE_CHARS = 20000
SUMMARY_MAX_TOKENS = 600
FETCH_FAILED = "[Could not fetch this page.]"
SUMMARY_FAILED = "[Could not summarize this page.]"

SUMMARY_SYSTEM = (
    "Extract the facts a support engineer needs from this page, in under 250 words: "
    "what the feature does, exact parameter names and values, which models/endpoints "
    "(pre-recorded vs streaming) support it, limits, and common gotchas. "
    "Copy names and numbers exactly. No marketing language."
)

# Per-source status values reported in KnowledgeBase.statuses.
STATUS_CACHED = "cached"
STATUS_SUMMARIZED = "summarized"
STATUS_FETCH_FAILED = "fetch_failed"
STATUS_ERROR = "error"


class SourceLike(Protocol):
    """Any approved source with a URL, title and type (e.g. engine.sources.Source)."""

    url: str
    title: str
    type: str


class HttpSession(Protocol):
    """The subset of `requests.Session` used by `fetch_text`."""

    def get(self, url: str, **kwargs: Any) -> Any: ...


def _candidate_urls(url: str) -> list[str]:
    """Deepgram docs serve clean Markdown at `<page>.md`; try that first."""
    if "developers.deepgram.com" in url:
        return [url.rstrip("/") + ".md", url]
    return [url]


def fetch_text(url: str, *, session: HttpSession | None = None, timeout_s: float = 15) -> str:
    """Fetch a page and return its visible text (capped), or "" on any failure."""
    if session is None:
        import requests

        session = requests
    for candidate in _candidate_urls(url):
        try:
            resp = session.get(
                candidate, timeout=timeout_s, headers={"User-Agent": "Mozilla/5.0"}
            )
            if resp.ok and resp.text.strip():
                text = BeautifulSoup(resp.text, "html.parser").get_text(" ", strip=True)
                return text[:MAX_PAGE_CHARS]
        except Exception:  # any network/parse error: try the next candidate
            continue
    return ""


@dataclass(frozen=True)
class SummaryResult:
    """A source summary plus how it was obtained (one of the STATUS_* values)."""

    summary: str
    status: str


class SourceSummarizer:
    """Summarizes approved sources with an LLM, caching successful summaries on disk."""

    def __init__(
        self,
        llm: LlmClient,
        *,
        cache_dir: Path,
        model: str = DEFAULT_SUMMARY_MODEL,
        fetch: Callable[[str], str] = fetch_text,
        cache_version: str = CACHE_VERSION,
    ) -> None:
        self._llm = llm
        self._cache_dir = Path(cache_dir)
        self._model = model
        self._fetch = fetch
        self._cache_version = cache_version

    def cache_path(self, url: str) -> Path:
        """Cache file for `url`; changing the cache version changes the key."""
        key = hashlib.sha256(f"{self._cache_version}\n{url}".encode()).hexdigest()[:16]
        return self._cache_dir / f"{key}.md"

    async def summarize(self, source: SourceLike) -> str:
        """Return the summary text for one source."""
        return (await self.summarize_with_status(source)).summary

    async def summarize_with_status(self, source: SourceLike) -> SummaryResult:
        """Summarize one source: cache hit, else fetch + LLM. Fetch failures are not cached."""
        path = self.cache_path(source.url)
        if path.exists():
            return SummaryResult(path.read_text(), STATUS_CACHED)
        text = await asyncio.to_thread(self._fetch, source.url)
        if not text:
            return SummaryResult(FETCH_FAILED, STATUS_FETCH_FAILED)
        summary = await self._llm.complete(
            model=self._model,
            system=SUMMARY_SYSTEM,
            user=f"URL: {source.url}\n\n{text}",
            max_tokens=SUMMARY_MAX_TOKENS,
        )
        if not summary.strip():
            return SummaryResult(SUMMARY_FAILED, STATUS_ERROR)
        self._write_cache(path, summary)
        return SummaryResult(summary, STATUS_SUMMARIZED)

    async def summarize_all(self, sources: Sequence[SourceLike]) -> list[SummaryResult]:
        """Summarize all sources concurrently; one failure never breaks the others."""
        return list(await asyncio.gather(*(self._safe_summarize(s) for s in sources)))

    async def _safe_summarize(self, source: SourceLike) -> SummaryResult:
        try:
            return await self.summarize_with_status(source)
        except Exception as exc:  # isolate per-source failures
            log.warning("Summarizing %s failed: %s", source.url, type(exc).__name__)
            return SummaryResult(SUMMARY_FAILED, STATUS_ERROR)

    def _write_cache(self, path: Path, summary: str) -> None:
        try:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(summary)
            tmp.replace(path)
        except OSError as exc:
            log.warning("Could not write summary cache %s: %s", path, exc)


def build_knowledge(
    sources: Sequence[SourceLike], summaries: Sequence[str], *, faq_text: str | None = None
) -> str:
    """Format sources as numbered `[S1]` blocks (plus an optional FAQ block)."""
    if len(sources) != len(summaries):
        raise ValueError("sources and summaries must have the same length")
    blocks = [
        f"[S{i}] {src.title or src.url}\nURL: {src.url}\nType: {src.type or ''}\n{summary}"
        for i, (src, summary) in enumerate(zip(sources, summaries), 1)
    ]
    if faq_text and faq_text.strip():
        blocks.append(
            "[FAQ] Approved customer-safe FAQ answers (no links unless listed above)\n"
            + faq_text
        )
    return "\n\n".join(blocks)


@dataclass(frozen=True)
class KnowledgeBase:
    """The static knowledge block the engine passes to the writer and critic."""

    text: str
    source_count: int
    statuses: dict[str, str] = field(default_factory=dict)  # url -> STATUS_* value
    elapsed_s: float = 0.0


async def load_knowledge(
    sources: Sequence[SourceLike],
    summarizer: SourceSummarizer,
    *,
    faq_text: str | None = None,
) -> KnowledgeBase:
    """Summarize all sources concurrently and build the knowledge block (engine startup)."""
    started = time.monotonic()
    results = await summarizer.summarize_all(sources)
    text = build_knowledge(sources, [r.summary for r in results], faq_text=faq_text)
    return KnowledgeBase(
        text=text,
        source_count=len(sources),
        statuses={s.url: r.status for s, r in zip(sources, results)},
        elapsed_s=time.monotonic() - started,
    )
