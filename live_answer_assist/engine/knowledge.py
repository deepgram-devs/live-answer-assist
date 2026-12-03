"""Startup knowledge loading: fetch approved sources, summarize (cached), build the knowledge block.

Run once at engine startup, never per utterance (latency budget). No env reads, no module-level
paths, no global state: the cache directory and LLM client are constructor arguments.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence
from urllib.parse import urlparse

from bs4 import BeautifulSoup

from live_answer_assist.engine.llm import (
    AUTO_THINKING,
    LlmClient,
    ThinkingArg,
    complete_with_meta,
    resolve_thinking,
)

log = logging.getLogger(__name__)

DEFAULT_SUMMARY_MODEL = "claude-haiku-5-5"
# v2: summaries cut off at max_tokens are no longer cached; regenerate any v1 summaries.
CACHE_VERSION = "v2"
MAX_PAGE_CHARS = 20000
MAX_DOWNLOAD_BYTES = 2 * 1024 * 1024
FETCH_TIMEOUT_S = 10.0
FETCH_FAILURE_TTL_S = 3600.0
# Deepgram docs hosts: pages are served as Markdown at `<page>.md`.
DOCS_HOSTS = ("developers.deepgram.com",)
ACCEPTED_MEDIA_TYPES = frozenset(
    {"text/html", "application/xhtml+xml", "text/markdown", "text/x-markdown", "text/plain"}
)
SUMMARY_MAX_TOKENS = 900
# Hidden thinking can use the whole token budget and leave no text, so turn it off by default
# (spelled per model: `llm.thinking_off`).
SUMMARY_THINKING: ThinkingArg = AUTO_THINKING
SUMMARY_EFFORT = "low"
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
STATUS_FETCH_FAILED_CACHED = "fetch_failed (cached)"
STATUS_ERROR = "error"


class SourceLike(Protocol):
    """Any approved source with a URL, title and type (e.g. engine.sources.Source)."""

    url: str
    title: str
    type: str


class HttpSession(Protocol):
    """The subset of `requests.Session` used by `fetch_text`."""

    def get(self, url: str, **kwargs: Any) -> Any: ...


@dataclass(frozen=True)
class FetchResult:
    """Fetched page text, or "" plus a short failure reason (never page contents)."""

    text: str
    reason: str = ""

    @property
    def ok(self) -> bool:
        return bool(self.text)


def is_docs_url(url: str, hosts: Sequence[str] = DOCS_HOSTS) -> bool:
    """True if `url`'s hostname is exactly one of the docs hosts."""
    try:
        return (urlparse(url).hostname or "") in hosts
    except ValueError:
        return False


def _candidate_urls(url: str) -> list[str]:
    """Deepgram docs serve clean Markdown at `<page>.md`; try that first."""
    if is_docs_url(url):
        return [url.rstrip("/") + ".md", url]
    return [url]


def _final_url(resp: Any, requested: str) -> str:
    """The URL the response came from after redirects (the requested URL if unknown)."""
    url = getattr(resp, "url", None)
    return url if isinstance(url, str) and url else requested


def _media_type(resp: Any) -> str:
    headers = getattr(resp, "headers", None) or {}
    return str(headers.get("content-type", "")).split(";")[0].strip().lower()


def _read_capped(resp: Any, max_bytes: int) -> bytes:
    """Read at most `max_bytes` of the (streamed) body, then stop downloading."""
    buf = bytearray()
    for chunk in resp.iter_content(chunk_size=64 * 1024):
        buf.extend(chunk)
        if len(buf) >= max_bytes:
            break
    return bytes(buf[:max_bytes])


def _visible_text(body: str, media_type: str) -> str:
    """Markdown/plain text is used as-is; HTML is reduced to its visible text."""
    if media_type in ("text/markdown", "text/x-markdown", "text/plain"):
        return body.strip()
    soup = BeautifulSoup(body, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    return soup.get_text(" ", strip=True)


def _fetch_one(
    session: HttpSession,
    url: str,
    *,
    timeout_s: float,
    max_bytes: int,
    max_chars: int,
    allowed_hosts: Sequence[str] | None = None,
) -> FetchResult:
    """Fetch one candidate URL; failures carry a reason (status / exception type / empty).

    With `allowed_hosts`, a response whose final URL (after redirects) is on another host is
    rejected without reading its body.
    """
    try:
        resp = session.get(
            url,
            timeout=timeout_s,
            headers={"User-Agent": "Mozilla/5.0"},
            allow_redirects=True,
            stream=True,
        )
    except Exception as exc:  # network error: report only the exception type
        return FetchResult("", type(exc).__name__)
    try:
        status = getattr(resp, "status_code", None)
        if not getattr(resp, "ok", False):
            return FetchResult("", f"HTTP {status}")
        if allowed_hosts is not None and not is_docs_url(_final_url(resp, url), allowed_hosts):
            return FetchResult("", "redirected off-host")
        media_type = _media_type(resp)
        if media_type and media_type not in ACCEPTED_MEDIA_TYPES:
            return FetchResult("", f"unsupported content-type {media_type}")
        raw = _read_capped(resp, max_bytes)
        body = raw.decode(getattr(resp, "encoding", None) or "utf-8", errors="replace")
        text = _visible_text(body, media_type)[:max_chars]
        return FetchResult(text) if text.strip() else FetchResult("", "empty")
    except Exception as exc:  # read/decode/parse error
        return FetchResult("", type(exc).__name__)
    finally:
        close = getattr(resp, "close", None)
        if callable(close):
            close()


def fetch_page(
    url: str,
    *,
    session: HttpSession | None = None,
    timeout_s: float = FETCH_TIMEOUT_S,
    max_bytes: int = MAX_DOWNLOAD_BYTES,
    max_chars: int = MAX_PAGE_CHARS,
    allowed_hosts: Sequence[str] | None = None,
) -> FetchResult:
    """Fetch a page's text (`.md` first for Deepgram docs); on failure, say why per candidate.

    `allowed_hosts` (e.g. DOCS_HOSTS) rejects content served from any other host after redirects.
    """
    if session is None:
        import requests

        session = requests
    candidates = _candidate_urls(url)
    reasons: list[str] = []
    for i, candidate in enumerate(candidates):
        result = _fetch_one(
            session, candidate, timeout_s=timeout_s, max_bytes=max_bytes, max_chars=max_chars,
            allowed_hosts=allowed_hosts,
        )
        if result.ok:
            return result
        label = "page" if i == len(candidates) - 1 else "md"
        reasons.append(f"{label}: {result.reason}" if len(candidates) > 1 else result.reason)
    return FetchResult("", "; ".join(reasons))


def fetch_text(
    url: str, *, session: HttpSession | None = None, timeout_s: float = FETCH_TIMEOUT_S
) -> str:
    """Fetch a page and return its visible text (capped), or "" on any failure."""
    return fetch_page(url, session=session, timeout_s=timeout_s).text


@dataclass(frozen=True)
class SummaryResult:
    """A source summary plus how it was obtained (one of the STATUS_* values)."""

    summary: str
    status: str


class SourceSummarizer:
    """Summarizes approved sources with an LLM, caching successful summaries on disk.

    A failed fetch is recorded next to the cache (`<key>.failed`, JSON with a timestamp and
    reason) and not retried for `fetch_failure_ttl_s`, so warm startups stay fast.
    """

    def __init__(
        self,
        llm: LlmClient,
        *,
        cache_dir: Path,
        model: str = DEFAULT_SUMMARY_MODEL,
        fetch: Callable[[str], str | FetchResult] = fetch_page,
        cache_version: str = CACHE_VERSION,
        fetch_failure_ttl_s: float = FETCH_FAILURE_TTL_S,
        clock: Callable[[], float] = time.time,
        thinking: ThinkingArg = SUMMARY_THINKING,
        effort: str | None = SUMMARY_EFFORT,
    ) -> None:
        # None means "don't send"; the value is copied so it is never shared/mutated.
        self._thinking = resolve_thinking(thinking, model)
        self._effort = effort
        self._llm = llm
        self._cache_dir = Path(cache_dir)
        self._model = model
        self._fetch = fetch
        self._cache_version = cache_version
        self._failure_ttl_s = fetch_failure_ttl_s
        self._clock = clock

    def cache_path(self, url: str) -> Path:
        """Cache file for `url`; changing the cache version changes the key."""
        key = hashlib.sha256(f"{self._cache_version}\n{url}".encode()).hexdigest()[:16]
        return self._cache_dir / f"{key}.md"

    def failure_path(self, url: str) -> Path:
        """Negative-cache file for `url` (same key and versioning as `cache_path`)."""
        return self.cache_path(url).with_suffix(".failed")

    async def summarize(self, source: SourceLike) -> str:
        """Return the summary text for one source."""
        return (await self.summarize_with_status(source)).summary

    async def summarize_with_status(self, source: SourceLike) -> SummaryResult:
        """Summarize one source: cache hit, recent fetch failure, else fetch + LLM."""
        path = self.cache_path(source.url)
        if path.exists():
            return SummaryResult(path.read_text(), STATUS_CACHED)
        recent = self._recent_failure(source.url)
        if recent is not None:
            log.warning("Skipping fetch of %s (failed recently, cached): %s", source.url, recent)
            return SummaryResult(FETCH_FAILED, STATUS_FETCH_FAILED_CACHED)
        fetched = _as_fetch_result(await asyncio.to_thread(self._fetch, source.url))
        if not fetched.ok:
            log.warning("Fetching %s failed: %s", source.url, fetched.reason or "unknown")
            self._write_failure(source.url, fetched.reason)
            return SummaryResult(FETCH_FAILED, STATUS_FETCH_FAILED)
        self._clear_failure(source.url)
        result = await complete_with_meta(
            self._llm,
            model=self._model,
            system=SUMMARY_SYSTEM,
            user=f"URL: {source.url}\n\n{fetched.text}",
            max_tokens=SUMMARY_MAX_TOKENS,
            thinking=self._thinking,
            effort=self._effort,
        )
        if not result.finished:  # cut off or refused: don't cache a partial summary
            log.warning(
                "Summarizing %s failed: model stopped early (stop_reason=%s)",
                source.url,
                result.stop_reason,
            )
            return SummaryResult(SUMMARY_FAILED, STATUS_ERROR)
        summary = result.text
        if not summary.strip():
            log.warning("Summarizing %s failed: empty summary from model", source.url)
            return SummaryResult(SUMMARY_FAILED, STATUS_ERROR)
        self._write_cache(path, summary)
        return SummaryResult(summary, STATUS_SUMMARIZED)

    def _recent_failure(self, url: str) -> str | None:
        """Reason of a fetch failure younger than the TTL, else None (missing/stale/corrupt)."""
        try:
            entry = json.loads(self.failure_path(url).read_text())
            age = self._clock() - float(entry["failed_at"])
            reason = str(entry.get("reason", ""))
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return (reason or "unknown") if 0 <= age < self._failure_ttl_s else None

    def _write_failure(self, url: str, reason: str) -> None:
        entry = {"url": url, "failed_at": self._clock(), "reason": reason}
        self._atomic_write(self.failure_path(url), json.dumps(entry))

    def _clear_failure(self, url: str) -> None:
        try:
            self.failure_path(url).unlink(missing_ok=True)
        except OSError as exc:
            log.warning("Could not remove fetch-failure cache for %s: %s", url, type(exc).__name__)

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
        self._atomic_write(path, summary)

    def _atomic_write(self, path: Path, content: str) -> None:
        try:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(content)
            tmp.replace(path)
        except OSError as exc:
            log.warning("Could not write summary cache %s: %s", path, exc)


def _as_fetch_result(value: str | FetchResult) -> FetchResult:
    """Accept fetchers returning plain text (legacy) or a FetchResult."""
    if isinstance(value, FetchResult):
        return value
    return FetchResult(value) if value else FetchResult("", "empty")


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
