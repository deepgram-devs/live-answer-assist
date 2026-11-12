"""Local docs index: fetch docs pages as Markdown at startup, chunk by heading, BM25 search.

Startup (`load_docs_index`) fetches `<url>.md` for every docs-host source (bounded concurrency,
on-disk cache, negative cache for failures) and splits each page into heading-based chunks.
Other sources (e.g. GitHub) get one short fallback chunk (title + notes): no fetch, no LLM.
Per utterance, `DocsIndex.search` returns the top chunks for the writer and critic.

No env reads, no module-level paths, no global state: cache dir, fetcher and clock are arguments.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import heapq
import json
import logging
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence
from urllib.parse import urlparse

from dg_link_helper.engine.knowledge import (
    FETCH_FAILURE_TTL_S,
    FetchResult,
    SourceLike,
    _as_fetch_result,
    fetch_page,
)

log = logging.getLogger(__name__)

# Bump when the cached page format changes; a new version lives in a new directory.
DOCS_CACHE_VERSION = "v1"
DOCS_HOSTS = ("developers.deepgram.com",)
DOCS_MAX_PAGE_CHARS = 60_000
FETCH_CONCURRENCY = 8
CHARS_PER_TOKEN = 4
MAX_CHUNK_TOKENS = 400
DEFAULT_K = 6
# Field weights (BM25F-style): title and heading terms count more than body terms.
TITLE_WEIGHT = 3.0
HEADING_WEIGHT = 2.0
TOPIC_WEIGHT = 1.0
BODY_WEIGHT = 1.0
CONTEXT_WEIGHT = 0.4
# A short utterance ("does it stream?") leans more on context to resolve "it".
SHORT_QUERY_TERMS = 3
SHORT_QUERY_CONTEXT_WEIGHT = 0.8
TOPIC_BOOST = 1.5
MAX_CHUNKS_PER_PAGE = 3
BM25_K1 = 1.2
BM25_B = 0.75

# Per-source status values reported in LoadedDocs.statuses.
DOC_CACHED = "cached"
DOC_FETCHED = "fetched"
DOC_STALE = "stale (refresh failed, cached copy used)"
DOC_FETCH_FAILED = "fetch_failed"
DOC_FETCH_FAILED_CACHED = "fetch_failed (cached)"
DOC_LINK_ONLY = "link_only"

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_FRONT_MATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.S)
_WORD_RE = re.compile(r"[a-z0-9]+")
_SPEAKER_LABEL_RE = re.compile(r"^\[[^\]]*\]\s*")
_STOPWORDS = frozenset(
    """a about after all also am an and any are as at be been being but by can could did do
    does doing for from get got had has have how i if in into is it its just like me my no not
    of on or our please so some such than that the their them then there these they this to
    too um uh us use using was we were what when where which while who why will with would
    yeah yes you your okay ok hey hi actually really kind sort maybe need want know think""".split()
)


# ---------- chunks ----------

@dataclass(frozen=True)
class Chunk:
    """A piece of one page: its URL, title, topic, heading path and text."""

    url: str
    title: str
    text: str
    topic: str = ""
    heading: str = ""  # heading path, e.g. "Usage > Streaming"

    @property
    def tokens(self) -> int:
        """Rough token estimate (chars / 4)."""
        return estimate_tokens(self.text)


def estimate_tokens(text: str) -> int:
    """Rough token count for budgeting (about 4 characters per token)."""
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def _split_long(text: str, max_chars: int) -> list[str]:
    """Split text at paragraph (then line) boundaries into pieces of at most max_chars."""
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    current = ""
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        while len(para) > max_chars:  # one huge paragraph: cut at a newline/space if possible
            cut = max(para.rfind("\n", 0, max_chars), para.rfind(" ", 0, max_chars))
            cut = cut if cut > max_chars // 2 else max_chars
            if current:
                pieces.append(current)
                current = ""
            pieces.append(para[:cut].strip())
            para = para[cut:].strip()
        if current and len(current) + 2 + len(para) > max_chars:
            pieces.append(current)
            current = ""
        current = f"{current}\n\n{para}" if current else para
    if current:
        pieces.append(current)
    return [p for p in pieces if p.strip()]


def chunk_markdown(
    markdown: str,
    *,
    url: str,
    title: str,
    topic: str = "",
    max_tokens: int = MAX_CHUNK_TOKENS,
) -> list[Chunk]:
    """Split a Markdown page into heading-based chunks of at most ~max_tokens each.

    Headings inside fenced code blocks are ignored. A top heading equal to the page title is
    left out of the heading path. Sections with no body text produce no chunk.
    """
    max_chars = max(max_tokens * CHARS_PER_TOKEN, 200)
    text = _FRONT_MATTER_RE.sub("", markdown.replace("\r\n", "\n"), count=1)
    path: list[tuple[int, str]] = []
    sections: list[tuple[str, list[str]]] = [("", [])]
    in_fence = False
    for line in text.split("\n"):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
        match = None if in_fence else _HEADING_RE.match(line)
        if match is None:
            sections[-1][1].append(line)
            continue
        level, name = len(match.group(1)), match.group(2).strip()
        path = [(lvl, h) for lvl, h in path if lvl < level]
        if not (level == 1 and name.lower() == title.strip().lower()):
            path.append((level, name))
        sections.append((" > ".join(h for _, h in path), []))
    chunks: list[Chunk] = []
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        for piece in _split_long(body, max_chars):
            chunks.append(Chunk(url=url, title=title, text=piece, topic=topic, heading=heading))
    return chunks


def fallback_chunk(source: SourceLike) -> Chunk:
    """One short chunk (title + notes) for a source whose page is not indexed."""
    notes = getattr(source, "notes", "") or ""
    text = notes.strip() or source.title
    return Chunk(
        url=source.url, title=source.title or source.url, text=text,
        topic=getattr(source, "topic", "") or "",
    )


# ---------- search ----------

def _stem(word: str) -> str:
    """Tiny suffix folding so plurals and diarize/diarization match."""
    for suffix in ("ization", "izing", "ized", "izes", "ize"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)] + "iz"
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("s") and len(word) > 3 and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, stopwords removed, lightly stemmed."""
    return [_stem(w) for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS]


class DocsIndex:
    """BM25 (title/heading-weighted) keyword search over chunks. Read-only after construction.

    Scores are precomputed per (term, chunk) at build time, so a search only sums floats.
    """

    def __init__(
        self,
        chunks: Iterable[Chunk],
        *,
        k1: float = BM25_K1,
        b: float = BM25_B,
        topic_boost: float = TOPIC_BOOST,
        max_per_page: int = MAX_CHUNKS_PER_PAGE,
    ) -> None:
        self.chunks: list[Chunk] = list(chunks)
        self.topic_boost = topic_boost
        self.max_per_page = max_per_page
        weighted: list[Counter[str]] = [self._weighted_terms(c) for c in self.chunks]
        lengths = [sum(tf.values()) for tf in weighted]
        avg_len = (sum(lengths) / len(lengths)) if lengths else 1.0
        df: Counter[str] = Counter()
        for tf in weighted:
            df.update(tf.keys())
        n = len(self.chunks)
        self._postings: dict[str, tuple[list[int], list[float]]] = {}
        for i, tf in enumerate(weighted):
            norm = k1 * (1 - b + b * lengths[i] / (avg_len or 1.0))
            for term, freq in tf.items():
                idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
                ids, weights = self._postings.setdefault(term, ([], []))
                ids.append(i)
                weights.append(idf * freq * (k1 + 1) / (freq + norm))

    @staticmethod
    def _weighted_terms(chunk: Chunk) -> Counter[str]:
        tf: Counter[str] = Counter()
        for text, weight in (
            (chunk.title, TITLE_WEIGHT),
            (chunk.heading, HEADING_WEIGHT),
            (chunk.topic, TOPIC_WEIGHT),
            (chunk.text, BODY_WEIGHT),
        ):
            for term in tokenize(text):
                tf[term] += weight
        return tf

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def page_count(self) -> int:
        return len({c.url for c in self.chunks})

    def search(
        self,
        query: str,
        k: int = DEFAULT_K,
        *,
        context: str = "",
        topics: Sequence[str] = (),
    ) -> list[Chunk]:
        """Top-k chunks for `query` (best first); `context` terms count less.

        Context counts more when the query has few content terms (likely "it"/"that").

        `topics` are optional hints: chunks whose topic matches get a score boost. At most
        `max_per_page` chunks come from one page, so results span several pages.
        """
        if k <= 0 or not self.chunks:
            return []
        weights: Counter[str] = Counter()
        for term in tokenize(query):
            weights[term] += 1.0
        short = len(weights) <= SHORT_QUERY_TERMS
        context_weight = SHORT_QUERY_CONTEXT_WEIGHT if short else CONTEXT_WEIGHT
        for term in tokenize(context):
            weights[term] += context_weight
        scores: dict[int, float] = {}
        for term, qw in weights.items():
            posting = self._postings.get(term)
            if posting is None:
                continue
            for i, w in zip(*posting):
                scores[i] = scores.get(i, 0.0) + qw * w
        if not scores:
            return []
        wanted = {t.strip().lower() for t in topics if t and t.strip()}
        if wanted and self.topic_boost != 1.0:
            for i in scores:
                if self.chunks[i].topic.lower() in wanted:
                    scores[i] *= self.topic_boost
        ranked = heapq.nlargest(
            k * max(self.max_per_page, 1) * 2, scores.items(), key=lambda kv: (kv[1], -kv[0])
        )
        out: list[Chunk] = []
        per_page: Counter[str] = Counter()
        for i, _ in ranked:
            chunk = self.chunks[i]
            if per_page[chunk.url] >= self.max_per_page:
                continue
            per_page[chunk.url] += 1
            out.append(chunk)
            if len(out) == k:
                break
        return out


# ---------- startup: fetch + cache ----------

@dataclass(frozen=True)
class LoadedDocs:
    """The built index plus per-source load status (url -> DOC_* value)."""

    index: DocsIndex
    statuses: dict[str, str] = field(default_factory=dict)
    elapsed_s: float = 0.0


def is_docs_url(url: str, hosts: Sequence[str] = DOCS_HOSTS) -> bool:
    """True if `url` is a page on one of the docs hosts (served as Markdown at `<url>.md`)."""
    return (urlparse(url).hostname or "") in hosts


class DocsCache:
    """On-disk page cache: `<cache_dir>/docs-<version>/<key>.md`, plus `<key>.failed` entries.

    A failed fetch is not retried for `failure_ttl_s` (unless refreshing).
    """

    def __init__(
        self,
        cache_dir: Path,
        *,
        version: str = DOCS_CACHE_VERSION,
        failure_ttl_s: float = FETCH_FAILURE_TTL_S,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.dir = Path(cache_dir) / f"docs-{version}"
        self._failure_ttl_s = failure_ttl_s
        self._clock = clock

    def page_path(self, url: str) -> Path:
        key = hashlib.sha256(url.encode()).hexdigest()[:16]
        return self.dir / f"{key}.md"

    def failure_path(self, url: str) -> Path:
        return self.page_path(url).with_suffix(".failed")

    def read(self, url: str) -> str | None:
        try:
            return self.page_path(url).read_text(encoding="utf-8")
        except OSError:
            return None

    def write(self, url: str, text: str) -> None:
        self._atomic_write(self.page_path(url), text)
        try:
            self.failure_path(url).unlink(missing_ok=True)
        except OSError as exc:
            log.warning("Could not remove fetch-failure cache for %s: %s", url, type(exc).__name__)

    def recent_failure(self, url: str) -> str | None:
        """Reason of a failure younger than the TTL, else None (missing/stale/corrupt)."""
        try:
            entry = json.loads(self.failure_path(url).read_text(encoding="utf-8"))
            age = self._clock() - float(entry["failed_at"])
            reason = str(entry.get("reason", ""))
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return (reason or "unknown") if 0 <= age < self._failure_ttl_s else None

    def write_failure(self, url: str, reason: str) -> None:
        entry = {"url": url, "failed_at": self._clock(), "reason": reason}
        self._atomic_write(self.failure_path(url), json.dumps(entry))

    def _atomic_write(self, path: Path, content: str) -> None:
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(content, encoding="utf-8")
            tmp.replace(path)
        except OSError as exc:
            log.warning("Could not write docs cache %s: %s", path.name, type(exc).__name__)


async def _load_page(
    source: SourceLike,
    cache: DocsCache,
    fetch: Callable[[str], str | FetchResult],
    semaphore: asyncio.Semaphore,
    refresh: bool,
) -> tuple[str | None, str]:
    """Markdown for one docs page (or None) and its DOC_* status."""
    cached = cache.read(source.url)
    if cached is not None and not refresh:
        return cached, DOC_CACHED
    if not refresh:
        recent = cache.recent_failure(source.url)
        if recent is not None:
            log.warning("Skipping fetch of %s (failed recently, cached): %s", source.url, recent)
            return None, DOC_FETCH_FAILED_CACHED
    async with semaphore:
        try:
            fetched = _as_fetch_result(await asyncio.to_thread(fetch, source.url))
        except Exception as exc:  # a broken fetcher never breaks startup
            fetched = FetchResult("", type(exc).__name__)
    if fetched.ok:
        cache.write(source.url, fetched.text)
        return fetched.text, DOC_FETCHED
    log.warning("Fetching %s failed: %s", source.url, fetched.reason or "unknown")
    cache.write_failure(source.url, fetched.reason)
    if cached is not None:
        return cached, DOC_STALE
    return None, DOC_FETCH_FAILED


def build_chunks(source: SourceLike, markdown: str | None, max_tokens: int) -> list[Chunk]:
    """Chunks for one source; the fallback chunk if there is no page text or no chunks."""
    if markdown:
        chunks = chunk_markdown(
            markdown, url=source.url, title=source.title or source.url,
            topic=getattr(source, "topic", "") or "", max_tokens=max_tokens,
        )
        if chunks:
            return chunks
    return [fallback_chunk(source)]


async def load_docs_index(
    sources: Sequence[SourceLike],
    *,
    cache_dir: Path,
    refresh: bool = False,
    fetch: Callable[[str], str | FetchResult] | None = None,
    concurrency: int = FETCH_CONCURRENCY,
    docs_hosts: Sequence[str] = DOCS_HOSTS,
    max_chunk_tokens: int = MAX_CHUNK_TOKENS,
    cache_version: str = DOCS_CACHE_VERSION,
    failure_ttl_s: float = FETCH_FAILURE_TTL_S,
    clock: Callable[[], float] = time.time,
) -> LoadedDocs:
    """Fetch (or read cached) docs pages, chunk them and build the index (engine startup).

    `refresh=True` refetches every docs page, ignoring cached pages and recent failures; if a
    refetch fails, the old cached copy is still used. Non-docs sources get a fallback chunk.
    """
    started = time.monotonic()
    if fetch is None:
        fetch = functools.partial(fetch_page, max_chars=DOCS_MAX_PAGE_CHARS)
    cache = DocsCache(
        cache_dir, version=cache_version, failure_ttl_s=failure_ttl_s, clock=clock
    )
    semaphore = asyncio.Semaphore(max(concurrency, 1))
    docs = [s for s in sources if is_docs_url(s.url, docs_hosts)]
    results = await asyncio.gather(
        *(_load_page(s, cache, fetch, semaphore, refresh) for s in docs)
    )
    pages = {s.url: r for s, r in zip(docs, results)}
    chunks: list[Chunk] = []
    statuses: dict[str, str] = {}
    for source in sources:
        if source.url in statuses:  # duplicate row: index the page once
            continue
        markdown, status = pages.get(source.url, (None, DOC_LINK_ONLY))
        statuses[source.url] = status
        chunks.extend(build_chunks(source, markdown, max_chunk_tokens))
    index = await asyncio.to_thread(DocsIndex, chunks)  # ~0.5 s for ~4k chunks
    return LoadedDocs(index=index, statuses=statuses, elapsed_s=time.monotonic() - started)


# ---------- retrieval for the card pipeline ----------

def retrieval_context(conversation: str, utterance: str, *, turns: int = 2) -> str:
    """The last few turns before the utterance, without speaker labels (resolves "it")."""
    lines = [
        _SPEAKER_LABEL_RE.sub("", line.strip())
        for line in conversation.splitlines()
        if line.strip().startswith("[")
    ]
    if lines and lines[-1].strip() == utterance.strip():
        lines = lines[:-1]
    return "\n".join(lines[-turns:]) if turns > 0 else ""
