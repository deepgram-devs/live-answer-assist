"""Local docs index: fetch docs pages as Markdown at startup, chunk by heading, BM25 search.

Startup (`load_docs_index`) fetches `<url>.md` for every docs-host source (bounded concurrency,
on-disk cache, negative cache for failures) and splits each page into heading-based chunks.
Other sources (e.g. GitHub) get one short fallback chunk (title + notes): no fetch, no LLM.
Pages not loaded by the startup deadline also get the fallback chunk. Source topics are mapped
onto shared labels (`TOPIC_ALIASES`) at load time. Per utterance, `DocsIndex.search` returns the
top chunks for the writer and critic; common customer phrasings are expanded to docs terms
(`QUERY_SYNONYMS`). Each page chunk also carries its page order (`seq`, for same-page
neighbours, `DocsIndex.neighbours`) and a short page overview (`page_summary`, display only).

No env reads, no module-level paths, no global state: cache dir, fetcher and clock are arguments.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import heapq
import html
import json
import logging
import math
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence, TypeVar

from live_answer_assist.engine.knowledge import (
    DOCS_HOSTS,
    FETCH_FAILURE_TTL_S,
    FetchResult,
    SourceLike,
    _as_fetch_result,
    fetch_page,
    is_docs_url,
)

log = logging.getLogger(__name__)

_T = TypeVar("_T")

# Bump when the cached page format changes; a new version lives in a new directory.
DOCS_CACHE_VERSION = "v1"
DOCS_MAX_PAGE_CHARS = 60_000
FETCH_CONCURRENCY = 8
# Overall startup budget for fetching pages; pages not loaded by then use their fallback chunk.
DEFAULT_FETCH_DEADLINE_S = 60.0
CHARS_PER_TOKEN = 4
MAX_CHUNK_TOKENS = 400
DEFAULT_K = 6
# Field weights (BM25F-style): title and heading terms count more than body terms.
TITLE_WEIGHT = 3.0
# The heading path counts more at its last (own) heading than at its parent headings.
HEADING_WEIGHT = 2.0
PARENT_HEADING_WEIGHT = 1.0
TOPIC_WEIGHT = 1.0
BODY_WEIGHT = 1.0
CONTEXT_WEIGHT = 0.4
# A short utterance ("does it stream?") leans more on context to resolve "it".
SHORT_QUERY_TERMS = 3
SHORT_QUERY_CONTEXT_WEIGHT = 0.8
TOPIC_BOOST = 1.5
# Query terms added by QUERY_SYNONYMS. The phrases are curated, unambiguous mappings ("separate
# the speakers" means diarization), so they outweigh a single spoken word (1.0) whose page
# merely shares vocabulary (e.g. "separate" on the multichannel page).
SYNONYM_WEIGHT = 2.0
MAX_CHUNKS_PER_PAGE = 3
# Page overview shown with every retrieved chunk of a page (see `page_summary`).
PAGE_SUMMARY_MAX_CHARS = 280
BM25_K1 = 1.2
BM25_B = 0.75

# Per-source status values reported in LoadedDocs.statuses.
DOC_CACHED = "cached"
DOC_FETCHED = "fetched"
DOC_STALE = "stale (refresh failed, cached copy used)"
DOC_FETCH_FAILED = "fetch_failed"
DOC_FETCH_FAILED_CACHED = "fetch_failed (cached)"
DOC_LINK_ONLY = "link_only"
DOC_FETCH_TIMEOUT = "fetch_timeout"

# Written into the page cache after a full refresh; its `refreshed_at` is the cache's age.
MANIFEST_FILE = "manifest.json"
# A refresh resets the cache age only if at least this share of the docs pages was fetched.
MANIFEST_MIN_FETCHED = 0.8

# Reference breadcrumb topics -> docs topics, so reference and docs pages share labels.
# Keys are lowercase; values are topic names used in sources.csv.
TOPIC_ALIASES: dict[str, str] = {
    "listen": "Speech-to-text",
    "speak": "Text-to-speech",
    "read": "Text Intelligence",
    "agent": "Voice Agent",
    "auth": "Platform",
    "manage": "Platform",
    "api": "Platform",
}

# Customer phrasing -> docs terms added to the query (lowercase phrases, punctuation ignored).
QUERY_SYNONYMS: dict[str, str] = {
    "speaker separation": "diarization",
    "separate speakers": "diarization",
    "separate the speakers": "diarization",
    "who is talking": "diarization",
    "who s talking": "diarization",
    "who is speaking": "diarization",
    "who said what": "diarization",
    "which speaker": "diarization",
    "speaker labels": "diarization",
    "custom vocabulary": "keyterm",
    "boost words": "keyterm",
    "word boost": "keyterm",
    "boosting words": "keyterm",
    "custom words": "keyterm",
    "voices": "aura tts",
    "pii": "redaction redact",
    "personal information": "redaction redact",
    "sensitive data": "redaction redact",
    "on prem": "self-hosted",
    "on premise": "self-hosted",
    "on premises": "self-hosted",
    "air gapped": "self-hosted",
    "turn detection": "endpointing",
    "end of speech": "endpointing",
    "partial results": "interim results",
    "partial transcripts": "interim results",
    # Word-level timing lives in the `words` array (start/end per word). Phrases only: a bare
    # "timestamp" also means utterance/paragraph/caption timing, so it gets no expansion.
    "word timestamps": "words start end",
    "word timestamp": "words start end",
    "word level": "words start end",
    "word timings": "words start end",
    "start and end time": "words start end",
    # Deepgram STT often hears "async" as "a sync". Known false positive: "run a sync job"
    # also gains "async"; accepted, since it only adds one term to a query that still has
    # its own words.
    "a sync": "async",
    "smart formatting": "smart format",
    "text to speech": "tts",
    "web socket": "websocket",
    "own llm": "byo custom llm",
    "custom llm": "byo custom llm",
    # "Does the <language> SDK support X?" -> the SDK feature matrix.
    "python sdk": "sdk feature matrix",
    "javascript sdk": "sdk feature matrix",
    "node sdk": "sdk feature matrix",
    "go sdk": "sdk feature matrix",
    "java sdk": "sdk feature matrix",
    "net sdk": "sdk feature matrix",
    "rust sdk": "sdk feature matrix",
    "sdk support": "sdk feature matrix",
}

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_FRONT_MATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.S)
_WORD_RE = re.compile(r"[a-z0-9]+")
_SPEAKER_LABEL_RE = re.compile(r"^\[[^\]]*\]\s*")
_NON_WORD_RE = re.compile(r"[^a-z0-9]+")
# "ums and uhs": filler plurals too short for the plural rule.
_FILLER_PLURALS = {"ums": "um", "uhs": "uh"}
# Page-summary cleanup: images, Markdown links (keep the text), emphasis/code marks, and runs of
# 2+ spaces (docs pages separate badges such as "Pre-recorded  Streaming:Nova" that way).
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_MD_MARK_RE = re.compile(r"\*+|`")
_WIDE_SPACE_RE = re.compile(r"[ \t\u00a0]{2,}")
# Temp files written by DocsCache._atomic_write: 16-hex-char key + ".md.tmp" / ".failed.tmp".
_TEMP_NAME_RE = re.compile(r"(?:[0-9a-f]{16}\.(?:md|failed)|manifest\.json)\.tmp")
# "um"/"uh" are not stopwords: they are content words in the docs (filler words feature), and
# Deepgram strips them from transcripts unless `filler_words=true`, so they rarely reach a query
# as noise.
_STOPWORDS = frozenset(
    """a about after all also am an and any are as at be been being but by can could did do
    does doing for from get got had has have how i if in into is it its just like me my no not
    of on or our please so some such than that the their them then there these they this to
    too us use using was we were what when where which while who why will with would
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
    # Order of this chunk within its page (0 = first; -1 = unknown, e.g. a fallback chunk).
    # Used to find same-page neighbours; not part of equality.
    seq: int = field(default=-1, compare=False)
    # Short page overview (lead text before the first section, see `page_summary`), shown in
    # the retrieved block's page header, never indexed for search; not part of equality.
    page_summary: str = field(default="", compare=False)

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
    drop_quoted_preamble: bool = False,
) -> list[Chunk]:
    """Split a Markdown page into heading-based chunks of at most ~max_tokens each.

    Headings inside fenced code blocks are ignored. A top heading equal to the page title is
    left out of the heading path. Sections with no body text produce no chunk. With
    `drop_quoted_preamble` (docs pages only), a blockquote-only preamble above a level-1 title
    (a note the docs host adds to every page) is dropped; notes keep theirs.
    Chunks are numbered in page order (`seq`).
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
        if (drop_quoted_preamble and len(sections) == 1 and level == 1
                and _is_quote_only(sections[0][1])):
            sections[0] = ("", [])  # a host note quoted above the page title is not content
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
            chunks.append(Chunk(url=url, title=title, text=piece, topic=topic, heading=heading,
                                seq=len(chunks)))
    return chunks


def _is_quote_only(lines: Sequence[str]) -> bool:
    """True if the non-blank lines are all Markdown blockquote lines (">")."""
    return all(line.lstrip().startswith(">") for line in lines if line.strip())


def _clean_summary_text(text: str) -> str:
    """One line of plain text from a Markdown lead: paragraphs and wide gaps become " / "."""
    parts: list[str] = []
    in_fence = False
    for para in re.split(r"\n\s*\n", text):
        words: list[str] = []
        for line in para.split("\n"):
            if _FENCE_RE.match(line):
                in_fence = not in_fence
                continue
            line = line.strip()
            if in_fence or not line or line.startswith("|"):  # tables don't fit one line
                continue
            line = line.lstrip(">").strip().rstrip("\\").strip()
            line = _MD_IMAGE_RE.sub("", line)
            line = _MD_LINK_RE.sub(r"\1", line)
            line = html.unescape(_MD_MARK_RE.sub("", line)).strip()
            if line:
                words.append(line)
        if words:
            parts.append(" ".join(words))
    joined = " / ".join(parts)
    return _WIDE_SPACE_RE.sub(" / ", joined).strip(" /")


def _shorten(text: str, max_chars: int) -> str:
    """`text` cut at a word boundary to at most max_chars (with "…" when cut)."""
    if len(text) <= max_chars:
        return text
    cut = text[: max_chars - 1].rsplit(" ", 1)[0].rstrip(" /,;:")
    return cut + "…"


def page_summary(
    chunks: Sequence[Chunk], description: str = "", max_chars: int = PAGE_SUMMARY_MAX_CHARS
) -> str:
    """A short overview of one page, shown with every chunk retrieved from it.

    General rule: the page's lead, i.e. the text before its first section heading (the leading
    chunks with no heading path). On docs pages the lead holds what applies to the whole page:
    the one-line description, parameter type and availability badges such as
    "Pre-recorded / Streaming:Nova / All available languages". A section further down is
    otherwise read without that page-wide context. If the page has no lead, the source's
    one-line description (sources.csv notes, from llms.txt) is used.
    Plain text, one line, at most `max_chars`.
    """
    lead: list[str] = []
    for chunk in chunks:
        if chunk.heading:
            break
        lead.append(chunk.text)
    summary = _clean_summary_text("\n\n".join(lead)) or _clean_summary_text(description)
    return _shorten(summary, max_chars)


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
    """Tiny suffix folding so plurals and diarize/diarization match.

    Plural folding applies to words of 4 letters or more only, so 3-letter acronyms (tts, aws)
    stay intact; the filler plurals "ums"/"uhs" are folded explicitly. No "-ing"/"-ed"
    stripping: it merges distinct concepts (endpointing/endpoint, settings/set, meeting/meet).
    """
    if word in _FILLER_PLURALS:
        return _FILLER_PLURALS[word]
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


def canonical_topic(topic: str, aliases: Mapping[str, str] = TOPIC_ALIASES) -> str:
    """The shared label for a source topic (e.g. reference "Speak" -> "Text-to-speech")."""
    topic = (topic or "").strip()
    return aliases.get(topic.lower(), topic)


def _normalize_phrase(text: str) -> str:
    return " " + _NON_WORD_RE.sub(" ", text.lower()).strip() + " "


def expand_query(query: str, synonyms: Mapping[str, str] = QUERY_SYNONYMS) -> list[str]:
    """Extra (tokenized) docs terms for synonym phrases found in `query`, in table order."""
    padded = _normalize_phrase(query)
    terms: list[str] = []
    for phrase, expansion in synonyms.items():
        if _normalize_phrase(phrase) in padded:
            terms.extend(t for t in tokenize(expansion) if t not in terms)
    return terms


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
        synonyms: Mapping[str, str] = QUERY_SYNONYMS,
    ) -> None:
        self.chunks: list[Chunk] = list(chunks)
        # (page url, seq) -> chunk position, for same-page neighbours.
        self._by_seq: dict[tuple[str, int], int] = {
            (c.url, c.seq): i for i, c in enumerate(self.chunks) if c.seq >= 0
        }
        self.topic_boost = topic_boost
        self.max_per_page = max_per_page
        self.synonyms = dict(synonyms)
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
        parents, _, own = chunk.heading.rpartition(" > ")
        for text, weight in (
            (chunk.title, TITLE_WEIGHT),
            (own, HEADING_WEIGHT),
            (parents, PARENT_HEADING_WEIGHT),
            (chunk.topic, TOPIC_WEIGHT),
            (chunk.text, BODY_WEIGHT),
        ):
            for term in tokenize(text):
                tf[term] += weight
        return tf

    def __len__(self) -> int:
        return len(self.chunks)

    def neighbours(self, chunk: Chunk) -> list[Chunk]:
        """The chunks right before and after `chunk` on its page (0-2, in page order).

        Empty if `chunk` is not in this index (e.g. it came from an index swapped out since)
        or has no page order (fallback chunks).
        """
        if chunk.seq < 0:
            return []
        own = self._by_seq.get((chunk.url, chunk.seq))
        if own is None or self.chunks[own] != chunk:
            return []
        found = (self._by_seq.get((chunk.url, chunk.seq + step)) for step in (-1, 1))
        return [self.chunks[i] for i in found if i is not None]

    @property
    def page_count(self) -> int:
        return len({c.url for c in self.chunks})

    def score(
        self,
        query: str,
        *,
        context: str = "",
        topics: Sequence[str] = (),
        topic_boost: float | None = None,
        topic_min_ratio: float = 0.0,
    ) -> dict[int, float]:
        """BM25 score per chunk position for `query` (only chunks with a matching term).

        Context counts less than the query, but more when the query has few content terms
        (likely "it"/"that"). Synonym phrases add docs terms (`SYNONYM_WEIGHT`). Chunks whose
        topic is in `topics` are multiplied by `topic_boost` (default: the index's boost), but
        only if their unboosted score is at least `topic_min_ratio` x the best unboosted score
        (0 boosts every match), so a hint only reorders lexically close chunks.
        """
        weights: Counter[str] = Counter()
        for term in tokenize(query):
            weights[term] += 1.0
        short = len(weights) <= SHORT_QUERY_TERMS
        for term in expand_query(query, self.synonyms):
            weights[term] += SYNONYM_WEIGHT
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
        boost = self.topic_boost if topic_boost is None else topic_boost
        wanted = {t.strip().lower() for t in topics if t and t.strip()}
        if scores and wanted and boost != 1.0:
            floor = topic_min_ratio * max(scores.values()) if topic_min_ratio > 0 else 0.0
            for i, value in scores.items():
                if value >= floor and self.chunks[i].topic.lower() in wanted:
                    scores[i] = value * boost
        return scores

    def rank(self, scores: Mapping[int, float], k: int = DEFAULT_K) -> list[tuple[int, float]]:
        """The k best (chunk position, score) pairs, at most `max_per_page` per page.

        Ties break by chunk position, so the order is deterministic.
        """
        if k <= 0 or not scores:
            return []
        ranked = heapq.nlargest(
            k * max(self.max_per_page, 1) * 2, scores.items(), key=lambda kv: (kv[1], -kv[0])
        )
        out: list[tuple[int, float]] = []
        per_page: Counter[str] = Counter()
        for i, value in ranked:
            url = self.chunks[i].url
            if per_page[url] >= self.max_per_page:
                continue
            per_page[url] += 1
            out.append((i, value))
            if len(out) == k:
                break
        return out

    def top(self, scores: Mapping[int, float], k: int = DEFAULT_K) -> list[tuple[Chunk, float]]:
        """Like `rank`, with chunks instead of positions."""
        return [(self.chunks[i], value) for i, value in self.rank(scores, k)]

    def search(
        self,
        query: str,
        k: int = DEFAULT_K,
        *,
        context: str = "",
        topics: Sequence[str] = (),
        topic_boost: float | None = None,
        topic_min_ratio: float = 0.0,
    ) -> list[Chunk]:
        """Top-k chunks for `query` (best first); see `score` for context, synonyms, topics.

        At most `max_per_page` chunks come from one page, so results span several pages.
        """
        if k <= 0 or not self.chunks:
            return []
        scores = self.score(query, context=context, topics=topics, topic_boost=topic_boost,
                            topic_min_ratio=topic_min_ratio)
        return [chunk for chunk, _ in self.top(scores, k)]


# ---------- startup: fetch + cache ----------

@dataclass(frozen=True)
class LoadedDocs:
    """The built index plus per-source load status (url -> DOC_* value).

    `timed_out` lists the pages whose fetch was cut by the deadline (status DOC_FETCH_TIMEOUT,
    or DOC_STALE when a cached copy was used).
    """

    index: DocsIndex
    statuses: dict[str, str] = field(default_factory=dict)
    elapsed_s: float = 0.0
    timed_out: frozenset[str] = frozenset()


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

    def write_manifest(self, refreshed_at: float, statuses: Mapping[str, str]) -> None:
        """Record a finished refresh (wall-clock time + status counts) in `manifest.json`."""
        counts = Counter(statuses.values())
        entry = {"refreshed_at": refreshed_at, "pages": len(statuses), "statuses": dict(counts)}
        self._atomic_write(self.dir / MANIFEST_FILE, json.dumps(entry))

    def manifest(self) -> dict[str, Any] | None:
        """The manifest's contents, or None if missing or unreadable."""
        try:
            entry = json.loads((self.dir / MANIFEST_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return entry if isinstance(entry, dict) else None

    def note_check(self, refreshed_at: float, changed: int, changed_at: float | None) -> bool:
        """Add a finished check's result to the manifest that check wrote: how many docs pages
        changed and when the docs content last changed (`changed_at`, None = unknown). Only if
        the manifest's `refreshed_at` is `refreshed_at` (never annotates another check's
        manifest). True if written."""
        entry = self.manifest()
        if entry is None or entry.get("refreshed_at") != refreshed_at:
            return False
        entry["changed"] = int(changed)
        if changed_at is not None:
            entry["changed_at"] = float(changed_at)
        self._atomic_write(self.dir / MANIFEST_FILE, json.dumps(entry))
        return True

    def refreshed_at(self, urls: Iterable[str] | None = None) -> float | None:
        """When the cache was last refreshed (wall clock), or None if it holds no pages.

        The manifest's `refreshed_at` if there is a valid one; otherwise the oldest page's
        write time (mtime): a cache filled by normal startups is as old as its oldest page.
        With `urls`, only those pages count for the fallback (e.g. the docs pages, not extra
        source files sharing the cache, which a docs refresh doesn't rewrite).
        """
        try:
            entry = json.loads((self.dir / MANIFEST_FILE).read_text(encoding="utf-8"))
            return float(entry["refreshed_at"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
        paths = (self.dir.glob("*.md") if urls is None
                 else (self.page_path(url) for url in dict.fromkeys(urls)))
        mtimes: list[float] = []
        try:
            for path in paths:
                try:
                    mtimes.append(path.stat().st_mtime)
                except FileNotFoundError:
                    continue  # a listed page that isn't cached
        except OSError:
            return None
        return min(mtimes) if mtimes else None

    def remove_stray_temp_files(self) -> int:
        """Delete leftover `<key>.md.tmp` / `<key>.failed.tmp` files; return how many.

        `_atomic_write` creates them and renames them right away, so any found at startup were
        left by an interrupted earlier run (e.g. a daemon fetch thread killed at exit). Only
        files matching that exact name pattern in this cache's own directory are touched.
        """
        removed = 0
        try:
            candidates = list(self.dir.glob("*.tmp"))
        except OSError:
            return 0
        for path in candidates:
            if not _TEMP_NAME_RE.fullmatch(path.name) or not path.is_file():
                continue
            try:
                path.unlink()
                removed += 1
            except OSError as exc:
                log.warning("Could not remove stray cache file %s: %s", path.name,
                            type(exc).__name__)
        if removed:
            log.info("removed %d stray temp file(s) from the docs cache", removed)
        return removed

    def _atomic_write(self, path: Path, content: str) -> None:
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")  # name must match _TEMP_NAME_RE
            tmp.write_text(content, encoding="utf-8")
            tmp.replace(path)
        except OSError as exc:
            log.warning("Could not write docs cache %s: %s", path.name, type(exc).__name__)


def _read_cache(
    cache: DocsCache, urls: Sequence[str], refresh: bool
) -> dict[str, tuple[str | None, str | None]]:
    """Disk-only: url -> (cached page or None, recent failure reason or None)."""
    state: dict[str, tuple[str | None, str | None]] = {}
    for url in urls:
        cached = cache.read(url)
        recent = None if refresh or cached is not None else cache.recent_failure(url)
        state[url] = (cached, recent)
    return state


def _fetch_and_store(
    fetch: Callable[[str], str | FetchResult], cache: DocsCache, url: str
) -> FetchResult:
    """Fetch one page and record the result on disk (runs in a worker thread)."""
    try:
        fetched = _as_fetch_result(fetch(url))
    except Exception as exc:  # a broken fetcher never breaks startup
        fetched = FetchResult("", type(exc).__name__)
    if fetched.ok:
        cache.write(url, fetched.text)
    else:
        cache.write_failure(url, fetched.reason or "unknown")
    return fetched


def _resolve(future: asyncio.Future[Any], value: Any, error: BaseException | None) -> None:
    if future.done():  # cancelled while the thread was running
        return
    if error is not None:
        future.set_exception(error)
    else:
        future.set_result(value)


def run_in_daemon_thread(func: Callable[..., _T], *args: Any) -> asyncio.Future[_T]:
    """Run `func(*args)` in a new daemon thread; await the returned future for its result.

    Unlike `asyncio.to_thread` (the loop's default executor) or any ThreadPoolExecutor, whose
    worker threads are joined at loop/interpreter shutdown, a daemon thread is never waited
    for: cancelling the future (deadline, Ctrl-C) lets the program exit while a slow HTTP
    request is still running. Use only for work that is safe to abandon.
    """
    loop = asyncio.get_running_loop()
    future: asyncio.Future[_T] = loop.create_future()

    def target() -> None:
        value: Any = None
        error: BaseException | None = None
        try:
            value = func(*args)
        except BaseException as exc:  # handed to the awaiting coroutine
            error = exc
        try:
            loop.call_soon_threadsafe(_resolve, future, value, error)
        except RuntimeError:  # the loop is closed: nobody is waiting any more
            pass

    threading.Thread(target=target, name="docs-fetch", daemon=True).start()
    return future


async def _fetch_page(
    url: str,
    cache: DocsCache,
    fetch: Callable[[str], str | FetchResult],
    semaphore: asyncio.Semaphore,
    on_done: Callable[[], None],
) -> FetchResult:
    """Fetch + cache one page in a daemon thread, bounded by the semaphore.

    `on_done` runs only when the fetch finished (not when it is cancelled at the deadline).
    """
    # After the fetch deadline: cancelling this task releases its semaphore slot right away
    # (`async with` exits on CancelledError), but the daemon thread keeps running until its HTTP
    # request ends. Its result is dropped (`_resolve` skips a done future) though it may still
    # write the cache. So the semaphore bounds concurrency only while fetches are awaited; nothing
    # waits for abandoned threads, and a new run's semaphore never counts them.
    async with semaphore:
        fetched = await run_in_daemon_thread(_fetch_and_store, fetch, cache, url)
    on_done()
    return fetched


def _page_result(
    cached: str | None, fetched: FetchResult | None, url: str
) -> tuple[str | None, str]:
    """Markdown (or None) and DOC_* status for a page that needed a fetch."""
    if fetched is None:  # not loaded by the deadline
        return (cached, DOC_STALE) if cached is not None else (None, DOC_FETCH_TIMEOUT)
    if fetched.ok:
        return fetched.text, DOC_FETCHED
    log.warning("Fetching %s failed: %s", url, fetched.reason or "unknown")
    return (cached, DOC_STALE) if cached is not None else (None, DOC_FETCH_FAILED)


async def _load_pages(
    urls: Sequence[str],
    cache: DocsCache,
    fetch: Callable[[str], str | FetchResult],
    *,
    concurrency: int,
    refresh: bool,
    deadline_at: float | None,
    progress: Callable[[int, int], None] | None,
) -> tuple[dict[str, tuple[str | None, str]], frozenset[str]]:
    """url -> (markdown or None, DOC_* status), plus the urls cut by the deadline.

    Fetches stop at `deadline_at` (monotonic).
    """
    state = await asyncio.to_thread(_read_cache, cache, urls, refresh)
    pages: dict[str, tuple[str | None, str]] = {}
    to_fetch: list[str] = []
    for url in urls:
        cached, recent = state[url]
        if cached is not None and not refresh:
            pages[url] = (cached, DOC_CACHED)
        elif recent is not None:
            log.warning("Skipping fetch of %s (failed recently, cached): %s", url, recent)
            pages[url] = (None, DOC_FETCH_FAILED_CACHED)
        else:
            to_fetch.append(url)
    if not to_fetch:
        return pages, frozenset()
    semaphore = asyncio.Semaphore(max(concurrency, 1))
    done = [0]

    def on_done() -> None:
        done[0] += 1
        if progress is not None:
            try:
                progress(done[0], len(to_fetch))
            except Exception as exc:  # a broken progress callback never breaks startup
                log.warning("docs progress callback failed: %s", type(exc).__name__)

    tasks = {
        url: asyncio.create_task(_fetch_page(url, cache, fetch, semaphore, on_done))
        for url in to_fetch
    }
    timeout = None if deadline_at is None else max(deadline_at - time.monotonic(), 0.0)
    _, pending = await asyncio.wait(tasks.values(), timeout=timeout)
    if pending:
        log.warning("docs fetch deadline reached: %d page(s) not loaded", len(pending))
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
    timed_out: set[str] = set()
    for url, task in tasks.items():
        fetched = None if task in pending or task.cancelled() else task.result()
        if fetched is None:
            timed_out.add(url)
        pages[url] = _page_result(state[url][0], fetched, url)
    return pages, frozenset(timed_out)


def _build_index(
    sources: Sequence[SourceLike],
    pages: Mapping[str, tuple[str | None, str]],
    max_chunk_tokens: int,
    topic_aliases: Mapping[str, str],
) -> tuple[DocsIndex, dict[str, str]]:
    """Chunk every source and build the index (CPU-bound: run it in a worker thread)."""
    chunks: list[Chunk] = []
    statuses: dict[str, str] = {}
    for source in sources:
        if source.url in statuses:  # duplicate row: index the page once
            continue
        markdown, status = pages.get(source.url, (None, DOC_LINK_ONLY))
        statuses[source.url] = status
        chunks.extend(build_chunks(source, markdown, max_chunk_tokens, topic_aliases))
    return DocsIndex(chunks), statuses  # ~0.5 s for ~4k chunks


def build_chunks(
    source: SourceLike,
    markdown: str | None,
    max_tokens: int,
    topic_aliases: Mapping[str, str] = TOPIC_ALIASES,
) -> list[Chunk]:
    """Chunks for one source (topic mapped through `topic_aliases`, each with the page's
    `page_summary`); the fallback chunk if there is no page text or no chunks."""
    topic = canonical_topic(getattr(source, "topic", "") or "", topic_aliases)
    if markdown:
        chunks = chunk_markdown(
            markdown, url=source.url, title=source.title or source.url,
            topic=topic, max_tokens=max_tokens, drop_quoted_preamble=True,
        )
        if chunks:
            summary = page_summary(chunks, getattr(source, "notes", "") or "")
            return [replace(chunk, page_summary=summary) for chunk in chunks]
    return [replace(fallback_chunk(source), topic=topic)]


def refresh_complete(statuses: Mapping[str, str], timed_out: Iterable[str]) -> bool:
    """True if a refresh counts as done (it may reset the cache age): no page was cut by the
    deadline and at least MANIFEST_MIN_FETCHED of the docs pages were fetched."""
    if any(True for _ in timed_out):
        return False
    attempted = [value for value in statuses.values() if value != DOC_LINK_ONLY]
    fetched = attempted.count(DOC_FETCHED)
    return fetched > 0 and fetched >= MANIFEST_MIN_FETCHED * len(attempted)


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
    deadline_s: float | None = DEFAULT_FETCH_DEADLINE_S,
    progress: Callable[[int, int], None] | None = None,
    topic_aliases: Mapping[str, str] = TOPIC_ALIASES,
) -> LoadedDocs:
    """Fetch (or read cached) docs pages, chunk them and build the index (engine startup).

    `refresh=True` refetches every docs page, ignoring cached pages and recent failures; if a
    refetch fails, the old cached copy is still used. Non-docs sources get a fallback chunk.
    Fetching stops `deadline_s` after the start (None = no deadline): pages still loading use
    their cached copy if any, else the fallback chunk (status DOC_FETCH_TIMEOUT). The default
    fetcher rejects pages redirected off `docs_hosts`. `progress(done, total)` is called after
    each page fetch that finished (deadline-cancelled fetches are not counted). Stray temp files
    from an interrupted earlier run are removed from the cache first. Cache reads run
    in a worker thread; fetches (and their cache writes) run in daemon threads, so a deadline
    or Ctrl-C never waits for a slow request; chunking and the index build also run in a worker
    thread. A refresh that fetched at least 80% of the docs pages and had no page cut by the
    deadline writes the cache manifest (`refresh_complete`; see `DocsCache.refreshed_at`, used
    for the auto-refresh age check).
    """
    started = time.monotonic()
    if fetch is None:
        fetch = functools.partial(
            fetch_page, max_chars=DOCS_MAX_PAGE_CHARS, allowed_hosts=tuple(docs_hosts)
        )
    cache = DocsCache(
        cache_dir, version=cache_version, failure_ttl_s=failure_ttl_s, clock=clock
    )
    await asyncio.to_thread(cache.remove_stray_temp_files)
    urls = list(dict.fromkeys(s.url for s in sources if is_docs_url(s.url, docs_hosts)))
    pages, timed_out = await _load_pages(
        urls, cache, fetch, concurrency=concurrency, refresh=refresh,
        deadline_at=None if deadline_s is None else started + deadline_s, progress=progress,
    )
    index, statuses = await asyncio.to_thread(
        _build_index, sources, pages, max_chunk_tokens, topic_aliases
    )
    # Only a (nearly) complete refresh resets the cache age: pages cut by the deadline weren't
    # refreshed, and a refresh where most fetches failed (e.g. 5xx) is retried next start. A few
    # real fetch failures still count as done; their cached copies are kept.
    if refresh and refresh_complete(statuses, timed_out):
        await asyncio.to_thread(cache.write_manifest, clock(), statuses)
    return LoadedDocs(index=index, statuses=statuses, elapsed_s=time.monotonic() - started,
                      timed_out=timed_out)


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
