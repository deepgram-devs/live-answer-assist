"""Internal FAQ rows (a knowledge package's `faq.json`) as knowledge chunks, never linked.

The CLI reads and validates the package file and passes the rows in; this module only turns rows
into chunks (no file reads, no env, no global state). Each Verified row becomes one chunk keyed
`faq:<id>`: the question is the chunk title (it carries the most search weight, like a docs page
title) and the text starts with `(verified <date>)` or `(time-sensitive, verified <date>)`,
then the answer. Answer sentences the commitment guard would flag (pricing, roadmap, SLA) are
left out. URLs are neutralized again here (defense in depth: the build script already
did it), so the writer never sees a URL it could copy. The chunks go into the same BM25 index as
the docs and notes (`notes.with_notes`) and count toward the same internal-chunk cap
(`NoteCappedRetriever`), so the docs stay the base layer. There is no FAQ-match shortcut: a row
is only one more retrieved section, and questions no row matches are answered from the docs.

`FaqHintRetriever` brings the docs an FAQ row is based on along with it: when a row is
retrieved, the best-matching chunk of each of its `doc_hints` pages (only approved pages that
are in the index) is placed right after it, replacing the lowest-ranked docs chunks. So the card
can link the real page, and the writer and critic can see when the FAQ and the docs disagree.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Callable, Iterable, Mapping, Sequence
from urllib.parse import urlsplit, urlunsplit

from live_answer_assist.engine.docs_index import (
    CHARS_PER_TOKEN,
    DEFAULT_K,
    MAX_CHUNK_TOKENS,
    Chunk,
    DocsIndex,
)
from live_answer_assist.engine.guards import check_commitments
from live_answer_assist.engine.notes import (
    FAQ_URL_PREFIX,
    delegate_neighbours,
    is_faq_chunk,
    is_internal_chunk,
    neutralize_urls,
)

VERIFIED = "verified"
# One FAQ row is one chunk; a longer answer is cut so it fits the per-chunk token budget.
MAX_ANSWER_CHARS = MAX_CHUNK_TOKENS * CHARS_PER_TOKEN
FAQ_LABEL = "internal FAQ"
# At most this many hinted docs chunks are added per search (they replace docs chunks).
DEFAULT_MAX_HINT_CHUNKS = 2
# The FAQ text used to pick the best chunk of a hinted page is cut to this many characters.
HINT_QUERY_CHARS = 800
# Sentence boundaries for dropping FAQ sentences the commitment guard would flag.
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
# Appended when sentences were dropped, so the writer knows the row said more (and redirects).
OMITTED_MARKER = "(pricing/roadmap details omitted)"


def _text(value: Any) -> str:
    return " ".join(str(value).split()) if value is not None else ""


def _row_id(row: Mapping[str, Any], question: str) -> str:
    raw = _text(row.get("id"))
    if raw and raw.replace("-", "").replace("_", "").isalnum():
        return raw[:40]
    return hashlib.sha256(question.lower().encode("utf-8")).hexdigest()[:10]


def verified_marker(last_verified: Any, time_sensitive: bool) -> str:
    """`verified 2026-10-01`, or `time-sensitive, verified 2026-10-01` (date may be unknown)."""
    date = _text(last_verified) or "date unknown"
    marker = f"verified {date}"
    return f"time-sensitive, {marker}" if time_sensitive else marker


def strip_commitments(text: str) -> str:
    """The text without the sentences the commitment guard flags (pricing, roadmap, SLA).

    FAQ answers sometimes mention plans, dates or prices; those must never reach a card, so
    the writer never sees them (the guard would drop such a card anyway). If a sentence was
    dropped and some text is left, OMITTED_MARKER is appended; if nothing is left, "".
    """
    parts = [part.strip() for part in _SENTENCE_RE.split(text) if part.strip()]
    kept = [part for part in parts if not check_commitments(part)]
    if kept and len(kept) < len(parts):
        kept.append(OMITTED_MARKER)
    return " ".join(kept)


def faq_chunk(row: Mapping[str, Any]) -> Chunk | None:
    """One chunk for an explicitly Verified row with a question and an answer; else None."""
    if _text(row.get("answer_status")).lower() != VERIFIED:  # explicit Verified only
        return None
    question = neutralize_urls(_text(row.get("question")))
    answer = strip_commitments(neutralize_urls(str(row.get("current_answer") or "").strip()))
    if not question or not answer:
        return None
    if len(answer) > MAX_ANSWER_CHARS:
        answer = answer[: MAX_ANSWER_CHARS - 1].rstrip() + "…"
    marker = verified_marker(row.get("last_verified"), row.get("time_sensitive") is True)
    return Chunk(
        url=FAQ_URL_PREFIX + _row_id(row, question),
        title=question,
        text=f"({marker})\n{answer}",
    )


def faq_chunks(rows: Iterable[Mapping[str, Any]]) -> list[Chunk]:
    """Chunks for every usable row, in file order; rows with a repeated key are left out."""
    chunks: list[Chunk] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        chunk = faq_chunk(row)
        if chunk is None or chunk.url in seen:
            continue
        seen.add(chunk.url)
        chunks.append(chunk)
    return chunks


def _page_url(url: str) -> str:
    """A hint URL without its #fragment (the index is keyed by page)."""
    parts = urlsplit(url.strip())
    return urlunsplit((parts.scheme, parts.netloc, parts.path, parts.query, ""))


def faq_hints(rows: Iterable[Mapping[str, Any]]) -> dict[str, tuple[str, ...]]:
    """FAQ chunk key -> the row's docs page hints (fragments dropped, order kept)."""
    hints: dict[str, tuple[str, ...]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        chunk = faq_chunk(row)
        raw = row.get("doc_hints")
        if chunk is None or chunk.url in hints or not isinstance(raw, (list, tuple)):
            continue
        pages = [_page_url(u) for u in raw if isinstance(u, str) and u.strip()]
        if pages:
            hints[chunk.url] = tuple(dict.fromkeys(pages))
    return hints


class FaqHintRetriever:
    """Wraps a retriever: each retrieved FAQ row brings the best chunk of its hinted docs pages.

    Hinted pages must be docs pages in `index` (never notes or FAQ keys) and pass `allowed`
    (the URL allowlist). A page already among the results adds nothing. Each hinted chunk goes
    right after its FAQ row, and the lowest-ranked docs chunk is dropped for it, so the result
    never grows past k and the internal-chunk count is unchanged. The chunk picked from a page
    is the one that best matches the utterance plus the FAQ row (BM25 over `index`), else the
    page's first chunk.
    """

    def __init__(
        self,
        inner: Any,
        index: DocsIndex,
        hints: Mapping[str, Sequence[str]],
        *,
        allowed: Callable[[str], bool] | None = None,
        max_hint_chunks: int = DEFAULT_MAX_HINT_CHUNKS,
    ) -> None:
        self.inner = inner
        self.hints = dict(hints)
        self.max_hint_chunks = max_hint_chunks
        self._allowed = allowed
        # (index, docs page -> chunk positions), replaced as one tuple by `swap_index`.
        self._state = (index, self._page_positions(index))

    @property
    def index(self) -> DocsIndex:
        return self._state[0]

    def swap_index(self, index: DocsIndex) -> None:
        """Pick hinted chunks from `index` from now on (a background docs refresh).

        The page map is built first, then index and map are replaced together, so a search
        never pairs one index with the other's chunk positions.
        """
        self._state = (index, self._page_positions(index))

    def _page_positions(self, index: DocsIndex) -> dict[str, list[int]]:
        pages: dict[str, list[int]] = {}
        for i, chunk in enumerate(index.chunks):
            if is_internal_chunk(chunk) or (
                self._allowed is not None and not self._allowed(chunk.url)
            ):
                continue
            pages.setdefault(chunk.url, []).append(i)
        return pages

    def search(
        self, query: str, k: int = DEFAULT_K, *, context: str = "", topics: Sequence[str] = ()
    ) -> list[Chunk]:
        index, pages = self._state  # read once: a swap mid-search never mixes indexes
        ranked = self.inner.search(query, k, context=context, topics=topics)
        if not self.hints or self.max_hint_chunks <= 0:
            return ranked
        out = list(ranked)
        present = {c.url for c in out if not is_internal_chunk(c)}
        added: list[Chunk] = []
        for faq in [c for c in ranked if is_faq_chunk(c)]:
            anchor = faq  # hinted chunks follow their FAQ row, in hint order
            for page in self.hints.get(faq.url, ()):
                if len(added) >= self.max_hint_chunks:
                    return out
                if page in present or page not in pages:
                    continue
                if not self._make_room(out, added, k):
                    return out
                extra = self._best_chunk(index, pages[page], query, faq)
                out.insert(out.index(anchor) + 1, extra)
                added.append(extra)
                present.add(page)
                anchor = extra
        return out

    def neighbours(self, chunk: Chunk) -> list[Chunk]:
        """Same-page neighbours from the inner retriever, else from this wrapper's index."""
        if callable(getattr(self.inner, "neighbours", None)):
            return delegate_neighbours(self.inner, chunk)
        return self.index.neighbours(chunk)

    @staticmethod
    def _best_chunk(index: DocsIndex, positions: list[int], query: str, faq: Chunk) -> Chunk:
        text = f"{query} {faq.title} {faq.text}"[:HINT_QUERY_CHARS]
        scores = index.score(text)
        best = max(positions, key=lambda i: (scores.get(i, 0.0), -i))
        return index.chunks[best]

    @staticmethod
    def _make_room(out: list[Chunk], added: list[Chunk], k: int) -> bool:
        """Drop the lowest-ranked docs chunk (never internal or added) if out has k chunks."""
        if len(out) < k:
            return True
        for i in range(len(out) - 1, -1, -1):
            if not is_internal_chunk(out[i]) and not any(out[i] is a for a in added):
                del out[i]
                return True
        return False
