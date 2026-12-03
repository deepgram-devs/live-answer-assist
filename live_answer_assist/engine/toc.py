"""Table of contents of every approved page, for the prompt-cached knowledge block.

Built once at startup from the loaded sources: one line per page (`- title — notes <url>`),
grouped by canonical topic (`TOPIC_ALIASES`), topics in alphabetical order (untopiced pages
last), pages in source order. The writer picks links from it even when search misses a page;
facts still come from the retrieved docs sections.

The TOC must stay within a token budget. Long notes are shortened until it fits; pages are
never dropped. No env reads, no global state.
"""

from __future__ import annotations

import logging
import re
from typing import Mapping, Sequence

from live_answer_assist.engine.docs_index import TOPIC_ALIASES, canonical_topic, estimate_tokens
from live_answer_assist.engine.knowledge import SourceLike

log = logging.getLogger(__name__)

DEFAULT_TOC_BUDGET_TOKENS = 20_000
OTHER_TOPIC = "Other"
TOC_HEADER = (
    "## Approved pages (table of contents)\n"
    "Every page you may link, grouped by topic: title — description <url>. "
    "Use it to choose links. Facts for an answer come from the retrieved docs sections, "
    "not from these one-line descriptions."
)
# Note lengths tried, longest first, when the full TOC is over budget (0 = no notes).
_NOTE_LIMITS = (240, 160, 120, 90, 60, 40, 0)
_ELLIPSIS = "…"
# One page entry line, as written by `_render`: `- title[ — notes] <url>`.
_ENTRY_RE = re.compile(r"^- .* <\S+>$", re.M)


def _clean(text: str) -> str:
    """One line, single spaces."""
    return " ".join((text or "").split())


def _shorten(text: str, limit: int | None) -> str:
    """Cut text at a word boundary to at most `limit` chars (None = no limit)."""
    if limit is None or len(text) <= limit:
        return text
    if limit <= 0:
        return ""
    cut = text.rfind(" ", 0, limit)
    cut = cut if cut > limit // 2 else limit
    return text[:cut].rstrip(" ,;:—-") + _ELLIPSIS


def _grouped(
    sources: Sequence[SourceLike], aliases: Mapping[str, str]
) -> list[tuple[str, list[SourceLike]]]:
    """Unique sources (first row per URL wins) grouped by canonical topic, sorted by topic."""
    groups: dict[str, list[SourceLike]] = {}
    seen: set[str] = set()
    for source in sources:
        url = source.url.strip()
        if not url or url in seen:
            continue
        seen.add(url)
        topic = canonical_topic(getattr(source, "topic", "") or "", aliases) or OTHER_TOPIC
        groups.setdefault(topic, []).append(source)
    return sorted(groups.items(), key=lambda kv: (kv[0] == OTHER_TOPIC, kv[0].lower(), kv[0]))


def _render(groups: list[tuple[str, list[SourceLike]]], note_limit: int | None) -> str:
    parts = [TOC_HEADER]
    for topic, pages in groups:
        lines = [f"### {topic}"]
        for source in pages:
            url = source.url.strip()
            title = _clean(source.title) or url
            notes = _shorten(_clean(getattr(source, "notes", "") or ""), note_limit)
            lines.append(f"- {title} — {notes} <{url}>" if notes else f"- {title} <{url}>")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def toc_page_count(toc: str) -> int:
    """Number of page entries in a TOC built by `build_toc` (counted from the text itself)."""
    return len(_ENTRY_RE.findall(toc))


def build_toc(
    sources: Sequence[SourceLike],
    *,
    budget_tokens: int = DEFAULT_TOC_BUDGET_TOKENS,
    aliases: Mapping[str, str] = TOPIC_ALIASES,
) -> str:
    """The TOC text for `sources` ("" if there are none), within `budget_tokens` if possible.

    Notes are shortened step by step until the TOC fits; if it still does not fit with no
    notes at all, the notes-free TOC is returned (and a warning logged): pages are never dropped.
    """
    groups = _grouped(sources, aliases)
    if not groups:
        return ""
    text = _render(groups, None)
    for limit in _NOTE_LIMITS:
        if estimate_tokens(text) <= budget_tokens:
            return text
        text = _render(groups, limit)
    if estimate_tokens(text) > budget_tokens:
        log.warning(
            "table of contents is ~%d tokens, over the %d-token budget, even without notes",
            estimate_tokens(text), budget_tokens,
        )
    return text
