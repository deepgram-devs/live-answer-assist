"""Quote check (T50): is the writer's QUOTE copied from the retrieved docs text it saw?

The writer backs a fact card's SAY THIS with one `QUOTE:` line. Code checks that every part of
the quote occurs in the retrieved block (the exact text the writer and critic saw), so a card
whose answer has no supporting text in front of the model becomes a redirect.

Matching is on normalized words (both sides the same way): NFKC, casefold, format characters
dropped, URLs and markdown link targets removed, every non-letter/digit (punctuation, curly
quotes, dashes, markdown) treated as a space. Not fuzzy: a reworded quote does not match.

Quotable text is the body of the block: docs chunk text and the page overview line. Source
headers (`[S1] title`, `URL:`, `Topic:`, extra-source breadcrumbs) and `## heading` lines are
not quotable and split the block into segments; a quote part must lie inside one segment
(so it can't stitch text across a heading or a page boundary). A line equal to
`SEGMENT_BREAK` also ends a segment: the pipeline puts one between chunks of a page that are not
adjacent in the page, so a quote can't stitch text across a gap.

A part passes if it has at least `MIN_FRAGMENT_WORDS` words, or if it is one or more whole,
consecutive sentences of its segment with at least `MIN_SENTENCE_WORDS` words (short complete
sentences such as "Diarization is supported." are fine, a 3-word fragment is not). Parts are
separated by "..." / "…" (the writer is told to join separate passages that way); every part
must pass, and at most `MAX_PARTS` are allowed.

Pure functions, no I/O; the pipeline passes the block text and its header labels.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Sequence

MIN_FRAGMENT_WORDS = 8
MIN_SENTENCE_WORDS = 3
MAX_PARTS = 3
# Marker line between non-adjacent chunks in the quotable text (never sent to a model).
SEGMENT_BREAK = "\x00segment break\x00"
# Separators between quoted passages that are not adjacent in the docs.
_PART_SPLIT_RE = re.compile(r"\s*(?:\.{3,}|…)\s*")
# Source tags the writer may copy in front of a quote ("[S2] ...").
_SOURCE_TAG_RE = re.compile(r"\[S\d+\]")
_SOURCE_LINE_RE = re.compile(r"^\[S\d+\]\s")
_HEADING_LINE_RE = re.compile(r"^#{1,6}\s")
# Markdown link targets "](...)" and bare URLs are dropped before matching (both sides).
_MD_TARGET_RE = re.compile(r"\]\([^)\s]*\)")
_URL_RE = re.compile(r"(?:[a-z][a-z0-9+.-]*://|www\.)\S+", re.IGNORECASE)
_NON_WORD_RE = re.compile(r"[\W_]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class QuoteCheck:
    """Result of `verify_quote`: ok, or why not (a short code-like detail, no quote text)."""

    ok: bool
    detail: str = ""


def normalize(text: str) -> str:
    """Lowercase words separated by single spaces (see module docstring)."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    text = _MD_TARGET_RE.sub("] ", text)
    text = _URL_RE.sub(" ", text)
    return " ".join(_NON_WORD_RE.sub(" ", text.casefold()).split())


def quote_segments(
    block: str, *, overview_label: str = "", header_labels: Sequence[str] = ()
) -> list[str]:
    """The quotable segments of a retrieved block, as raw text (lines joined by newlines).

    `[S1] ...` lines start a source header; while in it, lines starting with one of
    `header_labels` are skipped and the `overview_label` line is a segment of its own (label
    removed). `## heading` and `SEGMENT_BREAK` lines end a segment and are not quotable.
    """
    segments: list[str] = []
    current: list[str] = []
    in_header = False

    def flush() -> None:
        text = "\n".join(current).strip()
        if text:
            segments.append(text)
        current.clear()

    for line in block.splitlines():
        stripped = line.strip()
        if _SOURCE_LINE_RE.match(stripped):
            flush()
            in_header = True
            continue
        if in_header and overview_label and stripped.startswith(overview_label.strip()):
            segments.append(stripped[len(overview_label.strip()):].strip())
            continue
        if in_header and any(stripped.startswith(label.strip()) for label in header_labels):
            continue
        in_header = False
        if line == SEGMENT_BREAK or _HEADING_LINE_RE.match(stripped):
            flush()
            continue
        current.append(line)
    flush()
    return segments


def split_quote(quote: str) -> list[str]:
    """The quote's parts (split on "..." / "…"), source tags removed, empty parts dropped."""
    text = _SOURCE_TAG_RE.sub(" ", quote)
    return [part for part in _PART_SPLIT_RE.split(text) if normalize(part)]


def _sentences(segment: str) -> list[str]:
    return [s for s in (normalize(p) for p in _SENTENCE_SPLIT_RE.split(segment)) if s]


def _whole_sentences(part: str, sentences: Sequence[str]) -> bool:
    """True if `part` (normalized) is one or more consecutive whole sentences."""
    for start in range(len(sentences)):
        joined = ""
        for sentence in sentences[start:]:
            joined = f"{joined} {sentence}".strip()
            if joined == part:
                return True
            if len(joined) >= len(part):
                break
    return False


def _part_status(part: str, segments: Sequence[str]) -> str:
    """Empty if the normalized part verifies, else "too short" (found, but a short
    fragment) or "not in retrieved text"."""
    words = part.split()
    padded = f" {part} "
    found = False
    for segment in segments:
        if padded not in f" {normalize(segment)} ":
            continue
        found = True
        if len(words) >= MIN_FRAGMENT_WORDS:
            return ""
        if len(words) >= MIN_SENTENCE_WORDS and _whole_sentences(part, _sentences(segment)):
            return ""
    return "too short" if found else "not in retrieved text"


def verify_quote(
    quote: str, block: str, *, overview_label: str = "", header_labels: Sequence[str] = ()
) -> QuoteCheck:
    """Check that every part of `quote` occurs in the quotable text of `block`."""
    parts = split_quote(quote)
    if not parts:
        return QuoteCheck(False, "missing")
    if len(parts) > MAX_PARTS:
        return QuoteCheck(False, "too many parts")
    segments = quote_segments(block, overview_label=overview_label,
                              header_labels=header_labels)
    for part in parts:
        status = _part_status(normalize(part), segments)
        if status:
            return QuoteCheck(False, status)
    return QuoteCheck(True)
