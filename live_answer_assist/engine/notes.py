"""Internal notes (e.g. a Notion Markdown export): knowledge for answers, never linked.

`load_notes` reads a directory of `.md` files (nested folders allowed), strips Notion's
` <32-hex id>` suffix from file names to get each note's title, replaces every URL in the text
with `INTERNAL_LINK` (so the writer can't copy one) and splits each note into heading chunks
like the docs. Note chunks carry a `note:<relative path>` key in `Chunk.url`: it is only a
grouping key for search, never a link, and the retrieved block shows it as
"internal note: <title>" without any URL (see `answer.format_retrieved`). The URL allowlist
still drops any card that links a non-approved URL.

Notes go into the same `DocsIndex` as the docs (`with_notes`), so one BM25 search ranks both
with shared term statistics; scores from two separate indexes would not be comparable.
`NoteCappedRetriever` keeps internal knowledge from crowding out the docs: at most 2 internal
chunks (notes and internal FAQ rows, see `engine/faq.py`, together) per search.

No env reads, no global state: the directory and size caps are arguments.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from live_answer_assist.engine.docs_index import (
    DEFAULT_K,
    MAX_CHUNK_TOKENS,
    Chunk,
    DocsIndex,
    chunk_markdown,
)

log = logging.getLogger(__name__)

NOTE_URL_PREFIX = "note:"
# Internal FAQ rows (engine/faq.py) use this key prefix; like notes they are never linked.
FAQ_URL_PREFIX = "faq:"
INTERNAL_URL_PREFIXES = (NOTE_URL_PREFIX, FAQ_URL_PREFIX)
INTERNAL_LINK = "[internal link]"
DEFAULT_MAX_FILES = 500
DEFAULT_MAX_FILE_BYTES = 200_000
DEFAULT_MAX_CHUNKS = 2_000
# At most this many internal (note + FAQ) chunks per search, so they never crowd out the docs:
# with k = 6 at least 4 docs chunks stay in, so a fact can always be checked against the docs.
DEFAULT_MAX_NOTE_CHUNKS = 2
# The capped retriever asks its inner retriever for k * this many chunks, to refill with docs.
NOTE_OVERFETCH = 3

# Notion appends " <32 hex chars>" to exported page and folder names.
_NOTION_ID_RE = re.compile(r"\s+[0-9a-f]{32}$", re.IGNORECASE)
# Every regex below uses bounded repeats wherever a match can start at many positions, so a
# 200 KB note scans in linear time (no quadratic backtracking on long unbroken tokens).
# A whitespace-free run longer than this (base64 blob, minified JSON, a giant URL) is replaced
# wholesale with INTERNAL_LINK without being regex-scanned: fail closed.
MAX_TOKEN_CHARS = 2048
_LONG_TOKEN_RE = re.compile(r"(?<!\S)\S{%d,}" % (MAX_TOKEN_CHARS + 1))
# Unicode dot look-alikes (ideographic, fullwidth, halfwidth) -> ".".
_DOT_LOOKALIKES = str.maketrans({"\u3002": ".", "\uff0e": ".", "\uff61": "."})
# Link text and destinations exclude the characters that start another match ("[", "<"), so
# a scan from one start never runs past the next start: linear even for "[[[[..." or "<a:<a:".
_MAX_LINK_TEXT = 512
_MAX_DEST = MAX_TOKEN_CHARS
_LINK_TEXT = r"([^\[\]\n]{0,%d})" % _MAX_LINK_TEXT
# CommonMark destination: "<...>" (may hold spaces) or a run without whitespace.
_DEST = r"\((?:<[^<>\[\]\n]{0,%d}>|[^\s<>\[\]]{0,%d})[^)\n\[]{0,64}\)" % (_MAX_DEST, _MAX_DEST)
_IMAGE_RE = re.compile(r"!\[" + _LINK_TEXT + r"\]" + _DEST)
_MD_LINK_RE = re.compile(r"\[" + _LINK_TEXT + r"\]" + _DEST)
_AUTOLINK_RE = re.compile(
    r"<(?:[a-z][a-z0-9+.-]{0,31}:|www\.)[^<>\s]{0,%d}>" % _MAX_DEST, re.IGNORECASE
)
# Tokens are at most MAX_TOKEN_CHARS long, and a body is scanned once per match.
_URL_BODY = r"[^\s<>\"'()\[\]]+"
# Defanged dots ("secret[.]example", "host(dot)io") are turned back into "." first.
_DEFANG_DOT_RE = re.compile(r"\[\.\]|\(\.\)|\{\.\}|\[dot\]|\(dot\)", re.IGNORECASE)
# Any scheme with "//", also percent-encoded ("https%3A%2F%2F..."); "hxxps://" matches too.
_SCHEME = r"\b[a-z][a-z0-9+.-]{0,31}(?::|%3a)(?://|%2f%2f)"
# Schemes without "//" that still point somewhere (or run code).
_OPAQUE_SCHEME = r"\b(?:mailto|tel|sms|callto|data|javascript|vbscript|blob|file|urn):"
# Bracketed IPv6 literal: "[fe80::1]", "[2001:db8::1%eth0]" (at least two colons).
_IPV6 = r"\[[0-9a-f]{0,4}(?::[0-9a-f]{0,4}){2,7}(?:%[\w.-]{1,16})?\]"
_LABEL = r"[\w-]{1,63}"
_BARE_URL_RE = re.compile(
    r"(?:" + _SCHEME + r")(?:" + _IPV6 + r"(?:[^\s<>\"'()\[\]]*)|" + _URL_BODY + r")"
    + r"|(?:" + _OPAQUE_SCHEME + r"|\bwww\.)" + _URL_BODY
    + r"|(?<![\w.+-])[\w.+-]{1,64}@" + _LABEL + r"(?:\." + _LABEL + r"){1,10}"  # email address
    + r"|\b\d{1,3}(?:\.\d{1,3}){3}\b(?:[/:?#]" + _URL_BODY + r")?"  # IPv4 (as guards)
    + r"|" + _IPV6 + r"(?:[/:?#]" + _URL_BODY + r")?"  # bare IPv6
    + r"|\blocalhost\b(?:[/:?#]" + _URL_BODY + r")?"  # localhost (as guards)
    # name.tld host (labels <= 63 chars, <= 11 labels, TLD <= 24 letters)...
    + r"|(?P<host>(?<![\w-])" + _LABEL + r"(?:\." + _LABEL + r"){0,10}\.[a-z]{2,24}\b)"
    + r"(?P<rest>[/:?#]" + _URL_BODY + r")?",  # ...with an optional port/path/query
    re.IGNORECASE,
)
# Path-less hosts kept as plain text: public Deepgram hosts (useful knowledge, not internal).
PUBLIC_HOSTS = frozenset(
    {"deepgram.com", "developers.deepgram.com", "api.deepgram.com", "console.deepgram.com"}
)
# A path-less "name.<ext>" with one of these suffixes is a file or library name ("Node.js",
# "audio.wav"), not a host, so it is kept. Everything else that looks like "name.tld" is
# neutralized: notes are internal, and a false match only hides a word.
_FILE_SUFFIXES = frozenset({
    "js", "ts", "jsx", "tsx", "mjs", "py", "rb", "go", "rs", "java", "kt", "swift", "cs",
    "cpp", "sh", "md", "txt", "csv", "json", "yaml", "yml", "toml", "xml", "html", "css",
    "pdf", "png", "jpg", "jpeg", "gif", "svg", "wav", "flac", "ogg",
    "opus", "webm", "log",
})
_TRAILING_PUNCT = ".,;:!?"


class NotesError(ValueError):
    """The notes directory is missing or not a directory."""


@dataclass(frozen=True)
class LoadedNotes:
    """Note chunks plus what was loaded and skipped (relative path, reason)."""

    chunks: list[Chunk]
    files: int
    skipped: list[tuple[str, str]] = field(default_factory=list)


def note_title(name: str) -> str:
    """Title from a Notion file or folder name: no `.md`, no trailing 32-hex id."""
    stem = name[:-3] if name.lower().endswith(".md") else name
    title = _NOTION_ID_RE.sub("", stem).strip()
    return title or stem.strip()


def is_note_chunk(chunk: Chunk) -> bool:
    """True for chunks from internal notes (knowledge-only, never linked)."""
    return chunk.url.startswith(NOTE_URL_PREFIX)


def is_faq_chunk(chunk: Chunk) -> bool:
    """True for chunks from the package's internal FAQ (knowledge-only, never linked)."""
    return chunk.url.startswith(FAQ_URL_PREFIX)


def is_internal_chunk(chunk: Chunk) -> bool:
    """True for any internal knowledge chunk (note or FAQ): never linked, capped per search."""
    return chunk.url.startswith(INTERNAL_URL_PREFIXES)


def _replace_bare(match: re.Match[str]) -> str:
    token = match.group(0)
    host = match.group("host")
    if host and not match.group("rest"):
        name = host.lower()
        if name in PUBLIC_HOSTS or name.rsplit(".", 1)[-1] in _FILE_SUFFIXES:
            return token
    kept = token.rstrip(_TRAILING_PUNCT)
    return INTERNAL_LINK + token[len(kept):]


def neutralize_urls(text: str) -> str:
    """Replace every link target, URL, host and email address with `INTERNAL_LINK`.

    Covers any `scheme://` (also percent-encoded or `hxxp`), `mailto:`/`tel:`/`data:`/
    `javascript:` and similar, `www.`, IPv4 and localhost (with port/path), emails and any
    `name.tld` host with or without a path, and bracketed IPv6. Defanged dots (`[.]`,
    `(dot)`) and Unicode dot look-alikes (。．｡) count as dots. A whitespace-free run over
    `MAX_TOKEN_CHARS` is replaced wholesale (fail closed; keeps the scan linear).
    Kept as text: path-less public Deepgram hosts (`PUBLIC_HOSTS`) and file/library names with
    a common extension (`audio.wav`, `Node.js`). Prose such as "e.g.", "v1.2.3" or "99.9"
    never matches. Markdown links keep their text (`[Runbook](https://...)` ->
    `Runbook [internal link]`); images keep only their alt text.
    """
    text = _LONG_TOKEN_RE.sub(INTERNAL_LINK, text)
    text = _DEFANG_DOT_RE.sub(".", text.translate(_DOT_LOOKALIKES))
    text = _IMAGE_RE.sub(lambda m: m.group(1), text)
    text = _MD_LINK_RE.sub(
        lambda m: f"{m.group(1).strip()} {INTERNAL_LINK}" if m.group(1).strip()
        else INTERNAL_LINK,
        text,
    )
    text = _AUTOLINK_RE.sub(INTERNAL_LINK, text)
    return _BARE_URL_RE.sub(_replace_bare, text)


def note_chunks(
    markdown: str, *, key: str, title: str, max_tokens: int = MAX_CHUNK_TOKENS
) -> list[Chunk]:
    """Heading chunks for one note (URLs neutralized, keyed `note:<key>`, no topic)."""
    title = neutralize_urls(title)
    return chunk_markdown(
        neutralize_urls(markdown), url=NOTE_URL_PREFIX + key, title=title,
        max_tokens=max_tokens,
    )


def _markdown_files(root: Path) -> list[Path]:
    """`.md` files under root, sorted; hidden files/folders and symlinks are left out."""
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if name.startswith(".") or not name.lower().endswith(".md"):
                continue
            if path.is_symlink():
                continue
            found.append(path)
    return found


def _log_skipped(skipped: list[tuple[str, str]]) -> None:
    """Count (and reasons) at WARNING; file paths only at DEBUG (they may name customers)."""
    if not skipped:
        return
    reasons: dict[str, int] = {}
    for _, reason in skipped:
        reasons[reason] = reasons.get(reason, 0) + 1
    summary = ", ".join(f"{count} {reason}" for reason, count in reasons.items())
    log.warning("notes: skipped %d file(s) (%s); paths at debug level (-vv)",
                len(skipped), summary)
    for path, reason in skipped:
        log.debug("notes: skipped %s (%s)", path, reason)


def load_notes(
    notes_dir: Path,
    *,
    max_files: int = DEFAULT_MAX_FILES,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_chunks: int = DEFAULT_MAX_CHUNKS,
    max_chunk_tokens: int = MAX_CHUNK_TOKENS,
    key_prefix: str = "",
) -> LoadedNotes:
    """Load and chunk every `.md` note under `notes_dir` (sorted, so the result is stable).

    Each chunk's key is `note:<key_prefix><relative path>`. A prefix keeps two note folders
    (e.g. --notes-dir and the user's uploaded files) from sharing keys. Files beyond
    `max_files`, files over `max_file_bytes` and files whose chunks don't fit the remaining
    `max_chunks` budget are skipped and logged. Raises NotesError if `notes_dir` is not a
    directory.
    """
    root = Path(notes_dir)
    if not root.is_dir():
        raise NotesError(f"notes directory not found: {root}")
    files = _markdown_files(root)
    skipped = [(p.relative_to(root).as_posix(), "max files reached") for p in files[max_files:]]
    chunks: list[Chunk] = []
    loaded = 0
    for path in files[:max_files]:
        rel = path.relative_to(root).as_posix()
        try:
            size = path.stat().st_size
            if size > max_file_bytes:
                skipped.append((rel, f"over {max_file_bytes} bytes"))
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            skipped.append((rel, f"unreadable: {exc.strerror or type(exc).__name__}"))
            continue
        pieces = note_chunks(text, key=key_prefix + rel, title=note_title(path.name),
                             max_tokens=max_chunk_tokens)
        if len(chunks) + len(pieces) > max_chunks:
            skipped.append((rel, f"chunk budget of {max_chunks} reached"))
            continue
        chunks.extend(pieces)
        loaded += 1
    _log_skipped(skipped)
    log.info("notes: %d file(s), %d chunk(s) from %s", loaded, len(chunks), root)
    return LoadedNotes(chunks=chunks, files=loaded, skipped=skipped)


def with_notes(index: DocsIndex, notes: Iterable[Chunk]) -> DocsIndex:
    """A new index over the docs chunks plus note chunks (same search settings)."""
    extra = list(notes)
    if not extra:
        return index
    return DocsIndex(
        [*index.chunks, *extra],
        topic_boost=index.topic_boost,
        max_per_page=index.max_per_page,
        synonyms=index.synonyms,
    )


class NoteCappedRetriever:
    """Wraps a retriever so at most `max_notes` of the k results are internal chunks (notes and
    FAQ rows counted together).

    The inner retriever is searched once (it may keep per-call state, like `CallSearch`) for
    `k * NOTE_OVERFETCH` chunks; rank order is kept, extra notes are dropped and docs fill the
    rest. Docs-only scoring is unchanged.
    """

    def __init__(self, inner: Any, max_notes: int = DEFAULT_MAX_NOTE_CHUNKS) -> None:
        self.inner = inner
        self.max_notes = max_notes

    def search(
        self, query: str, k: int = DEFAULT_K, *, context: str = "", topics: Sequence[str] = ()
    ) -> list[Chunk]:
        if k <= 0:
            return []
        ranked = self.inner.search(query, k * NOTE_OVERFETCH, context=context, topics=topics)
        picked: list[Chunk] = []
        notes = 0
        for chunk in ranked:
            if is_internal_chunk(chunk):
                if notes >= self.max_notes:
                    continue
                notes += 1
            picked.append(chunk)
            if len(picked) == k:
                break
        return picked

    def neighbours(self, chunk: Chunk) -> list[Chunk]:
        """Same-page neighbours from the inner retriever ([] if it has none)."""
        return delegate_neighbours(self.inner, chunk)


def delegate_neighbours(retriever: Any, chunk: Chunk) -> list[Chunk]:
    """`retriever.neighbours(chunk)` for retrievers that have it, else []."""
    find = getattr(retriever, "neighbours", None)
    return list(find(chunk)) if callable(find) else []
