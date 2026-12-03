"""Extra public Markdown sources: more docs text for retrieval, never links.

A knowledge package may list extra sources (`[[extra_sources]]` in package.toml, off by
default). Three kinds:

- `llms_txt`: an index of page links (`- [Title](url): description`); each page's `.md` is
  fetched (same host as the index only, at most `max_pages`).
- `llms_full`: a whole site in one file; pages start at a level-1 heading `# Title`, optionally
  followed by a `Source: <url>` line (if any page has one, only headings with one start a page).
- `markdown`: one `.md` page.

Pages are split like the docs (`chunk_markdown`: heading path as chunk heading, headings inside
code fences ignored, long sections split), tiny sections are merged into the one before, and the
chunks join the existing docs index (BM25 + semantic) and page cache (`DocsCache`, refreshed
with the docs, see `engine/docs_refresh.py`). A page already in the approved sources is skipped:
it is indexed from there.

**Retrieval only.** Every extra chunk's `Chunk.url` is `extra:<page url>`: a grouping key that
is never an approved URL, so the URL allowlist guard (unchanged) drops any card linking it. The
retrieved block shows where the page is as a breadcrumb hint, not a URL (`page_hint`), labeled
"not linkable" (see `answer.format_retrieved`). Linkable pages come only from sources.csv (customer_safe=yes).
A page listed in sources.csv with customer_safe other than yes is excluded: someone decided it
is not customer-safe, so it is not indexed from here either (`blocked_urls`).

**Third-party text.** Extra chunk text is neutralized line by line (`neutralize_extra_text`):
a line that starts like a retrieved-block header (`#`, `[S1]`, `URL:`, `Source:`, `Topic:`,
...), also inside code fences, gets a leading backslash, so it can't pass for a section header
or a source URL line. Every Unicode line break (`\r`, `\v`, `\f`, `\x1c`-`\x1e`, `\x85`,
U+2028, U+2029: whatever `str.splitlines` splits on) becomes `\n` first, so no line hides behind
another kind of break. Section headings are neutralized the same way, per heading level.
Titles and topics are single lines (`one_line`). Docs chunks are untouched.

No env reads, no module-level paths, no global state: cache dir, fetcher and clock are arguments.
A failed fetch keeps the last good cached copy; nothing here raises on network errors.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence
from urllib.parse import urljoin, urlparse, urlunparse

from live_answer_assist.engine.docs_index import (
    CHARS_PER_TOKEN,
    DOC_FETCH_FAILED,
    DOC_FETCH_FAILED_CACHED,
    DOC_FETCH_TIMEOUT,
    DOCS_CACHE_VERSION,
    DOCS_MAX_PAGE_CHARS,
    FETCH_CONCURRENCY,
    MAX_CHUNK_TOKENS,
    TOPIC_ALIASES,
    Chunk,
    DocsCache,
    _load_pages,
    canonical_topic,
    chunk_markdown,
    estimate_tokens,
    page_summary,
)
from live_answer_assist.engine.knowledge import (
    ACCEPTED_MEDIA_TYPES,
    FETCH_FAILURE_TTL_S,
    FETCH_TIMEOUT_S,
    FetchResult,
    HttpSession,
    _final_url,
    _media_type,
    _read_capped,
)

log = logging.getLogger(__name__)

EXTRA_URL_PREFIX = "extra:"
KIND_LLMS_TXT = "llms_txt"
KIND_LLMS_FULL = "llms_full"
KIND_MARKDOWN = "markdown"
KINDS = (KIND_LLMS_TXT, KIND_LLMS_FULL, KIND_MARKDOWN)
DEFAULT_MAX_PAGES = 1000
MAX_PAGES_LIMIT = 5000
# Size caps per fetched file (bytes downloaded, characters kept).
MAX_INDEX_BYTES = 2 * 1024 * 1024
MAX_FULL_BYTES = 20 * 1024 * 1024
MAX_PAGE_BYTES = 2 * 1024 * 1024
MAX_PAGE_CHARS = DOCS_MAX_PAGE_CHARS
# A section shorter than this (tokens) is merged into the section before it on the same page.
MIN_SECTION_TOKENS = 40
# Extra source text is knowledge, not a link: only these media types are accepted (no HTML).
MARKDOWN_MEDIA_TYPES = frozenset(ACCEPTED_MEDIA_TYPES - {"text/html", "application/xhtml+xml"})
# Statuses that mean "no copy at all" (failed, or cut by the deadline with nothing cached).
_MISSING = frozenset({DOC_FETCH_FAILED, DOC_FETCH_FAILED_CACHED, DOC_FETCH_TIMEOUT})

_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_H1_RE = re.compile(r"^#\s+(.+?)\s*#*\s*$")
_SOURCE_RE = re.compile(r"^\s*Source:\s*(\S+)\s*$", re.IGNORECASE)
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+")
_LINK_RE = re.compile(r"\[([^\]\n]{1,300})\]\(\s*<?([^)\s>]{1,2000})>?(?:\s+\"[^\"]*\")?\s*\)")
_SLUG_RE = re.compile(r"[^a-z0-9]+")
# A Source: line must follow its page heading within this many non-blank lines.
_SOURCE_LOOKAHEAD = 3
# A line that could pass for structure in the retrieved block (see `answer._page_header`,
# `answer._retrieved_block`): a Markdown heading or comment ('#'), a source tag ('[S3]'), a
# speaker tag ('[Customer]', '[Deepgram - Rep]'), or a header label ('URL:', 'Source:',
# 'Topic:', 'Page overview (', 'Extra source (', 'internal note:', 'internal FAQ:', ...),
# optionally after indentation and bold/italic markers. Group 1 is the indentation.
_HEADER_LIKE_RE = re.compile(
    r"^(\s*)(?=[*_]*\s*(?:#"
    r"|\[\s*(?:s\s*\d+|customer|deepgram\b[^\]\n]*)\s*\]"
    r"|(?:urls?|sources?|topic|page overview|extra source|internal note|internal faq)\s*[:(]"
    r"|reference material from|knowledge sources))",
    re.IGNORECASE,
)
# Every line break `str.splitlines` honours, other than a plain "\n".
_OTHER_BREAKS_RE = re.compile("\r\n|[\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029]")


@dataclass(frozen=True)
class ExtraSource:
    """One extra public Markdown source from a package (see module docstring for kinds)."""

    url: str
    kind: str
    title: str = ""
    topic: str = ""
    max_pages: int = DEFAULT_MAX_PAGES


@dataclass(frozen=True)
class IndexEntry:
    """One page listed in an llms.txt index: page URL (no `.md`), Markdown URL, description."""

    title: str
    url: str
    md_url: str
    description: str = ""


@dataclass(frozen=True)
class FullPage:
    """One page of an llms-full.txt file."""

    title: str
    url: str
    markdown: str


@dataclass(frozen=True)
class LoadedExtras:
    """Extra-source chunks plus counts for the status line.

    `pages`: pages that produced chunks; `skipped`: pages already in the approved sources;
    `excluded`: pages listed in sources.csv as not customer-safe (not indexed);
    `failed`: files with no copy (fetch failed or deadline, nothing cached); `stale`: files whose
    refetch failed, last good copy used.
    """

    chunks: list[Chunk] = field(default_factory=list)
    sources: int = 0
    pages: int = 0
    skipped: int = 0
    excluded: int = 0
    failed: int = 0
    stale: int = 0
    statuses: dict[str, str] = field(default_factory=dict)
    elapsed_s: float = 0.0


def infer_kind(url: str) -> str | None:
    """The source kind from its URL (`llms-full.txt`, `llms.txt`, `*.md`), else None."""
    path = urlparse(url).path.lower()
    if path.endswith("/llms-full.txt") or path == "llms-full.txt":
        return KIND_LLMS_FULL
    if path.endswith("/llms.txt") or path == "llms.txt":
        return KIND_LLMS_TXT
    if path.endswith(".md"):
        return KIND_MARKDOWN
    return None


def is_extra_chunk(chunk: Chunk) -> bool:
    """True for chunks from an extra source (retrieval only, never linked)."""
    return chunk.url.startswith(EXTRA_URL_PREFIX)


def extra_page_url(chunk: Chunk) -> str:
    """The page URL of an extra chunk (its key without the prefix); a hint, never a link."""
    return chunk.url[len(EXTRA_URL_PREFIX):] if is_extra_chunk(chunk) else chunk.url


def page_hint(chunk: Chunk) -> str:
    """Where an extra chunk comes from, as a breadcrumb that is not a URL
    ("developers.deepgram.com › docs › page"): shown to the writer and critic as context only,
    so it is not copied into LINKS (the allowlist guard would drop such a card)."""
    url = extra_page_url(chunk)
    try:
        parts = urlparse(url)
    except ValueError:
        return ""
    crumbs = [parts.hostname or "", *(p for p in parts.path.split("/") if p)]
    if parts.fragment:
        crumbs.append(parts.fragment)
    return " › ".join(c for c in crumbs if c)


def page_key(url: str) -> str:
    """A URL normalized for de-duplication: no fragment/query, no `.md`, no trailing slash."""
    try:
        parts = urlparse(url.strip())
    except ValueError:
        return url.strip()
    path = parts.path
    if path.lower().endswith(".md"):
        path = path[:-3]
    path = path.rstrip("/")
    return urlunparse((parts.scheme.lower(), parts.netloc.lower(), path, "", "", ""))


def one_line(text: str) -> str:
    """`text` as one line: newlines and other whitespace runs become single spaces."""
    return " ".join((text or "").split())


def normalize_breaks(text: str) -> str:
    """`text` with every line break `str.splitlines` knows (CRLF, CR, VT, FF, FS/GS/RS, NEL,
    U+2028, U+2029) turned into "\n"; nothing else changes."""
    return _OTHER_BREAKS_RE.sub("\n", text)


def neutralize_line(line: str) -> str:
    """`line` with a backslash before its first character if it looks like a retrieved-block
    header (see `_HEADER_LIKE_RE`); other lines unchanged. Idempotent.

    Escaping instead of stripping (as `brief.neutralize_line` does for the rep's brief) keeps
    the text intact: extra pages are docs-like content with code comments ('# install') and
    labels the answer may need, and the backslash alone stops the line passing for structure.
    """
    return _HEADER_LIKE_RE.sub(r"\1\\", line, count=1)


def neutralize_extra_text(text: str) -> str:
    """Third-party chunk text with all line breaks made "\n" (`normalize_breaks`) and every
    header-like line neutralized (`neutralize_line`), code fences included."""
    return "\n".join(neutralize_line(line) for line in normalize_breaks(text).split("\n"))


def neutralize_heading(heading: str) -> str:
    """A section heading path ("A > B") as one line, each level neutralized."""
    return " > ".join(neutralize_line(part) for part in one_line(heading).split(" > "))


def blocked_key(url: str) -> str:
    """`page_key` that also treats http/https and a leading `www.` as the same page, for the
    not-customer-safe check (fails closed: more spellings match)."""
    key = page_key(url)
    try:
        parts = urlparse(key)
    except ValueError:
        return key
    netloc = parts.netloc.removeprefix("www.")
    scheme = "https" if parts.scheme in ("http", "https") else parts.scheme
    return urlunparse((scheme, netloc, parts.path, "", "", ""))


def _host(url: str) -> str:
    try:
        return (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""


# ---------- parsing ----------

def _outside_fences(lines: Iterable[str]) -> Iterable[tuple[int, str, bool]]:
    """(line number, line, inside a code fence) for every line."""
    in_fence = False
    for i, line in enumerate(lines):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            yield i, line, True
            continue
        yield i, line, in_fence


def parse_llms_index(
    text: str, base_url: str, *, max_pages: int = DEFAULT_MAX_PAGES
) -> list[IndexEntry]:
    """The pages an llms.txt lists, in file order (deduplicated, at most `max_pages`).

    Only https list-item links on the index's own host are kept, pointing at a `.md`
    file or an extension-less page (whose `.md` is fetched); spec files (`.yaml`, `.json`,
    `.txt`, ...) are skipped. Links inside code fences are ignored. Every line break counts
    (`normalize_breaks`).
    """
    host = _host(base_url)
    entries: list[IndexEntry] = []
    seen: set[str] = set()
    for _, line, fenced in _outside_fences(normalize_breaks(text).split("\n")):
        if fenced or not _LIST_ITEM_RE.match(line):
            continue
        match = _LINK_RE.search(line)
        if match is None:
            continue
        url = urljoin(base_url, match.group(2).strip())
        parts = urlparse(url)
        if parts.scheme != "https" or (parts.hostname or "").lower() != host:
            continue
        last = parts.path.rstrip("/").rsplit("/", 1)[-1]
        if last.lower().endswith(".md"):
            md_url = urlunparse(parts._replace(fragment="", query=""))
        elif "." in last:
            continue  # a spec or other non-page file
        else:
            md_url = urlunparse(parts._replace(path=parts.path.rstrip("/") + ".md", fragment="",
                                               query=""))
        key = page_key(md_url)
        if key in seen:
            continue
        seen.add(key)
        rest = line[match.end():].strip()
        description = rest[1:].strip() if rest.startswith(":") else ""
        entries.append(IndexEntry(title=match.group(1).strip(), url=key, md_url=md_url,
                                  description=description))
        if len(entries) >= max_pages:
            break
    return entries


def _slug(text: str) -> str:
    return _SLUG_RE.sub("-", text.lower()).strip("-") or "page"


def _source_line(lines: Sequence[str], start: int, fenced: Sequence[bool]) -> int | None:
    """Index of a `Source: <url>` line among the first non-blank lines after `start`."""
    seen = 0
    for j in range(start + 1, len(lines)):
        if fenced[j]:
            return None
        if not lines[j].strip():
            continue
        if _SOURCE_RE.match(lines[j]):
            return j
        if lines[j].lstrip().startswith(">"):
            continue  # a description quote may sit between the title and its Source line
        seen += 1
        if seen >= _SOURCE_LOOKAHEAD or _H1_RE.match(lines[j]):
            return None
    return None


def split_llms_full(text: str, base_url: str) -> list[FullPage]:
    """Split an llms-full.txt into pages at level-1 headings outside code fences.

    If any page heading is followed by a `Source: <url>` line, only such headings start a page
    (a `# ` heading inside a page stays part of it) and the Source line gives the page URL
    (removed from the text). Otherwise every level-1 heading starts a page. Pages without a
    Source URL get `<file url>#<title slug>`. Text before the first page is dropped. Every line
    break counts (`normalize_breaks`), so no page boundary hides behind a CR or U+2028.
    """
    lines = normalize_breaks(text).split("\n")
    fenced = [f for _, _, f in _outside_fences(lines)]
    heads: list[tuple[int, int | None]] = []
    for i, line in enumerate(lines):
        if not fenced[i] and _H1_RE.match(line):
            heads.append((i, _source_line(lines, i, fenced)))
    if any(src is not None for _, src in heads):
        heads = [(i, src) for i, src in heads if src is not None]
    pages: list[FullPage] = []
    for n, (start, src) in enumerate(heads):
        end = heads[n + 1][0] if n + 1 < len(heads) else len(lines)
        match = _H1_RE.match(lines[start])
        title = match.group(1).strip() if match else ""
        url = ""
        if src is not None:
            candidate = _SOURCE_RE.match(lines[src]).group(1)  # type: ignore[union-attr]
            if urlparse(candidate).scheme in ("http", "https"):
                url = candidate
        body = [line for j, line in enumerate(lines[start:end], start) if j != src]
        pages.append(FullPage(title=title, url=url or f"{base_url}#{_slug(title)}",
                              markdown="\n".join(body)))
    return pages


def _merge_tiny(chunks: Sequence[Chunk], min_tokens: int, max_chars: int) -> list[Chunk]:
    """Merge each section under `min_tokens` into the chunk before it (same page) if it fits.

    The merged section keeps its own heading as a bold line, so its words stay searchable.
    """
    out: list[Chunk] = []
    for chunk in chunks:
        if out and chunk.tokens < min_tokens:
            prev = out[-1]
            own = chunk.heading.rpartition(" > ")[2]
            label = f"**{own}**\n" if own and chunk.heading != prev.heading else ""
            text = f"{prev.text}\n\n{label}{chunk.text}"
            if len(text) <= max_chars:
                out[-1] = replace(prev, text=text)
                continue
        out.append(chunk)
    return out


def split_sections(
    markdown: str,
    *,
    url: str,
    title: str,
    topic: str = "",
    description: str = "",
    max_tokens: int = MAX_CHUNK_TOKENS,
    min_tokens: int = MIN_SECTION_TOKENS,
) -> list[Chunk]:
    """Chunks of one extra page: heading-split like the docs, tiny sections merged, numbered
    in page order, each with the page overview; keys are `extra:<url>` (never linkable).

    All line breaks become "\n" before splitting; chunk text and headings are neutralized
    (`neutralize_extra_text`, `neutralize_heading`) after it, so real headings still split the
    page; title and topic are single lines.
    """
    max_chars = max(max_tokens * CHARS_PER_TOKEN, 200)
    markdown = normalize_breaks(markdown)
    chunks = chunk_markdown(markdown, url=EXTRA_URL_PREFIX + url, title=one_line(title or url),
                            topic=one_line(topic), max_tokens=max_tokens,
                            drop_quoted_preamble=True)
    chunks = _merge_tiny(chunks, min_tokens, max_chars)
    if not chunks:
        return []
    summary = page_summary(chunks, one_line(description))
    return [replace(chunk, seq=i, page_summary=summary, text=neutralize_extra_text(chunk.text),
                    heading=neutralize_heading(chunk.heading))
            for i, chunk in enumerate(chunks)]


# ---------- fetching ----------

def fetch_markdown(
    url: str,
    *,
    session: HttpSession | None = None,
    timeout_s: float = FETCH_TIMEOUT_S,
    max_bytes: int = MAX_PAGE_BYTES,
    max_chars: int = MAX_PAGE_CHARS,
) -> FetchResult:
    """Fetch exactly `url` as Markdown/plain text (no `.md` rewriting, no HTML).

    A response redirected to another host, an HTML page, or an empty body is a failure with a
    short reason (never page contents).
    """
    if session is None:
        import requests

        session = requests
    try:
        resp = session.get(url, timeout=timeout_s, headers={"User-Agent": "Mozilla/5.0"},
                           allow_redirects=True, stream=True)
    except Exception as exc:  # network error: report only the exception type
        return FetchResult("", type(exc).__name__)
    try:
        if not getattr(resp, "ok", False):
            return FetchResult("", f"HTTP {getattr(resp, 'status_code', None)}")
        if _host(_final_url(resp, url)) != _host(url):
            return FetchResult("", "redirected off-host")
        media_type = _media_type(resp)
        if media_type and media_type not in MARKDOWN_MEDIA_TYPES:
            return FetchResult("", f"unsupported content-type {media_type}")
        raw = _read_capped(resp, max_bytes)
        text = raw.decode(getattr(resp, "encoding", None) or "utf-8", errors="replace")
        text = text.strip()[:max_chars]
        if text.lstrip()[:15].lower().startswith(("<!doctype", "<html")):
            return FetchResult("", "not markdown")
        return FetchResult(text) if text.strip() else FetchResult("", "empty")
    except Exception as exc:  # read/decode error
        return FetchResult("", type(exc).__name__)
    finally:
        close = getattr(resp, "close", None)
        if callable(close):
            close()


def _default_fetcher(caps: dict[str, tuple[int, int]]) -> Callable[[str], FetchResult]:
    """A fetcher using `fetch_markdown` with per-URL (bytes, chars) caps (page caps if unset)."""

    def fetch(url: str) -> FetchResult:
        max_bytes, max_chars = caps.get(url, (MAX_PAGE_BYTES, MAX_PAGE_CHARS))
        return fetch_markdown(url, max_bytes=max_bytes, max_chars=max_chars)

    return fetch


def _caps_for(source: ExtraSource) -> tuple[int, int]:
    if source.kind == KIND_LLMS_FULL:
        return MAX_FULL_BYTES, MAX_FULL_BYTES
    if source.kind == KIND_LLMS_TXT:
        return MAX_INDEX_BYTES, MAX_INDEX_BYTES
    return MAX_PAGE_BYTES, MAX_PAGE_CHARS


# ---------- loading ----------

@dataclass
class _Page:
    title: str
    url: str
    topic: str
    description: str = ""
    markdown: str | None = None
    md_url: str = ""


def _plan(
    sources: Sequence[ExtraSource],
    files: dict[str, tuple[str | None, str]],
    known: set[str],
    topic_aliases: Mapping[str, str],
    blocked: frozenset[str] = frozenset(),
) -> tuple[list[_Page], int, int]:
    """Pages to index from the top-level files (llms.txt entries still need a fetch), the
    number skipped as already approved (or listed twice) and the number excluded as not
    customer-safe (`blocked`, normalized with `blocked_key`)."""
    pages: list[_Page] = []
    seen = set(known)
    skipped = excluded = 0

    def add(page: _Page) -> None:
        nonlocal skipped, excluded
        key = page_key(page.url)
        if key in seen:
            skipped += 1
            return
        if blocked_key(page.url) in blocked:
            excluded += 1
            return
        seen.add(key)
        pages.append(page)

    for source in sources:
        text, _ = files.get(source.url, (None, ""))
        if not text:
            continue
        topic = canonical_topic(one_line(source.topic), topic_aliases)
        if source.kind == KIND_MARKDOWN:
            add(_Page(title=source.title or source.url, url=source.url, topic=topic,
                      markdown=text))
        elif source.kind == KIND_LLMS_FULL:
            for page in split_llms_full(text, source.url)[: source.max_pages]:
                add(_Page(title=page.title, url=page.url, topic=topic, markdown=page.markdown))
        else:
            for entry in parse_llms_index(text, source.url, max_pages=source.max_pages):
                add(_Page(title=entry.title, url=entry.url, topic=topic,
                          description=entry.description, md_url=entry.md_url))
    return pages, skipped, excluded


def _chunk_pages(pages: Sequence[_Page], max_tokens: int, min_tokens: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in pages:
        if page.markdown:
            chunks.extend(split_sections(
                page.markdown, url=page.url, title=page.title, topic=page.topic,
                description=page.description, max_tokens=max_tokens, min_tokens=min_tokens,
            ))
    return chunks


async def load_extra_sources(
    sources: Sequence[ExtraSource],
    *,
    cache_dir: Path,
    known_urls: Iterable[str] = (),
    blocked_urls: Iterable[str] = (),
    refresh: bool = False,
    fetch: Callable[[str], str | FetchResult] | None = None,
    concurrency: int = FETCH_CONCURRENCY,
    cache_version: str = DOCS_CACHE_VERSION,
    failure_ttl_s: float = FETCH_FAILURE_TTL_S,
    clock: Callable[[], float] = time.time,
    deadline_s: float | None = None,
    max_chunk_tokens: int = MAX_CHUNK_TOKENS,
    min_section_tokens: int = MIN_SECTION_TOKENS,
    topic_aliases: Mapping[str, str] = TOPIC_ALIASES,
) -> LoadedExtras:
    """Fetch (or read cached) the extra sources and chunk them; never raises on fetch errors.

    Uses the docs page cache and loader (`DocsCache`, `_load_pages`): cached copies are used
    as-is unless `refresh`; a refetch that fails keeps the last good copy; recent failures are
    not retried. llms.txt indexes are read first, then their pages, all within `deadline_s`.
    Pages whose URL (normalized, see `page_key`) is in `known_urls` (the approved sources) are
    skipped; pages in `blocked_urls` (sources.csv rows not customer-safe, matched more loosely,
    see `blocked_key`) are excluded: never indexed, and llms.txt pages not even fetched.
    Chunking runs in a worker thread.
    """
    started = time.monotonic()
    if not sources:
        return LoadedExtras()
    deadline_at = None if deadline_s is None else started + deadline_s
    caps = {source.url: _caps_for(source) for source in sources}
    fetcher = fetch if fetch is not None else _default_fetcher(caps)
    cache = DocsCache(cache_dir, version=cache_version, failure_ttl_s=failure_ttl_s,
                      clock=clock)
    top = list(dict.fromkeys(source.url for source in sources))
    files, cut = await _load_pages(top, cache, fetcher, concurrency=concurrency,
                                   refresh=refresh, deadline_at=deadline_at, progress=None)
    statuses = {url: status for url, (_, status) in files.items()}
    known = {page_key(url) for url in known_urls}
    blocked = frozenset(blocked_key(url) for url in blocked_urls)
    pages, skipped, excluded = await asyncio.to_thread(_plan, sources, files, known,
                                                       topic_aliases, blocked)
    pending = [page for page in pages if page.markdown is None]
    if pending:
        md_urls = list(dict.fromkeys(page.md_url for page in pending))
        loaded, _ = await _load_pages(md_urls, cache, fetcher, concurrency=concurrency,
                                      refresh=refresh, deadline_at=deadline_at, progress=None)
        for page in pending:
            page.markdown = loaded.get(page.md_url, (None, ""))[0]
        statuses.update({url: status for url, (_, status) in loaded.items()})
    chunks = await asyncio.to_thread(_chunk_pages, pages, max_chunk_tokens, min_section_tokens)
    indexed = len({chunk.url for chunk in chunks})
    return LoadedExtras(
        chunks=chunks,
        sources=len(top),
        pages=indexed,
        skipped=skipped,
        excluded=excluded,
        failed=sum(1 for value in statuses.values() if value in _MISSING),
        stale=sum(1 for value in statuses.values() if value.startswith("stale")),
        statuses=statuses,
        elapsed_s=time.monotonic() - started,
    )


def extras_status(loaded: LoadedExtras) -> str:
    """One status line: sources, pages, sections, skipped/failed counts, retrieval-only note."""
    parts = [f"{loaded.skipped} already approved, skipped"] if loaded.skipped else []
    if loaded.excluded:
        parts.append(f"{loaded.excluded} not customer-safe in sources.csv, excluded")
    if loaded.failed:
        parts.append(f"{loaded.failed} failed")
    if loaded.stale:
        parts.append(f"{loaded.stale} stale (last good copy)")
    extra = f"; {', '.join(parts)}" if parts else ""
    tokens = sum(estimate_tokens(chunk.text) for chunk in loaded.chunks)
    size = f"~{tokens // 1000}k" if tokens >= 1000 else f"~{tokens}"
    return (f"extra sources: {loaded.sources} source(s), {loaded.pages} pages, "
            f"{len(loaded.chunks)} sections ({size} tokens){extra}; "
            "retrieval only, never linked")
