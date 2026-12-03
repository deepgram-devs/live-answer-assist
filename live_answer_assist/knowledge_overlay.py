"""The user's own knowledge (T65): uploaded files and added approved URLs, at user level.

Both live next to the T62 settings file, never in the repo:
``~/Library/Application Support/live-answer-assist/knowledge/`` (env
``LIVE_ANSWER_ASSIST_KNOWLEDGE`` overrides it; cli.py passes the environment in, this module
never reads ``os.environ``).

- ``<root>/<package>/`` holds the uploaded files of one package as Markdown text: an upload
  (PDF, Markdown or plain text) is validated (extension, magic bytes, size, UTF-8), its text
  extracted (PDF through PDFKit, see `quartz_pdf_extractor`) and capped, and written as
  ``<name>.md`` (``<name>.pdf.md`` / ``<name>.txt.md`` for PDF and text). cli.py loads the folder
  with ``engine.notes.load_notes``: the files are internal notes, so every URL in them becomes
  "[internal link]", they show as "internal note: <title>", at most 2 internal chunks per
  search (NoteCappedRetriever) and their chunk keys are never linkable. Knowledge only.
- ``<root>/approved_urls.csv`` is the sources overlay: rows like sources.csv, all
  ``customer_safe=yes``, each URL https on one of `APPROVED_HOSTS` exactly
  (`validate_approved_url`). The allowlist is the repo sources.csv's approved rows plus these
  (`merge_sources`): the overlay can only add, never remove, and never re-approve a page that
  sources.csv marks not customer-safe. Rows are validated again whenever the file is read, so a
  hand-edited file can't add another host.

Changes apply at the next Start (cli.py's knowledge key includes the overlay file and the
upload folder's files). Writes are atomic (temp file + rename), files 0600 in 0700 folders.

`KnowledgeService` is the contract the web display uses (cli.py injects it into the server):
every value from the page is validated here, in Python.
"""

from __future__ import annotations

import asyncio
import contextlib
import csv
import io
import ipaddress
import logging
import os
import re
import tempfile
import threading
import unicodedata
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urljoin, urlsplit

from live_answer_assist.engine.docs_index import DOCS_MAX_PAGE_CHARS, run_in_daemon_thread
from live_answer_assist.engine.knowledge import (
    ACCEPTED_MEDIA_TYPES,
    FETCH_TIMEOUT_S,
    MAX_DOWNLOAD_BYTES,
    FetchResult,
    HttpSession,
    _candidate_urls,
    _media_type,
    _read_capped,
    _visible_text,
)
from live_answer_assist.engine.notes import DEFAULT_MAX_FILE_BYTES
from live_answer_assist.engine.sources import (
    OPTIONAL_COLUMNS,
    REQUIRED_COLUMNS,
    Source,
    SourcesError,
    load_sources,
)
from live_answer_assist.settings_store import DIR_MODE, FILE_MODE, PACKAGE_RE, env_value
from live_answer_assist.settings_store import default_path as settings_path

log = logging.getLogger("live_answer_assist.knowledge_overlay")

ENV_DIR = "LIVE_ANSWER_ASSIST_KNOWLEDGE"
URLS_FILE = "approved_urls.csv"
# Chunk keys of uploaded files: `note:.uploads/<file>` (never a link, see engine/notes.py).
# load_notes skips hidden files and folders, so no --notes-dir path can start with ".": the
# two key spaces never collide.
UPLOAD_KEY_PREFIX = ".uploads/"

# ---------- approved URLs ----------

# The only hosts a URL added from the page may have (exact match, after lowercasing).
APPROVED_HOSTS = frozenset({"deepgram.com", "www.deepgram.com", "developers.deepgram.com"})
DOCS_HOST = "developers.deepgram.com"
MAX_URL_CHARS = 512
MAX_OVERLAY_URLS = 200
MAX_TITLE_CHARS = 120
# Seconds an added page may take to load (fetch_page's own timeout is per request).
ADD_FETCH_DEADLINE_S = 20.0
# Redirects an added page may take; every hop must be https on an approved host.
MAX_REDIRECTS = 5
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
# Path characters allowed in an added URL: letters, digits and - . _ ~ / (no "%", no "@").
_PATH_RE = re.compile(r"^(?:/[A-Za-z0-9._~-]*)*$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f​-‏‪-‮⁠-⁩﻿]")
_H1_RE = re.compile(r"^#\s+(.+?)\s*#*\s*$")


class OverlayError(ValueError):
    """A URL, file or name from the page was refused (the message is for the page)."""


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return False
    return True


def validate_approved_url(raw: Any) -> str:
    """The normalized URL if `raw` is an https URL on an approved host, else OverlayError.

    Rules: ASCII only (no IDN or look-alike characters), no whitespace, control characters,
    backslashes or "%" anywhere (no encoded tricks), scheme https, no user info, no port, host
    exactly one of APPROVED_HOSTS (case-insensitive; no trailing dot, no IP address), a path of
    plain segments only (no "." / ".." segments, no "//"), no query. The fragment is dropped,
    scheme and host are lowercased and a trailing "/" is removed. The result is parsed again
    and must give the same host.
    """
    if not isinstance(raw, str):
        raise OverlayError("enter a URL")
    url = raw.strip()
    if not url:
        raise OverlayError("enter a URL")
    if len(url) > MAX_URL_CHARS:
        raise OverlayError("the URL is too long")
    if not url.isascii() or _CONTROL_RE.search(url) or any(c.isspace() for c in url):
        raise OverlayError("the URL may contain only plain ASCII characters")
    if "\\" in url or "%" in url or "@" in url:
        raise OverlayError("the URL must not contain \\, % or @")
    url = url.split("#", 1)[0]
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise OverlayError("not a valid URL") from None
    if parts.scheme.lower() != "https":
        raise OverlayError("only https:// URLs can be added")
    if parts.username is not None or parts.password is not None or port is not None:
        raise OverlayError("the URL must not have a user name or port")
    netloc = parts.netloc
    if not netloc:
        raise OverlayError("not a valid URL")
    if ":" in netloc:
        raise OverlayError("the URL must not have a user name or port")
    host = netloc.lower()
    if _is_ip(host):
        raise OverlayError("IP addresses can't be added")
    if host not in APPROVED_HOSTS:
        allowed = ", ".join(sorted(APPROVED_HOSTS))
        raise OverlayError(f"only pages on {allowed} can be added")
    if parts.query or "?" in url:
        raise OverlayError("the URL must not have a query (?…)")
    path = parts.path
    if "//" in path:
        raise OverlayError("the URL's path must not contain //")
    if not _PATH_RE.match(path):
        raise OverlayError("the URL's path has characters that aren't allowed")
    if any(segment in (".", "..") for segment in path.split("/")):
        raise OverlayError("the URL's path must not contain . or .. segments")
    path = path.rstrip("/")
    normalized = f"https://{host}{path}"
    check = urlsplit(normalized)
    if check.hostname != host or check.netloc != host or check.path != path:
        raise OverlayError("not a valid URL")
    return normalized


def is_approved_url(url: Any) -> bool:
    """True if `url` is already in the normalized form `validate_approved_url` returns."""
    try:
        return validate_approved_url(url) == url
    except OverlayError:
        return False


def clean_title(raw: Any) -> str:
    """One line of plain text (no control characters), at most MAX_TITLE_CHARS; '' if none."""
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise OverlayError("the title must be text")
    text = " ".join(_CONTROL_RE.sub(" ", unicodedata.normalize("NFC", raw)).split())
    if len(text) > MAX_TITLE_CHARS:
        text = text[: MAX_TITLE_CHARS - 1].rstrip() + "…"
    return text


def title_from_text(text: str) -> str:
    """The first Markdown level-1 heading in the first lines of a page ('' if none)."""
    for line in text.splitlines()[:60]:
        match = _H1_RE.match(line.strip())
        if match:
            return clean_title(re.sub(r"[*_`]", "", match.group(1)))
    return ""


def title_from_url(url: str) -> str:
    """A readable title from the URL's last path segment ('speech-to-text' -> 'Speech to
    text'), or the host for the site root."""
    parts = urlsplit(url)
    segment = parts.path.rstrip("/").rsplit("/", 1)[-1]
    words = re.sub(r"[-_.]+", " ", segment).strip()
    return clean_title(words[:1].upper() + words[1:]) if words else parts.netloc


def is_approved_hop(url: str) -> bool:
    """True if a redirect target is https on exactly one of APPROVED_HOSTS (no user info, no
    port). Looser than `validate_approved_url` on the path: it is only fetched, never stored."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return False
    return (parts.scheme == "https" and port is None and parts.username is None
            and parts.password is None and ":" not in parts.netloc
            and parts.netloc.lower() in APPROVED_HOSTS)


def _fetch_hops(
    session: HttpSession, url: str, *, timeout_s: float, max_bytes: int, max_chars: int,
    max_hops: int,
) -> FetchResult:
    """Fetch one candidate URL, following redirects by hand: every hop must pass
    `is_approved_hop` (an off-host hop or an https -> http downgrade fails the fetch)."""
    current = url
    for _ in range(max_hops + 1):
        if not is_approved_hop(current):
            return FetchResult("", "redirected off the approved https hosts")
        try:
            resp = session.get(current, timeout=timeout_s, headers={"User-Agent": "Mozilla/5.0"},
                               allow_redirects=False, stream=True)
        except Exception as exc:  # network error: the exception type only
            return FetchResult("", type(exc).__name__)
        try:
            status = getattr(resp, "status_code", None)
            if status in _REDIRECT_STATUSES:
                headers = getattr(resp, "headers", None) or {}
                location = headers.get("location") or headers.get("Location")
                if not location:
                    return FetchResult("", f"HTTP {status} without a location")
                current = urljoin(current, str(location))
                continue
            if not getattr(resp, "ok", False):
                return FetchResult("", f"HTTP {status}")
            media_type = _media_type(resp)
            if media_type and media_type not in ACCEPTED_MEDIA_TYPES:
                return FetchResult("", f"unsupported content-type {media_type}")
            raw = _read_capped(resp, max_bytes)
            body = raw.decode(getattr(resp, "encoding", None) or "utf-8", errors="replace")
            text = _visible_text(body, media_type)[:max_chars]
            return FetchResult(text) if text.strip() else FetchResult("", "empty")
        except Exception as exc:
            return FetchResult("", type(exc).__name__)
        finally:
            close = getattr(resp, "close", None)
            if callable(close):
                close()
    return FetchResult("", "too many redirects")


def fetch_approved_page(
    url: str,
    *,
    session: HttpSession | None = None,
    timeout_s: float = FETCH_TIMEOUT_S,
    max_bytes: int = MAX_DOWNLOAD_BYTES,
    max_chars: int = DOCS_MAX_PAGE_CHARS,
    max_hops: int = MAX_REDIRECTS,
) -> FetchResult:
    """Like `engine.knowledge.fetch_page` (`.md` first for docs pages), but redirects are
    followed by hand and every hop must be https on an approved host (see `_fetch_hops`)."""
    if session is None:
        import requests

        session = requests
    reasons: list[str] = []
    for candidate in _candidate_urls(url):
        result = _fetch_hops(session, candidate, timeout_s=timeout_s, max_bytes=max_bytes,
                             max_chars=max_chars, max_hops=max_hops)
        if result.ok:
            return result
        reasons.append(result.reason)
    return FetchResult("", "; ".join(reasons))


_PCT_RE = re.compile(r"%([0-9A-Fa-f]{2})")
_UNRESERVED = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")
_DEFAULT_PORTS = (None, 80, 443)


def _decode_unreserved(path: str) -> str:
    """`%XX` that encodes an unreserved character (letter, digit, - . _ ~) decoded."""
    def decode(match: re.Match[str]) -> str:
        char = chr(int(match.group(1), 16))
        return char if char in _UNRESERVED else match.group(0)

    return _PCT_RE.sub(decode, path)


def _remove_dot_segments(path: str) -> str:
    """`path` with `.` and `..` segments resolved (RFC 3986 section 5.2.4)."""
    out: list[str] = []
    segments = path.split("/")
    for i, segment in enumerate(segments):
        last = i == len(segments) - 1
        if segment == ".":
            if last:
                out.append("")
        elif segment == "..":
            if len(out) > 1:
                out.pop()
            if last:
                out.append("")
        else:
            out.append(segment)
    resolved = "/".join(out)
    return resolved if not path.startswith("/") or resolved.startswith("/") else "/" + resolved


def page_key(url: Any) -> str:
    """A key for "is this the same page?", for matching only (never stored or fetched).

    Leans to matching more: the scheme, user info, a default port (:80/:443), the query and
    fragment are ignored; the host is lowercased without a trailing dot or leading `www.`;
    in the path, `%XX` of unreserved characters is decoded, repeated `/` collapsed, `.` and
    `..` segments resolved, the trailing `/` dropped and case folded; on
    developers.deepgram.com a trailing `.md` (the Markdown copy of a docs page) is dropped.
    Text without a scheme (`deepgram.com/pricing`) is read as `//` + text. A URL that can't be
    parsed (or has no host) is its stripped text.
    """
    if not isinstance(url, str):
        return repr(url)
    text = url.strip()
    if "://" not in text and not text.startswith("//"):
        key = _page_key_of("//" + text)
        return key if key is not None else text
    key = _page_key_of(text)
    return key if key is not None else text


def _page_key_of(text: str) -> str | None:
    """`page_key` of stripped `text`, or None when it can't be parsed or has no host."""
    try:
        parts = urlsplit(text)
        port = parts.port
        host = (parts.hostname or "").rstrip(".")
    except ValueError:
        return None
    if not host:
        return None
    host = host.removeprefix("www.")
    if port not in _DEFAULT_PORTS:
        host = f"{host}:{port}"
    path = re.sub(r"/{2,}", "/", _decode_unreserved(parts.path))
    path = _remove_dot_segments(path).rstrip("/").casefold()
    if host == DOCS_HOST and path.endswith(".md"):
        path = path[:-3].rstrip("/")
    return f"//{host}{path}"


def merge_sources(
    approved: Sequence[Source], overlay: Iterable[Source], unsafe: Iterable[str] = ()
) -> list[Source]:
    """`approved` (repo sources.csv, customer_safe=yes) plus the overlay rows that pass the
    URL check again and are the same page (`page_key`) as neither an approved row nor a row
    marked not customer-safe (any spelling of it: http, www, a port, a query, `.md`...)."""
    known = {page_key(source.url) for source in approved}
    blocked = {page_key(url) for url in unsafe}
    merged = list(approved)
    for source in overlay:
        key = page_key(source.url)
        if not is_approved_url(source.url) or key in known or key in blocked:
            continue
        known.add(key)
        merged.append(source)
    return merged


def _private_dirs(folder: Path, root: Path | None = None) -> None:
    """Create `folder` (and its parents); make it and every folder from `root` down to it
    0700 (mkdir's mode doesn't apply to parents it creates)."""
    folder.mkdir(mode=DIR_MODE, parents=True, exist_ok=True)
    chain = [folder]
    if root is not None and folder != root and root in folder.parents:
        chain += [p for p in folder.parents if p == root or root in p.parents]
    for path in chain:
        with contextlib.suppress(OSError):
            os.chmod(path, DIR_MODE)


def _atomic_write(path: Path, body: bytes, root: Path | None = None) -> None:
    """Write `body` to `path` atomically (temp file in the same folder, then rename), 0600, in
    0700 folders (from `root` down, see `_private_dirs`)."""
    folder = path.parent
    _private_dirs(folder, root)
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            os.fchmod(handle.fileno(), FILE_MODE)
            handle.write(body)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


class UrlOverlay:
    """The sources overlay file (see module docstring). Not thread-safe: callers lock."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def rows(self) -> list[Source]:
        """The overlay's valid rows (customer_safe=yes, approved host, normalized, no
        duplicates, at most MAX_OVERLAY_URLS); a missing file is no rows. Invalid rows are
        dropped with one warning (count only); an unreadable file is a warning and no rows."""
        if not self.path.is_file():
            return []
        try:
            loaded = load_sources(self.path)
        except (SourcesError, OSError, UnicodeDecodeError, csv.Error) as exc:
            log.warning("approved URLs file unreadable (%s); ignored", type(exc).__name__)
            return []
        rows: list[Source] = []
        seen: set[str] = set()
        dropped = 0
        for source in loaded:
            if not is_approved_url(source.url) or source.url in seen:
                dropped += 1
                continue
            if len(rows) >= MAX_OVERLAY_URLS:
                dropped += 1
                continue
            seen.add(source.url)
            rows.append(Source(url=source.url, title=clean_title(source.title) or source.url,
                               type=source.type, notes=clean_title(source.notes),
                               topic=clean_title(source.topic)))
        if dropped:
            log.warning("approved URLs file: %d row(s) ignored (not an approved https host, "
                        "duplicate or over the limit)", dropped)
        return rows

    def save(self, rows: Sequence[Source]) -> None:
        out = io.StringIO()
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow([*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS])
        for row in rows:
            writer.writerow([row.url, row.title, row.type, "yes", row.notes, row.topic])
        _atomic_write(self.path, out.getvalue().encode("utf-8"), self.path.parent)

    def add(self, source: Source) -> None:
        self.save([*self.rows(), source])

    def remove(self, url: str) -> bool:
        rows = self.rows()
        kept = [row for row in rows if row.url != url]
        if len(kept) == len(rows):
            return False
        self.save(kept)
        return True


# ---------- uploaded files ----------

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_FILES = 50
MAX_PDF_PAGES = 300
# Text kept per file: what engine.notes loads per note (larger files would be skipped there).
MAX_TEXT_BYTES = DEFAULT_MAX_FILE_BYTES
MAX_NAME_CHARS = 100
# Upload extension -> kind.
UPLOAD_KINDS = {".pdf": "pdf", ".md": "md", ".markdown": "md", ".txt": "txt"}
PDF_MAGIC = b"%PDF-"
# A text upload starting like one of these is a binary file with a text extension.
_BINARY_MAGIC = (PDF_MAGIC, b"PK\x03\x04", b"\x89PNG", b"GIF8", b"\xff\xd8\xff", b"\x7fELF",
                 b"MZ", b"\xca\xfe\xba\xbe", b"\xcf\xfa\xed\xfe", b"\x1f\x8b", b"BZh",
                 b"7z\xbc\xaf", b"Rar!", b"\xd0\xcf\x11\xe0", b"bplist")
_NAME_CHAR_RE = re.compile(r"[^A-Za-z0-9 ._()+-]+")
_TEXT_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
PDF_UNAVAILABLE = ("PDF upload needs the window extra (PDFKit via pyobjc): "
                   ".venv/bin/pip install -e '.[ui]'. Markdown and text files still work.")


@dataclass(frozen=True)
class PdfText:
    """Text of the first pages of a PDF, and how many pages it has in all."""

    pages: list[str]
    page_count: int


PdfExtractor = Callable[[bytes, int], PdfText]


def quartz_pdf_extractor() -> PdfExtractor | None:
    """A PDF text extractor using macOS PDFKit through pyobjc's Quartz (installed with the
    `ui` extra), or None if it can't be imported (PDF upload is then disabled)."""
    try:
        import objc  # type: ignore[import-not-found]
        from Foundation import NSData  # type: ignore[import-not-found]
        from Quartz import PDFDocument  # type: ignore[import-not-found]
    except Exception:  # ImportError, or a broken pyobjc install
        return None

    def extract(data: bytes, max_pages: int) -> PdfText:
        with objc.autorelease_pool():
            document = PDFDocument.alloc().initWithData_(
                NSData.dataWithBytes_length_(data, len(data)))
            if document is None:
                raise OverlayError("the PDF can't be read")
            if document.isLocked():
                raise OverlayError("the PDF is password-protected")
            count = int(document.pageCount())
            pages: list[str] = []
            for i in range(min(count, max_pages)):
                page = document.pageAtIndex_(i)
                text = page.string() if page is not None else None
                if text:
                    pages.append(str(text))
            return PdfText(pages=pages, page_count=count)

    return extract


def upload_kind(name: str) -> str:
    """'pdf', 'md' or 'txt' from a file name's extension, else OverlayError."""
    kind = UPLOAD_KINDS.get(os.path.splitext(name)[1].lower())
    if kind is None:
        raise OverlayError("only PDF, Markdown (.md) or text (.txt) files can be added")
    return kind


def stored_name(raw: Any) -> str:
    """The file name an upload is stored under (see module docstring), or OverlayError.

    A name with a path separator, a control character or a leading "." is refused (no
    traversal, no hidden files); other unusual characters become "_".
    """
    if not isinstance(raw, str) or not raw.strip():
        raise OverlayError("the file has no name")
    if len(raw) > 255:
        raise OverlayError("the file name is too long")
    name = unicodedata.normalize("NFC", raw).strip()
    if "/" in name or "\\" in name or _CONTROL_RE.search(name) or ":" in name:
        raise OverlayError("the file name must not contain a path")
    if name.startswith(".") or name in (".", ".."):
        raise OverlayError("the file name must not start with '.'")
    kind = upload_kind(name)
    stem = os.path.splitext(name)[0]
    stem = _NAME_CHAR_RE.sub("_", stem).strip(" ._")[:MAX_NAME_CHARS].strip(" ._")
    if not stem:
        raise OverlayError("the file name has no usable characters")
    return f"{stem}.md" if kind == "md" else f"{stem}.{kind}.md"


def display_name(stored: str) -> str:
    """The name shown for a stored file ('guide.pdf.md' -> 'guide.pdf', 'notes.md' as is)."""
    for kind in ("pdf", "txt"):
        if stored.endswith(f".{kind}.md"):
            return stored[:-3]
    return stored


def _cap_text(text: str, max_bytes: int) -> tuple[str, bool]:
    """`text` cut to at most `max_bytes` of UTF-8 (on a character boundary), and whether cut."""
    data = text.encode("utf-8")
    if len(data) <= max_bytes:
        return text, False
    return data[:max_bytes].decode("utf-8", errors="ignore"), True


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return _TEXT_CONTROL_RE.sub("", text)


@dataclass(frozen=True)
class UploadText:
    """An upload's extracted text and what was cut."""

    text: str
    truncated: bool = False
    pages_cut: int = 0


def extract_upload(name: str, data: bytes, pdf: PdfExtractor | None) -> UploadText:
    """Validate an upload (kind from `name`, magic bytes, size, UTF-8) and extract its text,
    capped at MAX_TEXT_BYTES (PDF: the first MAX_PDF_PAGES pages). OverlayError if refused."""
    kind = upload_kind(name)
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise OverlayError("the file is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise OverlayError(f"the file is over {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    data = bytes(data)
    pages_cut = 0
    if kind == "pdf":
        if not data.startswith(PDF_MAGIC):
            raise OverlayError("the file is not a PDF (its content doesn't match .pdf)")
        if pdf is None:
            raise OverlayError(PDF_UNAVAILABLE)
        try:
            result = pdf(data, MAX_PDF_PAGES)
        except OverlayError:
            raise
        except Exception as exc:
            raise OverlayError(f"the PDF can't be read ({type(exc).__name__})") from None
        pages_cut = max(0, result.page_count - MAX_PDF_PAGES)
        text = "\n\n".join(page.strip() for page in result.pages[:MAX_PDF_PAGES])
    else:
        if data.startswith(_BINARY_MAGIC) or b"\x00" in data:
            raise OverlayError("the file is not text (it looks like a binary file)")
        try:
            text = data.removeprefix(b"\xef\xbb\xbf").decode("utf-8")
        except UnicodeDecodeError:
            raise OverlayError("the file is not UTF-8 text") from None
    text = _clean_text(text)
    if not text.strip():
        raise OverlayError("no text found in the file" + (
            " (a scanned PDF has only images)" if kind == "pdf" else ""))
    text, truncated = _cap_text(text, MAX_TEXT_BYTES)
    return UploadText(text=text, truncated=truncated, pages_cut=pages_cut)


# Seconds text extraction (PDFKit) may take per upload before the upload fails.
EXTRACT_DEADLINE_S = 30.0


class Overruns:
    """Counts work still running after its deadline (thread-safe)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._count = 0

    def add(self, delta: int) -> None:
        with self._lock:
            self._count += delta

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._count > 0


def _with_deadline(
    func: Callable[[], Any], deadline_s: float, message: str, overruns: Overruns | None = None
) -> Any:
    """`func()` in a daemon thread; OverlayError(message) if it takes over `deadline_s` (the
    thread is abandoned, its result dropped, and counted in `overruns` until it ends). Its
    own exception is raised again."""
    box: dict[str, Any] = {}
    done = threading.Event()
    state = threading.Lock()
    late = [False]

    def run() -> None:
        try:
            box["value"] = func()
        except BaseException as exc:
            box["error"] = exc
        finally:
            with state:
                done.set()
                if late[0] and overruns is not None:
                    overruns.add(-1)

    threading.Thread(target=run, name="upload-extract", daemon=True).start()
    if not done.wait(deadline_s):
        with state:
            if not done.is_set():  # it may have finished just now
                late[0] = True
                if overruns is not None:
                    overruns.add(1)
                raise OverlayError(message)
    if "error" in box:
        raise box["error"]
    return box["value"]


STILL_READING = "a previous file is still being read; try again in a minute"


@dataclass(frozen=True)
class StoredFile:
    name: str  # stored file name (the id the page sends back to remove it)
    shown: str  # display name
    kind: str
    size: int


class UploadStore:
    """One package's uploaded files (see module docstring). Not thread-safe: callers lock."""

    def __init__(self, folder: Path, root: Path | None = None) -> None:
        self.folder = Path(folder)
        self.root = Path(root) if root is not None else None  # made 0700 too

    def files(self) -> list[StoredFile]:
        """Stored files, sorted (top level only; no hidden files or symlinks)."""
        if not self.folder.is_dir():
            return []
        found: list[StoredFile] = []
        try:
            entries = sorted(os.scandir(self.folder), key=lambda e: e.name)
        except OSError:
            return []
        for entry in entries:
            if entry.name.startswith(".") or not entry.name.endswith(".md"):
                continue
            try:
                if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                    continue
                size = entry.stat(follow_symlinks=False).st_size
            except OSError:
                continue
            shown = display_name(entry.name)
            kind = shown.rsplit(".", 1)[-1] if shown != entry.name else "md"
            found.append(StoredFile(entry.name, shown, kind, size))
        return found

    def add(self, raw_name: Any, data: bytes, pdf: PdfExtractor | None) -> tuple[str, UploadText]:
        """Validate, extract and store one upload; (stored name, text info). A file with the
        same stored name is replaced."""
        name = stored_name(raw_name)
        self.check_room(name)
        extracted = extract_upload(raw_name.strip(), data, pdf)
        self.write(name, extracted)
        return name, extracted

    def check_room(self, name: str) -> None:
        """OverlayError if `name` is new and the package already has MAX_FILES files."""
        names = {f.name for f in self.files()}
        if name not in names and len(names) >= MAX_FILES:
            raise OverlayError(f"at most {MAX_FILES} files per package; remove one first")

    def write(self, name: str, extracted: UploadText) -> None:
        """Store extracted text under a `stored_name` result (replacing a file of that name)."""
        path = self.folder / name
        if path.parent != self.folder or path.is_symlink():
            raise OverlayError("the file name must not contain a path")
        _atomic_write(path, extracted.text.encode("utf-8"), self.root)

    def remove(self, name: Any) -> bool:
        """Remove a stored file by its exact stored name (must be listed); False if unknown."""
        if not isinstance(name, str):
            return False
        if name not in {f.name for f in self.files()}:
            return False
        try:
            (self.folder / name).unlink()
        except FileNotFoundError:
            return False
        return True


# ---------- paths ----------


def knowledge_root(environ: Mapping[str, str], app_dir: Path | None = None) -> Path:
    """$LIVE_ANSWER_ASSIST_KNOWLEDGE (or its old name) if set, else `knowledge/` next to the
    settings file (`app_dir`: the user folder to use, see settings_store.default_path)."""
    override = env_value(environ, ENV_DIR)
    if override:
        return Path(override).expanduser()
    return settings_path(environ, app_dir).parent / "knowledge"


def urls_path(root: Path) -> Path:
    return Path(root) / URLS_FILE


def uploads_path(root: Path, package: str) -> Path:
    """`<root>/<package>/` (OverlayError for a name that isn't a package name)."""
    if not isinstance(package, str) or not PACKAGE_RE.match(package):
        raise OverlayError("no valid package selected")
    return Path(root) / package


# ---------- the page's contract ----------


class FaqSyncBackend(Protocol):
    """The FAQ sync block (notion_faq.FaqSyncService): `snapshot` may block, `sync` runs on
    the loop thread and returns "" when started, else a reason."""

    def snapshot(self) -> dict[str, Any]: ...

    def sync(self) -> str: ...


class KnowledgeService:
    """What the web display's Knowledge section uses (cli.py injects it into the server).

    Blocking methods (`snapshot`, `add_file`, `remove_file`, `remove_url`) run in a worker
    thread; `add_url` is a coroutine (fetches the page in a daemon thread, with a deadline);
    `refresh_docs` runs on the loop thread and returns "" when accepted, else a reason.
    `package()` names the package the next Start uses, `docs_status()` returns the docs
    status dict, `known_urls()` returns (approved, not customer-safe) URL sets of the repo
    sources.csv, `fetch(url)` loads a page, `write_page(url, text)` (optional) keeps a fetched
    docs page in the docs cache, and `pdf_loader()` returns the PDF extractor or None (called
    once, lazily). `faq` (optional, T66) is the "Sync FAQ now" block (notion_faq's
    FaqSyncService): its view is the snapshot's "faq" entry and `sync_faq` starts it.
    """

    def __init__(
        self,
        root: Path,
        *,
        package: Callable[[], str],
        docs_status: Callable[[], dict[str, Any]] = dict,
        refresh: Callable[[], str] | None = None,
        known_urls: Callable[[], tuple[set[str], set[str]]] = lambda: (set(), set()),
        fetch: Callable[[str], FetchResult] | None = None,
        write_page: Callable[[str, str], None] | None = None,
        pdf_loader: Callable[[], PdfExtractor | None] = quartz_pdf_extractor,
        fetch_deadline_s: float = ADD_FETCH_DEADLINE_S,
        extract_deadline_s: float = EXTRACT_DEADLINE_S,
        faq: FaqSyncBackend | None = None,
    ) -> None:
        self.root = Path(root)
        self._faq = faq
        self._package = package
        self._docs_status = docs_status
        self._refresh = refresh
        self._known_urls = known_urls
        self._fetch = fetch or fetch_approved_page
        self._write_page = write_page
        self._pdf_loader = pdf_loader
        self._pdf: PdfExtractor | None = None
        self._pdf_loaded = False
        self.fetch_deadline_s = fetch_deadline_s
        self.extract_deadline_s = extract_deadline_s
        self._lock = threading.Lock()  # file and overlay changes, one at a time
        self._pdf_lock = threading.Lock()  # loading the extractor (may import Quartz)
        # Extractions still running after their deadline: no new PDF until they end.
        self.overruns = Overruns()
        self.urls = UrlOverlay(urls_path(self.root))
        # Called on the loop thread when the docs status changes (cli.py sets it to the
        # server's knowledge broadcast).
        self.on_change: Callable[[], None] | None = None

    # ---------- helpers ----------

    def pdf_extractor(self) -> PdfExtractor | None:
        """The PDF extractor (None if unavailable), loaded on first use. Blocking: it may
        import Quartz, so call it from a worker thread (see `preload`)."""
        if not self._pdf_loaded:
            with self._pdf_lock:
                if not self._pdf_loaded:
                    try:
                        self._pdf = self._pdf_loader()
                    except Exception:
                        self._pdf = None
                    self._pdf_loaded = True
        return self._pdf

    def preload(self) -> None:
        """Load the PDF extractor in a daemon thread now (app start), so nothing on the event
        loop ever imports Quartz."""
        threading.Thread(target=self.pdf_extractor, name="pdf-preload", daemon=True).start()

    def uploads(self) -> UploadStore:
        return UploadStore(uploads_path(self.root, self._package()), root=self.root)

    def changed(self) -> None:
        if self.on_change is not None:
            self.on_change()

    # ---------- page contract ----------

    def snapshot(self) -> dict[str, Any]:
        """The Knowledge section's view (blocking: reads the folder and docs cache)."""
        try:
            package = self._package()
            store = UploadStore(uploads_path(self.root, package), root=self.root)
            files = [{"name": f.name, "shown": f.shown, "kind": f.kind, "bytes": f.size}
                     for f in store.files()]
            error = ""
        except Exception as exc:  # e.g. disagreeing --package/--profile flags
            package, files = "", []
            error = str(exc)[:200] if isinstance(exc, ValueError) else type(exc).__name__
        try:
            docs = dict(self._docs_status())
        except Exception as exc:
            docs = {"error": type(exc).__name__}
        with self._lock:
            rows = self.urls.rows()
        pdf = self.pdf_extractor() is not None
        faq: dict[str, Any] = {"available": False}
        if self._faq is not None:
            try:
                faq = dict(self._faq.snapshot())
            except Exception as exc:
                faq = {"available": False, "error": type(exc).__name__}
        return {
            "faq": faq,
            "package": package,
            "package_error": error,
            "docs": docs,
            "files": files,
            "urls": [{"url": r.url, "title": r.title} for r in rows],
            "pdf_available": pdf,
            "pdf_message": "" if pdf else PDF_UNAVAILABLE,
            "limits": {"max_upload_bytes": MAX_UPLOAD_BYTES, "max_files": MAX_FILES,
                       "max_urls": MAX_OVERLAY_URLS, "max_pdf_pages": MAX_PDF_PAGES,
                       "hosts": sorted(APPROVED_HOSTS)},
            "folder": str(self.root),
        }

    def check_upload(self, name: Any, size: Any) -> None:
        """Before receiving an upload: name, kind and size are acceptable (else OverlayError)."""
        stored = stored_name(name)
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise OverlayError("the file is empty")
        if size > MAX_UPLOAD_BYTES:
            raise OverlayError(f"the file is over {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
        # Never loads the extractor here (this runs on the loop thread): before `preload` has
        # finished, a PDF is accepted for transfer and `add_file` decides.
        if stored.endswith(".pdf.md") and self._pdf_loaded and self._pdf is None:
            raise OverlayError(PDF_UNAVAILABLE)
        if stored.endswith(".pdf.md") and self.overruns.busy:
            raise OverlayError(STILL_READING)

    def add_file(self, name: Any, data: bytes) -> str:
        """Store an upload (blocking, after the whole file arrived); a short notice for the
        page. The package folder is resolved once, when this starts: a package switch while
        the file is being read still writes to that package. A PDF is refused while an
        earlier extraction is still running past its deadline (`overruns`)."""
        store = self.uploads()
        stored = stored_name(name)
        with self._lock:
            store.check_room(stored)
        if stored.endswith(".pdf.md") and self.overruns.busy:
            raise OverlayError(STILL_READING)
        pdf = self.pdf_extractor()
        # Outside the lock and with a deadline: a slow or stuck PDF never blocks other changes.
        extracted: UploadText = _with_deadline(
            lambda: extract_upload(name.strip(), data, pdf), self.extract_deadline_s,
            "reading the file took too long; nothing added", self.overruns)
        with self._lock:
            store.check_room(stored)
            store.write(stored, extracted)
        notes = []
        if extracted.pages_cut:
            notes.append(f"only the first {MAX_PDF_PAGES} pages were kept")
        if extracted.truncated:
            notes.append(f"text cut at {MAX_TEXT_BYTES // 1000} KB")
        extra = f" ({'; '.join(notes)})" if notes else ""
        return f"added {display_name(stored)}{extra}; used from the next Start"

    def remove_file(self, name: Any) -> str:
        store = self.uploads()
        with self._lock:
            removed = store.remove(name)
        if not removed:
            raise OverlayError("that file is not in the list")
        return f"removed {display_name(name)}; applies at the next Start"

    async def add_url(self, url: Any, title: Any = None) -> str:
        """Validate, fetch and add an approved URL (see module docstring); a short notice."""
        normalized = validate_approved_url(url)
        wanted_title = clean_title(title)
        approved, unsafe = await asyncio.to_thread(self._known_urls)
        key = page_key(normalized)  # same page in any spelling (see page_key)
        if key in {page_key(u) for u in unsafe}:
            raise OverlayError("sources.csv marks this page as not customer-safe; "
                               "it can't be added here")
        if key in {page_key(u) for u in approved}:
            return "already approved (in sources.csv)"
        rows = await asyncio.to_thread(self._rows)
        if any(page_key(row.url) == key for row in rows):
            return "already added"
        if len(rows) >= MAX_OVERLAY_URLS:
            raise OverlayError(f"at most {MAX_OVERLAY_URLS} added URLs; remove one first")
        fetched = await self._fetch_with_deadline(normalized)
        page_title = (wanted_title or title_from_text(fetched.text)
                      or title_from_url(normalized))
        source = Source(url=normalized, title=page_title,
                        type="docs" if urlsplit(normalized).hostname == DOCS_HOST else "page")
        await asyncio.to_thread(self._add_row, source, fetched.text)
        return f"added {page_title}; linkable from the next Start"

    def remove_url(self, url: Any) -> str:
        if not isinstance(url, str):
            raise OverlayError("that URL is not in the list")
        with self._lock:
            removed = self.urls.remove(url)
        if not removed:
            raise OverlayError("that URL is not in the list")
        return "removed; applies at the next Start"

    def refresh_docs(self) -> str:
        if self._refresh is None:
            return "docs refresh is not available here"
        return self._refresh()

    def sync_faq(self) -> str:
        """Start "Sync FAQ now" (loop thread): "" when started, else why not."""
        if self._faq is None:
            return "FAQ sync is not available here"
        return self._faq.sync()

    # ---------- internals ----------

    def _rows(self) -> list[Source]:
        with self._lock:
            return self.urls.rows()

    def _add_row(self, source: Source, text: str) -> None:
        with self._lock:
            rows = self.urls.rows()
            if any(row.url == source.url for row in rows):
                return
            if len(rows) >= MAX_OVERLAY_URLS:
                raise OverlayError(f"at most {MAX_OVERLAY_URLS} added URLs; remove one first")
            self.urls.save([*rows, source])
        if self._write_page is not None and source.type == "docs":
            try:
                self._write_page(source.url, text)
            except Exception as exc:  # only a cache: the next Start fetches it again
                log.warning("could not cache an added page (%s)", type(exc).__name__)

    async def _fetch_with_deadline(self, url: str) -> FetchResult:
        future: Awaitable[FetchResult] = run_in_daemon_thread(self._fetch, url)
        try:
            fetched = await asyncio.wait_for(future, self.fetch_deadline_s)
        except asyncio.TimeoutError:
            raise OverlayError("the page did not load in time; nothing added") from None
        except Exception as exc:
            raise OverlayError(f"could not fetch the page ({type(exc).__name__}); "
                               "nothing added") from None
        if not isinstance(fetched, FetchResult) or not fetched.ok:
            reason = getattr(fetched, "reason", "") or "no text"
            raise OverlayError(f"could not fetch the page ({reason[:80]}); nothing added")
        return fetched
