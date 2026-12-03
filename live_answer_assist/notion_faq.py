"""In-app FAQ sync from Notion (T66): Home → Knowledge → "Sync FAQ now".

The app reads the package's FAQ database with the user's own **read-only** Notion integration
token (``NOTION_TOKEN``: environment first, then the macOS Keychain, read at sync time) through
Notion's public REST API (``requests``; Notion-Version 2025-09-03, where a database holds one or
more *data sources* and rows are queried with ``POST /v1/data_sources/{id}/query``). The data
source id is internal and supplied locally: the package's gitignored ``data/faq_sync.toml``,
else its ``[faq_sync] notion_data_source`` (package.toml; empty in the shipped packages). With
no id the button is disabled with a one-line hint saying where to put it (``SyncTarget.missing``)
and faq.json is left as it is. The id is never logged.

Columns: only `faq_build.ALLOWED_COLUMNS` (Question, Current answer, Sources, Answer status,
Topic, Segment, Last verified, Time-sensitive), each only with its expected Notion type
(`COLUMN_TYPES`): an allowed name holding another type (formula, rollup, people, relation,
files...) is treated as missing, so e.g. a formula echoing account names is never read. In rich
text, mentions contribute text only for dates; page/user/database/link mentions become
"[mention]". The query asks Notion for the allowed property ids only (``filter_properties``),
and every page's properties are reduced to them right after the response is parsed, before
anything is kept, logged or built: Accounts and per-account rollups are never read into files,
logs or messages. Raw rows stay in memory; `faq_build` then applies the same
rules as ``scripts/build_package.py`` (Verified only, URL neutralization, doc hints, redact terms,
version, refuse empty, atomic 0600 write). The new faq.json applies at the next Start (cli.py's
knowledge key stamps the file).

The token is only ever put in the Authorization header. It is never logged, shown, sent to the
page or put in an error: every error here is our own short wording (HTTP status and Notion's
error code at most, never Notion's message or any row content), raised without the underlying
exception.

Imports nothing from the engine's call path, capture or display (cli.py wires it).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote, unquote

import requests

from live_answer_assist.engine.docs_index import run_in_daemon_thread
from live_answer_assist.faq_build import (
    ALLOWED_COLUMNS,
    REDACT_FILE,
    BuildError,
    build_rows,
    column_key,
    load_redact_terms,
    make_faq,
    validate_faq,
    write_atomic,
)
from live_answer_assist.packages import STALE_AFTER, format_age, read_faq

log = logging.getLogger("live_answer_assist.notion_faq")

TOKEN_NAME = "NOTION_TOKEN"
NOTION_API = "https://api.notion.com/v1"
NOTION_VERSION = "2025-09-03"
# Columns a row can't do without (the rest are optional).
REQUIRED_COLUMNS = ("question", "current_answer", "answer_status")
PAGE_SIZE = 100
MAX_ROWS = 2000  # the FAQ is a few hundred rows; more means the wrong database
MAX_TEXT_ITEMS = 25  # Notion caps rich text in query results; longer values are fetched again
MAX_PROPERTY_PAGES = 20
REQUEST_TIMEOUT = (5.0, 30.0)  # (connect, read) seconds per request
MAX_RETRIES = 3  # per request, for 429 and 5xx
MAX_RETRY_WAIT_S = 30.0
SYNC_DEADLINE_S = 180.0  # the whole sync
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
NO_TOKEN = "add a Notion token in Settings → Keys"
NO_NOTION_FAQ = "this package has no Notion FAQ"
STOPPED = "FAQ sync stopped; kept the existing FAQ"
BAD_TOKEN = ("the Notion token can't be sent (stray characters?): check the Notion token in "
             "Settings → Keys")
# The Notion property types accepted per allowed column; any other type = column missing.
COLUMN_TYPES: dict[str, frozenset[str]] = {
    "question": frozenset({"title"}),
    "current_answer": frozenset({"rich_text"}),
    "sources": frozenset({"rich_text", "url"}),
    "answer_status": frozenset({"status", "select"}),
    "topic": frozenset({"select", "multi_select"}),
    "segment": frozenset({"select", "multi_select"}),
    "last_verified": frozenset({"date"}),
    "time_sensitive": frozenset({"checkbox", "select"}),
}
MENTION = "[mention]"
_TOKEN_RE = re.compile(r"^[\x21-\x7e]+$")  # printable ASCII, no spaces: header-safe
_CODE_RE = re.compile(r"^[a-z_]{1,40}$")


class NotionError(RuntimeError):
    """Notion can't be read; the message is our own short wording (never a token or row text)."""

    def __init__(self, message: str, status: int = 0, code: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.code = code


class SyncError(RuntimeError):
    """The sync produced nothing usable or could not write; the last good file is kept."""


class Session(Protocol):
    """The subset of `requests.Session` used here (tests inject a fake)."""

    def request(self, method: str, url: str, **kwargs: Any) -> Any: ...

    def close(self) -> None: ...


# ---------- Notion REST client ----------

def _code(response: Any) -> str:
    """Notion's error code (e.g. "unauthorized") if it looks like one; never its message."""
    try:
        body = response.json()
    except Exception:
        return ""
    code = body.get("code") if isinstance(body, dict) else None
    return code if isinstance(code, str) and _CODE_RE.match(code) else ""


def describe(status: int, code: str) -> str:
    """A short, safe error line for an HTTP failure."""
    detail = f"HTTP {status}" + (f", {code}" if code else "")
    if status == 401:
        return f"Notion rejected the token ({detail}): check the Notion token in Settings → Keys"
    if status == 403:
        return (f"the Notion integration may not read this database ({detail}): share the "
                "database with the integration")
    if status == 404:
        return (f"Notion FAQ not found ({detail}): share the database with the integration and "
                "check the Notion FAQ id in the package's data/faq_sync.toml")
    if status == 429:
        return f"Notion is rate limiting requests ({detail}); try again in a minute"
    if status >= 500:
        return f"Notion is unavailable ({detail}); try again later"
    return f"Notion refused the request ({detail})"


def _retry_after(response: Any, attempt: int) -> float:
    """Seconds to wait before retrying: Retry-After if given (capped), else 1, 2, 4 ..."""
    headers = getattr(response, "headers", None) or {}
    try:
        wait = float(headers.get("Retry-After", ""))
    except (TypeError, ValueError):
        wait = float(2 ** attempt)
    return min(max(wait, 0.0), MAX_RETRY_WAIT_S)


class NotionClient:
    """Minimal Notion API client: GET/POST with retries on 429/5xx (bounded) and a deadline."""

    def __init__(
        self,
        token: str,
        session: Session,
        *,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        deadline_s: float = SYNC_DEADLINE_S,
    ) -> None:
        self._headers = {"Authorization": f"Bearer {token}", "Notion-Version": NOTION_VERSION,
                         "Content-Type": "application/json"}
        self._session = session
        self._sleep = sleep
        self._clock = clock
        self._deadline = clock() + deadline_s

    def request(self, method: str, path: str, *, params: Any = None,
                body: Any = None) -> dict[str, Any]:
        """The JSON object Notion returned; NotionError on any failure (after retries)."""
        for attempt in range(MAX_RETRIES + 1):
            if self._clock() > self._deadline:
                raise NotionError("the Notion sync took too long; nothing changed")
            try:
                response = self._session.request(
                    method, f"{NOTION_API}{path}", headers=self._headers, params=params,
                    json=body, timeout=REQUEST_TIMEOUT)
            except requests.Timeout:
                raise NotionError("Notion did not answer in time; try again later") from None
            except (requests.exceptions.InvalidHeader, UnicodeError):  # token not a header
                raise NotionError(BAD_TOKEN) from None
            except requests.RequestException as exc:
                raise NotionError(f"could not reach Notion ({type(exc).__name__})") from None
            status = int(getattr(response, "status_code", 0) or 0)
            if status == 200:
                try:
                    data = response.json()
                except Exception:
                    data = None
                if not isinstance(data, dict):
                    raise NotionError("Notion sent an unreadable answer", status)
                return data
            if status in RETRY_STATUSES and attempt < MAX_RETRIES:
                wait = _retry_after(response, attempt)
                if self._clock() + wait > self._deadline:
                    code = _code(response)
                    raise NotionError(describe(status, code), status, code)
                self._sleep(wait)
                continue
            code = _code(response)
            raise NotionError(describe(status, code), status, code)
        raise NotionError("Notion did not answer; try again later")  # pragma: no cover


# ---------- reading the FAQ data source ----------

@dataclass(frozen=True)
class Schema:
    """The data source to query and its allowed properties: Notion name -> (column, id)."""

    data_source_id: str
    properties: dict[str, tuple[str, str]]


def _allowed_columns(properties: Any) -> set[str]:
    """The allowed columns the data source names (whatever their type)."""
    if not isinstance(properties, dict):
        return set()
    return {column_key(name) for name in properties} & set(ALLOWED_COLUMNS)


def allowed_properties(properties: Any) -> dict[str, tuple[str, str]]:
    """Notion property name -> (faq_build column, property id): allowed columns of their
    expected type only (any other type is treated as missing and never requested)."""
    allowed: dict[str, tuple[str, str]] = {}
    seen: set[str] = set()
    if not isinstance(properties, dict):
        return allowed
    for name, prop in properties.items():
        column = column_key(name)
        if column not in ALLOWED_COLUMNS or column in seen or not isinstance(prop, dict):
            continue
        kind = prop.get("type")
        if kind not in COLUMN_TYPES[column]:
            shown = kind if isinstance(kind, str) and _CODE_RE.match(kind) else "unknown"
            log.warning("Notion column %s has type %s; treated as missing", column, shown)
            continue
        prop_id = prop.get("id")
        if isinstance(prop_id, str) and prop_id:
            allowed[str(name)] = (column, prop_id)
            seen.add(column)
    return allowed


def _pick_data_source(database: dict[str, Any]) -> str:
    """The one data source of a database (or the one called "Questions"), else NotionError."""
    sources = [s for s in database.get("data_sources") or [] if isinstance(s, dict)
               and isinstance(s.get("id"), str)]
    if len(sources) > 1:
        sources = [s for s in sources if str(s.get("name", "")).strip().lower() == "questions"]
    if len(sources) != 1:
        raise NotionError("the Notion id names a database without one clear data source: put "
                          "the Questions data source id in the package's data/faq_sync.toml")
    return sources[0]["id"]


def read_schema(client: NotionClient, source_id: str) -> Schema:
    """The data source's allowed properties. If Notion doesn't know the id as a data source
    (404 / 400), it is tried as a database id whose single data source is used."""
    try:
        data = client.request("GET", f"/data_sources/{source_id}")
    except NotionError as exc:
        if exc.status not in (400, 404):
            raise
        try:
            database = client.request("GET", f"/databases/{source_id}")
        except NotionError:
            if exc.status == 400:
                code = f", {exc.code}" if exc.code else ""
                raise NotionError(f"Notion rejected the data-source API (HTTP 400{code}); this "
                                  f"app needs Notion-Version {NOTION_VERSION}",
                                  exc.status, exc.code) from None
            raise exc from None
        source_id = _pick_data_source(database)
        data = client.request("GET", f"/data_sources/{source_id}")
    schema = Schema(source_id, allowed_properties(data.get("properties")))
    have = _allowed_columns(data.get("properties"))
    missing = [c for c in REQUIRED_COLUMNS if c not in have]
    if missing:
        names = ", ".join(c.replace("_", " ") for c in missing)
        raise NotionError(f"the Notion database has no column(s): {names}")
    return schema


def _item_text(item: dict[str, Any]) -> str:
    """One rich text item's text: text and equations as is, date mentions as their text,
    any other mention (page, user, database, link...) as "[mention]", anything else ""."""
    kind = item.get("type")
    if kind in ("text", "equation"):
        return str(item.get("plain_text") or "")
    if kind == "mention":
        mention = item.get("mention")
        if isinstance(mention, dict) and mention.get("type") == "date":
            return str(item.get("plain_text") or "")
        return MENTION
    return ""


def _text(items: Any, with_links: bool) -> str:
    """Plain text of a rich text array; with_links adds link targets (of text items only) not
    already in it."""
    if not isinstance(items, list):
        return ""
    parts: list[str] = []
    links: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        parts.append(_item_text(item))
        href = item.get("href")
        if with_links and item.get("type") == "text" and isinstance(href, str) and href:
            links.append(href)
    text = "".join(parts)
    extra = [link for link in dict.fromkeys(links) if link not in text]
    return " ".join([text, *extra]).strip() if extra else text


def property_value(prop: Any, column: str) -> Any:
    """A Notion property value as the plain value faq_build expects; None if the property
    isn't of the column's expected type (`COLUMN_TYPES`): the column is then missing."""
    if not isinstance(prop, dict):
        return None
    kind = prop.get("type")
    if column not in COLUMN_TYPES or kind not in COLUMN_TYPES[column]:
        return None
    value = prop.get(kind)
    if kind in ("title", "rich_text"):
        return _text(value, with_links=column == "sources")
    if kind in ("select", "status"):
        return str(value.get("name") or "") if isinstance(value, dict) else ""
    if kind == "multi_select":
        return ", ".join(str(v.get("name") or "") for v in value or [] if isinstance(v, dict))
    if kind == "date":
        return str(value.get("start") or "") if isinstance(value, dict) else ""
    if kind == "checkbox":
        return bool(value)
    if kind == "url":
        return str(value or "")
    return None  # pragma: no cover  (every type in COLUMN_TYPES is handled above)


def _full_text(client: NotionClient, page_id: str, prop_id: str, column: str) -> str:
    """All rich text items of a long property (paginated property-item endpoint)."""
    items: list[Any] = []
    cursor: str | None = None
    for _ in range(MAX_PROPERTY_PAGES):
        params: dict[str, Any] = {"page_size": PAGE_SIZE}
        if cursor:
            params["start_cursor"] = cursor
        path = f"/pages/{page_id}/properties/{quote(unquote(prop_id), safe='')}"
        data = client.request("GET", path, params=params)
        for result in data.get("results") or []:
            if isinstance(result, dict):
                kind = result.get("type")
                items.append(result.get(kind) if isinstance(kind, str) else None)
        cursor = data.get("next_cursor")
        if not data.get("has_more") or not isinstance(cursor, str):
            break
    return _text(items, with_links=column == "sources")


def page_row(client: NotionClient, page: Any, schema: Schema) -> dict[str, Any] | None:
    """One page reduced to the allowed columns (every other property is never read)."""
    if not isinstance(page, dict) or page.get("object") != "page":
        return None
    props = page.get("properties")
    if not isinstance(props, dict):
        return None
    row: dict[str, Any] = {}
    for name, (column, prop_id) in schema.properties.items():
        prop = props.get(name)
        if not isinstance(prop, dict) or prop.get("type") not in COLUMN_TYPES[column]:
            continue  # absent, or another type than expected: the column is missing
        value = prop.get(prop["type"])
        if (prop["type"] in ("title", "rich_text") and isinstance(value, list)
                and len(value) >= MAX_TEXT_ITEMS and isinstance(page.get("id"), str)):
            row[column] = _full_text(client, page["id"], prop_id, column)
        else:
            plain = property_value(prop, column)
            if plain is not None:
                row[column] = plain
    return row


def fetch_rows(client: NotionClient, source_id: str) -> list[dict[str, Any]]:
    """Every row of the FAQ data source, allowed columns only (in memory; never written)."""
    schema = read_schema(client, source_id)
    typed = {column for column, _ in schema.properties.values()}
    if any(column not in typed for column in REQUIRED_COLUMNS):
        return []  # a required column of another type: no row could be used, read none
    ids = [unquote(prop_id) for _, prop_id in schema.properties.values()]
    params: dict[str, Any] | None = {"filter_properties": ids}
    rows: list[dict[str, Any]] = []
    cursor: str | None = None
    for _ in range(MAX_ROWS // PAGE_SIZE + 1):
        body: dict[str, Any] = {"page_size": PAGE_SIZE,
                                "sorts": [{"timestamp": "created_time",
                                           "direction": "ascending"}]}
        if cursor:
            body["start_cursor"] = cursor
        path = f"/data_sources/{schema.data_source_id}/query"
        try:
            data = client.request("POST", path, params=params, body=body)
        except NotionError as exc:
            if params is None or exc.status != 400 or exc.code != "validation_error" or rows:
                raise
            # Any validation_error on the first query (filter_properties or otherwise): ask
            # for all properties and drop the rest right here, as each page is parsed.
            log.warning("Notion refused the query (validation_error); retrying without "
                        "filter_properties, other columns are dropped locally")
            params = None
            data = client.request("POST", path, params=params, body=body)
        for page in data.get("results") or []:
            row = page_row(client, page, schema)
            if row is not None:
                rows.append(row)
        data.pop("results", None)  # nothing beyond the allowed columns is kept
        if len(rows) > MAX_ROWS:
            raise NotionError(f"the Notion FAQ has over {MAX_ROWS} rows; is the data source id "
                              "right?")
        cursor = data.get("next_cursor")
        if not data.get("has_more") or not isinstance(cursor, str) or not cursor:
            return rows
    raise NotionError(f"the Notion FAQ has over {MAX_ROWS} rows; is the data source id right?")


# ---------- building faq.json ----------

def _excluded(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{count} {reason}" for reason, count in counts.items()
                     if reason != "verified" and count) or "none"


def build_and_write(raw_rows: list[dict[str, Any]], path: Path, now: datetime) -> str:
    """faq.json from raw rows (faq_build rules), written atomically; the result line.
    SyncError if nothing is usable or the write fails (the existing file is kept)."""
    try:
        terms = load_redact_terms(path.parent / REDACT_FILE)
    except BuildError as exc:
        raise SyncError(f"{exc}; kept the existing FAQ") from None
    rows, counts, _ = build_rows(raw_rows, terms or [])
    if not rows:
        raise SyncError(f"no usable Verified rows in Notion ({len(raw_rows)} fetched); kept "
                        "the existing FAQ")
    faq = make_faq(rows, now)
    try:
        validate_faq(faq)
        write_atomic(path, faq)
    except BuildError as exc:
        raise SyncError(f"{exc}; kept the existing FAQ") from None
    except OSError as exc:
        raise SyncError(f"could not write {path.name} ({type(exc).__name__}); kept the "
                        "existing FAQ") from None
    note = "" if terms is not None else f"; no {REDACT_FILE} (names not replaced)"
    return (f"synced {faq['row_count']} Verified rows (FAQ v{faq['version']}); excluded: "
            f"{_excluded(counts)}{note}; used from the next Start")


# ---------- the Knowledge section's FAQ block ----------

@dataclass(frozen=True)
class SyncTarget:
    """What a sync reads and writes: the package of the next Start."""

    package: str
    data_source: str  # "" = no id: see `missing`
    faq_path: Path | None
    # Why there is no id although the package syncs from Notion (where to enter it, or what is
    # wrong with the local file); "" with no data_source = the package has no Notion FAQ.
    missing: str = ""


def _scrub(text: str, token: str) -> str:
    """Defense in depth: never let the token through, whatever produced `text`."""
    text = " ".join(str(text).split())[:200]
    for secret in dict.fromkeys((token, token.strip())):
        if secret and len(secret) >= 4:
            text = text.replace(secret, "[redacted]")
    return text


class SyncCancel:
    """Whether an abandoned sync may still write faq.json (thread-safe, held only briefly).

    The loop calls `cancel()` when it stops waiting (close, deadline): True means no write
    will happen; False means the worker already started writing. The worker calls
    `begin_write()` right before writing and writes only if it returns True.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = "running"  # -> "cancelled" | "writing"

    def cancel(self) -> bool:
        with self._lock:
            if self._state == "running":
                self._state = "cancelled"
            return self._state == "cancelled"

    def begin_write(self) -> bool:
        with self._lock:
            if self._state == "running":
                self._state = "writing"
            return self._state == "writing"

    @property
    def cancelled(self) -> bool:
        with self._lock:
            return self._state == "cancelled"


class FaqSyncService:
    """"Sync FAQ now" (cli.py injects it into KnowledgeService).

    `target()` (blocking) names the next Start's package, its data source and faq.json;
    `token()` (blocking) reads NOTION_TOKEN at sync time (env, then Keychain; surrounding
    whitespace stripped); `token_set()` (blocking) only says whether one is set. `sync()` runs
    on the loop thread: "" when started, else why not (no token per the last snapshot is
    refused there, without a task). The sync runs in a daemon thread, one at a time;
    `on_change` (loop thread) tells the page, `show` gets the result line (e.g. the display's
    status line).

    Late writes: when the loop stops waiting (`close()`, or the deadline) the worker thread is
    abandoned, not killed, and may still be talking to Notion. A per-sync `SyncCancel` flag is
    checked right before faq.json is written, so an abandoned sync never writes it after the
    status said "kept the existing FAQ". If the write had already begun when the loop gave up,
    the status says the FAQ may have been updated instead (the write itself is atomic).
    """

    def __init__(
        self,
        *,
        target: Callable[[], SyncTarget],
        token: Callable[[], str],
        token_set: Callable[[], bool],
        session_factory: Callable[[], Session] = requests.Session,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        deadline_s: float = SYNC_DEADLINE_S,
    ) -> None:
        self._target = target
        self._token = token
        self._token_set = token_set
        self._session_factory = session_factory
        self._sleep = sleep
        self._now = now
        self.deadline_s = deadline_s
        self._thread_lock = threading.Lock()  # one sync thread, even past a deadline
        self.running = False
        self.last = ""
        self.last_ok = False
        self.last_at = ""
        self.task: asyncio.Task[None] | None = None
        self.on_change: Callable[[], None] | None = None
        self.show: Callable[[str], None] | None = None
        self._token_known: bool | None = None  # token set? as of the last snapshot

    # ---------- page contract ----------

    def snapshot(self) -> dict[str, Any]:
        """The FAQ block (blocking: reads faq.json and checks the token is set)."""
        view: dict[str, Any] = {"running": self.running, "last": self.last,
                                "last_ok": self.last_ok, "last_at": self.last_at}
        try:
            target = self._target()
        except Exception as exc:
            view.update({"available": False, "error": _short_error(exc)})
            return view
        view.update({"package": target.package,
                     "available": bool(target.data_source or target.missing)})
        if target.faq_path is not None:
            view.update(faq_file_view(target.faq_path, self._now()))
        if not target.data_source:
            view["disabled"] = target.missing or NO_NOTION_FAQ
            return view
        try:
            has_token = bool(self._token_set())
        except Exception:
            has_token = False
        self._token_known = has_token
        view["token_set"] = has_token
        view["disabled"] = "" if has_token else NO_TOKEN
        return view

    def sync(self) -> str:
        """Start a sync in the background (loop thread): "" if started, else why not."""
        if self.running:
            return "a FAQ sync is already running"
        if self._token_known is False:  # never a blocking Keychain read on the loop
            self._changed()  # re-checks the token for the page (a key may have been added)
            return NO_TOKEN
        self.running = True
        self.task = asyncio.create_task(self._sync())
        self._changed()
        return ""

    async def close(self) -> None:
        task = self.task
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self.running = False  # also when it was cancelled before its first step

    # ---------- internals ----------

    def _changed(self) -> None:
        if self.on_change is not None:
            try:
                self.on_change()
            except Exception as exc:
                log.warning("FAQ status update failed (%s)", type(exc).__name__)

    async def _sync(self) -> None:
        ok, line = False, ""
        cancel = SyncCancel()
        try:
            future = run_in_daemon_thread(self.run_sync, cancel)
            ok, line = True, await asyncio.wait_for(future, self.deadline_s + 30.0)
        except asyncio.TimeoutError:
            line = ("the Notion sync took too long; kept the existing FAQ" if cancel.cancel()
                    else "the Notion sync took too long while writing faq.json; it may hold "
                         "the new FAQ")
        except (NotionError, SyncError) as exc:
            line = str(exc)
        except asyncio.CancelledError:
            line = (STOPPED if cancel.cancel()
                    else "FAQ sync stopped while writing faq.json; it may hold the new FAQ")
            raise
        except Exception as exc:
            line = f"FAQ sync failed ({type(exc).__name__}); kept the existing FAQ"
        finally:
            self.running = False
            self.last, self.last_ok = line, ok
            self.last_at = datetime.now().strftime("%Y-%m-%d %H:%M")
            if ok:
                log.info("FAQ sync: %s", line)
            else:
                log.warning("FAQ sync failed: %s", line)
            if self.show is not None:
                with contextlib.suppress(Exception):
                    self.show(f"FAQ sync: {line}" if ok else f"FAQ sync failed: {line}")
            self._changed()

    def run_sync(self, cancel: SyncCancel | None = None) -> str:
        """The whole sync (blocking, worker thread): fetch, build, write. The result line, or
        NotionError / SyncError with a safe message (never the token or row content). Once
        `cancel` is cancelled, faq.json is not written."""
        if not self._thread_lock.acquire(blocking=False):
            raise SyncError("an earlier FAQ sync is still finishing; try again shortly")
        raw = ""
        try:
            target = self._target()
            if not target.data_source or target.faq_path is None:
                raise SyncError(target.missing or NO_NOTION_FAQ)
            raw = str(self._token() or "")
            token = raw.strip()
            if not token:
                raise SyncError(NO_TOKEN)
            if not _TOKEN_RE.match(token):
                raise SyncError(BAD_TOKEN)
            try:
                return self._fetch_and_write(target, token, cancel or SyncCancel())
            except (NotionError, SyncError) as exc:
                raise type(exc)(_scrub(str(exc), raw)) from None
            except Exception as exc:
                raise SyncError(f"FAQ sync failed ({type(exc).__name__}); kept the existing "
                                "FAQ") from None
        finally:
            self._thread_lock.release()

    def _fetch_and_write(self, target: SyncTarget, token: str, cancel: SyncCancel) -> str:
        if cancel.cancelled:
            raise SyncError(STOPPED)
        session = self._session_factory()
        try:
            client = NotionClient(token, session, sleep=self._sleep,
                                  deadline_s=self.deadline_s)
            rows = fetch_rows(client, target.data_source)
        finally:
            with contextlib.suppress(Exception):
                session.close()
        assert target.faq_path is not None
        if not cancel.begin_write():  # the loop gave up: never write after "kept"
            raise SyncError(STOPPED)
        return build_and_write(rows, target.faq_path, self._now())


def faq_file_view(path: Path, now: datetime) -> dict[str, Any]:
    """faq.json's version, synced_at, age, row count and stale warning (blocking)."""
    faq = read_faq(path)
    if not faq.ok:
        return {"faq_error": faq.error}
    assert faq.synced_at is not None
    age = max(now - faq.synced_at, timedelta(0))
    stale = age > STALE_AFTER
    return {
        "version": faq.version,
        "synced_at": faq.synced_at.strftime("%Y-%m-%d %H:%M UTC"),
        "age": format_age(age),
        "row_count": faq.row_count,
        "stale": stale,
        "warning": (f"the FAQ is {age.days} days old (over {STALE_AFTER.days}); sync it"
                    if stale else ""),
    }


def _short_error(exc: BaseException) -> str:
    return (" ".join(str(exc).split())[:200] if isinstance(exc, ValueError)
            else type(exc).__name__)
