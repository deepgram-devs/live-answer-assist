"""Local web display: one HTTP + WebSocket server on 127.0.0.1 that serves the static card page
and pushes event JSON (cards, debug, transcript finals, status) to every connected page.

Security model (the page shows call content, so only this user's own page may read it):
- Binds 127.0.0.1 only (hardcoded, no host argument), on a random free port.
- A random per-run token is in the page URL; the WebSocket handshake must present it
  (``/ws?token=...``) AND come from the page's own origin (``http://127.0.0.1:<port>``), so
  other web pages and local processes without the token can't read events.
- Every request must carry ``Host: 127.0.0.1:<port>`` (blocks DNS-rebinding pages).
- Static files are served WITHOUT the token: they are fixed, public code with no call data
  (requiring it would mean putting the token in every asset URL). Only names in a fixed list are
  served, so nothing outside ``static/`` is reachable. Responses carry a strict CSP and
  ``Cache-Control: no-store``.
- Pages are served for GET and HEAD only (HEAD gets no body); anything else is 405.
- The page asks Python to open a link (``{"type": "open", "url": ...}``); only http(s) URLs that
  were links on an answer card pushed by this server (or, T67, approved links of a viewed
  session log, see below) are opened (the engine already enforced the
  allowlist), in the background, at most once per ``OPEN_DEDUPE_S`` per URL. Debug draft URLs are
  never opened.
- The floating window also sends ``close``, ``collapse`` and ``prefs`` (see-through mode and
  opacity); each goes to an optional callback, only after its values are validated.
- Settings (Home view, T62): the page sends ``settings_get`` and ``settings_put`` over the same
  token-checked WebSocket (the HTTP side serves no request bodies). Both go to an injected
  ``settings`` object (cli.py's SettingsService) that validates every value in Python against
  the allowed enums/ranges; the server never trusts the page. A good update is broadcast to every
  page as a ``settings`` message and its applies-now changes go to ``on_settings``; a bad one is
  answered to that page only with an ``error`` and nothing is saved. ``prefs`` is mirrored into
  the settings too.
- Keys (Home view, T63): ``keys_get``, ``key_set`` (``name`` + ``value``) and ``key_clear``
  (``name``) go to an injected ``keys`` object (cli.py's KeysService), which validates the name
  against a fixed list and the value's shape and writes the macOS Keychain. Pages only ever get
  a ``keys`` message with set / not set and the source per key, never a value. A key value is
  never logged, echoed in an error or kept here; errors name the problem only. Keychain calls
  run in a worker thread, in a background task, so a slow ``security`` tool stalls neither the
  event loop nor the page's other control messages.
- Calls (start screen, T64): ``app_get``, ``start`` and ``stop`` go to an injected ``calls``
  object (cli.py's CallController), which guards double Start, Start while stopping and Stop
  when idle. Pages get an ``app`` message (call state, how the last call ended, an error line
  for the start screen and status info such as package, keys set / not set, audio and model,
  never a key value); it is broadcast on every change, and a refused Start/Stop is answered to
  that page only with a ``notice``. After a settings or key change the start screen's info is
  re-read. ``reset_call`` (at each Start) forgets the previous call's cards, drafts, transcript
  and status lines, so a page that reconnects sees only the current call.
- Knowledge (Home view, T65/T66): ``knowledge_get``, ``docs_refresh``, ``faq_sync``,
  ``upload_chunk``, ``file_remove``, ``url_add`` and ``url_remove`` go to an injected
  ``knowledge`` object (cli.py's KnowledgeService), which validates every value in Python (file
  name, kind, magic bytes, size, URL host) before anything is stored; nothing from the page reaches the engine directly (the
  files and URLs apply at the next Start). Uploads come as base64 chunks of at most
  ``UPLOAD_CHUNK_BYTES`` (the HTTP side takes no request bodies), one upload at a time per
  page, numbered in order, never more than the announced size or ``MAX_UPLOAD_BYTES``; a bad
  chunk drops the upload. Pages get a ``knowledge`` message (docs status, FAQ sync status,
  files, added URLs); errors and notices go to the sending page only. ``faq_sync`` starts the
  in-app Notion FAQ sync in the background; its progress and result reach every page in the
  ``faq`` entry (status only: never the token or any Notion row content). Blocking work runs
  in worker threads.
- Recent sessions (Home view, T67): ``sessions_list``, ``session_get`` (``name``, ``drafts``),
  ``sessions_open_folder`` and ``session_delete`` (``name``) go to an injected ``sessions``
  object (cli.py's SessionsService) in worker threads. The folder is fixed by cli.py; the page
  only names a file from the list (the backend checks the name pattern, no paths, no
  symlinks). Replies go to the sending page only: ``sessions`` (the list, plus a notice or
  error) and ``session`` (one timeline as structured JSON; draft content only when the page
  asked for drafts). A logged card link the backend marked approved may be opened with
  ``open``, only by the page that viewed it (each view replaces that page's set) and only if
  the backend finds it on the current allowlist again right before opening; nothing else from
  a session log is ever opened.

Pushing never blocks the caller: each client has a bounded queue (oldest message dropped when
full) drained by its own sender task. Imports only ``live_answer_assist.events``, the stdlib and
``websockets``.

Threading: create and use the server on the asyncio loop thread that runs the pipeline. A
floating window (which must own the main thread on macOS) just loads ``server.url``.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import email.utils
import json
import logging
import re
import secrets
import socket
import time
import webbrowser
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import parse_qs, urlsplit

from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response

from live_answer_assist.events import (
    CARD_ANSWER,
    CARD_NO_ANSWER,
    CardEvent,
    DebugEvent,
    StatusEvent,
    TranscriptEvent,
)

HOST = "127.0.0.1"
WS_PATH = "/ws"
STATIC_DIR = Path(__file__).resolve().parent / "static"
# Request path -> (file in static/, content type). Nothing else is ever served.
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
# Replay buffer for a page that connects (or reloads) late.
CARD_BUFFER = 10
DEBUG_BUFFER = 20  # a debug event per card, plus some for utterances with no card
TRANSCRIPT_BUFFER = 50
# Startup status lines (e.g. pre-call brief, debug mode) are pushed before the page connects;
# keep the last few so a late page still sees them (the newest one ends up in the header).
STATUS_BUFFER = 5
# Per-client queue; when a client falls this far behind, its oldest messages are dropped.
CLIENT_QUEUE = 256
# The page sends small control messages, and file uploads in base64 chunks (Knowledge):
# UPLOAD_CHUNK_BYTES of file data is 4/3 as much base64, plus a little JSON.
UPLOAD_CHUNK_BYTES = 192 * 1024
_UPLOAD_CHUNK_B64 = 4 * ((UPLOAD_CHUNK_BYTES + 2) // 3)
MAX_CLIENT_MESSAGE_BYTES = _UPLOAD_CHUNK_B64 + 4096
# Transport cap per upload (the knowledge backend checks its own, equal cap again).
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
UPLOAD_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
CLOSE_TIMEOUT_S = 2.0
OPEN_DEDUPE_S = 2.0  # a double click (or two pages) opens a link once
PAGE_METHODS = ("GET", "HEAD")
OPEN_SCHEMES = ("http", "https")
# See-through preferences the page may report (mirrors app.js).
PREF_MODES = ("solid", "see-through")
MIN_OPACITY, MAX_OPACITY = 20, 100
SETTINGS_MESSAGE = "settings"
SESSIONS_MESSAGE = "sessions"
SESSION_MESSAGE = "session"
KEYS_MESSAGE = "keys"
APP_MESSAGE = "app"
KNOWLEDGE_MESSAGE = "knowledge"
# Debug outcomes that always follow a card with the same id (the others have no card).
CARD_OUTCOMES = ("card", CARD_NO_ANSWER)
SESSIONS_KINDS = ("sessions_list", "session_get", "sessions_open_folder", "session_delete")

log = logging.getLogger("live_answer_assist.display.web")
# The websockets library logs every frame's content at DEBUG; frames can carry a key typed in
# the Keys section, so the server's protocol logger never goes below INFO (even with -vv).
ws_log = logging.getLogger("live_answer_assist.display.web.ws")
ws_log.setLevel(logging.INFO)


class SettingsBackend(Protocol):
    """What the server needs for the Home view (cli.py injects a SettingsService)."""

    def snapshot(self) -> dict[str, Any]: ...

    def update(self, values: Any) -> dict[str, Any]: ...


class KeysBackend(Protocol):
    """What the server needs for the Keys section (cli.py injects a KeysService).

    `set`/`clear` raise ValueError for a bad name or value and RuntimeError when the Keychain
    fails; neither message contains a key value.
    """

    def snapshot(self) -> dict[str, Any]: ...

    def set(self, name: Any, value: Any) -> None: ...

    def clear(self, name: Any) -> None: ...


class CallsBackend(Protocol):
    """What the server needs for the start screen (cli.py injects a CallController).

    `start`/`stop` return "" when accepted, else a short reason (no secrets); `refresh`
    re-reads the start screen's info in the background. Called on the loop thread.
    """

    def snapshot(self) -> dict[str, Any]: ...

    def start(self) -> str: ...

    def stop(self) -> str: ...

    def refresh(self) -> None: ...


class KnowledgeBackend(Protocol):
    """What the server needs for the Knowledge section (cli.py injects a KnowledgeService).

    `snapshot`, `check_upload`, `add_file`, `remove_file` and `remove_url` may block (run in a
    worker thread, except `check_upload`, which is cheap); `add_url` is a coroutine;
    `refresh_docs` and `sync_faq` run on the loop thread and return "" when accepted, else a
    reason. Refusals raise ValueError with a message for the page.
    """

    def snapshot(self) -> dict[str, Any]: ...

    def check_upload(self, name: Any, size: Any) -> None: ...

    def add_file(self, name: Any, data: bytes) -> str: ...

    def remove_file(self, name: Any) -> str: ...

    async def add_url(self, url: Any, title: Any = None) -> str: ...

    def remove_url(self, url: Any) -> str: ...

    def refresh_docs(self) -> str: ...

    def sync_faq(self) -> str: ...


class SessionsBackend(Protocol):
    """What the server needs for Recent sessions (cli.py injects a SessionsService).

    Every method may block (run in a worker thread). Refusals raise ValueError with a message
    for the page. `view` marks a card link ``approved`` only if it is on the current allowlist.
    """

    def snapshot(self) -> dict[str, Any]: ...

    def view(self, name: Any, drafts: Any = False) -> dict[str, Any]: ...

    def link_allowed(self, url: Any) -> bool: ...

    def open_folder(self) -> str: ...

    def delete(self, name: Any) -> str: ...


@dataclass
class _Upload:
    """One page's upload in progress: id, announced name and size, data so far, next chunk."""

    id: str
    name: Any
    size: int
    data: bytearray = field(default_factory=bytearray)
    seq: int = 0


def _csp(port: int) -> str:
    """Strict Content-Security-Policy: own files only, WebSocket only to this server."""
    return "; ".join([
        "default-src 'none'",
        "script-src 'self'",
        "style-src 'self'",
        "img-src 'self' data:",
        f"connect-src ws://{HOST}:{port}",
        "base-uri 'none'",
        "form-action 'none'",
        "frame-ancestors 'none'",
    ])


def _response(
    status: int, reason: str, body: bytes, content_type: str, port: int, *, head: bool = False
) -> Response:
    """An HTTP response with the security headers; ``head`` sends the headers only."""
    headers = Headers([
        ("Date", email.utils.formatdate(usegmt=True)),
        ("Connection", "close"),
        ("Content-Length", str(len(body))),
        ("Content-Type", content_type),
        ("Cache-Control", "no-store"),
        ("Content-Security-Policy", _csp(port)),
        ("X-Content-Type-Options", "nosniff"),
        ("Referrer-Policy", "no-referrer"),
        ("Cross-Origin-Resource-Policy", "same-origin"),
    ])
    if status == 405:
        headers["Allow"] = ", ".join(PAGE_METHODS)
    return Response(status, reason, headers, b"" if head else body)


def _single_header(headers: Headers, name: str) -> str | None:
    """The header's value if it appears exactly once, else None."""
    values = headers.get_all(name)
    return values[0] if len(values) == 1 else None


class EventServer:
    """Serves the card page and pushes events to every connected page (see module docstring)."""

    def __init__(
        self,
        *,
        opener: Callable[[str], Any] | None = None,
        on_close: Callable[[], None] | None = None,
        on_collapse: Callable[[bool], None] | None = None,
        on_prefs: Callable[[str, int], None] | None = None,
        settings: SettingsBackend | None = None,
        on_settings: Callable[[dict[str, Any]], None] | None = None,
        keys: KeysBackend | None = None,
        calls: CallsBackend | None = None,
        knowledge: KnowledgeBackend | None = None,
        sessions: SessionsBackend | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        # opener(url) opens an approved link; resolved at call time so tests can patch it.
        self._opener = opener
        # Floating-window callbacks (called on the loop thread): the page's close button,
        # collapse-to-pill toggle, and see-through preference (mode, opacity percent).
        self._on_close = on_close
        self._on_collapse = on_collapse
        self._on_prefs = on_prefs
        # Home view settings (validated by `settings`); applies-now changes go to on_settings.
        self._settings = settings
        self._on_settings = on_settings
        # Keys section (Keychain; status only ever leaves this object, never values).
        self._keys = keys
        # Start screen: call state and Start / Stop (see CallsBackend).
        self._calls = calls
        # Knowledge section: docs status/refresh, uploaded files, added approved URLs.
        self._knowledge = knowledge
        self._uploads: dict[asyncio.Queue[str], _Upload] = {}  # per page, one at a time
        self._knowledge_tasks: set[asyncio.Task[None]] = set()
        self._knowledge_broadcast: asyncio.Task[None] | None = None
        self._knowledge_again = False
        # Recent sessions: session logs listed / viewed (approved links of viewed logs).
        self._sessions = sessions
        self._sessions_tasks: set[asyncio.Task[None]] = set()
        # Per page: the approved card links of the session it viewed last.
        self._viewer_urls: dict[asyncio.Queue[str], frozenset[str]] = {}
        self._clock = clock
        self._opened: dict[str, float] = {}  # url -> when it was last opened
        self._open_tasks: set[asyncio.Task[None]] = set()
        self._key_tasks: set[asyncio.Task[None]] = set()  # Keychain work off the receive loop
        # One lock per key name: a Save then Clear of the same key finish in that order.
        self._key_locks: dict[str, asyncio.Lock] = {}
        self._key_lock_users: dict[str, int] = {}
        self.token = secrets.token_urlsafe(24)
        self._server: Server | None = None
        self._port = 0
        self._seq = 0
        self._cards: deque[tuple[int, str, str]] = deque(maxlen=CARD_BUFFER)  # (seq, json, id)
        # (seq, message, id of the card it belongs to or None if it has no card)
        self._debug: deque[tuple[int, str, str | None]] = deque(maxlen=DEBUG_BUFFER)
        self._transcript: deque[tuple[int, str]] = deque(maxlen=TRANSCRIPT_BUFFER)
        self._statuses: deque[tuple[int, str]] = deque(maxlen=STATUS_BUFFER)
        self._clients: set[asyncio.Queue[str]] = set()
        # Every URL that was a link on an answer card pushed by this server.
        self._card_urls: set[str] = set()
        self.dropped = 0  # messages dropped for slow clients

    # ---------- lifecycle ----------

    @property
    def port(self) -> int:
        return self._port

    @property
    def origin(self) -> str:
        return f"http://{HOST}:{self._port}"

    @property
    def url(self) -> str:
        """The page URL, including the per-run token."""
        return f"{self.origin}/?token={self.token}"

    @property
    def sockets(self) -> tuple[socket.socket, ...]:
        return tuple(self._server.sockets) if self._server is not None else ()

    async def start(self) -> None:
        """Bind 127.0.0.1 on a random free port and start serving."""
        sock = socket.create_server((HOST, 0))
        self._port = sock.getsockname()[1]
        self._server = await serve(
            self._handler,
            sock=sock,
            origins=[self.origin],  # also checked in _process_request
            process_request=self._process_request,
            compression=None,
            server_header=None,
            max_size=MAX_CLIENT_MESSAGE_BYTES,
            close_timeout=CLOSE_TIMEOUT_S / 2,  # a stuck page never delays shutdown for long
            logger=ws_log,  # never logs frame contents (see ws_log)
        )

    async def close(self) -> None:
        """Stop serving and close every client connection."""
        if self._server is None:
            return
        server, self._server = self._server, None
        for task in [*self._open_tasks, *self._key_tasks, *self._knowledge_tasks,
                     *self._sessions_tasks]:
            task.cancel()  # a worker thread itself finishes on its own
        server.close()
        try:
            await asyncio.wait_for(server.wait_closed(), CLOSE_TIMEOUT_S)
        except asyncio.TimeoutError:
            log.warning("web display: clients did not close in time")

    # ---------- pushing ----------

    def push(self, event: CardEvent | DebugEvent | TranscriptEvent | StatusEvent) -> None:
        """Send an event to every connected page and keep it for late joiners. Never blocks.

        Interim transcripts are ignored (the page shows finals only). Call on the loop thread.
        """
        if not isinstance(event, (CardEvent, DebugEvent, TranscriptEvent, StatusEvent)):
            raise TypeError(f"unsupported event: {type(event).__name__}")
        if isinstance(event, TranscriptEvent) and not event.is_final:
            return
        message = event.to_json()
        self._seq += 1
        entry = (self._seq, message)
        if isinstance(event, CardEvent):
            self._cards.append((self._seq, message, event.id))
            if event.kind == CARD_ANSWER:
                self._card_urls.update(link.url for link in event.links)
        elif isinstance(event, DebugEvent):
            card_id = event.id if event.outcome in CARD_OUTCOMES else None
            self._debug.append((self._seq, message, card_id))
        elif isinstance(event, TranscriptEvent):
            self._transcript.append(entry)
        else:
            self._statuses.append(entry)
        for queue in self._clients:
            self._enqueue(queue, message)

    def reset_call(self) -> None:
        """A new call starts: forget the last call's cards, drafts, transcript, status lines
        and card links (pages clear their own view when the `app` message's call count
        changes)."""
        self._cards.clear()
        self._debug.clear()
        self._transcript.clear()
        self._statuses.clear()
        self._card_urls.clear()

    def _enqueue(self, queue: asyncio.Queue[str], message: str) -> None:
        """Put without waiting; a full queue (slow client) loses its oldest message."""
        if queue.full():
            queue.get_nowait()
            self.dropped += 1
        queue.put_nowait(message)

    def _replay(self) -> list[str]:
        """Buffered messages in the order they were pushed.

        A debug event whose card already left the card buffer is skipped (it would show up as
        an orphan draft panel with no card).
        """
        card_ids = {card_id for _, _, card_id in self._cards}
        entries = [(seq, message) for seq, message, _ in self._cards]
        entries += [(seq, message) for seq, message, card_id in self._debug
                    if card_id is None or card_id in card_ids]
        entries += self._transcript
        entries += self._statuses
        return [message for _, message in sorted(entries)]

    # ---------- HTTP ----------

    def _process_request(self, connection: ServerConnection, request: Request) -> Response | None:
        """Serve static files; let only token + same-origin requests upgrade on WS_PATH."""
        port = self._port
        if _single_header(request.headers, "Host") != f"{HOST}:{port}":
            return _response(403, "Forbidden", b"Forbidden\n", "text/plain; charset=utf-8", port)
        parts = urlsplit(request.path)
        head = request.method == "HEAD"
        if request.method not in PAGE_METHODS or (parts.path == WS_PATH and head):
            return _response(405, "Method Not Allowed", b"Method not allowed\n",
                             "text/plain; charset=utf-8", port, head=head)
        if parts.path == WS_PATH:
            tokens = parse_qs(parts.query).get("token", [])
            token_ok = len(tokens) == 1 and secrets.compare_digest(
                tokens[0].encode(), self.token.encode()
            )
            origin_ok = _single_header(request.headers, "Origin") == self.origin
            if not (token_ok and origin_ok):
                return _response(403, "Forbidden", b"Forbidden\n",
                                 "text/plain; charset=utf-8", port)
            return None  # continue the WebSocket handshake
        static = STATIC_FILES.get(parts.path)
        if static is None or request.headers.get_all("Upgrade"):
            return _response(404, "Not Found", b"Not found\n", "text/plain; charset=utf-8", port,
                             head=head)
        name, content_type = static
        return _response(200, "OK", (STATIC_DIR / name).read_bytes(), content_type, port,
                         head=head)

    # ---------- WebSocket ----------

    async def _handler(self, connection: ServerConnection) -> None:
        queue: asyncio.Queue[str] = asyncio.Queue(CLIENT_QUEUE)
        app = self._app_message()
        if app is not None:  # the start screen state first, then the call's events
            self._enqueue(queue, app)
        for message in self._replay():  # snapshot + register with no await in between
            self._enqueue(queue, message)
        self._clients.add(queue)
        sender = asyncio.create_task(self._send_loop(connection, queue))
        try:
            async for message in connection:
                await self._on_message(message, queue)
        except ConnectionClosed:
            pass
        finally:
            self._clients.discard(queue)
            self._uploads.pop(queue, None)
            self._viewer_urls.pop(queue, None)
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)

    @staticmethod
    async def _send_loop(connection: ServerConnection, queue: asyncio.Queue[str]) -> None:
        try:
            while True:
                await connection.send(await queue.get())
        except ConnectionClosed:
            pass

    async def _on_message(
        self, message: str | bytes, queue: asyncio.Queue[str] | None = None
    ) -> None:
        """Handle a control message from the page (open, close, collapse, prefs, settings,
        keys, app_get, start, stop).

        `queue` is the sending page's queue (settings replies go to that page only).

        Never waits on the opener, so a slow browser launch can't stall this page's messages.
        """
        if not isinstance(message, str):
            return
        try:
            data = json.loads(message)
        except json.JSONDecodeError:
            return
        if not isinstance(data, dict):
            return
        kind = data.get("type")
        if kind == "open":
            self._open(data.get("url"), queue)
        elif kind == "close" and self._on_close is not None:
            self._on_close()
        elif kind == "collapse" and self._on_collapse is not None:
            collapsed = data.get("collapsed")
            if isinstance(collapsed, bool):
                self._on_collapse(collapsed)
        elif kind == "prefs":
            prefs = valid_prefs(data.get("mode"), data.get("opacity"))
            if prefs is not None:
                self._mirror_prefs(*prefs)
                if self._on_prefs is not None:
                    self._on_prefs(*prefs)
        elif kind == "settings_get" and self._settings is not None and queue is not None:
            self._reply_settings(queue)
        elif kind == "settings_put" and self._settings is not None:
            self._put_settings(data.get("values"), queue)
        elif kind == "keys_get" and self._keys is not None and queue is not None:
            self._key_task(self._reply_keys(queue))
        elif kind in ("key_set", "key_clear") and self._keys is not None:
            name, value = data.get("name"), data.pop("value", None)
            self._key_task(self._change_key(kind, name, value, queue))
        elif kind == "app_get" and self._calls is not None and queue is not None:
            self._reply_app(queue)
        elif kind in ("start", "stop") and self._calls is not None:
            self._start_stop(kind, queue)
        elif kind in SESSIONS_KINDS:
            if self._sessions is not None and queue is not None:
                self._on_sessions(kind, data, queue)
        elif self._knowledge is not None and queue is not None:
            self._on_knowledge(kind, data, queue)

    # ---------- knowledge (Home view) ----------

    def _on_knowledge(self, kind: Any, data: dict[str, Any], queue: asyncio.Queue[str]) -> None:
        """Knowledge section messages (see module docstring); unknown types are ignored."""
        backend = self._knowledge
        assert backend is not None
        if kind == "knowledge_get":
            self._knowledge_task(self._reply_knowledge(queue))
        elif kind == "docs_refresh":
            try:
                refused = backend.refresh_docs()
            except Exception as exc:
                log.warning("web display: docs refresh failed (%s)", type(exc).__name__)
                refused = "could not start the docs refresh"
            if refused:
                self._knowledge_task(self._reply_knowledge(queue, error=str(refused)[:200]))
        elif kind == "faq_sync":
            try:
                refused = backend.sync_faq()
            except Exception as exc:
                log.warning("web display: FAQ sync failed to start (%s)", type(exc).__name__)
                refused = "could not start the FAQ sync"
            if refused:
                self._knowledge_task(self._reply_knowledge(queue, error=str(refused)[:200]))
        elif kind == "upload_chunk":
            self._upload_chunk(data, queue)
        elif kind == "file_remove":
            self._knowledge_task(self._knowledge_action(
                queue, lambda: asyncio.to_thread(backend.remove_file, data.get("name"))))
        elif kind == "url_add":
            url, title = data.get("url"), data.get("title")
            self._knowledge_task(self._knowledge_action(
                queue, lambda: backend.add_url(url, title)))
        elif kind == "url_remove":
            self._knowledge_task(self._knowledge_action(
                queue, lambda: asyncio.to_thread(backend.remove_url, data.get("url"))))

    def _knowledge_task(self, work: Any) -> None:
        task = asyncio.create_task(work)
        self._knowledge_tasks.add(task)
        task.add_done_callback(self._knowledge_tasks.discard)

    def _upload_refused(self, queue: asyncio.Queue[str], error: str) -> None:
        self._uploads.pop(queue, None)
        self._knowledge_task(self._reply_knowledge(queue, error=error))

    def _upload_chunk(self, data: dict[str, Any], queue: asyncio.Queue[str]) -> None:
        """Collect one base64 chunk of the page's upload; the last one hands the file to the
        backend (in a worker thread). Any bad chunk drops the whole upload."""
        assert self._knowledge is not None
        upload_id, seq = data.get("upload"), data.get("seq")
        chunk, last = data.get("data"), data.get("last")
        if (not isinstance(upload_id, str) or not UPLOAD_ID_RE.match(upload_id)
                or isinstance(seq, bool) or not isinstance(seq, int)
                or not isinstance(chunk, str) or not isinstance(last, bool)):
            self._upload_refused(queue, "upload refused: malformed message")
            return
        if seq == 0:  # a new upload (replaces one this page left unfinished)
            size = data.get("size")
            if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
                self._upload_refused(queue, "the file is empty")
                return
            if size > MAX_UPLOAD_BYTES:
                self._upload_refused(
                    queue, f"the file is over {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
                return
            try:
                self._knowledge.check_upload(data.get("name"), size)
            except ValueError as exc:
                self._upload_refused(queue, _short(exc, "upload refused"))
                return
            except Exception as exc:
                log.warning("web display: upload check failed (%s)", type(exc).__name__)
                self._upload_refused(queue, "upload refused")
                return
            current = _Upload(upload_id, data.get("name"), size)
            self._uploads[queue] = current
        else:
            current = self._uploads.get(queue)
            if current is None or current.id != upload_id or seq != current.seq:
                self._upload_refused(queue, "upload interrupted; try again")
                return
        if len(chunk) > _UPLOAD_CHUNK_B64:
            self._upload_refused(queue, "upload refused: chunk too large")
            return
        try:
            raw = base64.b64decode(chunk, validate=True)
        except (binascii.Error, ValueError):
            self._upload_refused(queue, "upload refused: bad data")
            return
        if len(current.data) + len(raw) > current.size:
            self._upload_refused(queue, "upload refused: more data than the file size")
            return
        current.data += raw
        current.seq += 1
        if not last:
            return
        self._uploads.pop(queue, None)
        if len(current.data) != current.size:
            self._knowledge_task(self._reply_knowledge(
                queue, error="upload incomplete; try again"))
            return
        backend = self._knowledge
        name, body = current.name, bytes(current.data)
        self._knowledge_task(self._knowledge_action(
            queue, lambda: asyncio.to_thread(backend.add_file, name, body)))

    async def _knowledge_action(self, queue: asyncio.Queue[str], work: Callable[[], Any]) -> None:
        """Run a change (`work()` returns an awaitable notice); on success every page gets the
        new state and the sender the notice, on a refusal the sender gets the error."""
        try:
            notice = await work()
        except ValueError as exc:  # OverlayError: our own wording for the page
            await self._reply_knowledge(queue, error=_short(exc, "refused"))
            return
        except Exception as exc:
            log.warning("web display: knowledge change failed (%s)", type(exc).__name__)
            await self._reply_knowledge(queue, error="could not change the knowledge")
            return
        payload = await self._knowledge_payload()
        if payload is None:
            return
        for client in self._clients:
            if client is not queue:
                self._enqueue(client, json.dumps(payload, ensure_ascii=False))
        payload["notice"] = str(notice or "")[:200]
        self._enqueue(queue, json.dumps(payload, ensure_ascii=False))

    async def _knowledge_payload(self) -> dict[str, Any] | None:
        try:
            payload = dict(await asyncio.to_thread(self._knowledge.snapshot))  # type: ignore[union-attr]
        except Exception as exc:
            log.warning("web display: knowledge status unavailable (%s)", type(exc).__name__)
            return None
        payload.update({"type": KNOWLEDGE_MESSAGE, "v": 1, "chunk_bytes": UPLOAD_CHUNK_BYTES})
        return payload

    async def _reply_knowledge(
        self, queue: asyncio.Queue[str], error: str = "", notice: str = ""
    ) -> None:
        payload = await self._knowledge_payload()
        if payload is None:
            payload = {"type": KNOWLEDGE_MESSAGE, "v": 1, "unavailable": True}
        if error:
            payload["error"] = error
        if notice:
            payload["notice"] = notice
        self._enqueue(queue, json.dumps(payload, ensure_ascii=False))

    def broadcast_knowledge(self) -> None:
        """Push the knowledge state to every page (e.g. a docs check started or ended). Call on
        the loop thread; calls while one is being built are folded into one more push."""
        if self._knowledge is None:
            return
        if self._knowledge_broadcast is not None and not self._knowledge_broadcast.done():
            self._knowledge_again = True
            return
        self._knowledge_broadcast = asyncio.create_task(self._push_knowledge())
        self._knowledge_tasks.add(self._knowledge_broadcast)
        self._knowledge_broadcast.add_done_callback(self._knowledge_tasks.discard)

    async def _push_knowledge(self) -> None:
        while True:
            self._knowledge_again = False
            payload = await self._knowledge_payload()
            if payload is not None:
                message = json.dumps(payload, ensure_ascii=False)
                for client in self._clients:
                    self._enqueue(client, message)
            if not self._knowledge_again:
                return

    # ---------- recent sessions (Home view) ----------

    def _on_sessions(self, kind: str, data: dict[str, Any], queue: asyncio.Queue[str]) -> None:
        """Recent sessions messages; each runs in a worker thread, in a background task."""
        backend = self._sessions
        assert backend is not None
        if kind == "sessions_list":
            work = self._sessions_reply(queue)
        elif kind == "session_get":
            work = self._session_view(queue, data.get("name"), data.get("drafts") is True)
        elif kind == "sessions_open_folder":
            work = self._sessions_reply(queue, lambda: backend.open_folder())
        else:  # session_delete
            name = data.get("name")
            work = self._sessions_reply(queue, lambda: backend.delete(name))
        task = asyncio.create_task(work)
        self._sessions_tasks.add(task)
        task.add_done_callback(self._sessions_tasks.discard)

    async def _sessions_reply(
        self, queue: asyncio.Queue[str], action: Callable[[], str] | None = None
    ) -> None:
        """Run `action` (if any), then send the list with its notice or error to this page."""
        backend = self._sessions
        assert backend is not None
        notice = error = ""
        if action is not None:
            try:
                notice = str(await asyncio.to_thread(action) or "")
            except ValueError as exc:
                error = _short(exc, "refused")
            except Exception as exc:
                log.warning("web display: session action failed (%s)", type(exc).__name__)
                error = "could not do that"
        try:
            payload = dict(await asyncio.to_thread(backend.snapshot))
        except Exception as exc:
            log.warning("web display: session list unavailable (%s)", type(exc).__name__)
            payload = {"unavailable": True}
            error = error or "could not list the sessions"
        payload.update({"type": SESSIONS_MESSAGE, "v": 1})
        if notice:
            payload["notice"] = notice[:300]
        if error:
            payload["error"] = error
        self._enqueue(queue, json.dumps(payload, ensure_ascii=False))

    async def _session_view(self, queue: asyncio.Queue[str], name: Any, drafts: bool) -> None:
        """One session's timeline to this page; its approved card links become openable."""
        backend = self._sessions
        assert backend is not None
        try:
            payload = dict(await asyncio.to_thread(backend.view, name, drafts))
        except ValueError as exc:
            payload = {"error": _short(exc, "can't show this session")}
        except Exception as exc:
            log.warning("web display: session unavailable (%s)", type(exc).__name__)
            payload = {"error": "can't show this session"}
        if "error" in payload:  # the page matches the reply to what it asked for
            payload.update({"name": name if isinstance(name, str) else "", "drafts": drafts})
        urls = frozenset(
            link["url"] for entry in payload.get("entries") or [] if isinstance(entry, dict)
            for link in entry.get("links") or []
            if isinstance(link, dict) and link.get("approved") is True
            and isinstance(link.get("url"), str))
        if queue in self._clients:  # this page's openable session links: this view's only
            self._viewer_urls[queue] = urls
        payload.update({"type": SESSION_MESSAGE, "v": 1})
        self._enqueue(queue, json.dumps(payload, ensure_ascii=False))

    # ---------- calls (start screen) ----------

    def _app_message(self, notice: str = "") -> str | None:
        """The page's `app` message, or None without a calls backend (or if it fails)."""
        if self._calls is None:
            return None
        try:
            payload = dict(self._calls.snapshot())
        except Exception as exc:
            log.warning("web display: call state unavailable (%s)", type(exc).__name__)
            return None
        payload.update({"type": APP_MESSAGE, "v": 1})
        if notice:
            payload["notice"] = notice
        return json.dumps(payload, ensure_ascii=False)

    def _reply_app(self, queue: asyncio.Queue[str], notice: str = "") -> None:
        message = self._app_message(notice)
        if message is not None:
            self._enqueue(queue, message)

    def broadcast_app(self) -> None:
        """Push the current call state to every page (the calls backend calls this on every
        change). Call on the loop thread."""
        message = self._app_message()
        if message is not None:
            for client in self._clients:
                self._enqueue(client, message)

    def _start_stop(self, kind: str, queue: asyncio.Queue[str] | None) -> None:
        """Start or Stop a call; a refusal (double Start, Stop when idle…) goes to that page
        only. Accepted changes are broadcast by the backend itself (`broadcast_app`)."""
        assert self._calls is not None
        try:
            refused = self._calls.start() if kind == "start" else self._calls.stop()
        except Exception as exc:
            log.warning("web display: %s failed (%s)", kind, type(exc).__name__)
            refused = f"could not {kind} the call"
        if refused and queue is not None:
            self._reply_app(queue, str(refused)[:200])

    def _refresh_calls(self) -> None:
        """Settings or keys changed: re-read the start screen's info (in the background)."""
        if self._calls is None:
            return
        try:
            self._calls.refresh()
        except Exception as exc:
            log.warning("web display: call status refresh failed (%s)", type(exc).__name__)

    # ---------- settings ----------

    def _settings_message(self, error: str = "") -> str | None:
        """The page's `settings` message, or None if the settings can't be read."""
        try:
            payload = dict(self._settings.snapshot()) if self._settings is not None else None
        except Exception as exc:
            log.warning("web display: settings unavailable (%s)", type(exc).__name__)
            return None
        if payload is None:
            return None
        payload.update({"type": SETTINGS_MESSAGE, "v": 1})
        if error:
            payload["error"] = error
        return json.dumps(payload, ensure_ascii=False)

    def _reply_settings(self, queue: asyncio.Queue[str], error: str = "") -> None:
        message = self._settings_message(error)
        if message is not None:
            self._enqueue(queue, message)

    def _broadcast_settings(self) -> None:
        message = self._settings_message()
        if message is not None:
            for client in self._clients:
                self._enqueue(client, message)

    def _put_settings(self, values: Any, queue: asyncio.Queue[str] | None) -> None:
        """Validate + save via the settings backend; broadcast, then fire on_settings."""
        assert self._settings is not None
        try:
            applied_now = self._settings.update(values)
        except ValueError as exc:  # InvalidSettingError: names keys, never values
            if queue is not None:
                self._reply_settings(queue, str(exc) or "invalid settings")
            return
        except Exception as exc:
            log.warning("web display: could not save settings (%s)", type(exc).__name__)
            if queue is not None:
                self._reply_settings(queue, "could not save settings")
            return
        self._broadcast_settings()
        self._refresh_calls()
        if applied_now and self._on_settings is not None:
            try:
                self._on_settings(applied_now)
            except Exception as exc:
                log.warning("web display: settings callback failed (%s)", type(exc).__name__)

    # ---------- keys ----------

    def _key_task(self, work: Any) -> None:
        """Run Keychain work in the background, so a slow `security` call never holds up the
        page's other control messages (Start, Stop, settings)."""
        task = asyncio.create_task(work)
        self._key_tasks.add(task)
        task.add_done_callback(self._key_tasks.discard)

    async def _keys_message(self, error: str = "") -> str | None:
        """The page's `keys` message (status only), or None if it can't be built."""
        try:
            payload = dict(await asyncio.to_thread(self._keys.snapshot))  # type: ignore[union-attr]
        except Exception as exc:
            log.warning("web display: keys status unavailable (%s)", type(exc).__name__)
            return None
        payload.update({"type": KEYS_MESSAGE, "v": 1})
        if error:
            payload["error"] = error
        return json.dumps(payload, ensure_ascii=False)

    async def _reply_keys(self, queue: asyncio.Queue[str], error: str = "") -> None:
        message = await self._keys_message(error)
        if message is not None:
            self._enqueue(queue, message)

    async def _change_key(
        self, kind: str, name: Any, value: Any, queue: asyncio.Queue[str] | None
    ) -> None:
        """Store or clear a key via the keys backend; broadcast the new status.

        The value is passed straight through, never stored here; errors never include it (the
        backend's messages name the problem only; `_safe_error` double-checks).
        """
        assert self._keys is not None
        # Locked per key name (FIFO): changes to the same key run in the order they arrived.
        lock_name = name if isinstance(name, str) else ""
        lock = self._key_locks.setdefault(lock_name, asyncio.Lock())
        self._key_lock_users[lock_name] = self._key_lock_users.get(lock_name, 0) + 1
        try:
            async with lock:
                await self._change_key_locked(kind, name, value, queue)
        finally:
            users = self._key_lock_users[lock_name] - 1
            if users:
                self._key_lock_users[lock_name] = users
            else:  # nobody waiting: drop it (names come from the page, keep this bounded)
                del self._key_lock_users[lock_name]
                del self._key_locks[lock_name]

    async def _change_key_locked(
        self, kind: str, name: Any, value: Any, queue: asyncio.Queue[str] | None
    ) -> None:
        """`_change_key` while holding that key name's lock."""
        assert self._keys is not None
        try:
            if kind == "key_set":
                await asyncio.to_thread(self._keys.set, name, value)
            else:
                await asyncio.to_thread(self._keys.clear, name)
        except (ValueError, RuntimeError) as exc:  # InvalidKeyError / KeychainError
            error = _safe_error(exc, value, "could not save the key")
            if isinstance(exc, RuntimeError):
                log.warning("web display: %s", error)
            if queue is not None:
                await self._reply_keys(queue, error)
            return
        except Exception as exc:
            log.warning("web display: could not change a key (%s)", type(exc).__name__)
            if queue is not None:
                await self._reply_keys(queue, "could not save the key")
            return
        message = await self._keys_message()
        if message is not None:
            for client in self._clients:
                self._enqueue(client, message)
        self._refresh_calls()
        self.broadcast_knowledge()  # e.g. the FAQ block's "add a Notion token" hint

    def _mirror_prefs(self, mode: str, opacity: int) -> None:
        """Keep the settings' window look in step with the header toggle (window mode)."""
        if self._settings is None:
            return
        try:
            changed = self._settings.update({"window_mode": mode, "window_opacity": opacity})
        except Exception as exc:
            log.warning("web display: could not save the window look (%s)", type(exc).__name__)
            return
        if changed:
            self._broadcast_settings()

    def _open(self, url: Any, queue: asyncio.Queue[str] | None = None) -> None:
        """Open an approved card link in the background (deduped; never logs the URL). A link
        from a session this page viewed is checked against the current allowlist first."""
        on_card = isinstance(url, str) and url in self._card_urls
        viewed = (not on_card and isinstance(url, str) and queue is not None
                  and self._sessions is not None
                  and url in self._viewer_urls.get(queue, frozenset()))
        if not (on_card or viewed) or urlsplit(url).scheme.lower() not in OPEN_SCHEMES:
            log.warning("web display: refused to open a link that is not on a card")
            return
        now = self._clock()
        last = self._opened.get(url)
        if last is not None and now - last < OPEN_DEDUPE_S:
            return
        self._opened[url] = now
        task = asyncio.create_task(self._run_opener(url, recheck=viewed))
        self._open_tasks.add(task)
        task.add_done_callback(self._open_tasks.discard)

    async def _run_opener(self, url: str, recheck: bool = False) -> None:
        opener = self._opener or webbrowser.open
        try:
            if recheck:
                assert self._sessions is not None
                if not await asyncio.to_thread(self._sessions.link_allowed, url):
                    log.warning("web display: refused to open a link that is not approved now")
                    return
            await asyncio.to_thread(opener, url)
        except Exception as exc:
            log.warning("web display: could not open a link (%s)", type(exc).__name__)


def _short(exc: BaseException, fallback: str) -> str:
    """The exception's message on one line (at most 200 characters), or `fallback`."""
    return " ".join(str(exc).split())[:200] or fallback


def _safe_error(exc: BaseException, value: Any, fallback: str) -> str:
    """The exception's message for the page, or `fallback` if it is empty or could contain the
    submitted key value (defense in depth: the keys backend never puts values in messages)."""
    message = " ".join(str(exc).split())[:200]
    secret = value.strip() if isinstance(value, str) else ""
    if not message or (secret and secret in message):
        return fallback
    return message


def valid_prefs(mode: Any, opacity: Any) -> tuple[str, int] | None:
    """(mode, opacity) if both are valid see-through preferences, else None."""
    if mode not in PREF_MODES or isinstance(opacity, bool) or not isinstance(opacity, int):
        return None
    if not MIN_OPACITY <= opacity <= MAX_OPACITY:
        return None
    return mode, opacity


class WebDisplay:
    """The display interface the CLI uses (show/status/transcript), backed by EventServer.

    Status lines are also echoed (e.g. to the terminal) when ``echo`` is given.
    """

    def __init__(self, server: EventServer, echo: Callable[[str], Any] | None = None) -> None:
        self.server = server
        self._echo = echo

    def show(self, event: CardEvent | DebugEvent) -> None:
        self.server.push(event)

    def status(self, msg: str, state: str = "info") -> None:
        if self._echo is not None:
            self._echo(msg)
        # Before start or after close this only updates the buffer (no clients): harmless.
        self.server.push(StatusEvent(message=msg, state=state))

    def transcript(self, event: TranscriptEvent) -> None:
        self.server.push(event)

    def new_call(self) -> None:
        """A new call starts (Start on the start screen): drop the last call's buffered events."""
        self.server.reset_call()
