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
- The page asks Python to open a link (``{"type": "open", "url": ...}``); only URLs that were
  links on an answer card pushed by this server are opened (the engine already enforced the
  allowlist). Debug draft URLs are never opened.

Pushing never blocks the caller: each client has a bounded queue (oldest message dropped when
full) drained by its own sender task. Imports only ``dg_link_helper.events``, the stdlib and
``websockets``.

Threading: create and use the server on the asyncio loop thread that runs the pipeline. A
floating window (which must own the main thread on macOS) just loads ``server.url``.
"""

from __future__ import annotations

import asyncio
import email.utils
import json
import logging
import secrets
import socket
import webbrowser
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response

from dg_link_helper.events import (
    CARD_ANSWER,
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
# Per-client queue; when a client falls this far behind, its oldest messages are dropped.
CLIENT_QUEUE = 256
MAX_CLIENT_MESSAGE_BYTES = 4096  # the page only sends small control messages
CLOSE_TIMEOUT_S = 2.0

log = logging.getLogger("dg_link_helper.display.web")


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


def _response(status: int, reason: str, body: bytes, content_type: str, port: int) -> Response:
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
    return Response(status, reason, headers, body)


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
    ) -> None:
        # opener(url) opens an approved link; resolved at call time so tests can patch it.
        self._opener = opener
        # Called when the page's close button is pressed (the floating window uses it).
        self._on_close = on_close
        self.token = secrets.token_urlsafe(24)
        self._server: Server | None = None
        self._port = 0
        self._seq = 0
        self._cards: deque[tuple[int, str]] = deque(maxlen=CARD_BUFFER)
        self._debug: deque[tuple[int, str]] = deque(maxlen=DEBUG_BUFFER)
        self._transcript: deque[tuple[int, str]] = deque(maxlen=TRANSCRIPT_BUFFER)
        self._status: tuple[int, str] | None = None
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
        )

    async def close(self) -> None:
        """Stop serving and close every client connection."""
        if self._server is None:
            return
        server, self._server = self._server, None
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
        if isinstance(event, TranscriptEvent) and not event.is_final:
            return
        message = event.to_json()
        self._seq += 1
        entry = (self._seq, message)
        if isinstance(event, CardEvent):
            self._cards.append(entry)
            if event.kind == CARD_ANSWER:
                self._card_urls.update(link.url for link in event.links)
        elif isinstance(event, DebugEvent):
            self._debug.append(entry)
        elif isinstance(event, TranscriptEvent):
            self._transcript.append(entry)
        elif isinstance(event, StatusEvent):
            self._status = entry
        else:
            raise TypeError(f"unsupported event: {type(event).__name__}")
        for queue in self._clients:
            self._enqueue(queue, message)

    def _enqueue(self, queue: asyncio.Queue[str], message: str) -> None:
        """Put without waiting; a full queue (slow client) loses its oldest message."""
        if queue.full():
            queue.get_nowait()
            self.dropped += 1
        queue.put_nowait(message)

    def _replay(self) -> list[str]:
        """Buffered messages in the order they were pushed."""
        entries = [*self._cards, *self._debug, *self._transcript]
        if self._status is not None:
            entries.append(self._status)
        return [message for _, message in sorted(entries)]

    # ---------- HTTP ----------

    def _process_request(self, connection: ServerConnection, request: Request) -> Response | None:
        """Serve static files; let only token + same-origin requests upgrade on WS_PATH."""
        port = self._port
        if _single_header(request.headers, "Host") != f"{HOST}:{port}":
            return _response(403, "Forbidden", b"Forbidden\n", "text/plain; charset=utf-8", port)
        parts = urlsplit(request.path)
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
            return _response(404, "Not Found", b"Not found\n", "text/plain; charset=utf-8", port)
        name, content_type = static
        return _response(200, "OK", (STATIC_DIR / name).read_bytes(), content_type, port)

    # ---------- WebSocket ----------

    async def _handler(self, connection: ServerConnection) -> None:
        queue: asyncio.Queue[str] = asyncio.Queue(CLIENT_QUEUE)
        for message in self._replay():  # snapshot + register with no await in between
            self._enqueue(queue, message)
        self._clients.add(queue)
        sender = asyncio.create_task(self._send_loop(connection, queue))
        try:
            async for message in connection:
                await self._on_message(message)
        except ConnectionClosed:
            pass
        finally:
            self._clients.discard(queue)
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)

    @staticmethod
    async def _send_loop(connection: ServerConnection, queue: asyncio.Queue[str]) -> None:
        try:
            while True:
                await connection.send(await queue.get())
        except ConnectionClosed:
            pass

    async def _on_message(self, message: str | bytes) -> None:
        """Handle a control message from the page: open an approved link, or close."""
        if not isinstance(message, str):
            return
        try:
            data = json.loads(message)
        except json.JSONDecodeError:
            return
        if not isinstance(data, dict):
            return
        if data.get("type") == "open":
            url = data.get("url")
            if isinstance(url, str) and url in self._card_urls:
                opener = self._opener or webbrowser.open
                await asyncio.to_thread(opener, url)
            else:
                log.warning("web display: refused to open a link that is not on a card")
        elif data.get("type") == "close" and self._on_close is not None:
            self._on_close()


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
