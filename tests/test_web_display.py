"""T30: web display (local WebSocket server + static card page) and `--ui` wiring.

No browser and no network beyond 127.0.0.1: a fake WebSocket client (the `websockets` client
library) and raw HTTP over asyncio streams stand in for the page.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import json
import os
import re
import signal
import statistics
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from live_answer_assist import cli
from live_answer_assist.display.web import server as server_mod
from live_answer_assist.display.web.server import (
    CARD_BUFFER,
    CLIENT_QUEUE,
    HOST,
    STATIC_DIR,
    TRANSCRIPT_BUFFER,
    EventServer,
    WebDisplay,
)
from live_answer_assist.events import (
    CardEvent,
    DebugEvent,
    DraftLink,
    EventError,
    Link,
    StatusEvent,
    TranscriptEvent,
    parse_event,
)
from tests.fakes import ends_stopped
from tests.test_cli import (  # noqa: F401  (fixtures)
    DIAR,
    QUESTION,
    FakeStt,
    _replay_args,
    _restore_logging,
    fakes,
    keys,
)

REPO = Path(__file__).resolve().parent.parent
WEB_PKG = REPO / "live_answer_assist" / "display" / "web"
EVIL = "https://evil.example.com/secret-pricing"


# ---------- helpers ----------

def _card(cid: str = "c1", url: str = DIAR, **kw: Any) -> CardEvent:
    base = dict(id=cid, question="How do I label speakers?", say="Turn on diarization.",
                links=[Link("Speaker Diarization", url)], confidence=0.9, latency_ms=1800.0)
    base.update(kw)
    return CardEvent(**base)


def _no_answer(cid: str = "n1") -> CardEvent:
    return CardEvent(id=cid, question="Why is Japanese worse?", kind="no_answer", ask="Research")


def _debug(cid: str = "n1") -> DebugEvent:
    return DebugEvent(id=cid, question="Why is Japanese worse?", draft_say="Draft text.",
                      draft_links=[DraftLink("Secret", EVIL, False)], ask="Research",
                      critic_score=6, threshold=8, outcome="no_answer",
                      reason="critic_rejected: score=6 < min_score=8")


def _final(text: str, speaker: str = "customer") -> TranscriptEvent:
    return TranscriptEvent(speaker=speaker, text=text, is_final=True, utterance_end=True)


def _connect(server: EventServer, token: str | None = None, origin: str | None = "same"):
    query = "" if token == "" else f"?token={server.token if token is None else token}"
    return connect(
        f"ws://{HOST}:{server.port}/ws{query}",
        origin=server.origin if origin == "same" else origin,
        proxy=None,
        open_timeout=5,
        close_timeout=0.5,  # a client that stopped reading can't finish the close handshake
    )


async def _recv(ws, timeout: float = 2.0) -> str:
    return await asyncio.wait_for(ws.recv(), timeout)


async def _http(server: EventServer, path: str, host: str | None = None,
                extra: str = "") -> tuple[int, dict[str, str], bytes]:
    reader, writer = await asyncio.open_connection(HOST, server.port)
    host = host if host is not None else f"{HOST}:{server.port}"
    writer.write(f"GET {path} HTTP/1.1\r\nHost: {host}\r\n{extra}\r\n".encode())
    await writer.drain()
    raw = await asyncio.wait_for(reader.read(), 5)
    writer.close()
    await writer.wait_closed()
    head, _, body = raw.partition(b"\r\n\r\n")
    lines = head.decode("latin-1").split("\r\n")
    status = int(lines[0].split()[1])
    headers = {k.lower(): v.strip() for k, _, v in (line.partition(":") for line in lines[1:])}
    return status, headers, body


def _serve(test):
    """Run `await test(server)` with a started server, always closing it."""
    async def main() -> Any:
        server = EventServer()
        await server.start()
        try:
            return await test(server)
        finally:
            await server.close()

    return asyncio.run(main())


async def _wait_for(predicate, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


# ---------- StatusEvent ----------

def test_status_event_round_trips_and_dispatches() -> None:
    event = StatusEvent(message="listening (Ctrl-C to stop)", state="listening")
    data = json.loads(event.to_json())
    assert data == {"message": "listening (Ctrl-C to stop)", "state": "listening",
                    "type": "status", "v": 1}
    assert parse_event(event.to_json()) == event
    assert StatusEvent.from_json('{"type": "status", "v": 1, "message": "x", "new": 1}').state \
        == "info"


@pytest.mark.parametrize("bad", [
    {"type": "status", "v": 1, "message": "x", "state": "dancing"},
    {"type": "status", "v": 1, "message": 3},
    {"type": "status", "v": 2, "message": "x"},
    {"type": "status", "v": 1},
])
def test_status_event_rejects_bad_input(bad) -> None:
    with pytest.raises(EventError):
        parse_event(json.dumps(bad))


# ---------- pushing ----------

def test_client_receives_events_in_order_as_valid_json() -> None:
    events = [StatusEvent("listening", "listening"), _final("Hi there", "rep"),
              _final("Why is Japanese worse?"), _card(), _no_answer(), _debug()]

    async def test(server: EventServer) -> list[str]:
        async with _connect(server) as ws:
            for event in events:
                server.push(event)
            server.push(TranscriptEvent(speaker="customer", text="interim"))  # not pushed
            server.push(StatusEvent("done", "stopped"))
            return [await _recv(ws) for _ in range(len(events) + 1)]

    received = _serve(test)
    parsed = [parse_event(message) for message in received]
    assert parsed == events + [StatusEvent("done", "stopped")]
    assert all(json.loads(m)["v"] == 1 for m in received)


def test_every_client_gets_every_event() -> None:
    async def test(server: EventServer) -> tuple[str, str]:
        async with _connect(server) as a, _connect(server) as b:
            await _wait_for(lambda: len(server._clients) == 2)
            server.push(_card())
            return await _recv(a), await _recv(b)

    first, second = _serve(test)
    assert first == second == _card().to_json()


def test_engine_to_client_hop_under_50ms() -> None:
    """Median push -> client receive time over many cards (the UI hop budget is 50 ms)."""
    async def test(server: EventServer) -> list[float]:
        hops = []
        async with _connect(server) as ws:
            await _wait_for(lambda: len(server._clients) == 1)
            for i in range(40):
                start = time.perf_counter()
                server.push(_card(f"c{i}"))
                assert json.loads(await _recv(ws))["id"] == f"c{i}"
                hops.append((time.perf_counter() - start) * 1000.0)
        return hops

    hops = _serve(test)
    assert statistics.median(hops) < 50.0, hops


def test_late_client_gets_replay_buffer_in_order() -> None:
    async def test(server: EventServer) -> list[str]:
        for i in range(CARD_BUFFER + 3):
            server.push(_card(f"c{i}"))
            server.push(DebugEvent(id=f"c{i}", outcome="card"))
        for i in range(TRANSCRIPT_BUFFER + 7):
            server.push(_final(f"line {i}"))
        server.push(StatusEvent("loading", "info"))
        server.push(StatusEvent("listening", "listening"))
        async with _connect(server) as ws:
            got = []
            while True:
                try:
                    got.append(await _recv(ws, 0.3))
                except asyncio.TimeoutError:
                    return got

    got = [parse_event(m) for m in _serve(test)]
    cards = [e.id for e in got if isinstance(e, CardEvent)]
    debug = [e.id for e in got if isinstance(e, DebugEvent)]
    lines = [e.text for e in got if isinstance(e, TranscriptEvent)]
    status = [e for e in got if isinstance(e, StatusEvent)]
    assert cards == [f"c{i}" for i in range(3, CARD_BUFFER + 3)]
    assert set(cards) <= set(debug)  # every buffered card keeps its debug panel
    assert lines == [f"line {i}" for i in range(7, TRANSCRIPT_BUFFER + 7)]
    # the last STATUS_BUFFER status lines (T43d), newest last
    assert status == [StatusEvent("loading", "info"), StatusEvent("listening", "listening")]
    # original push order is kept (each card before its debug, transcript after the cards)
    kinds = [type(e).__name__ for e in got]
    assert kinds.index("TranscriptEvent") > max(i for i, k in enumerate(kinds) if k == "CardEvent")
    assert kinds[-1] == "StatusEvent"


def test_slow_client_never_blocks_push_and_others_keep_up() -> None:
    big = "x" * 20_000

    async def test(server: EventServer) -> tuple[float, int, str]:
        # The slow client never reads; flow control stops it reading from the socket.
        async with _connect(server) as slow, _connect(server) as fast:
            await _wait_for(lambda: len(server._clients) == 2)
            start = time.perf_counter()
            for i in range(CLIENT_QUEUE * 4):
                server.push(_final(f"{i} {big}"))
            elapsed = time.perf_counter() - start
            server.push(_card("last"))
            last = ""
            while '"last"' not in last:
                last = await _recv(fast, 5.0)
            del slow
            return elapsed, server.dropped, last

    elapsed, dropped, last = _serve(test)
    assert elapsed < 1.0  # push is synchronous and never waits on a client
    assert dropped > 0  # the slow client lost its oldest messages instead
    assert parse_event(last).id == "last"


def test_web_display_routes_show_status_transcript_and_echoes_status() -> None:
    echoed: list[str] = []

    async def test(server: EventServer) -> list[Any]:
        display = WebDisplay(server, echo=echoed.append)
        async with _connect(server) as ws:
            await _wait_for(lambda: len(server._clients) == 1)
            display.status("listening (Ctrl-C to stop)", state="listening")
            display.transcript(_final("Hello"))
            display.show(_card())
            return [parse_event(await _recv(ws)) for _ in range(3)]

    got = _serve(test)
    assert got == [StatusEvent("listening (Ctrl-C to stop)", "listening"), _final("Hello"),
                   _card()]
    assert echoed == ["listening (Ctrl-C to stop)"]


# ---------- access control ----------

@pytest.mark.parametrize("token", ["", "wrong", "x" * 32])
def test_wrong_or_missing_token_rejected(token) -> None:
    async def test(server: EventServer) -> int:
        with pytest.raises(InvalidStatus) as exc:
            async with _connect(server, token=token):
                pass
        return exc.value.response.status_code

    assert _serve(test) == 403


@pytest.mark.parametrize("origin", [None, "http://evil.example.com", "null",
                                    "http://localhost:1", "http://127.0.0.1"])
def test_bad_origin_rejected(origin) -> None:
    async def test(server: EventServer) -> int:
        with pytest.raises(InvalidStatus) as exc:
            async with _connect(server, origin=origin):
                pass
        return exc.value.response.status_code

    assert _serve(test) == 403


def test_wrong_host_header_rejected_for_page_and_socket() -> None:
    async def test(server: EventServer) -> list[int]:
        statuses = []
        for host in (f"evil.example.com:{server.port}", f"localhost:{server.port}", ""):
            status, _, _ = await _http(server, "/", host=host)
            statuses.append(status)
        return statuses

    assert _serve(test) == [403, 403, 403]


def test_binds_only_127_0_0_1_on_a_random_port() -> None:
    async def test(server: EventServer) -> list[tuple]:
        return [sock.getsockname() for sock in server.sockets]

    names = _serve(test)
    assert names and all(name[0] == "127.0.0.1" and name[1] > 0 for name in names)
    assert HOST == "127.0.0.1"
    # No way to pass another host: neither the constructor nor start() take one.
    assert "host" not in inspect.signature(EventServer).parameters
    assert list(inspect.signature(EventServer.start).parameters) == ["self"]


def test_each_server_has_its_own_token_and_url() -> None:
    a, b = EventServer(), EventServer()
    assert a.token != b.token and len(a.token) >= 24


def test_url_contains_token_and_closed_server_refuses() -> None:
    async def main() -> tuple[str, int]:
        server = EventServer()
        await server.start()
        url, port = server.url, server.port
        await server.close()
        await server.close()  # idempotent
        with pytest.raises(OSError):
            await asyncio.open_connection(HOST, port)
        return url, port

    url, port = asyncio.run(main())
    parts = urlsplit(url)
    assert (parts.scheme, parts.hostname, parts.port) == ("http", "127.0.0.1", port)
    assert parts.query.startswith("token=")


# ---------- link opening ----------

def test_open_only_allowlisted_card_links(monkeypatch) -> None:
    opened: list[str] = []
    monkeypatch.setattr(server_mod.webbrowser, "open", opened.append)

    async def test(server: EventServer) -> None:
        server.push(_card(url=DIAR))
        server.push(_no_answer())
        server.push(_debug())  # its draft URL (EVIL) must never open
        async with _connect(server) as ws:
            for url in (EVIL, "https://unknown.example.com/x", DIAR + "?x=1", "javascript:1"):
                await ws.send(json.dumps({"type": "open", "url": url}))
            await ws.send(json.dumps({"type": "open", "url": 42}))
            await ws.send("not json")
            await ws.send(b"\x00binary")
            await ws.send(json.dumps({"type": "open", "url": DIAR}))
            await _wait_for(lambda: opened)
            await asyncio.sleep(0.05)

    _serve(test)
    assert opened == [DIAR]


def test_close_message_calls_on_close() -> None:
    closed: list[bool] = []

    async def main() -> None:
        server = EventServer(on_close=lambda: closed.append(True))
        await server.start()
        try:
            async with _connect(server) as ws:
                await ws.send(json.dumps({"type": "close"}))
                await _wait_for(lambda: closed)
        finally:
            await server.close()

    asyncio.run(main())
    assert closed == [True]


# ---------- static files ----------

STATIC_NAMES = ("index.html", "app.css", "app.js")


def _static(name: str) -> str:
    return (STATIC_DIR / name).read_text(encoding="utf-8")


def test_static_files_exist_and_are_packaged() -> None:
    for name in STATIC_NAMES:
        assert (STATIC_DIR / name).is_file()
    pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    assert '"live_answer_assist.display.web" = ["static/*"]' in pyproject
    assert re.search(r'"websockets>=[\d.]+"', pyproject)


@pytest.mark.parametrize("name", STATIC_NAMES)
def test_static_files_have_no_external_urls(name) -> None:
    text = _static(name)
    assert "http://" not in text and "https://" not in text
    assert not re.search(r"(?:src|href)\s*=\s*[\"']?\s*//", text)  # protocol-relative
    assert "@import" not in text and "@font-face" not in text
    assert not re.search(r"url\(", text)
    assert "fonts.googleapis" not in text and "cdn" not in text.lower()


def test_page_has_no_inline_script_or_style_or_handlers() -> None:
    html = _static("index.html")
    scripts = re.findall(r"<script\b([^>]*)>(.*?)</script>", html, re.S)
    assert scripts == [(' src="app.js" defer', "")]
    assert "<style" not in html
    assert not re.search(r"\sstyle\s*=", html)
    assert not re.search(r"\son[a-z]+\s*=", html)
    assert "target=" not in html


def test_page_js_never_injects_html_or_opens_arbitrary_urls() -> None:
    js = _static("app.js")
    for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(",
                   "new Function", "window.open", "_blank", "location.href =", ".href ="):
        assert banned not in js, banned
    assert not re.search(r"\.target\s*=|setAttribute\(\s*[\"']target", js)
    assert "textContent" in js
    # links are buttons that ask the server to open the URL
    assert 'send({ type: "open", url: link.url })' in js
    # the raw utterance is never rendered
    assert "utterance" not in js


def test_page_look_and_controls() -> None:
    css, js, html = _static("app.css"), _static("app.js"), _static("index.html")
    for color in ("#0B0B0C", "#141416", "#26262A", "#13EF93"):
        assert color in css
    assert "border-radius: var(--radius)" in css and "--radius: 12px" in css
    assert "prefers-reduced-motion" in css
    assert "font-weight: 600" not in css and "font-weight: 700" not in css and "bold" not in css
    sizes = {int(n) for n in re.findall(r"font(?:-size)?:[^;]*?(\d+)px", css)}
    assert min(sizes) == 12 and 14 in sizes
    for control in ("btn-see-through", "btn-transcript", "btn-collapse", "btn-close", "orb"):
        assert f'id="{control}"' in html
    assert 'id="transcript" class="transcript" aria-label="Live transcript" hidden' in html
    assert "localStorage" in js and 'e.key.toLowerCase() === "t"' in js and "e.metaKey" in js
    assert 'min="20" max="100"' in html
    assert "No approved answer — ask: " in js and "DEBUG — draft, not approved" in js
    assert '"Customer" : "You"' in js
    assert "MAX_ITEMS = 10" in js


def test_page_and_assets_served_with_strict_headers() -> None:
    async def test(server: EventServer) -> dict[str, tuple[int, dict[str, str], bytes]]:
        return {path: await _http(server, path) for path in ("/", "/app.css", "/app.js")}

    responses = _serve(test)
    types = {"/": "text/html", "/app.css": "text/css", "/app.js": "text/javascript"}
    for path, (status, headers, body) in responses.items():
        assert status == 200, path
        assert headers["content-type"].startswith(types[path])
        assert headers["cache-control"] == "no-store"
        assert headers["x-content-type-options"] == "nosniff"
        assert headers["referrer-policy"] == "no-referrer"
        csp = headers["content-security-policy"]
        assert "default-src 'none'" in csp and "script-src 'self'" in csp
        assert "unsafe-inline" not in csp and "unsafe-eval" not in csp
        assert re.search(r"connect-src ws://127\.0\.0\.1:\d+(;|$)", csp)
        assert "server" not in headers
    assert responses["/"][2] == (STATIC_DIR / "index.html").read_bytes()


@pytest.mark.parametrize("path", [
    "/../server.py", "/static/../server.py", "/%2e%2e/server.py", "/..%2fserver.py",
    "/server.py", "/static/app.js", "/__init__.py", "/app.js/", "//etc/passwd",
    "/index.html/../../server.py", "/favicon.ico", "/ws/../app.js",
])
def test_unknown_paths_and_traversal_return_404(path) -> None:
    async def test(server: EventServer) -> int:
        status, _, body = await _http(server, path)
        assert b"import" not in body
        return status

    assert _serve(test) == 404


def test_upgrade_on_a_page_path_is_refused() -> None:
    async def test(server: EventServer) -> int:
        with pytest.raises(InvalidStatus) as exc:
            async with connect(f"ws://{HOST}:{server.port}/?token={server.token}",
                               origin=server.origin, proxy=None):
                pass
        return exc.value.response.status_code

    assert _serve(test) == 404


# ---------- import rule ----------

def test_web_display_imports_only_events_stdlib_and_websockets() -> None:
    """server.py: events + stdlib + websockets; window.py: also webview and server.py."""
    for path in sorted(WEB_PKG.rglob("*.py")):
        window = path.name == "window.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0, (path, "relative import")
                names = [node.module or ""]
            else:
                continue
            for name in names:
                top = name.split(".")[0]
                ok = (name == "live_answer_assist.events" or top == "websockets"
                      or top in sys.stdlib_module_names or top == "__future__"
                      or (window and name in ("webview", "live_answer_assist.display.web.server")))
                assert ok, (path.name, name)


# ---------- cli ----------

def test_ui_flag_choices_and_default(capsys) -> None:
    parser = cli.build_parser()
    assert parser.parse_args(["--live"]).ui == "terminal"
    assert parser.parse_args(["--live", "--ui", "browser"]).ui == "browser"
    with pytest.raises(SystemExit):
        parser.parse_args(["--live", "--ui", "web"])
    assert "invalid choice" in capsys.readouterr().err


def test_ui_window_without_pywebview_exits_2_with_install_hint(fakes, monkeypatch, capsys):
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: None)
    assert cli.main(_replay_args(fakes, "--ui", "window")) == 2
    err = capsys.readouterr().err.strip().splitlines()
    assert err == ["live-answer-assist: error: --ui window needs pywebview: "
                   ".venv/bin/pip install -e '.[ui]'"]
    assert not FakeStt.instances


def test_ui_window_with_broken_pywebview_import_exits_2_with_install_hint(
        fakes, monkeypatch, capsys):
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setitem(sys.modules, "webview", None)  # import webview -> ImportError
    assert cli.main(_replay_args(fakes, "--ui", "window")) == 2
    err = capsys.readouterr().err.strip().splitlines()
    assert err == ["live-answer-assist: error: --ui window needs pywebview: "
                   ".venv/bin/pip install -e '.[ui]'"]
    assert not FakeStt.instances


def test_ui_window_check_needs_no_keys(monkeypatch, capsys, tmp_path):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: None)
    code = cli.main(["--replay", str(tmp_path / "x.wav"), "--ui", "window"])
    assert code == 2 and "pip install -e '.[ui]'" in capsys.readouterr().err


def test_ui_terminal_unchanged(fakes, monkeypatch, capsys):
    opened: list[str] = []
    monkeypatch.setattr(cli.webbrowser, "open", opened.append)
    assert cli.main(_replay_args(fakes, "--ui", "terminal")) == 0
    out = capsys.readouterr().out
    assert out.count("ANSWER:") == 1 and f"Q: {QUESTION}" in out
    assert "card page:" not in out and opened == []
    assert out.rstrip().endswith("replay finished")


def _browser_run(fakes, monkeypatch, *extra: str) -> dict[str, Any]:
    """Run `--ui browser --autostart` with a fake page that connects once STT starts.

    `messages` holds the event messages only (the start screen's `app` messages, T64, are
    left out); with --autostart the app exits when the replay ends."""
    state: dict[str, Any] = {"opened": [], "messages": [], "servers": []}
    monkeypatch.setattr(cli.webbrowser, "open", state["opened"].append)
    real_server = cli.EventServer

    def make_server(**kw: Any) -> EventServer:
        server = real_server(**kw)
        state["servers"].append(server)
        return server

    monkeypatch.setattr(cli, "EventServer", make_server)

    async def page() -> None:
        url = state["opened"][0]
        parts = urlsplit(url)
        ws = await connect(f"ws://{parts.netloc}/ws?{parts.query}",
                           origin=f"http://{parts.netloc}", proxy=None)

        async def collect() -> None:
            try:
                async for message in ws:
                    if json.loads(message).get("type") != "app":
                        state["messages"].append(message)
            except Exception:
                pass

        state["task"] = asyncio.create_task(collect())
        server = state["servers"][0]
        await _wait_for(lambda: len(server._clients) == 1)

    FakeStt.action = page
    state["code"] = cli.main(_replay_args(fakes, "--ui", "browser", "--autostart", *extra))
    return state


def test_ui_browser_serves_cards_transcript_and_status(fakes, monkeypatch, capsys):
    state = _browser_run(fakes, monkeypatch)
    out, err = capsys.readouterr()
    assert state["code"] == 0, err
    server = state["servers"][0]
    assert state["opened"] == [server.url]
    assert out.count(f"card page: {server.url}") == 1
    assert "ANSWER:" not in out  # cards go to the page, status lines to the terminal
    assert "replay finished" in out
    events = [parse_event(m) for m in state["messages"]]
    cards = [e for e in events if isinstance(e, CardEvent)]
    assert len(cards) == 1 and cards[0].question == QUESTION
    assert cards[0].links[0].url == DIAR
    lines = [(e.speaker, e.text) for e in events if isinstance(e, TranscriptEvent)]
    assert lines == [("rep", "Hi, thanks for joining."), ("customer", QUESTION)]
    assert all(e.is_final for e in events if isinstance(e, TranscriptEvent))
    states = [e.state for e in events if isinstance(e, StatusEvent)]
    assert "listening" in states and states[-1] == "stopped"
    # the transcript line arrives before the card it triggered
    kinds = [type(e).__name__ for e in events]
    assert kinds.index("CardEvent") > max(i for i, k in enumerate(kinds) if k == "TranscriptEvent")
    # the server is shut down at the end
    with pytest.raises(OSError):
        asyncio.run(asyncio.open_connection(HOST, server.port))


def test_ui_browser_debug_events_reach_the_page(fakes, monkeypatch, capsys):
    state = _browser_run(fakes, monkeypatch, "--debug")
    assert state["code"] == 0
    events = [parse_event(m) for m in state["messages"]]
    card = next(e for e in events if isinstance(e, CardEvent))
    debug = next(e for e in events if isinstance(e, DebugEvent))
    assert debug.id == card.id and debug.outcome == "card"


def test_ui_browser_ctrl_c_stops_server_cleanly(fakes, monkeypatch, capsys):
    servers: list[EventServer] = []
    real_server = cli.EventServer

    def make_server(**kw: Any) -> EventServer:
        servers.append(real_server(**kw))
        return servers[-1]

    async def interrupt() -> None:
        os.kill(os.getpid(), signal.SIGINT)
        await asyncio.sleep(5)

    monkeypatch.setattr(cli, "EventServer", make_server)
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: True)
    FakeStt.action = interrupt
    code = cli.main(_replay_args(fakes, "--ui", "browser", "--autostart"))
    out, err = capsys.readouterr()
    assert code == 0 and "Traceback" not in err
    assert ends_stopped(out)
    assert fakes["closed"]
    with pytest.raises(OSError):
        asyncio.run(asyncio.open_connection(HOST, servers[0].port))


def test_ui_browser_error_pushes_error_status_and_exits_1(fakes, monkeypatch, capsys):
    from live_answer_assist.engine.stt import SttError

    statuses: list[tuple[str, str]] = []
    real_status = WebDisplay.status

    def record(self, msg: str, state: str = "info") -> None:
        statuses.append((msg, state))
        real_status(self, msg, state)

    async def fail() -> None:
        raise SttError("boom dg-test-SECRET-123")

    monkeypatch.setattr(WebDisplay, "status", record)
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: True)
    FakeStt.action = fail
    assert cli.main(_replay_args(fakes, "--ui", "browser", "--autostart")) == 1
    assert ("error: SttError", "error") in statuses
    assert all("SECRET" not in msg for msg, _ in statuses)


# ---------- transcript tee ----------

def test_tee_finals_passes_everything_and_sinks_only_finished_utterances() -> None:
    events = [
        TranscriptEvent(speaker="customer", text="Can you", is_final=False),
        TranscriptEvent(speaker="customer", text="Can you send", is_final=True),
        _final("Can you send the docs?"),
        _final("   ", "rep"),
        _final("Sure.", "rep"),
    ]
    sunk: list[TranscriptEvent] = []

    def sink(event: TranscriptEvent) -> None:
        sunk.append(event)
        if event.speaker == "rep":
            raise RuntimeError("display broke")

    async def gen():
        for event in events:
            yield event

    async def main() -> list[TranscriptEvent]:
        return [e async for e in cli.tee_finals(gen(), sink)]

    assert asyncio.run(main()) == events
    assert [e.text for e in sunk] == ["Can you send the docs?", "Sure."]
