"""T30 tester gap tests: web display security edges, link opening, replay buffer, static assets,
event parsing, and fold-in edges. Fake clients over 127.0.0.1 only; no browser, no network."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from live_answer_assist import cli
from live_answer_assist.display.terminal import defang, defang_text
from live_answer_assist.display.web.server import (
    CARD_BUFFER,
    HOST,
    MAX_CLIENT_MESSAGE_BYTES,
    STATIC_DIR,
    EventServer,
)
from live_answer_assist.engine.core import Core
from live_answer_assist.events import (
    CardEvent,
    DebugEvent,
    DraftLink,
    Link,
    StatusEvent,
    TranscriptEvent,
    parse_event,
)
from tests.fakes import critic_json
from tests.test_debug import _core_run, _customer
from tests.test_no_answer import (  # noqa: F401  (checker is a fixture)
    UTTERANCE,
    _llm,
    _pipeline,
    card_text,
    checker,
)
from tests.test_web_display import (
    DIAR,
    EVIL,
    _card,
    _connect,
    _debug,
    _final,
    _http,
    _no_answer,
    _recv,
    _serve,
    _wait_for,
)

APPROVED_2 = "https://developers.deepgram.com/docs/smart-format"  # only ever in a debug draft
WS_KEY = "dGhlIHNhbXBsZSBub25jZQ=="


# ---------- helpers ----------

async def _raw(server: EventServer, data: bytes, limit: int = 4096) -> bytes:
    """Send raw bytes, return what the server answers (until it closes)."""
    reader, writer = await asyncio.open_connection(HOST, server.port)
    writer.write(data)
    await writer.drain()
    try:
        out = await asyncio.wait_for(reader.read(limit), 3)
    except asyncio.TimeoutError:
        out = b""
    writer.close()
    try:
        await writer.wait_closed()
    except (ConnectionError, OSError):
        pass
    return out


def _status(raw: bytes) -> int:
    return int(raw.split(b"\r\n", 1)[0].split()[1]) if raw.startswith(b"HTTP/") else 0


def _upgrade(server: EventServer, path: str, *, method: str = "GET", host: str | None = None,
             origin: str | None = "same", extra: str = "") -> bytes:
    lines = [f"{method} {path} HTTP/1.1"]
    if host != "":
        lines.append(f"Host: {host if host is not None else f'{HOST}:{server.port}'}")
    if origin is not None:
        lines.append(f"Origin: {server.origin if origin == 'same' else origin}")
    lines += ["Upgrade: websocket", "Connection: Upgrade", f"Sec-WebSocket-Key: {WS_KEY}",
              "Sec-WebSocket-Version: 13"]
    return ("\r\n".join(lines) + "\r\n" + extra + "\r\n").encode()


async def _drain(ws, quiet: float = 0.3) -> list[str]:
    got = []
    while True:
        try:
            got.append(await _recv(ws, quiet))
        except asyncio.TimeoutError:
            return got


# ---------- 1. WebSocket access control edges ----------

def test_valid_raw_upgrade_is_accepted() -> None:
    """Sanity check for the raw helper: a correct handshake gets 101."""
    async def test(server: EventServer) -> int:
        return _status(await _raw(server, _upgrade(server, f"/ws?token={server.token}")))

    assert _serve(test) == 101


@pytest.mark.parametrize("path", [
    "/ws?tok={t}", "/ws?x={t}", "/ws?token={t}&token={t}", "/ws?token={t}x",
    "/ws?token=x{t}", "/ws?Token={t}", "/ws?token={t}%00", "/ws?token=%20{t}",
])
def test_token_in_the_wrong_param_or_altered_is_403(path) -> None:
    async def test(server: EventServer) -> int:
        return _status(await _raw(server, _upgrade(server, path.format(t=server.token))))

    assert _serve(test) == 403


@pytest.mark.parametrize("path", [
    "/ws/{t}", "/ws/?token={t}", "/WS?token={t}", "/ws;token={t}", "/{t}", "/ws/../ws?token={t}",
])
def test_token_on_another_path_is_404(path) -> None:
    async def test(server: EventServer) -> int:
        return _status(await _raw(server, _upgrade(server, path.format(t=server.token))))

    assert _serve(test) == 404


@pytest.mark.parametrize("extra", [
    "Authorization: Bearer {t}\r\n", "Cookie: token={t}\r\n", "Sec-WebSocket-Protocol: {t}\r\n",
])
def test_token_in_a_header_instead_of_the_query_is_403(extra) -> None:
    async def test(server: EventServer) -> int:
        return _status(await _raw(server, _upgrade(server, "/ws",
                                                   extra=extra.format(t=server.token))))

    assert _serve(test) == 403


@pytest.mark.parametrize("origin", [
    "{o}/", "https://127.0.0.1:{p}", "http://localhost:{p}", "http://127.0.0.1:{q}",
    "HTTP://127.0.0.1:{p}", "http://127.0.0.1:{p}.evil.com", "", "file://",
])
def test_origin_variants_rejected(origin) -> None:
    async def test(server: EventServer) -> int:
        value = origin.format(o=server.origin, p=server.port, q=server.port + 1)
        return _status(await _raw(server, _upgrade(server, f"/ws?token={server.token}",
                                                   origin=value)))

    assert _serve(test) == 403


def test_missing_or_duplicated_origin_rejected() -> None:
    async def test(server: EventServer) -> list[int]:
        path = f"/ws?token={server.token}"
        missing = await _raw(server, _upgrade(server, path, origin=None))
        dup = await _raw(server, _upgrade(server, path, extra=f"Origin: {server.origin}\r\n"))
        return [_status(missing), _status(dup)]

    assert _serve(test) == [403, 403]


@pytest.mark.parametrize("host", [
    "localhost:{p}", "127.0.0.1", "127.0.0.1:{q}", "127.0.0.1:{p}.evil.com", "evil.com:{p}",
    "[::1]:{p}", "0.0.0.0:{p}", "",
])
def test_wrong_host_on_socket_upgrade_with_valid_token_is_403(host) -> None:
    """DNS rebinding: a page on evil.com resolved to 127.0.0.1 sends its own Host header."""
    async def test(server: EventServer) -> int:
        value = host.format(p=server.port, q=server.port + 1)
        return _status(await _raw(server, _upgrade(server, f"/ws?token={server.token}",
                                                   host=value)))

    assert _serve(test) == 403


def test_duplicated_host_header_is_403() -> None:
    async def test(server: EventServer) -> int:
        extra = f"Host: {HOST}:{server.port}\r\n"
        return _status(await _raw(server, _upgrade(server, f"/ws?token={server.token}",
                                                   extra=extra)))

    assert _serve(test) == 403


@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE", "OPTIONS", "PATCH"])
def test_non_get_upgrade_on_ws_path_never_opens_a_socket(method) -> None:
    async def test(server: EventServer) -> int:
        return _status(await _raw(server, _upgrade(server, f"/ws?token={server.token}",
                                                   method=method)))

    status = _serve(test)
    assert status != 101 and 400 <= status < 500


@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE", "OPTIONS"])
def test_non_get_methods_on_pages_are_refused(method) -> None:
    async def test(server: EventServer) -> int:
        raw = await _raw(server, f"{method} /app.js HTTP/1.1\r\nHost: {HOST}:{server.port}\r\n"
                                 "Content-Length: 0\r\n\r\n".encode())
        return _status(raw)

    assert _serve(test) in (403, 404, 405)


@pytest.mark.parametrize("path", [
    "/static/../cli.py", "/static/../../cli.py", "/..%2F..%2Fcli.py", "/%2E%2E/%2E%2E/cli.py",
    "/%2e%2e%2f%2e%2e%2fpyproject.toml", "/etc/passwd", "/Users/x/.ssh/id_rsa",
    "/./app.js", "/APP.JS", "/app.js%00", "/..\\server.py", "/app.css/..", "/%2fapp.js",
    "/index.html%2f..%2fserver.py", "/static/index.html", "/server.py%23", "/.git/config",
    "/static/", "/ws.py", "/app.js.map",
])
def test_more_traversal_and_absolute_paths_are_404(path) -> None:
    async def test(server: EventServer) -> tuple[int, bytes]:
        status, _, body = await _http(server, path)
        return status, body

    status, body = _serve(test)
    assert status == 404 and body == b"Not found\n"


def test_absolute_form_request_target_never_escapes_static() -> None:
    async def test(server: EventServer) -> list[int]:
        out = []
        for target in (f"http://{HOST}:{server.port}/../cli.py",
                       f"http://{HOST}:{server.port}/%2e%2e/cli.py", "file:///etc/passwd"):
            raw = await _raw(server, f"GET {target} HTTP/1.1\r\nHost: {HOST}:{server.port}"
                                     "\r\n\r\n".encode())
            assert b"import" not in raw and b"root:" not in raw
            out.append(_status(raw))
        return out

    assert all(status in (0, 400, 404) for status in _serve(test))


def test_server_survives_garbage_and_keeps_serving() -> None:
    async def test(server: EventServer) -> tuple[int, str]:
        for junk in (b"\x16\x03\x01\x02\x00garbage\r\n\r\n", b"GET\r\n\r\n",
                     b"GET / HTTP/1.1\r\n" + b"X: " + b"a" * 20000 + b"\r\n\r\n",
                     "GET /é HTTP/1.1\r\n\r\n".encode(), b""):
            await _raw(server, junk)
        status, _, _ = await _http(server, "/app.js")
        async with _connect(server) as ws:
            server.push(_card("after"))
            return status, parse_event(await _recv(ws)).id

    assert _serve(test) == (200, "after")


# ---------- 2. open-link ----------

def _open_server(opened: list[str], **kw: Any) -> EventServer:
    return EventServer(opener=opened.append, **kw)


def _with(server: EventServer, test):
    async def main() -> Any:
        await server.start()
        try:
            return await test(server)
        finally:
            await server.close()

    return asyncio.run(main())


def test_approved_url_only_in_a_debug_draft_is_never_opened() -> None:
    opened: list[str] = []
    server = _open_server(opened)

    async def test(server: EventServer) -> None:
        server.push(_no_answer("n1"))
        server.push(DebugEvent(id="n1", draft_links=[DraftLink("Smart", APPROVED_2, True)],
                               outcome="no_answer", ask="Research"))
        server.push(_card("c1", url=DIAR))
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "open", "url": APPROVED_2}))
            await ws.send(json.dumps({"type": "open", "url": DIAR}))
            await _wait_for(lambda: opened)
            await asyncio.sleep(0.05)

    _with(server, test)
    assert opened == [DIAR]


@pytest.mark.parametrize("variant", [
    DIAR + "/", DIAR.upper(), " " + DIAR, DIAR + " ", DIAR + "#x", DIAR.replace("https", "http"),
    DIAR + "\n", "​" + DIAR, DIAR + "%00",
])
def test_near_miss_card_urls_are_refused(variant) -> None:
    opened: list[str] = []
    server = _open_server(opened)

    async def test(server: EventServer) -> None:
        server.push(_card(url=DIAR))
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "open", "url": variant}))
            await ws.send(json.dumps({"type": "open", "url": DIAR}))  # marker
            await _wait_for(lambda: opened)
            await asyncio.sleep(0.05)

    _with(server, test)
    assert opened == [DIAR]


def test_card_link_from_replay_buffer_and_evicted_card_still_open() -> None:
    """A card pushed before the page connected is openable; so is one evicted from the
    10-card buffer (URLs are remembered for the run; all were allowlisted by the engine)."""
    opened: list[str] = []
    server = _open_server(opened)

    async def test(server: EventServer) -> None:
        server.push(_card("old", url=APPROVED_2))
        for i in range(CARD_BUFFER + 2):
            server.push(_card(f"c{i}", url=DIAR))
        async with _connect(server) as ws:
            got = [parse_event(m).id for m in await _drain(ws)]
            assert "old" not in got
            await ws.send(json.dumps({"type": "open", "url": APPROVED_2}))
            await ws.send(json.dumps({"type": "open", "url": DIAR}))
            await _wait_for(lambda: len(opened) == 2)

    _with(server, test)
    assert opened == [APPROVED_2, DIAR]


@pytest.mark.parametrize("message", [
    "", "null", "[]", "42", '"open"', "NaN", "{", "[" * 2000 + "]" * 2000,
    '{"type": "open"}', '{"type": "open", "url": null}', '{"type": "open", "url": ["x"]}',
    '{"type": "open", "url": {"u": 1}}', '{"type": ["open"], "url": "x"}',
    '{"type": {"a": 1}}', '{"type": "close"}', '{"type": "unknown"}',
    "\ud800".encode("utf-8", "surrogatepass").decode("utf-8", "replace"),
])
def test_malformed_control_messages_keep_connection_and_server_alive(message) -> None:
    opened: list[str] = []
    server = _open_server(opened)  # no on_close: a close message must be a no-op

    async def test(server: EventServer) -> str:
        server.push(_card(url=DIAR))
        async with _connect(server) as ws:
            await _drain(ws, 0.1)
            await ws.send(message)
            await ws.send(json.dumps({"type": "open", "url": DIAR}))
            await _wait_for(lambda: opened)
            server.push(_card("after"))
            return parse_event(await _recv(ws)).id

    assert _with(server, test) == "after"
    assert opened == [DIAR]


def test_oversized_message_closes_only_that_client() -> None:
    async def test(server: EventServer) -> tuple[int | None, str]:
        async with _connect(server) as bad, _connect(server) as good:
            await _wait_for(lambda: len(server._clients) == 2)
            await bad.send("x" * (MAX_CLIENT_MESSAGE_BYTES + 1))
            with pytest.raises(ConnectionClosed) as exc:
                await _recv(bad)
            server.push(_card("after"))  # push still works for everyone else
            return exc.value.rcvd.code if exc.value.rcvd else None, \
                parse_event(await _recv(good)).id

    code, after = _serve(test)
    assert code == 1009 and after == "after"


def test_binary_frames_ignored() -> None:
    opened: list[str] = []
    server = _open_server(opened)

    async def test(server: EventServer) -> None:
        server.push(_card(url=DIAR))
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "open", "url": DIAR}).encode())  # binary frame
            await ws.send(json.dumps({"type": "open", "url": DIAR}))
            await _wait_for(lambda: opened)
            await asyncio.sleep(0.05)

    _with(server, test)
    assert opened == [DIAR]


def test_opener_error_does_not_take_down_the_server() -> None:
    """A failing webbrowser.open must not stop pushes to other pages."""
    def boom(url: str) -> None:
        raise RuntimeError("no browser")

    server = EventServer(opener=boom)

    async def test(server: EventServer) -> str:
        server.push(_card(url=DIAR))
        async with _connect(server) as clicker, _connect(server) as other:
            await _wait_for(lambda: len(server._clients) == 2)
            await _drain(other, 0.1)
            await clicker.send(json.dumps({"type": "open", "url": DIAR}))
            await asyncio.sleep(0.1)
            server.push(_card("after"))
            return parse_event(await _recv(other)).id

    assert _with(server, test) == "after"


def test_open_burst_is_deduplicated_and_server_stays_responsive() -> None:
    """A burst of 'open' messages for one approved URL opens it once (T31 fold-in (b))."""
    opened: list[str] = []
    server = _open_server(opened)
    burst = 100

    async def test(server: EventServer) -> str:
        server.push(_card(url=DIAR))
        async with _connect(server) as ws, _connect(server) as other:
            await _wait_for(lambda: len(server._clients) == 2)
            await _drain(other, 0.1)
            for _ in range(burst):
                await ws.send(json.dumps({"type": "open", "url": DIAR}))
            server.push(_card("after"))
            got = parse_event(await _recv(other)).id
            await _wait_for(lambda: len(opened) == 1, timeout=5)
            await asyncio.sleep(0.1)
            return got

    assert _with(server, test) == "after"
    assert opened == [DIAR]


# ---------- 3. replay buffer ----------

def test_replay_keeps_interleaved_push_order_across_kinds() -> None:
    events = [StatusEvent("loading", "info"), _final("Hi", "rep"), _final("Why Japanese?"),
              _no_answer("n1"), _debug("n1"), _final("Docs?"), _card("c1"),
              DebugEvent(id="c1", outcome="card"), StatusEvent("listening", "listening")]

    async def test(server: EventServer) -> list[str]:
        for event in events:
            server.push(event)
        async with _connect(server) as ws:
            return await _drain(ws)

    got = [parse_event(m) for m in _serve(test)]
    assert got == events  # startup status lines are kept too (T43d), in push order


def test_reconnect_gets_each_buffered_message_once_then_live() -> None:
    async def test(server: EventServer) -> tuple[list[str], list[str]]:
        server.push(_card("c1"))
        async with _connect(server) as first:
            server.push(_final("line"))
            first_got = await _drain(first)
        await _wait_for(lambda: not server._clients)
        server.push(_card("c2"))  # while nobody is connected
        async with _connect(server) as second:
            replay = await _drain(second)
            server.push(_card("c3"))
            second_got = replay + [await _recv(second)]
            assert await _drain(second, 0.2) == []  # nothing repeated after the live push
        return first_got, second_got

    first, second = _serve(test)
    assert [parse_event(m) for m in first] == [_card("c1"), _final("line")]
    assert [parse_event(m) for m in second] == [_card("c1"), _final("line"), _card("c2"),
                                                _card("c3")]
    assert len(second) == len(set(second))


def test_pushes_racing_a_connect_are_never_duplicated_or_reordered() -> None:
    total = 300

    async def test(server: EventServer) -> list[int]:
        async def pusher() -> None:
            for i in range(total):
                server.push(_final(f"{i}"))
                await asyncio.sleep(0)

        task = asyncio.create_task(pusher())
        async with _connect(server) as ws:
            got: list[int] = []
            while not got or got[-1] != total - 1:
                got.append(int(parse_event(await _recv(ws)).text))
        await task
        return got

    got = _serve(test)
    assert got == sorted(set(got))  # strictly increasing: no duplicates, no reordering
    assert got == list(range(got[0], total))  # no gaps once the buffer window starts


# ---------- 4. static assets ----------

def _js() -> str:
    return (STATIC_DIR / "app.js").read_text(encoding="utf-8")


def test_static_has_no_dynamic_handlers_or_network_calls() -> None:
    js, html, css = _js(), (STATIC_DIR / "index.html").read_text(), \
        (STATIC_DIR / "app.css").read_text()
    import re
    assert not re.search(r"\.on[a-z]+\s*=", js)  # addEventListener only
    assert not re.search(r"setAttribute\(\s*[\"']on", js, re.I)
    assert "fetch(" not in js and "XMLHttpRequest" not in js and "sendBeacon" not in js
    assert "importScripts" not in js and "import(" not in js and "setTimeout(\"" not in js
    assert "javascript:" not in html.lower() + js.lower()
    assert "expression(" not in css and "behavior:" not in css
    assert js.count("new WebSocket(") == 1
    assert '"ws://" + location.host + "/ws?token="' in js
    # only element creation + textContent; no attribute set from event data except data-id
    assert ".href" not in js and ".src" not in js


@pytest.mark.skipif(shutil.which("node") is None, reason="node not on PATH")
def test_app_js_parses_with_node() -> None:
    proc = subprocess.run(["node", "--check", str(STATIC_DIR / "app.js")],
                          capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr


DEFANG_CASES = [
    EVIL, "http://evil.example.com", "HTTPS://Evil.Example.com/A", "ftp://files.example.com/x",
    "mailto:a@b.com", "evil.example.com/path", "https://a.com/?next=https://b.com",
    "javascript:alert(1)", "file:///etc/passwd", "data:text/html,x",
    "https://user:pw@evil.example.com:8443/x?a=http://b.c&d=HTTPS://e.f#g", "", "plain text",
    # T31 fold-in (c): leading whitespace and protocol-relative / odd-slash forms
    "  https://evil.example.com/x", "\t\nhttp://evil.example.com", "\u00a0\u2003https://e.f/g",
    "\ufeffhttps://e.f", "//evil.example.com/x.y", "  //evil.example.com", "\\\\evil.example.com",
    "https:///evil.example.com", "/\\evil.example.com", "/relative/path.html",
]
DEFANG_TEXT_CASES = [
    f"link not allowlisted: {EVIL}", "see www.evil.com and v1.2",
    "see (https://evil.com/x) and <https://a.b/c>", "mailto:x@y.z ok", "nothing here",
]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not on PATH")
def test_js_defang_matches_python_defang() -> None:
    """The page's defang()/defangText() must mirror display/terminal.py."""
    js = _js()
    start = js.index("  const CONTROL_RE")
    clean = js[js.index("  function clean("):js.index("  function el(")]
    body = js[js.index("  function defang("):js.index("  function host(")]
    script = (js[start:js.index("\n", start)] + "\n" + clean + body
              + "const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
              + "process.stdout.write(JSON.stringify([input[0].map(defang),"
              + " input[1].map(defangText)]));\n")
    proc = subprocess.run(["node", "-e", script], input=json.dumps([DEFANG_CASES,
                                                                     DEFANG_TEXT_CASES]),
                          capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    js_urls, js_texts = json.loads(proc.stdout)
    assert js_urls == [defang(u) for u in DEFANG_CASES]
    assert js_texts == [defang_text(t) for t in DEFANG_TEXT_CASES]


# ---------- 5. every event type from the server parses ----------

def test_every_event_type_from_the_server_parses_live_and_replayed() -> None:
    events = [_card("c1"), _no_answer("n1"), _debug("n1"), _final("Hello"),
              StatusEvent("listening", "listening")]

    async def test(server: EventServer) -> tuple[list[str], list[str]]:
        async with _connect(server) as live:
            await _wait_for(lambda: len(server._clients) == 1)
            for event in events:
                server.push(event)
            live_got = [await _recv(live) for _ in events]
        async with _connect(server) as late:
            return live_got, await _drain(late)

    live, replayed = _serve(test)
    for messages in (live, replayed):
        parsed = [parse_event(m) for m in messages]
        assert parsed == events
        assert [json.loads(m)["type"] for m in messages] == \
            ["card", "card", "debug", "transcript", "status"]
        assert parsed[0].kind == "answer" and parsed[1].kind == "no_answer"
        assert parsed[1].say == "" and parsed[1].links == [] and parsed[1].ask == "Research"


def test_interim_transcripts_are_not_buffered_or_replayed() -> None:
    async def test(server: EventServer) -> list[str]:
        server.push(TranscriptEvent(speaker="customer", text="interim", is_final=False))
        server.push(_final("final"))
        async with _connect(server) as ws:
            return await _drain(ws)

    assert [parse_event(m).text for m in _serve(test)] == ["final"]


def test_unsupported_event_type_raises_and_does_not_corrupt_state() -> None:
    server = EventServer()
    with pytest.raises((TypeError, AttributeError)):
        server.push(Link("t", DIAR))  # type: ignore[arg-type]
    server.push(_card())
    assert [parse_event(m) for m in server._replay()] == [_card()]


# ---------- 6. fold-ins ----------

@pytest.mark.parametrize(("url", "expected"), [
    ("javascript:alert(1)", "javascript[:]alert(1)"),
    ("file:///etc/passwd", "file[:]///etc/passwd"),
    ("data:text/html,x", "data[:]text/html,x"),
    ("HTTP://EVIL.COM", "hxxp://EVIL[.]COM"),
    ("https://a.com/x?u=http://b.c&v=HTTPS://d.e",
     "hxxps://a[.]com/x?u=http[:]//b.c&v=HTTPS[:]//d.e"),
    ("https://user:pw@evil.example.com:8443/x", "hxxps://user:pw@evil[.]example[.]com:8443/x"),
])
def test_defang_other_schemes_and_nested(url, expected) -> None:
    assert defang(url) == expected
    assert "://" not in defang(url).replace("hxxp://", "").replace("hxxps://", "") \
        .replace("[:]//", "")


def test_info_logs_without_debug_never_carry_draft_say_on_critic_reject(checker, caplog) -> None:
    caplog.set_level(logging.INFO, logger="live_answer_assist")
    draft = "Nova-3 trims Japanese filler words via the zzdraftzz setting."
    llm = _llm(card_text(draft, ""), critic_json(score=3))
    _core_run(Core(_pipeline(llm, checker)), [_customer(UTTERANCE)])
    logs = "\n".join(r.getMessage() for r in caplog.records)
    assert "zzdraftzz" not in logs
    assert "critic_rejected" in logs


def test_info_logs_without_debug_never_carry_rejected_url_in_say(checker, caplog) -> None:
    caplog.set_level(logging.INFO, logger="live_answer_assist")
    llm = _llm(card_text(f"See {EVIL} for the zzdraftzz details.", ""))
    _core_run(Core(_pipeline(llm, checker)), [_customer(UTTERANCE)])
    logs = "\n".join(r.getMessage() for r in caplog.records)
    assert "evil.example.com" not in logs and "zzdraftzz" not in logs
    assert "url in answer not allowlisted" in logs


def test_ui_window_exits_2_before_any_key_or_file_check(monkeypatch, capsys, tmp_path) -> None:
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: None)
    started: list[Any] = []
    monkeypatch.setattr(cli, "EventServer", lambda **kw: started.append(kw))
    code = cli.main(["--replay", str(tmp_path / "missing.wav"), "--ui", "window"])
    err = capsys.readouterr().err
    assert code == 2 and err.strip().count("\n") == 0
    assert "pip install -e '.[ui]'" in err and "API_KEY" not in err
    assert started == []


def test_ui_window_hint_on_live_mode_too(monkeypatch, capsys) -> None:
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: None)
    assert cli.main(["--live", "--ui", "window"]) == 2
    assert "pip install -e '.[ui]'" in capsys.readouterr().err


def test_terminal_status_accepts_state_and_ignores_it() -> None:
    import io

    from live_answer_assist.display.terminal import TerminalDisplay
    stream = io.StringIO()
    display = TerminalDisplay(stream=stream, color=False)
    display.status("listening", state="listening")
    display.status("plain")
    assert stream.getvalue() == "listening\nplain\n"


def test_repo_web_package_contains_only_expected_files() -> None:
    web = Path(STATIC_DIR).parent
    assert sorted(p.name for p in STATIC_DIR.iterdir()) == ["app.css", "app.js", "index.html"]
    assert {p.name for p in web.glob("*.py")} <= {"__init__.py", "server.py", "window.py"}
