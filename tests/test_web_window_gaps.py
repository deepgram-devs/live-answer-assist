"""T31 tester gap probes: extra shutdown paths of FloatingWindow (fake webview), prefs file
validation, window URL parameters, server-side validation of the window-only page messages,
open-link scheme refusal and defang edge forms. No GUI, no network, no pywebview needed."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import threading
import time
import types
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

from dg_link_helper import cli
from dg_link_helper.display.terminal import _clean, defang
from dg_link_helper.display.web.server import STATIC_DIR, EventServer
from dg_link_helper.display.web.window import FloatingWindow, load_prefs, save_prefs
from dg_link_helper.events import CardEvent, Link
from tests.test_web_display import _card, _connect, _recv, _wait_for
from tests.test_web_window import (
    PAGE,
    FakeWindow,
    _app,
    _cancellable,
    _pipeline_threads,
    fake_webview,
)

# ---------- shutdown paths ----------


@pytest.mark.parametrize("where", ["create_window", "screens"])
def test_ctrl_c_before_gui_loop_stops_pipeline_and_reports_stopped(where) -> None:
    state: dict[str, Any] = {}
    module = fake_webview()
    if where == "create_window":
        def create_window(*a: Any, **k: Any) -> None:
            raise KeyboardInterrupt
        module.create_window = create_window
    else:
        class Screens(types.ModuleType):
            @property
            def screens(self):  # noqa: D401
                raise KeyboardInterrupt  # not an Exception: _placement must not swallow it

        broken = Screens("webview")
        broken.__dict__.update({k: v for k, v in module.__dict__.items() if k != "screens"})
        module = broken
    app = _app(module)
    started = time.monotonic()
    assert app.run(_cancellable(app, state)) is True
    assert time.monotonic() - started < 3
    assert state["cancelled"] and state["cleaned_up"] and not _pipeline_threads()
    assert module.started == []


def test_second_ctrl_c_while_waiting_for_pipeline_stops_waiting() -> None:
    app = _app(fake_webview())

    class Thread:
        def join(self, timeout: float | None = None) -> None:
            raise KeyboardInterrupt

        def is_alive(self) -> bool:  # pragma: no cover - not reached
            raise AssertionError

    app._join(Thread())  # type: ignore[arg-type]  # returns, does not raise


def test_pipeline_that_ends_without_page_ready_returns_fast_without_window() -> None:
    module = fake_webview()
    app = _app(module, start_timeout_s=10)

    async def pipeline() -> None:
        return

    started = time.monotonic()
    assert app.run(pipeline) is False
    assert time.monotonic() - started < 2  # the 10 s start timeout is not waited out
    assert module.created == [] and module.started == []


def test_window_closed_first_is_not_destroyed_again() -> None:
    state: dict[str, Any] = {}
    module = fake_webview(on_start=lambda window: (time.sleep(0.1), window._close()))
    app = _app(module)
    assert app.run(_cancellable(app, state)) is True
    assert module.created[0].destroyed == 0  # already closed: the pipeline thread skips destroy


def test_request_stop_twice_while_cleaning_up_cancels_only_once() -> None:
    state: dict[str, Any] = {}
    module = fake_webview()
    app = _app(module)

    async def pipeline() -> None:
        app.page_ready(PAGE)
        await asyncio.sleep(0.05)
        app.request_stop()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            app.request_stop()  # e.g. page close then window close: no second cancel
            assert app._on_closing() is False  # window close: deferred, no new cancel
            await asyncio.sleep(0.1)  # cleanup must not be interrupted
            state["cleaned_up"] = True
            raise

    assert app.run(pipeline) is True
    assert state["cleaned_up"] and module.created[0].destroyed == 1


def test_concurrent_request_stop_from_many_threads_is_safe() -> None:
    cancels: list[int] = []
    module = fake_webview()
    app = _app(module)

    async def pipeline() -> None:
        app.page_ready(PAGE)
        task = asyncio.current_task()
        real_cancel = task.cancel

        def counting_cancel(*a: Any, **k: Any) -> bool:
            cancels.append(1)
            return real_cancel(*a, **k)

        task.cancel = counting_cancel  # type: ignore[method-assign]
        threads = [threading.Thread(target=app.request_stop) for _ in range(8)]
        for thread in threads:
            thread.start()
        await asyncio.sleep(30)

    assert app.run(pipeline) is True
    assert cancels == [1]


def test_pipeline_error_after_window_close_still_reraised() -> None:
    module = fake_webview(on_start=lambda window: (time.sleep(0.1), window.user_close()))
    app = _app(module)

    async def pipeline() -> None:
        app.page_ready(PAGE)
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            raise RuntimeError("cleanup failed") from None

    with pytest.raises(RuntimeError, match="cleanup failed"):
        app.run(pipeline)
    assert not _pipeline_threads()


def test_collapse_after_window_closed_is_a_no_op() -> None:
    app = _app(fake_webview())
    window = FakeWindow("t", {"width": 380, "height": 560}, None)
    app._window = window
    app._window_closed.set()
    app.collapse(True)
    assert window.resizes == []


# ---------- prefs file ----------


def test_prefs_file_not_utf8_or_a_directory_is_ignored(tmp_path) -> None:
    bad = tmp_path / "window.json"
    bad.write_bytes(b"\xff\xfe{\x00")
    assert load_prefs(bad) is None
    folder = tmp_path / "dir.json"
    folder.mkdir()
    assert load_prefs(folder) is None
    assert load_prefs(None) is None


@pytest.mark.parametrize("content", [
    '{"mode": "see-through", "opacity": 1e2}', '{"mode": "see-through", "opacity": 50.5}',
    '{"mode": "see-through", "opacity": -50}', '{"mode": "see-through", "opacity": 1000}',
    '{"mode": "solid&ui=browser", "opacity": 50}', '{"mode": null, "opacity": 50}',
    '{"opacity": 50}', '"solid"', "null", "",
])
def test_more_invalid_prefs_files_are_ignored(tmp_path, content) -> None:
    path = tmp_path / "window.json"
    path.write_text(content)
    assert load_prefs(path) is None


def test_saved_prefs_file_is_plain_json(tmp_path) -> None:
    path = tmp_path / "a" / "b" / "window.json"
    save_prefs(path, "solid", 100)
    assert json.loads(path.read_text()) == {"mode": "solid", "opacity": 100}


def test_cli_window_prefs_path_is_under_dot_cache() -> None:
    assert cli.WINDOW_PREFS == Path(".cache") / "window.json"
    assert not cli.WINDOW_PREFS.is_absolute()  # same convention as the docs cache


# ---------- window URL ----------


def test_tampered_prefs_never_reach_the_window_url(tmp_path) -> None:
    path = tmp_path / "window.json"
    path.write_text(json.dumps({"mode": "solid&ui=browser#x", "opacity": 50}))
    module = fake_webview()
    app = _app(module, prefs_path=path)

    async def pipeline() -> None:
        app.page_ready(PAGE)

    app.run(pipeline)
    url = module.created[0].kwargs["url"]
    assert url == PAGE + "&ui=window"
    assert parse_qs(urlsplit(url).query) == {"token": ["tok"], "ui": ["window"]}


def test_window_url_keeps_real_server_token_intact(tmp_path) -> None:
    server = EventServer()
    save_prefs(tmp_path / "window.json", "see-through", 20)
    module = fake_webview()
    app = _app(module, prefs_path=tmp_path / "window.json")

    async def pipeline() -> None:
        app.page_ready(f"http://127.0.0.1:5555/?token={server.token}")

    app.run(pipeline)
    query = parse_qs(urlsplit(module.created[0].kwargs["url"]).query, strict_parsing=True)
    assert query == {"token": [server.token], "ui": ["window"], "mode": ["see-through"],
                     "opacity": ["20"]}


# ---------- window-only page messages (server validation) ----------

BAD_COLLAPSE = [{"type": "collapse"}, {"type": "collapse", "collapsed": 1},
                {"type": "collapse", "collapsed": "true"}, {"type": "collapse", "collapsed": None},
                {"type": "collapse", "collapsed": [True]}]
BAD_PREFS = [{"type": "prefs"}, {"type": "prefs", "mode": "solid"},
             {"type": "prefs", "mode": "solid", "opacity": 50.0},
             {"type": "prefs", "mode": "solid", "opacity": True},
             {"type": "prefs", "mode": "solid", "opacity": "50"},
             {"type": "prefs", "mode": "solid", "opacity": 19},
             {"type": "prefs", "mode": "solid", "opacity": 101},
             {"type": "prefs", "mode": "SOLID", "opacity": 50},
             {"type": "prefs", "mode": {"x": 1}, "opacity": 50}]


def test_invalid_collapse_and_prefs_messages_never_reach_callbacks() -> None:
    calls: list[Any] = []

    async def main() -> None:
        server = EventServer(on_collapse=lambda c: calls.append(("collapse", c)),
                             on_prefs=lambda m, o: calls.append(("prefs", m, o)))
        await server.start()
        try:
            async with _connect(server) as ws:
                for message in BAD_COLLAPSE + BAD_PREFS:
                    await ws.send(json.dumps(message))
                await ws.send(json.dumps({"type": "collapse", "collapsed": False}))  # sentinel
                await _wait_for(lambda: calls)
                server.push(_card())
                await _recv(ws)  # the connection survived every bad message
        finally:
            await server.close()

    asyncio.run(main())
    assert calls == [("collapse", False)]


def test_window_messages_without_callbacks_are_ignored() -> None:
    async def main() -> str:
        server = EventServer()  # browser mode: no on_close/on_collapse/on_prefs
        await server.start()
        try:
            async with _connect(server) as ws:
                for message in ({"type": "close"}, {"type": "collapse", "collapsed": True},
                                {"type": "prefs", "mode": "solid", "opacity": 50}):
                    await ws.send(json.dumps(message))
                server.push(_card("still"))
                return json.loads(await _recv(ws))["id"]
        finally:
            await server.close()

    assert asyncio.run(main()) == "still"


# ---------- open-link scheme ----------

BAD_SCHEME_URLS = ["javascript:alert(1)", "JavaScript:alert(1)", " javascript:alert(1)",
                   "file:///etc/passwd", "data:text/html,<b>x</b>", "vbscript:x",
                   "about:blank", "//evil.example.com/x", "developers.deepgram.com/docs"]


@pytest.mark.parametrize("url", BAD_SCHEME_URLS)
def test_open_refuses_non_http_schemes_even_when_on_a_card(url, caplog) -> None:
    opened: list[str] = []

    async def main() -> None:
        server = EventServer(opener=opened.append)
        await server.start()
        try:
            server.push(CardEvent(id="c1", question="q?", say="", links=[Link("x", url)]))
            async with _connect(server) as ws:
                await _recv(ws)
                await ws.send(json.dumps({"type": "open", "url": url}))
                await _wait_for(lambda: "refused to open" in caplog.text)
        finally:
            await server.close()

    asyncio.run(main())
    assert opened == [] and url.strip() not in caplog.text


def test_open_accepts_uppercase_https_scheme() -> None:
    opened: list[str] = []
    url = "HTTPS://developers.deepgram.com/docs/diarization"

    async def main() -> None:
        server = EventServer(opener=opened.append)
        await server.start()
        try:
            server.push(_card(url=url))
            async with _connect(server) as ws:
                await _recv(ws)
                await ws.send(json.dumps({"type": "open", "url": url}))
                await _wait_for(lambda: opened)
        finally:
            await server.close()

    asyncio.run(main())
    assert opened == [url]


# ---------- defang edge forms ----------

# Unicode spaces a terminal or browser may trim: defanged in Python and JS alike.
UNICODE_SPACES = [" ", " ", " ", " ", " ", " ", " ",
                  "　", "﻿﻿", "\x1c", "\x00", "\x1b"]


@pytest.mark.parametrize("prefix", UNICODE_SPACES)
def test_defang_after_unicode_space_or_control_prefix(prefix) -> None:
    for url in ("https://evil.example.com/a", "//evil.example.com/a"):
        out = defang(_clean(prefix + url))
        assert "evil.example.com" not in out and "evil[.]example[.]com" in out


ZERO_WIDTH = ["\u200b", "\u200c", "\u200d", "\u200e", "\u200f", "\u2060", "\u2061",
              "\u2062", "\u2063", "\u2064", "\u180e", "\ufeff", "\u200b \u2060\ufeff"]


@pytest.mark.parametrize("prefix", ZERO_WIDTH)
def test_defang_after_zero_width_prefix(prefix) -> None:
    for url in ("https://evil.example.com/a", "//evil.example.com/a"):
        out = defang(_clean(prefix + url))
        assert "evil.example.com" not in out and "evil[.]example[.]com" in out


@pytest.mark.skipif(shutil.which("node") is None, reason="node not on PATH")
def test_js_defang_matches_python_for_unicode_prefixes() -> None:
    js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    start = js.index("  const CONTROL_RE")
    script = (js[start:js.index("\n", start)] + "\n"
              + js[js.index("  function clean("):js.index("  function el(")]
              + js[js.index("  function defang("):js.index("  function host(")]
              + "const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
              + "process.stdout.write(JSON.stringify(input.map(defang)));\n")
    cases = [p + u for p in UNICODE_SPACES + ZERO_WIDTH
             for u in ("https://evil.example.com/a", "//evil.example.com/a")]
    cases += ["HTTP://A.B", "hTtPs://a.b", "JaVaScRiPt:alert(1)", "///evil.com",
              "https:\\\\evil.com", "https:/evil.com", "a.b:80/x"]
    proc = subprocess.run(["node", "-e", script], input=json.dumps(cases),
                          capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == [defang(_clean(c)) for c in cases]


# ---------- T31b window polish ----------


def test_window_close_hides_at_once_then_destroys_after_cleanup() -> None:
    state: dict[str, Any] = {}
    seen: dict[str, Any] = {}

    def user_closes(window: FakeWindow) -> None:
        time.sleep(0.1)
        window.user_close()
        seen["hidden_before_cleanup"] = window.hidden == 1 and window.destroyed == 0

    module = fake_webview(on_start=user_closes)
    app = _app(module)
    assert app.run(_cancellable(app, state)) is True
    window = module.created[0]
    assert seen["hidden_before_cleanup"] and window.hidden == 1 and window.destroyed == 1


def test_page_close_hides_window_from_the_loop_thread() -> None:
    module = fake_webview()
    app = _app(module)

    async def pipeline() -> None:
        app.page_ready(PAGE)
        await _wait_for(lambda: bool(module.created) and module.created[0].events.shown.is_set())
        app.close()  # EventServer on_close, on the loop thread
        await asyncio.sleep(30)

    assert app.run(pipeline) is True
    window = module.created[0]
    assert window.hidden == 1 and window.destroyed == 1


def test_close_before_the_window_is_shown_only_stops() -> None:
    app = _app(fake_webview())
    app._window = FakeWindow("t", {"width": 380, "height": 560}, None)  # not shown: hide waits
    app.close()
    assert app._stop.is_set() and app._window.hidden == 0


def test_pipeline_done_before_show_destroys_once_shown(caplog) -> None:
    """Destroy-before-shown race: the pipeline thread leaves it to the shown handler (pywebview's
    destroy() would block it for up to 20 s waiting for the first show)."""
    app = _app(fake_webview())
    window = FakeWindow("t", {"width": 380, "height": 560}, None)
    app._window = window  # created, start() not called yet

    async def pipeline() -> None:
        return

    app._pipeline_thread(pipeline)  # runs to the end on this thread
    assert app._done.is_set() and window.destroyed == 0
    assert "could not close the window" not in caplog.text
    window.events.shown.fired.set()
    app._on_shown()  # start() showed it after all
    assert window.destroyed == 1


def test_pipeline_done_after_show_destroys_from_the_pipeline_thread() -> None:
    app = _app(fake_webview())
    window = FakeWindow("t", {"width": 380, "height": 560}, None)
    app._window = window
    window.events.shown.fired.set()
    app._on_shown()
    assert window.destroyed == 0

    async def pipeline() -> None:
        return

    app._pipeline_thread(pipeline)
    assert window.destroyed == 1


def test_pipeline_end_then_closed_event_still_reports_not_stopped() -> None:
    """The closed event of the window the pipeline destroyed calls request_stop afterwards."""
    module = fake_webview()
    app = _app(module)

    async def pipeline() -> None:
        app.page_ready(PAGE)
        await _wait_for(lambda: bool(module.created) and module.created[0].events.shown.is_set())

    assert app.run(pipeline) is False
    app.request_stop()
    assert module.created[0].destroyed == 1


def test_window_url_built_with_urllib_keeps_other_params(tmp_path) -> None:
    save_prefs(tmp_path / "window.json", "solid", 70)
    app = _app(fake_webview(), prefs_path=tmp_path / "window.json")
    app.page_ready("http://127.0.0.1:5555/?token=a-b_c")
    url = app._page_url()
    parts = urlsplit(url)
    assert (parts.scheme, parts.netloc, parts.path) == ("http", "127.0.0.1:5555", "/")
    assert parse_qs(parts.query, strict_parsing=True) == {
        "token": ["a-b_c"], "ui": ["window"], "mode": ["solid"], "opacity": ["70"]}


def test_save_prefs_refuses_to_follow_a_symlink(tmp_path, caplog) -> None:
    target = tmp_path / "elsewhere.txt"
    target.write_text("keep me\n")
    link = tmp_path / "window.json"
    link.symlink_to(target)
    save_prefs(link, "see-through", 40)
    assert target.read_text() == "keep me\n" and link.is_symlink()
    assert "could not save window preferences" in caplog.text


def test_save_prefs_creates_and_overwrites_a_regular_file(tmp_path) -> None:
    path = tmp_path / "sub" / "window.json"
    save_prefs(path, "solid", 100)
    save_prefs(path, "see-through", 25)
    assert load_prefs(path) == ("see-through", 25) and not path.is_symlink()


def test_cli_window_live_capture_end_keeps_window_open_message() -> None:
    import argparse

    assert cli._finished_status(argparse.Namespace(replay=None)) == "capture ended"
    assert cli._finished_status(argparse.Namespace(replay="x.wav")) == "replay finished"
