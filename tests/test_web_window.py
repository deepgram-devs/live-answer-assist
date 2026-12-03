"""T31: floating window (display/web/window.py) with a fake `webview` module, plus the T30
fold-ins (GET/HEAD only, background deduped link opening, push type check, replay without
orphan debug panels, window-only page messages). No real GUI, no network, no pywebview needed.
Real-GUI checks run only with DG_GUI_TESTS=1."""

from __future__ import annotations

import asyncio
import enum
import importlib.machinery
import json
import logging
import os
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from websockets.asyncio.client import connect

from live_answer_assist import cli
from live_answer_assist.display.web import window as window_mod
from live_answer_assist.display.web.server import (
    HOST,
    OPEN_DEDUPE_S,
    STATIC_DIR,
    EventServer,
    valid_prefs,
)
from live_answer_assist.display.web.window import (
    HEIGHT,
    MARGIN,
    PILL_HEIGHT,
    TOP,
    WIDTH,
    FloatingWindow,
    WindowError,
    disable_screen_sharing,
    load_prefs,
    save_prefs,
)
from live_answer_assist.events import CardEvent, DebugEvent, Link, StatusEvent, parse_event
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
from tests.test_web_display import _card, _connect, _debug, _no_answer, _recv, _wait_for

REPO = Path(__file__).resolve().parent.parent
PAGE = "http://127.0.0.1:5555/?token=tok"
THREAD_NAME = "live-answer-assist-pipeline"


# ---------- fake pywebview ----------

class FakeEvent:
    def __init__(self) -> None:
        self.handlers: list[Any] = []
        self.fired = threading.Event()

    def __iadd__(self, handler: Any) -> "FakeEvent":
        self.handlers.append(handler)
        return self

    def is_set(self) -> bool:
        return self.fired.is_set()

    def fire(self, *args: Any) -> None:
        """Like pywebview's non-locking events: each handler in its own thread."""
        self.fired.set()
        for handler in self.handlers:
            threading.Thread(target=handler, args=args).start()


class FakeNative:
    def __init__(self, fail: bool = False) -> None:
        self.sharing: list[int] = []
        self.fail = fail

    def setSharingType_(self, value: int) -> None:
        if self.fail:
            raise RuntimeError("no")
        self.sharing.append(value)


class FakeWindow:
    def __init__(self, title: str, kwargs: dict[str, Any], native: Any) -> None:
        self.title = title
        self.kwargs = kwargs
        self.native = native
        self.width, self.height = kwargs["width"], kwargs["height"]
        self.events = types.SimpleNamespace(
            before_show=FakeEvent(), shown=FakeEvent(), resized=FakeEvent(),
            closing=FakeEvent(), closed=FakeEvent())
        self.gone = threading.Event()
        self.destroyed = 0
        self.hidden = 0
        self.resizes: list[tuple[int, int, Any]] = []
        self.close_results: list[bool] = []

    def user_close(self) -> bool:
        """Like pywebview's should_close: any closing handler returning False cancels it."""
        cancel = any(handler() is False for handler in self.events.closing.handlers)
        self.close_results.append(not cancel)
        if not cancel:
            self._close()
        return not cancel

    def destroy(self) -> None:
        assert self.events.shown.is_set(), "pywebview's destroy() waits for the first show"
        self.destroyed += 1
        self._close()

    def hide(self) -> None:
        assert self.events.shown.is_set(), "pywebview's hide() waits for the first show"
        self.hidden += 1

    def resize(self, width: int, height: int, fix_point: Any = None) -> None:
        self.resizes.append((width, height, fix_point))
        self.width, self.height = width, height

    def _close(self) -> None:
        if self.gone.is_set():
            return
        self.gone.set()
        self.events.closed.fire()  # pywebview: non-locking event


class FixPoint(enum.Flag):
    NORTH = enum.auto()
    WEST = enum.auto()
    EAST = enum.auto()
    SOUTH = enum.auto()


def fake_webview(*, native: Any = "default", screens: Any = None, on_start: Any = None,
                 start_error: BaseException | None = None) -> types.ModuleType:
    """A stand-in `webview` module. `on_start(window)` runs in a thread once the GUI loop runs."""
    module = types.ModuleType("webview")
    module.__spec__ = importlib.machinery.ModuleSpec("webview", None)
    module.window = types.SimpleNamespace(FixPoint=FixPoint)
    module.screens = [types.SimpleNamespace(width=1440, height=900)] if screens is None \
        else screens
    module.created = []
    module.started = []

    def create_window(title: str, **kwargs: Any) -> FakeWindow:
        window = FakeWindow(title, kwargs, FakeNative() if native == "default" else native)
        module.created.append(window)
        return window

    def start(**kwargs: Any) -> None:
        module.started.append((kwargs, threading.current_thread() is threading.main_thread()))
        window = module.created[-1]
        for handler in window.events.before_show.handlers:
            handler(window)  # pywebview: locking event, main thread, before the first show
        if start_error is not None:
            raise start_error
        window.events.shown.fire()
        if on_start is not None:
            threading.Thread(target=on_start, args=(window,), daemon=True).start()
        assert window.gone.wait(10), "window never closed"

    module.create_window = create_window
    module.start = start
    return module


def _pipeline_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == THREAD_NAME]


def _app(module: types.ModuleType, **kw: Any) -> FloatingWindow:
    kw.setdefault("stop_timeout_s", 5.0)
    return FloatingWindow(webview=module, **kw)


# ---------- window creation and placement ----------

def test_window_created_with_expected_kwargs_url_and_top_right_position(tmp_path) -> None:
    module = fake_webview()
    app = _app(module, prefs_path=tmp_path / "window.json")

    async def pipeline() -> None:
        app.page_ready(PAGE)
        await asyncio.sleep(0.05)

    assert app.run(pipeline) is False  # the pipeline finished on its own
    (window,) = module.created
    kw = window.kwargs
    assert window.title == "live-answer-assist"
    assert kw["url"] == PAGE + "&ui=window"
    assert (kw["width"], kw["height"]) == (WIDTH, HEIGHT) == (380, 560)
    assert kw["x"] == 1440 - WIDTH - MARGIN and kw["y"] == TOP
    assert kw["screen"] is module.screens[0]
    assert kw["frameless"] is True and kw["on_top"] is True and kw["transparent"] is True
    assert kw["easy_drag"] is False  # drag region in the page header instead (see window.py)
    assert kw["text_select"] is True  # False would inject an inline <style> the CSP blocks
    assert kw["min_size"] == (300, PILL_HEIGHT)
    (start_kwargs, on_main), = module.started
    assert on_main and start_kwargs == {"private_mode": True}
    assert window.destroyed == 1 and not _pipeline_threads()


def test_window_is_centered_when_screens_are_unknown() -> None:
    class Broken(types.ModuleType):
        @property
        def screens(self):  # noqa: D401
            raise RuntimeError("no screens")

    module = fake_webview()
    broken = Broken("webview")
    broken.__dict__.update({k: v for k, v in module.__dict__.items() if k != "screens"})
    app = _app(broken)

    async def pipeline() -> None:
        app.page_ready(PAGE)
        await asyncio.sleep(0.01)

    app.run(pipeline)
    kw = broken.created[0].kwargs
    assert kw["x"] is None and kw["y"] is None and kw["screen"] is None


def test_small_screen_never_gives_a_negative_x() -> None:
    module = fake_webview(screens=[types.SimpleNamespace(width=200, height=300)])
    app = _app(module)

    async def pipeline() -> None:
        app.page_ready(PAGE)

    app.run(pipeline)
    assert module.created[0].kwargs["x"] == 0


def test_pipeline_runs_in_a_background_thread_with_its_own_loop() -> None:
    seen: dict[str, Any] = {}
    module = fake_webview()
    app = _app(module)

    async def pipeline() -> None:
        seen["thread"] = threading.current_thread().name
        seen["main"] = threading.current_thread() is threading.main_thread()
        app.page_ready(PAGE)

    app.run(pipeline)
    assert seen == {"thread": THREAD_NAME, "main": False}


# ---------- shutdown paths ----------

def _cancellable(app: FloatingWindow, state: dict[str, Any]):
    async def pipeline() -> None:
        state["loop"] = asyncio.get_running_loop()
        app.page_ready(PAGE)
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            state["cancelled"] = True
            await asyncio.sleep(0.05)  # cleanup still runs before the window goes
            state["cleaned_up"] = True
            raise

    return pipeline


def test_window_close_cancels_pipeline_then_window_closes() -> None:
    state: dict[str, Any] = {}

    def user_closes(window: FakeWindow) -> None:
        time.sleep(0.1)
        state["first_close_allowed"] = window.user_close()

    module = fake_webview(on_start=user_closes)
    app = _app(module)
    started = time.monotonic()
    assert app.run(_cancellable(app, state)) is True  # stopped by the user
    assert time.monotonic() - started < 3
    window = module.created[0]
    assert state["first_close_allowed"] is False  # close deferred until the pipeline stopped
    assert state["cancelled"] and state["cleaned_up"]
    assert window.destroyed == 1 and window.gone.is_set()
    assert not _pipeline_threads()


def test_second_close_request_is_a_force_close() -> None:
    state: dict[str, Any] = {}

    def impatient(window: FakeWindow) -> None:
        time.sleep(0.1)
        window.user_close()
        window.user_close()

    module = fake_webview(on_start=impatient)
    app = _app(module)

    async def stubborn() -> None:
        app.page_ready(PAGE)
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            await asyncio.sleep(0.3)
            state["stopped"] = True
            raise

    assert app.run(stubborn) is True
    assert module.created[0].close_results == [False, True]
    assert state["stopped"]  # run still waited for the pipeline after the forced close


def test_closed_event_alone_also_stops_the_pipeline() -> None:
    state: dict[str, Any] = {}
    module = fake_webview(on_start=lambda window: (time.sleep(0.1), window._close()))
    app = _app(module)
    assert app.run(_cancellable(app, state)) is True
    assert state["cancelled"] and not _pipeline_threads()


def test_page_close_button_request_stop_from_loop_thread() -> None:
    """EventServer calls on_close (= request_stop) on the pipeline's loop thread."""
    state: dict[str, Any] = {}
    module = fake_webview()
    app = _app(module)

    async def pipeline() -> None:
        app.page_ready(PAGE)
        await asyncio.sleep(0.1)
        app.request_stop()  # the page's close button
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            state["cancelled"] = True
            raise

    assert app.run(pipeline) is True
    assert state["cancelled"] and module.created[0].destroyed == 1


def test_pipeline_error_destroys_window_and_is_reraised() -> None:
    module = fake_webview()
    app = _app(module)

    async def pipeline() -> None:
        app.page_ready(PAGE)
        await asyncio.sleep(0.05)
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        app.run(pipeline)
    assert module.created[0].destroyed == 1 and not _pipeline_threads()


def test_pipeline_error_before_page_ready_creates_no_window() -> None:
    module = fake_webview()
    app = _app(module)

    async def pipeline() -> None:
        raise OSError("port in use")

    with pytest.raises(OSError, match="port in use"):
        app.run(pipeline)
    assert module.created == [] and module.started == []


def test_page_server_start_timeout_stops_pipeline_and_raises() -> None:
    state: dict[str, Any] = {}
    module = fake_webview()
    app = _app(module, start_timeout_s=0.2)

    async def never_ready() -> None:
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            state["cancelled"] = True
            raise

    with pytest.raises(WindowError, match="did not start in time"):
        app.run(never_ready)
    assert state["cancelled"] and module.created == [] and not _pipeline_threads()


def test_ctrl_c_during_gui_start_stops_pipeline_and_returns_stopped() -> None:
    state: dict[str, Any] = {}
    module = fake_webview(start_error=KeyboardInterrupt())
    app = _app(module)
    assert app.run(_cancellable(app, state)) is True
    assert state["cancelled"] and not _pipeline_threads()


def test_gui_error_stops_pipeline_and_is_reraised() -> None:
    state: dict[str, Any] = {}
    module = fake_webview(start_error=RuntimeError("no display"))
    app = _app(module)
    with pytest.raises(RuntimeError, match="no display"):
        app.run(_cancellable(app, state))
    assert state["cancelled"] and not _pipeline_threads()


def test_request_stop_before_the_loop_exists_still_cancels() -> None:
    module = fake_webview()
    app = _app(module)
    app.request_stop()
    ran: list[bool] = []

    async def pipeline() -> None:
        app.page_ready(PAGE)
        await asyncio.sleep(0.5)
        ran.append(True)

    assert app.run(pipeline) is True
    assert ran == []


def test_request_stop_is_idempotent_after_the_pipeline_ended() -> None:
    module = fake_webview()
    app = _app(module)

    async def pipeline() -> None:
        app.page_ready(PAGE)

    app.run(pipeline)
    app.request_stop()
    app.request_stop()  # no loop any more: nothing to do, no error


def test_closing_after_pipeline_finished_is_allowed() -> None:
    app = _app(fake_webview())
    app._done.set()
    assert app._on_closing() is True


def test_missing_pywebview_raises_import_error(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "webview", None)
    app = FloatingWindow()

    async def pipeline() -> None:  # pragma: no cover - never runs
        raise AssertionError

    with pytest.raises(ImportError):
        app.run(pipeline)
    assert not _pipeline_threads()


# ---------- screen sharing ----------

def test_sharing_type_none_applied_before_first_show(caplog) -> None:
    caplog.set_level(logging.INFO, logger="live_answer_assist")
    module = fake_webview()
    app = _app(module)

    async def pipeline() -> None:
        app.page_ready(PAGE)

    app.run(pipeline)
    assert module.created[0].native.sharing == [0]
    assert "screen-sharing protection applied" in caplog.text


@pytest.mark.parametrize("native", [None, object(), FakeNative(fail=True)])
def test_sharing_type_skipped_safely_without_a_cocoa_window(native, caplog) -> None:
    caplog.set_level(logging.INFO, logger="live_answer_assist")
    module = fake_webview(native=native)
    app = _app(module)

    async def pipeline() -> None:
        app.page_ready(PAGE)

    assert app.run(pipeline) is False
    assert "screen-sharing protection not" in caplog.text


def test_disable_screen_sharing_return_values() -> None:
    native = FakeNative()
    assert disable_screen_sharing(native) is True and native.sharing == [0]
    assert disable_screen_sharing(None) is False
    assert disable_screen_sharing(FakeNative(fail=True)) is False


# ---------- collapse and preferences ----------

def _shown_window(app: FloatingWindow, width: int = WIDTH, height: int = HEIGHT) -> FakeWindow:
    window = FakeWindow("t", {"width": width, "height": height}, None)
    window.events.shown.fired.set()
    app._window = window
    app._on_shown()
    return window


def test_collapse_shrinks_to_pill_keeping_top_right_and_restores_size() -> None:
    module = fake_webview()
    app = _app(module)
    window = _shown_window(app)
    app._on_resized(400.0, 600.0)  # the user resized it: cached, never read back
    app.collapse(True)
    app._on_resized(400.0, float(PILL_HEIGHT))  # the pill's own resize event is not cached
    app.collapse(False)
    assert window.resizes == [(400, PILL_HEIGHT, FixPoint.NORTH | FixPoint.EAST),
                              (400, 600, FixPoint.NORTH | FixPoint.EAST)]


def test_collapse_uses_creation_size_and_ignores_repeats() -> None:
    app = _app(fake_webview())
    window = _shown_window(app)
    window.width = window.height = None  # reading the size would be a bug (it can block)
    app.collapse(True)
    app.collapse(True)  # repeat: ignored
    app.collapse(False)
    app.collapse(False)
    assert window.resizes == [(WIDTH, PILL_HEIGHT, FixPoint.NORTH | FixPoint.EAST),
                              (WIDTH, HEIGHT, FixPoint.NORTH | FixPoint.EAST)]


def test_collapse_before_the_window_is_shown_is_ignored() -> None:
    """pywebview's resize() waits up to 20 s for the first show: never call it before."""
    app = _app(fake_webview())
    window = FakeWindow("t", {"width": WIDTH, "height": HEIGHT}, None)
    app._window = window
    app.collapse(True)
    assert window.resizes == []
    window.events.shown.fired.set()
    app._on_shown()
    app.collapse(True)  # the earlier request did not change the state
    assert window.resizes == [(WIDTH, PILL_HEIGHT, FixPoint.NORTH | FixPoint.EAST)]


def test_collapse_without_window_or_failing_resize_never_raises(caplog) -> None:
    app = _app(fake_webview())
    app.collapse(True)  # no window yet

    class Bad:
        width = height = 10

        def resize(self, *a: Any, **k: Any) -> None:
            raise RuntimeError("gone")

    app._window = Bad()
    app._on_shown()
    app.collapse(True)
    assert "could not resize the window" in caplog.text


def test_prefs_round_trip_and_page_url(tmp_path) -> None:
    path = tmp_path / "sub" / "window.json"
    assert load_prefs(path) is None
    save_prefs(path, "see-through", 45)
    assert load_prefs(path) == ("see-through", 45)
    module = fake_webview()
    app = _app(module, prefs_path=path)

    async def pipeline() -> None:
        app.page_ready(PAGE)

    app.run(pipeline)
    query = parse_qs(urlsplit(module.created[0].kwargs["url"]).query)
    assert query == {"token": ["tok"], "ui": ["window"], "mode": ["see-through"],
                     "opacity": ["45"]}


@pytest.mark.parametrize("content", [
    "not json", "[]", '{"mode": "glass", "opacity": 50}', '{"mode": "solid", "opacity": 5}',
    '{"mode": "solid", "opacity": true}', '{"mode": "solid", "opacity": "50"}',
    '{"mode": "solid"}',
])
def test_invalid_prefs_file_is_ignored(tmp_path, content) -> None:
    path = tmp_path / "window.json"
    path.write_text(content)
    assert load_prefs(path) is None


def test_save_prefs_rejects_invalid_values_and_survives_os_errors(tmp_path, caplog) -> None:
    path = tmp_path / "window.json"
    save_prefs(path, "glass", 50)
    save_prefs(path, "solid", 101)
    assert not path.exists()
    blocker = tmp_path / "file"
    blocker.write_text("x")
    save_prefs(blocker / "window.json", "solid", 50)  # parent is a file: OSError
    assert "could not save window preferences" in caplog.text
    save_prefs(None, "solid", 50)  # no path: no-op


@pytest.mark.parametrize(("mode", "opacity", "ok"), [
    ("solid", 20, True), ("see-through", 100, True), ("see-through", 35, True),
    ("see-through", 19, False), ("solid", 101, False), ("solid", 35.0, False),
    ("solid", True, False), ("Solid", 50, False), (None, 50, False), (["solid"], 50, False),
])
def test_valid_prefs(mode, opacity, ok) -> None:
    assert (valid_prefs(mode, opacity) is not None) is ok


# ---------- import is lazy ----------

def test_window_and_cli_import_without_pywebview() -> None:
    code = ("import sys; sys.modules['webview'] = None; "
            "import live_answer_assist.display.web.window, live_answer_assist.cli; "
            "assert sys.modules['webview'] is None; print('ok')")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          timeout=60, cwd=REPO)
    assert proc.returncode == 0 and proc.stdout.strip() == "ok", proc.stderr


def test_importing_window_module_does_not_import_webview() -> None:
    # `is not None`: a run that hides pywebview with sys.modules['webview'] = None still passes.
    code = ("import sys, live_answer_assist.cli; "
            "print(sys.modules.get('webview') is not None)")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          timeout=60, cwd=REPO)
    assert proc.returncode == 0 and proc.stdout.strip() == "False", proc.stderr


# ---------- cli --ui window ----------

# T64: after a call the window goes back to the start screen ("<reason> — press Start for a new
# call") and stays open until the user closes it.
FINISHED_HINT = cli.START_HINT


def press_start(window: Any) -> None:
    """Like the rep pressing Start on the start screen: a page client sends `start` and
    waits until the call runs (runs in the fake GUI thread)."""
    async def send() -> None:
        ws_url, origin = _ws_url(window.kwargs["url"])
        async with connect(ws_url, origin=origin, proxy=None) as ws:
            await ws.send(json.dumps({"type": "start"}))
            while True:
                data = json.loads(await asyncio.wait_for(ws.recv(), 5))
                if data.get("type") == "app" and data.get("calls", 0) >= 1:
                    return

    asyncio.run(send())


def _last_status(server: EventServer) -> dict[str, Any] | None:
    return json.loads(server._statuses[-1][1]) if server._statuses else None


def _window_cli(fakes, monkeypatch, tmp_path, on_start=None, page=None, *extra: str):
    """Run `--ui window` with a fake webview; `page(url)` is an async fake page client.

    The window opens on the start screen; the fake user presses Start first (T64). By default
    the user closes the window once the call has ended (it stays open on the start screen:
    "replay finished — press Start…", or an error status).
    """
    servers: list[EventServer] = []

    def close_when_finished(window: FakeWindow) -> None:
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and not window.gone.is_set():
            status = _last_status(servers[0]) if servers else None
            if status is not None and (FINISHED_HINT in status["message"]
                                       or status["state"] == "error"):
                window.user_close()
                return
            time.sleep(0.01)

    user = on_start or close_when_finished

    def start_then_user(window: FakeWindow) -> None:
        press_start(window)
        user(window)

    module = fake_webview(on_start=start_then_user)
    monkeypatch.setitem(sys.modules, "webview", module)
    monkeypatch.setattr(cli, "WINDOW_PREFS", tmp_path / "window.json")
    real_server = cli.EventServer

    def make_server(**kw: Any) -> EventServer:
        servers.append(real_server(**kw))
        return servers[-1]

    monkeypatch.setattr(cli, "EventServer", make_server)
    if page is not None:
        async def action() -> None:
            await _wait_for(lambda: bool(module.created)
                            and module.created[0].events.shown.is_set(), 5)
            await page(module.created[0].kwargs["url"], servers[0])
        FakeStt.action = action
    code = cli.main(_replay_args(fakes, "--ui", "window", *extra))
    return code, module, servers


def _ws_url(page_url: str) -> tuple[str, str]:
    parts = urlsplit(page_url)
    token = parse_qs(parts.query)["token"][0]
    return f"ws://{parts.netloc}/ws?token={token}", f"http://{parts.netloc}"


def test_cli_ui_window_shows_cards_and_stays_open_after_replay_until_closed(
        fakes, monkeypatch, capsys, tmp_path):
    got: list[str] = []

    async def page(url: str, server: EventServer) -> None:
        ws_url, origin = _ws_url(url)
        ws = await connect(ws_url, origin=origin, proxy=None)

        async def collect() -> None:
            try:
                async for message in ws:
                    got.append(message)
            except Exception:
                pass

        asyncio.get_running_loop().create_task(collect())
        await _wait_for(lambda: len(server._clients) == 1)

    code, module, servers = _window_cli(fakes, monkeypatch, tmp_path, None, page)
    out, err = capsys.readouterr()
    assert code == 0, err
    window = module.created[0]
    assert window.kwargs["url"].startswith(servers[0].url + "&ui=window")
    # The replay finished: the window stayed open (connected) until the user closed it.
    assert window.close_results == [False] and window.hidden == 1 and window.destroyed == 1
    assert "replay finished" in out and "ANSWER:" not in out
    assert out.rstrip().endswith(f"replay finished — {FINISHED_HINT}\nstopped")
    events = [parse_event(m) for m in got if json.loads(m).get("type") != "app"]
    cards = [e for e in events if isinstance(e, CardEvent)]
    assert len(cards) == 1 and cards[0].question == QUESTION
    statuses = [e for e in events if isinstance(e, StatusEvent)]
    assert statuses[-1].state == "stopped" and FINISHED_HINT in statuses[-1].message
    with pytest.raises(OSError):
        asyncio.run(asyncio.open_connection(HOST, servers[0].port))


def test_cli_ui_window_page_close_button_stops_the_app(fakes, monkeypatch, capsys, tmp_path):
    async def page(url: str, server: EventServer) -> None:
        ws_url, origin = _ws_url(url)
        async with connect(ws_url, origin=origin, proxy=None) as ws:
            await ws.send(json.dumps({"type": "close"}))
            await asyncio.sleep(30)  # cancelled by the close

    code, module, _ = _window_cli(fakes, monkeypatch, tmp_path, None, page)
    out, err = capsys.readouterr()
    assert code == 0 and "Traceback" not in err
    assert ends_stopped(out)
    assert fakes["closed"] and module.created[0].destroyed == 1
    assert module.created[0].hidden == 1  # hidden at once, destroyed after cleanup


def test_cli_ui_window_user_closes_window(fakes, monkeypatch, capsys, tmp_path):
    reached = threading.Event()

    async def page(url: str, server: EventServer) -> None:
        reached.set()
        await asyncio.sleep(30)

    def user(window: FakeWindow) -> None:
        reached.wait(5)
        window.user_close()

    code, module, _ = _window_cli(fakes, monkeypatch, tmp_path, user, page)
    out, _ = capsys.readouterr()
    assert code == 0 and ends_stopped(out)
    assert module.created[0].close_results == [False]


def test_cli_ui_window_collapse_and_prefs_messages(fakes, monkeypatch, capsys, tmp_path):
    async def page(url: str, server: EventServer) -> None:
        ws_url, origin = _ws_url(url)
        async with connect(ws_url, origin=origin, proxy=None) as ws:
            for message in ({"type": "collapse", "collapsed": True},
                            {"type": "collapse", "collapsed": True},  # repeat: ignored
                            {"type": "collapse", "collapsed": "yes"},
                            {"type": "prefs", "mode": "see-through", "opacity": 40},
                            {"type": "prefs", "mode": "x", "opacity": 40}):
                await ws.send(json.dumps(message))
            await _wait_for(lambda: (tmp_path / "window.json").exists())

    code, module, _ = _window_cli(fakes, monkeypatch, tmp_path, None, page)
    assert code == 0
    window = module.created[0]
    assert window.resizes == [(WIDTH, PILL_HEIGHT, FixPoint.NORTH | FixPoint.EAST)]
    assert load_prefs(tmp_path / "window.json") == ("see-through", 40)


def test_cli_ui_window_call_error_back_on_start_screen_then_close_exits_1(
        fakes, monkeypatch, capsys, tmp_path):
    """T64: a failed call returns to the start screen (the app keeps running); closing the
    window afterwards exits 1 because the last call failed."""
    from live_answer_assist.engine.stt import SttError

    async def page(url: str, server: EventServer) -> None:
        raise SttError("boom dg-test-SECRET-123")

    code, module, servers = _window_cli(fakes, monkeypatch, tmp_path, None, page)
    err = capsys.readouterr().err
    assert code == 1 and "boom" in err and "SECRET" not in err
    assert module.created[0].close_results == [False]  # still open until the user closed it
    assert module.created[0].destroyed == 1


def test_cli_ui_window_missing_pywebview_exits_2_before_keys(monkeypatch, capsys, tmp_path):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "webview", None)
    code = cli.main(["--replay", str(tmp_path / "x.wav"), "--ui", "window"])
    err = capsys.readouterr().err
    assert code == 2 and err.strip() == ("live-answer-assist: error: --ui window needs pywebview: "
                                         ".venv/bin/pip install -e '.[ui]'")


def test_check_ui_accepts_window_when_pywebview_imports(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "webview", fake_webview())
    assert cli.check_ui("window") is None
    assert cli.check_ui("browser") is None and cli.check_ui("terminal") is None


def test_ui_hop_through_window_page_url_under_50ms(fakes, monkeypatch, tmp_path) -> None:
    """engine -> WebSocket -> page using exactly the URL the window loads."""
    hops: list[float] = []

    async def page(url: str, server: EventServer) -> None:
        ws_url, origin = _ws_url(url)
        async with connect(ws_url, origin=origin, proxy=None) as ws:
            await _wait_for(lambda: len(server._clients) == 1)
            while True:  # drain the replay
                try:
                    await asyncio.wait_for(ws.recv(), 0.1)
                except asyncio.TimeoutError:
                    break
            for i in range(20):
                started = time.perf_counter()
                server.push(_card(f"hop{i}"))
                await _recv(ws)
                hops.append((time.perf_counter() - started) * 1000)

    code, _, _ = _window_cli(fakes, monkeypatch, tmp_path, None, page)
    assert code == 0 and len(hops) == 20
    assert sorted(hops)[len(hops) // 2] < 50


# ---------- T30 fold-in (a): GET/HEAD only ----------

async def _raw(server: EventServer, request: str) -> bytes:
    reader, writer = await asyncio.open_connection(HOST, server.port)
    writer.write(request.encode())
    await writer.drain()
    data = await asyncio.wait_for(reader.read(), 5)
    writer.close()
    await writer.wait_closed()
    return data


def _serve(test, **kw: Any):
    async def main() -> Any:
        server = EventServer(**kw)
        await server.start()
        try:
            return await test(server)
        finally:
            await server.close()

    return asyncio.run(main())


def test_head_returns_headers_without_body() -> None:
    async def test(server: EventServer) -> tuple[bytes, bytes]:
        head = await _raw(server, f"HEAD /app.js HTTP/1.1\r\nHost: {HOST}:{server.port}\r\n\r\n")
        get = await _raw(server, f"GET /app.js HTTP/1.1\r\nHost: {HOST}:{server.port}\r\n\r\n")
        return head, get

    head, get = _serve(test)
    head_headers, _, head_body = head.partition(b"\r\n\r\n")
    get_headers, _, get_body = get.partition(b"\r\n\r\n")
    assert head_headers.startswith(b"HTTP/1.1 200") and head_body == b""
    assert get_body == (STATIC_DIR / "app.js").read_bytes()
    assert f"Content-Length: {len(get_body)}".encode() in head_headers
    assert b"Content-Security-Policy" in head_headers


@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE", "OPTIONS", "PATCH", "TRACE"])
@pytest.mark.parametrize("path", ["/", "/app.js", "/nope"])
def test_other_methods_get_405_with_allow(method, path) -> None:
    async def test(server: EventServer) -> bytes:
        return await _raw(server, f"{method} {path} HTTP/1.1\r\nHost: {HOST}:{server.port}\r\n"
                                  "Content-Length: 0\r\n\r\n")

    raw = _serve(test)
    assert raw.startswith(b"HTTP/1.1 405") and b"Allow: GET, HEAD" in raw
    assert b"function" not in raw and b"<html" not in raw.lower()


def test_head_on_websocket_path_is_405() -> None:
    async def test(server: EventServer) -> bytes:
        return await _raw(server, f"HEAD /ws?token={server.token} HTTP/1.1\r\n"
                                  f"Host: {HOST}:{server.port}\r\n\r\n")

    raw = _serve(test)
    assert raw.startswith(b"HTTP/1.1 405") and raw.endswith(b"\r\n\r\n")


def test_bad_host_still_403_before_method_check() -> None:
    async def test(server: EventServer) -> bytes:
        return await _raw(server, "POST /app.js HTTP/1.1\r\nHost: evil.example.com\r\n"
                                  "Content-Length: 0\r\n\r\n")

    assert _serve(test).startswith(b"HTTP/1.1 403")


# ---------- T30 fold-in (b): open-link hardening ----------

def test_open_requires_http_scheme_even_for_card_urls(caplog) -> None:
    opened: list[str] = []
    odd = "ftp://files.example.com/a"

    async def test(server: EventServer) -> None:
        server.push(_card(url=odd))
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "open", "url": odd}))
            await asyncio.sleep(0.2)

    _serve(test, opener=opened.append)
    assert opened == []
    assert "refused to open" in caplog.text and odd not in caplog.text


def test_opener_error_logs_without_url_and_server_keeps_working(caplog) -> None:
    def opener(url: str) -> None:
        raise OSError(f"cannot open {url}")

    async def test(server: EventServer) -> str:
        server.push(_card())
        async with _connect(server) as ws:
            await _recv(ws)
            await ws.send(json.dumps({"type": "open", "url": DIAR}))
            await _wait_for(lambda: "could not open a link" in caplog.text)
            server.push(_card("after"))
            return parse_event(await _recv(ws)).id

    assert _serve(test, opener=opener) == "after"
    assert "could not open a link (OSError)" in caplog.text and DIAR not in caplog.text


def test_open_is_fire_and_forget() -> None:
    release = threading.Event()
    closed: list[bool] = []
    calls: list[str] = []

    def slow_opener(url: str) -> None:
        calls.append(url)
        release.wait(5)

    async def test(server: EventServer) -> None:
        server.push(_card())
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "open", "url": DIAR}))
            await ws.send(json.dumps({"type": "close"}))
            await _wait_for(lambda: closed)  # handled while the opener still blocks
            assert calls == [DIAR] and not release.is_set()
        release.set()

    _serve(test, opener=slow_opener, on_close=lambda: closed.append(True))
    assert closed == [True]


def test_open_dedupes_within_window_then_allows_again() -> None:
    now = [100.0]
    opened: list[str] = []
    other = "https://developers.deepgram.com/docs/smart-format"

    async def test(server: EventServer) -> None:
        server.push(_card(url=DIAR))
        server.push(_card("c2", url=other))
        async with _connect(server) as ws:
            async def send(url: str) -> None:
                await ws.send(json.dumps({"type": "open", "url": url}))
                await asyncio.sleep(0.05)

            await send(DIAR)
            await send(DIAR)  # same URL, same instant: skipped
            await send(other)  # different URL: opened
            now[0] += OPEN_DEDUPE_S - 0.1
            await send(DIAR)  # still inside the window
            now[0] += 0.2
            await send(DIAR)  # window passed: opened again
            await _wait_for(lambda: len(opened) == 3)

    _serve(test, opener=opened.append, clock=lambda: now[0])
    assert opened == [DIAR, other, DIAR]


def test_close_cancels_pending_open_tasks() -> None:
    release = threading.Event()

    async def main() -> int:
        server = EventServer(opener=lambda url: release.wait(2))
        await server.start()
        server.push(_card())
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "open", "url": DIAR}))
            await _wait_for(lambda: server._open_tasks)
        await server.close()
        pending = len([t for t in server._open_tasks if not t.done()])
        release.set()
        await asyncio.sleep(0.05)
        return pending

    assert asyncio.run(main()) <= 1  # cancelled (to_thread thread finishes on its own)


# ---------- T30 fold-in (d): push type check ----------

def test_push_unsupported_object_raises_type_error_without_state_change() -> None:
    server = EventServer()

    class Bad:
        def to_json(self) -> str:  # would succeed if called
            return "{}"

    for bad in (Link("t", DIAR), Bad(), None, "{}"):
        with pytest.raises(TypeError, match="unsupported event"):
            server.push(bad)  # type: ignore[arg-type]
    assert server._seq == 0 and server._replay() == []


# ---------- T30 fold-in (e): replay without orphan debug panels ----------

def _debug_for(cid: str, outcome: str) -> DebugEvent:
    return DebugEvent(id=cid, question="q?", outcome=outcome, threshold=8)


def test_replay_drops_debug_events_whose_card_was_evicted() -> None:
    server = EventServer()
    for i in range(12):  # cards c0..c11; c0 and c1 are evicted from the 10-card buffer
        server.push(_card(f"c{i}"))
        server.push(_debug_for(f"c{i}", "card"))
    server.push(_debug_for("x1", "no_card"))  # no card by design: kept
    server.push(_debug_for("x2", "error"))
    replayed = [parse_event(m) for m in server._replay()]
    card_ids = [e.id for e in replayed if isinstance(e, CardEvent)]
    debug_ids = [e.id for e in replayed if isinstance(e, DebugEvent)]
    assert card_ids == [f"c{i}" for i in range(2, 12)]
    assert set(debug_ids) <= set(card_ids) | {"x1", "x2"}
    assert {"x1", "x2"} <= set(debug_ids)
    assert "c0" not in debug_ids and "c1" not in debug_ids


def test_replay_keeps_no_answer_debug_with_its_card() -> None:
    server = EventServer()
    server.push(_no_answer("n1"))
    server.push(_debug("n1"))
    assert [type(parse_event(m)).__name__ for m in server._replay()] == \
        ["CardEvent", "DebugEvent"]


def test_live_push_still_sends_debug_after_its_card() -> None:
    async def test(server: EventServer) -> list[str]:
        async with _connect(server) as ws:
            await _wait_for(lambda: len(server._clients) == 1)
            server.push(_card("c1"))
            server.push(_debug_for("c1", "card"))
            server.push(StatusEvent("listening", "listening"))
            return [json.loads(await _recv(ws))["type"] for _ in range(3)]

    assert _serve(test) == ["card", "debug", "status"]


# ---------- page (static contract) ----------

def _static(name: str) -> str:
    return (STATIC_DIR / name).read_text(encoding="utf-8")


def test_page_close_button_hidden_by_default_and_only_shown_in_window_mode() -> None:
    html, js, css = _static("index.html"), _static("app.js"), _static("app.css")
    assert 'aria-label="Close and stop" hidden>' in html
    assert '$("btn-close").hidden = !inWindow;' in js
    assert 'params.get("ui") === "window"' in js
    assert "[hidden] { display: none !important; }" in css


def test_page_sends_collapse_and_prefs_only_in_window_mode() -> None:
    js = _static("app.js")
    assert 'if (inWindow) send({ type: "collapse", collapsed: on });' in js
    assert "if (!inWindow) return;" in js[js.index("function sendPrefs"):]
    assert 'send({ type: "prefs", mode: mode, opacity: Number($("opacity").value) });' in js


def test_page_reads_initial_prefs_from_url_after_local_storage() -> None:
    js = _static("app.js")
    body = js[js.index("function initialMode"):js.index("function applyOpacity")]
    assert body.index("load(STORE_MODE)") < body.index('params.get("mode")')
    assert 'params.get("opacity")' in js


def test_page_gives_up_reconnecting_with_a_clear_message() -> None:
    js = _static("app.js")
    assert "const MAX_RECONNECTS = 6;" in js
    assert '"app stopped — reopen from the terminal"' in js
    close = js[js.index('ws.addEventListener("close"'):]
    assert close.index("attempts >= MAX_RECONNECTS") < close.index("setTimeout(connect")


def test_page_caps_cards_and_debug_only_panels_separately() -> None:
    js = _static("app.js")
    trim = js[js.index("function trimItems"):js.index("function addItem")]
    assert 'contains("debug-only")' in trim and "kept[kind] > MAX_ITEMS" in trim
    debug = js[js.index("function renderDebug"):js.index("// ---------- transcript")]
    assert 'event.outcome === "card" || event.outcome === "no_answer"' in debug
    assert "addItem(event.id, true)" in debug


def test_page_header_is_the_window_drag_region() -> None:
    html = _static("index.html")
    assert '<div class="state pywebview-drag-region">' in html
    tools = html[html.index('<div class="tools">'):]
    assert "pywebview-drag-region" not in tools  # the opacity slider must not drag


def test_page_has_no_anchor_navigation() -> None:
    """Links are buttons that ask Python to open them; WKWebView never navigates away."""
    html, js = _static("index.html"), _static("app.js")
    assert "<a " not in html and 'createElement("a")' not in js and '"a"' not in js


# ---------- packaging ----------

def test_pyproject_declares_ui_extra_with_pywebview() -> None:
    import tomllib

    data = tomllib.loads((REPO / "pyproject.toml").read_text())
    ui = data["project"]["optional-dependencies"]["ui"]
    assert len(ui) == 1 and ui[0].startswith("pywebview>=")


# ---------- real GUI (manual opt-in) ----------

@pytest.mark.skipif(os.environ.get("DG_GUI_TESTS") != "1", reason="set DG_GUI_TESTS=1")
def test_real_window_opens_and_closes() -> None:  # pragma: no cover - needs a display
    app = FloatingWindow(stop_timeout_s=5)

    async def pipeline() -> None:
        server = EventServer(on_close=app.request_stop)
        await server.start()
        try:
            app.page_ready(server.url)
            server.push(_card())
            await asyncio.sleep(2)
        finally:
            await server.close()

    assert app.run(pipeline) is False


# ---------- T30 fold-in (c): defang edge forms (Python; JS parity is in test_web_gaps) ----------

@pytest.mark.parametrize(("url", "expected"), [
    ("  https://evil.example.com/x", "hxxps://evil[.]example[.]com/x"),
    ("\t\nhttp://evil.example.com", "hxxp://evil[.]example[.]com"),
    (" ﻿https://e.f", "hxxps://e[.]f"),
    ("//evil.example.com/x.y", "//evil[.]example[.]com/x.y"),
    ("  //evil.example.com", "//evil[.]example[.]com"),
    ("\\\\evil.example.com", "\\\\evil[.]example[.]com"),
    ("https:///evil.example.com", "hxxps:///evil[.]example[.]com"),
    ("file:///etc/passwd", "file[:]///etc/passwd"),
    ("/relative/path.html", "/relative/path.html"),
])
def test_defang_leading_space_and_protocol_relative(url, expected) -> None:
    from live_answer_assist.display.terminal import defang

    assert defang(url) == expected
