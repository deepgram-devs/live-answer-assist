"""T32 fold-ins: close watchdog for a hung pipeline cleanup, collapse state restored when the
resize fails, defang of leading bidi controls (Python + JS parity), and `--live` in window mode
keeping the window open after the capture ends. Fake webview only; no GUI, no network."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
import threading
import time
from typing import Any

import pytest

from live_answer_assist import cli
from live_answer_assist.display.terminal import _clean, defang
from live_answer_assist.display.web.server import STATIC_DIR, EventServer
from live_answer_assist.display.web.window import PILL_HEIGHT, WIDTH
from tests.test_cli import (  # noqa: F401  (fixtures)
    REPO,
    _restore_logging,
    fakes,
    keys,
)
from tests.test_web_window import (
    FINISHED_HINT,
    PAGE,
    FakeWindow,
    FixPoint,
    _app,
    _cancellable,
    _pipeline_threads,
    _shown_window,
    fake_webview,
    press_start,
)

NE = FixPoint.NORTH | FixPoint.EAST


# ---------- (a) watchdog: a hung cleanup can't leave an invisible running app ----------

def _hung_cleanup(app: Any, state: dict[str, Any], release: threading.Event):
    """A pipeline whose cleanup after cancel blocks until `release` is set."""
    async def pipeline() -> None:
        app.page_ready(PAGE)
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            state["cancelled"] = True
            await asyncio.to_thread(release.wait, 10)
            raise

    return pipeline


def _wait_threads_gone(timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while _pipeline_threads() and time.monotonic() < deadline:
        time.sleep(0.01)


@pytest.mark.parametrize("how", ["window", "page"])
def test_watchdog_destroys_hidden_window_when_cleanup_hangs(how, caplog) -> None:
    state: dict[str, Any] = {}
    release = threading.Event()
    holder: dict[str, Any] = {}

    def close(window: FakeWindow) -> None:
        time.sleep(0.05)
        if how == "window":
            window.user_close()  # cancelled close: hidden, pipeline asked to stop
        else:
            holder["app"].close()  # the page's close button

    module = fake_webview(on_start=close)
    app = _app(module, stop_timeout_s=0.3)
    holder["app"] = app
    started = time.monotonic()
    try:
        assert app.run(_hung_cleanup(app, state, release)) is True
        elapsed = time.monotonic() - started
    finally:
        release.set()
        _wait_threads_gone()
    window = module.created[0]
    assert state["cancelled"]
    assert window.hidden == 1 and window.destroyed == 1 and window.gone.is_set()
    assert elapsed < 3  # watchdog (0.3 s) + join (0.3 s), not the 10 s hang
    assert "closing the window anyway" in caplog.text
    assert not _pipeline_threads()


def test_watchdog_stays_quiet_when_the_pipeline_stops_in_time(caplog) -> None:
    state: dict[str, Any] = {}

    def close(window: FakeWindow) -> None:
        time.sleep(0.05)
        window.user_close()

    module = fake_webview(on_start=close)
    app = _app(module, stop_timeout_s=0.5)
    assert app.run(_cancellable(app, state)) is True
    time.sleep(0.7)  # past the watchdog deadline
    window = module.created[0]
    assert state["cleaned_up"] and window.destroyed == 1  # the pipeline thread's, only
    assert "closing the window anyway" not in caplog.text


def test_watchdog_never_runs_without_a_close() -> None:
    module = fake_webview()
    app = _app(module, stop_timeout_s=0.2)

    async def pipeline() -> None:
        app.page_ready(PAGE)
        await asyncio.sleep(0.05)

    assert app.run(pipeline) is False  # ended on its own
    assert not app._watchdog_started and module.created[0].destroyed == 1


def test_watchdog_started_once_for_repeated_closes(monkeypatch) -> None:
    app = _app(fake_webview(), stop_timeout_s=5.0)
    window = _shown_window(app)
    started: list[Any] = []
    real_thread = threading.Thread

    def thread(*a: Any, **k: Any) -> threading.Thread:
        started.append(k.get("name"))
        return real_thread(*a, **k)

    monkeypatch.setattr(threading, "Thread", thread)
    app.close()
    app.close()
    window.user_close()  # a window close after the page close: still one watchdog
    assert window.hidden >= 2 and app._watchdog_started
    assert started.count("live-answer-assist-watchdog") == 1
    app._done.set()  # let the watchdog thread exit


def test_watchdog_does_not_destroy_twice_after_pipeline_thread_claimed_it() -> None:
    app = _app(fake_webview(), stop_timeout_s=0.05)
    window = _shown_window(app)
    with app._lock:
        assert app._claim_destroy()  # e.g. the pipeline thread got there first
    app._watchdog()  # _done never set: times out, but the destroy is already claimed
    assert window.destroyed == 0


# ---------- (b) collapse: state follows the window when resize fails ----------

def test_collapse_restores_state_when_resize_raises(caplog) -> None:
    app = _app(fake_webview())
    window = _shown_window(app)
    calls: list[tuple[int, int]] = []
    fail = {"on": True}

    def resize(width: int, height: int, fix_point: Any = None) -> None:
        calls.append((width, height))
        if fail["on"]:
            raise RuntimeError("busy")

    window.resize = resize
    app.collapse(True)
    assert app._collapsed is False and "could not resize the window" in caplog.text
    fail["on"] = False
    app.collapse(True)  # retried, not ignored as a repeat
    assert app._collapsed is True
    assert calls == [(WIDTH, PILL_HEIGHT), (WIDTH, PILL_HEIGHT)]


def test_failed_expand_keeps_collapsed_so_expand_can_retry() -> None:
    app = _app(fake_webview())
    window = _shown_window(app)
    app.collapse(True)
    assert window.resizes == [(WIDTH, PILL_HEIGHT, NE)]

    def broken(*a: Any, **k: Any) -> None:
        raise RuntimeError("busy")

    window.resize = broken
    app.collapse(False)
    assert app._collapsed is True
    del window.resize  # back to the recording FakeWindow.resize
    app.collapse(False)
    assert app._collapsed is False and window.resizes[-1][1] > PILL_HEIGHT


# ---------- (c) defang: leading bidi controls ----------

BIDI = ["‪", "‫", "‬", "‭", "‮",
        "⁦", "⁧", "⁨", "⁩", "‮⁦ ​"]


@pytest.mark.parametrize("prefix", BIDI)
def test_defang_after_bidi_prefix(prefix) -> None:
    for url in ("https://evil.example.com/a", "//evil.example.com/a"):
        out = defang(_clean(prefix + url))
        assert "evil.example.com" not in out and "evil[.]example[.]com" in out
        assert out.startswith(("hxxps://", "//"))


def test_defang_keeps_bidi_controls_that_are_not_leading() -> None:
    assert defang("https://a.b/x‮y") == "hxxps://a[.]b/x‮y"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not on PATH")
def test_js_defang_matches_python_for_bidi_prefixes() -> None:
    js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    start = js.index("  const CONTROL_RE")
    script = (js[start:js.index("\n", start)] + "\n"
              + js[js.index("  function clean("):js.index("  function el(")]
              + js[js.index("  function defang("):js.index("  function host(")]
              + "const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
              + "process.stdout.write(JSON.stringify(input.map(defang)));\n")
    cases = [p + u for p in BIDI
             for u in ("https://evil.example.com/a", "//evil.example.com/a", "www.a.b")]
    cases.append("https://a.b/x‮y")
    proc = subprocess.run(["node", "-e", script], input=json.dumps(cases),
                          capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == [defang(_clean(c)) for c in cases]


# ---------- (d) --live in window mode: the window stays open after the capture ends ----------

def test_cli_window_live_capture_end_keeps_window_open_until_closed(
        fakes, monkeypatch, capsys, tmp_path) -> None:
    made: list[dict[str, Any]] = []
    servers: list[EventServer] = []

    class FakeLiveCapture:
        sample_rate = 16000
        channels = 2

        def __init__(self, **kwargs: Any) -> None:
            made.append(kwargs)

        async def chunks(self):
            yield bytes(4 * 1600)

        def close(self) -> None:
            fakes["closed"].append(True)

    seen: dict[str, Any] = {}

    def close_when_finished(window: FakeWindow) -> None:
        press_start(window)  # T64: the window opens on the start screen
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and not window.gone.is_set():
            status = servers[0]._statuses[-1] if servers and servers[0]._statuses else None
            if status is not None and FINISHED_HINT in status[1]:
                seen["status"] = status
                seen["open_while_finished"] = not window.gone.is_set()
                window.user_close()
                return
            time.sleep(0.01)

    module = fake_webview(on_start=close_when_finished)
    monkeypatch.setitem(sys.modules, "webview", module)
    monkeypatch.setattr(cli, "WINDOW_PREFS", tmp_path / "window.json")
    monkeypatch.setattr(cli, "LiveCapture", FakeLiveCapture)
    real_server = cli.EventServer

    def make_server(**kw: Any) -> EventServer:
        servers.append(real_server(**kw))
        return servers[-1]

    monkeypatch.setattr(cli, "EventServer", make_server)
    argv = ["--live", "--mic-as-customer", "--ui", "window", "--sources",
            str(REPO / "sources.csv"), "--cache-dir", str(fakes["cache"]), "--no-warmup"]
    code = cli.main(argv)
    out, err = capsys.readouterr()
    assert code == 0, err
    assert made == [{"mic_device": None, "system_device": None, "mic_as_customer": True}]
    assert seen["open_while_finished"]
    status = json.loads(seen["status"][1])
    assert status["message"] == f"capture ended — {FINISHED_HINT}"
    assert status["state"] == "stopped"
    assert "replay finished" not in out
    assert out.rstrip().endswith(f"capture ended — {FINISHED_HINT}\nstopped")
    window = module.created[0]
    assert window.close_results == [False] and window.hidden == 1 and window.destroyed == 1
    assert fakes["closed"] and not _pipeline_threads()
