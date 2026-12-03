"""T31b probes (tester): keep_open shutdown paths, errors after the page is up, close before the
window is shown, collapse/expand sequences with resize events, terminal/browser modes unchanged,
and Python/JS defang parity for zero-width prefixes mixed with whitespace. Fake webview only."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import time
from typing import Any

import pytest

from live_answer_assist import cli
from live_answer_assist.display.terminal import defang
from live_answer_assist.display.web.server import STATIC_DIR, EventServer
from live_answer_assist.display.web.window import HEIGHT, PILL_HEIGHT, WIDTH
from live_answer_assist.events import StatusEvent, parse_event
from tests.test_cli import (  # noqa: F401  (fixtures)
    FakeStt,
    _replay_args,
    _restore_logging,
    fakes,
    keys,
)
from tests.test_web_display import _wait_for
from tests.test_web_window import (
    FINISHED_HINT,
    FakeWindow,
    press_start,
    FixPoint,
    _app,
    _pipeline_threads,
    _shown_window,
    _window_cli,
    fake_webview,
)
from tests.test_web_window_gaps import _clean

NE = FixPoint.NORTH | FixPoint.EAST


# ---------- keep_open: Ctrl-C while waiting for the user to close ----------

def _ctrl_c_once_finished(monkeypatch, tmp_path, fakes):
    """`--ui window` where the GUI loop gets a KeyboardInterrupt once the window says
    'replay finished — close this window to exit' (the keep_open wait)."""
    servers: list[EventServer] = []
    module = fake_webview()

    def start(**kwargs: Any) -> None:
        window = module.created[-1]
        for handler in window.events.before_show.handlers:
            handler(window)
        window.events.shown.fire()
        press_start(window)
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            status = servers[0]._statuses[-1] if servers and servers[0]._statuses else None
            if status is not None and FINISHED_HINT in status[1]:
                raise KeyboardInterrupt
            time.sleep(0.01)
        raise AssertionError("never reached the keep_open state")

    module.start = start
    monkeypatch.setitem(sys.modules, "webview", module)
    monkeypatch.setattr(cli, "WINDOW_PREFS", tmp_path / "window.json")
    real_server = cli.EventServer

    def make_server(**kw: Any) -> EventServer:
        servers.append(real_server(**kw))
        return servers[-1]

    monkeypatch.setattr(cli, "EventServer", make_server)
    code = cli.main(_replay_args(fakes, "--ui", "window"))
    return code, module, servers


def test_ctrl_c_while_kept_open_exits_0_with_stopped(fakes, monkeypatch, capsys, tmp_path):
    started = time.monotonic()
    code, module, servers = _ctrl_c_once_finished(monkeypatch, tmp_path, fakes)
    out, err = capsys.readouterr()
    assert code == 0 and "Traceback" not in err
    assert time.monotonic() - started < 6
    assert out.rstrip().endswith(f"replay finished — {FINISHED_HINT}\nstopped")
    window = module.created[0]
    assert window.destroyed == 1  # the pipeline thread closed it after the server shut down
    assert fakes["closed"]
    assert not _pipeline_threads()


def test_window_close_while_kept_open_closes_server_and_exits_0(
        fakes, monkeypatch, capsys, tmp_path):
    """Default _window_cli path (user closes once finished) also frees the server port."""
    import asyncio

    code, module, servers = _window_cli(fakes, monkeypatch, tmp_path)
    out, err = capsys.readouterr()
    assert code == 0 and "Traceback" not in err
    assert out.count("stopped") >= 1 and out.rstrip().endswith("stopped")
    assert "stopping…" not in out  # the pipeline already ended; only the wait was cancelled
    with pytest.raises(OSError):
        asyncio.run(asyncio.open_connection("127.0.0.1", servers[0].port))


# ---------- error during a call: back on the start screen (T64) ----------

def test_error_after_page_ready_returns_to_start_screen_then_exit_1(
        fakes, monkeypatch, capsys, tmp_path):
    from live_answer_assist.engine.stt import SttError

    statuses: list[StatusEvent] = []

    async def page(url: str, server: EventServer) -> None:
        raise SttError("boom")

    real_push = EventServer.push

    def record(self, event: Any) -> None:
        if isinstance(event, StatusEvent):
            statuses.append(event)
        return real_push(self, event)

    monkeypatch.setattr(EventServer, "push", record)
    started = time.monotonic()
    # The default fake user closes the window once the error status shows.
    code, module, _ = _window_cli(fakes, monkeypatch, tmp_path, None, page)
    out, err = capsys.readouterr()
    assert code == 1 and "boom" in err
    assert time.monotonic() - started < 6
    window = module.created[0]
    assert window.destroyed == 1 and window.close_results == [False]
    assert FINISHED_HINT not in out
    assert all(FINISHED_HINT not in s.message for s in statuses)
    # the error status is the last one before the user closed the window ("stopped")
    assert statuses[-1].message == "stopped" and statuses[-2].state == "error"
    assert not _pipeline_threads()


# ---------- terminal / browser unchanged ----------

def test_terminal_replay_has_no_keep_open_hint(fakes, capsys):
    assert cli.main(_replay_args(fakes)) == 0
    out = capsys.readouterr().out
    assert out.rstrip().endswith("replay finished") and FINISHED_HINT not in out


def test_browser_autostart_replay_exits_on_finish(fakes, monkeypatch, capsys):
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: True)
    messages: list[str] = []
    servers: list[EventServer] = []
    real_server = cli.EventServer

    def make_server(**kw: Any) -> EventServer:
        servers.append(real_server(**kw))
        # T64: the page's close button quits the app; no other window callbacks
        assert not {"on_collapse", "on_prefs"} & set(kw)
        return servers[-1]

    real_push = EventServer.push

    def record(self, event: Any) -> None:
        messages.append(event.to_json())
        return real_push(self, event)

    monkeypatch.setattr(cli, "EventServer", make_server)
    monkeypatch.setattr(EventServer, "push", record)
    result: dict[str, int] = {}
    thread = threading.Thread(
        target=lambda: result.setdefault("code", cli.main(
            _replay_args(fakes, "--ui", "browser", "--autostart"))),
        daemon=True)
    thread.start()
    thread.join(10)
    assert not thread.is_alive(), "browser mode kept running after the replay finished"
    out = capsys.readouterr().out
    assert result["code"] == 0
    assert out.rstrip().endswith("replay finished") and FINISHED_HINT not in out
    statuses = [e for e in map(parse_event, messages) if isinstance(e, StatusEvent)]
    assert statuses[-1].message == "replay finished" and statuses[-1].state == "stopped"


def test_run_app_autostart_defaults_to_false() -> None:
    import inspect

    assert inspect.signature(cli.run_app).parameters["autostart"].default is False


# ---------- close before the window is shown ----------

def test_closing_event_before_shown_stops_without_hide() -> None:
    app = _app(fake_webview())
    window = FakeWindow("t", {"width": WIDTH, "height": HEIGHT}, None)
    app._window = window  # created, not shown: hide() would wait for the show
    assert app._on_closing() is False
    assert app._stop.is_set() and window.hidden == 0
    assert app._on_closing() is True  # second request goes through


def test_close_then_shown_destroys_once_pipeline_ends() -> None:
    app = _app(fake_webview())
    window = FakeWindow("t", {"width": WIDTH, "height": HEIGHT}, None)
    app._window = window
    app.close()  # before shown: only stops

    async def pipeline() -> None:
        return

    app._pipeline_thread(pipeline)
    assert window.destroyed == 0 and app._stopped_at_done is True
    window.events.shown.fired.set()
    app._on_shown()
    assert window.destroyed == 1 and window.hidden == 0


def test_page_close_after_window_closed_does_not_hide() -> None:
    app = _app(fake_webview())
    window = _shown_window(app)
    app._on_closed()
    app.close()
    assert window.hidden == 0


# ---------- collapse / expand sequences ----------

def test_long_collapse_expand_sequence_alternates_and_restores() -> None:
    app = _app(fake_webview())
    window = _shown_window(app)
    seq = [True, True, False, True, False, False, True, False, True, True, False]
    for collapsed in seq:
        app.collapse(collapsed)
    expected, state = [], False
    for collapsed in seq:
        if collapsed != state:
            state = collapsed
            expected.append((WIDTH, PILL_HEIGHT if collapsed else HEIGHT, NE))
    assert window.resizes == expected
    assert window.resizes[-1] == (WIDTH, HEIGHT, NE)


def test_resizes_while_collapsed_never_change_the_expanded_size() -> None:
    app = _app(fake_webview())
    window = _shown_window(app)
    app._on_resized(420.0, 640.0)  # user resize while expanded: cached
    app.collapse(True)
    for w, h in ((420.0, float(PILL_HEIGHT)), (500.0, 300.0), (300.0, 900.0), (420.0, 10.0)):
        app._on_resized(w, h)  # pill echo, or a drag on the pill: ignored
    app.collapse(False)
    app._on_resized(420.0, float(PILL_HEIGHT))  # late pill echo after expanding: ignored
    app.collapse(True)
    app.collapse(False)
    assert window.resizes == [(420, PILL_HEIGHT, NE), (420, 640, NE),
                              (420, PILL_HEIGHT, NE), (420, 640, NE)]


def test_resize_events_from_many_threads_while_collapsed_are_ignored() -> None:
    app = _app(fake_webview())
    window = _shown_window(app)
    app.collapse(True)
    threads = [threading.Thread(target=app._on_resized, args=(float(500 + i), float(700 + i)))
               for i in range(50)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    app.collapse(False)
    assert window.resizes[-1] == (WIDTH, HEIGHT, NE)


def test_collapse_after_pipeline_done_and_window_closed_is_a_no_op() -> None:
    app = _app(fake_webview())
    window = _shown_window(app)
    app._on_closed()
    app.collapse(True)
    assert window.resizes == []


# ---------- defang parity: zero-width mixed with whitespace ----------

ZW = ["​", "‌", "‍", "‎", "‏", "⁠", "⁡", "⁢",
      "⁣", "⁤", "᠎", "﻿"]
SPACES = [" ", "\t", " ", " ", "　", "\n"]
MIXED = ([zw + sp for zw in ZW for sp in SPACES] + [sp + zw for zw in ZW for sp in SPACES]
         + ["".join(ZW), " ".join(ZW), "​ ⁠\t﻿᠎ ",
            "​" * 20 + " " * 5 + "⁤"])
URLS = ["https://evil.example.com/a", "//evil.example.com/a", "http://a.b.c/x?y=1",
        "javascript:alert(1)", "\\\\evil.com/x"]


@pytest.mark.parametrize("prefix", MIXED, ids=lambda p: "+".join(f"{ord(c):04x}" for c in p))
def test_defang_after_mixed_zero_width_and_space_prefix(prefix) -> None:
    for url in ("https://evil.example.com/a", "//evil.example.com/a"):
        out = defang(_clean(prefix + url))
        assert "evil.example.com" not in out and "evil[.]example[.]com" in out


def test_zero_width_inside_url_is_not_stripped() -> None:
    """Only leading chars are stripped; an inner ZWSP stays (the host still gets defanged)."""
    out = defang("https://evil​.example.com/a")
    assert out.startswith("hxxps://") and "​" in out


@pytest.mark.skipif(shutil.which("node") is None, reason="node not on PATH")
def test_js_defang_matches_python_for_mixed_prefixes() -> None:
    js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    start = js.index("  const CONTROL_RE")
    script = (js[start:js.index("\n", start)] + "\n"
              + js[js.index("  function clean("):js.index("  function el(")]
              + js[js.index("  function defang("):js.index("  function host(")]
              + "const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
              + "process.stdout.write(JSON.stringify(input.map(defang)));\n")
    cases = [p + u for p in MIXED + ZW + [""] for u in URLS]
    cases += ["https://evil​.example.com/a", "​", "​ ⁠", ""]
    proc = subprocess.run(["node", "-e", script], input=json.dumps(cases),
                          capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    want = [defang(_clean(c)) for c in cases]
    mismatches = [(repr(c), g, w) for c, g, w in zip(cases, got, want) if g != w]
    assert not mismatches, mismatches[:5]
