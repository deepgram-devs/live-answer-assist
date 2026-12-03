"""T64 tester gaps: Start/Stop races, Stop during knowledge load and warm-up, no leaked tasks or
threads after start/stop cycles, per-call state never reused across Starts, no keys in
start-screen errors.

No network, no pywebview: same fakes as tests/test_start_screen_t64.py."""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
from typing import Any

from live_answer_assist import cli
from live_answer_assist.call_control import FINISHED, IDLE, STOPPED, CallController
from live_answer_assist.display.web.server import EventServer, WebDisplay
from live_answer_assist.engine.answer import WARMUP_WRITER_USER
from live_answer_assist.events import TranscriptEvent
from tests.fakes import FakeKeychain
from tests.test_cli import (  # noqa: F401  (fixtures)
    QUESTION,
    SECRET_AN,
    SECRET_DG,
    FakeStt,
    _replay_args,
    _restore_logging,
    fakes,
    keys,
)
from tests.test_start_screen_t64 import FakeDisplay, _one_call, _ui_calls
from tests.test_web_display import _connect, _recv, _wait_for


def _customer(text: str) -> TranscriptEvent:
    return TranscriptEvent(speaker="customer", text=text, is_final=True, utterance_end=True)


# ---------- CallController races ----------


def test_stop_in_the_same_tick_as_start_returns_to_idle() -> None:
    """A Stop that arrives before the call task ran its first step (e.g. Start and Stop
    frames read back to back) must not wedge the controller in "stopping"."""

    async def call() -> None:
        await asyncio.sleep(10)

    async def main() -> None:
        controller = CallController(call)
        assert controller.start() == ""
        assert controller.stop() == ""
        for _ in range(50):
            await asyncio.sleep(0)
        assert controller.state == IDLE, controller.state
        assert controller.last == STOPPED
        assert controller.start() == ""  # Start works again
        await controller.shutdown()

    asyncio.run(asyncio.wait_for(main(), 5))


def test_start_then_stop_frames_back_to_back_over_the_socket(fakes) -> None:
    """The same race from the page: Start and Stop sent without waiting in between."""
    calls, _ = _ui_calls(fakes)
    calls.display = WebDisplay(EventServer(calls=calls.controller))

    async def hang() -> None:
        await asyncio.Event().wait()

    FakeStt.action = hang

    async def main() -> None:
        server = calls.display.server
        calls.controller.on_change = server.broadcast_app
        await server.start()
        try:
            async with _connect(server) as ws:
                await _recv(ws)
                await ws.send(json.dumps({"type": "start"}))
                await ws.send(json.dumps({"type": "stop"}))
                await _wait_for(lambda: calls.controller.calls == 1, timeout=5)
                await asyncio.sleep(0.2)
                snap = calls.controller.snapshot()
                assert snap["state"] == IDLE and snap["last"] == STOPPED, snap
                FakeStt.action = None
                await ws.send(json.dumps({"type": "start"}))
                await _wait_for(lambda: calls.controller.last == FINISHED, timeout=5)
        finally:
            await calls.close()
            await server.close()

    asyncio.run(main())


# ---------- Stop during knowledge load / warm-up ----------


def test_stop_during_knowledge_load_then_start_loads_again(fakes, monkeypatch) -> None:
    real = cli.load_docs_index
    gate = {"block": True, "loads": 0}
    entered = asyncio.Event

    async def slow(sources, **kw):
        gate["loads"] += 1
        if gate["block"]:
            gate["entered"].set()
            await asyncio.Event().wait()
        return await real(sources, **kw)

    monkeypatch.setattr(cli, "load_docs_index", slow)
    calls, _ = _ui_calls(fakes)

    async def main() -> None:
        gate["entered"] = entered()
        assert calls.controller.start() == ""
        await asyncio.wait_for(gate["entered"].wait(), 5)
        assert calls.controller.stop() == ""
        await asyncio.wait_for(calls.controller.wait(), 5)
        assert calls.controller.last == STOPPED and calls.controller.state == IDLE
        assert calls.knowledge.current is None  # nothing half-loaded is kept
        gate["block"] = False
        await asyncio.wait_for(_one_call(calls), 5)
        assert calls.controller.last == FINISHED, calls.controller.error
        await calls.close()
        leftover = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        assert leftover == []

    asyncio.run(main())
    assert gate["loads"] == 2
    assert FakeStt.instances and len(FakeStt.instances) == 1  # no STT for the stopped call


def test_stop_during_warm_up_then_start_warms_again(fakes) -> None:
    parser = cli.build_parser()
    base = parser.parse_args([a for a in _replay_args(fakes) if a != "--no-warmup"]
                             + ["--ui", "browser"])
    base.brief_notes, base.brief_edits = "", cli.BriefEdits()
    calls = cli.UiCalls(base, environ=cli.os.environ,
                        store=cli.SettingsStore(environ=cli.os.environ), keystore=FakeKeychain())
    calls.display = FakeDisplay()
    llm = fakes["llm"]
    real = llm.complete_with_meta
    state: dict[str, Any] = {"block": True}

    async def blocking(**kw: Any):
        if kw.get("user") == WARMUP_WRITER_USER and state["block"]:
            state["entered"].set()
            await asyncio.Event().wait()
        return await real(**kw)

    llm.complete_with_meta = blocking  # type: ignore[method-assign]

    async def main() -> None:
        state["entered"] = asyncio.Event()
        assert calls.controller.start() == ""
        await asyncio.wait_for(state["entered"].wait(), 5)
        assert calls.controller.stop() == ""
        await asyncio.wait_for(calls.controller.wait(), 5)
        assert calls.controller.last == STOPPED
        assert len(fakes["closed"]) == 1  # the capture built before warm-up was closed
        assert calls.knowledge.current is not None and not calls.knowledge.current.warm
        state["block"] = False
        await asyncio.wait_for(_one_call(calls), 5)
        assert calls.controller.last == FINISHED, calls.controller.error
        await calls.close()
        leftover = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        assert leftover == []

    asyncio.run(main())
    messages = [m for m, _ in calls.display.statuses]
    assert not any("warm-up skipped" in m for m in messages)  # the stopped warm-up didn't count
    assert len(FakeStt.instances) == 1


# ---------- no leaks over cycles ----------


def test_start_stop_cycles_leave_no_tasks_or_threads(fakes, recwarn) -> None:
    before = {t.ident for t in threading.enumerate()}
    calls, _ = _ui_calls(fakes)

    async def hang() -> None:
        hang.listening.set()  # type: ignore[attr-defined]
        await asyncio.Event().wait()

    async def main() -> None:
        for i in range(4):
            if i % 2:
                hang.listening = asyncio.Event()  # type: ignore[attr-defined]
                FakeStt.action = hang
                assert calls.controller.start() == ""
                await asyncio.wait_for(hang.listening.wait(), 5)  # type: ignore[attr-defined]
                assert calls.controller.stop() == ""
                await asyncio.wait_for(calls.controller.wait(), 5)
                assert calls.controller.last == STOPPED
            else:
                FakeStt.action = None
                await asyncio.wait_for(_one_call(calls), 5)
                assert calls.controller.last == FINISHED
        await calls.close()
        leftover = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        assert leftover == []

    asyncio.run(main())
    assert len(fakes["closed"]) == 4  # every capture closed, stopped or not
    after = {t.ident for t in threading.enumerate() if t.is_alive()}
    assert after <= before
    bad = [w for w in recwarn if issubclass(w.category, (RuntimeWarning, ResourceWarning))]
    assert bad == [], [str(w.message) for w in bad]


# ---------- per-call state ----------


def test_second_call_never_sees_the_first_calls_conversation(fakes) -> None:
    calls, _ = _ui_calls(fakes)
    llm = fakes["llm"]
    first_events = list(FakeStt.events)
    marker = "We run Zorblax nine thousand on premises."

    async def main() -> None:
        FakeStt.events = [_customer(marker), *first_events]
        await _one_call(calls)
        n = len(llm.calls)
        assert any(marker in c.user for c in llm.calls)  # the context window had it
        FakeStt.events = first_events
        await _one_call(calls)
        second = llm.calls[n:]
        assert second
        assert not any("Zorblax" in c.user for c in second)
        await calls.close()

    asyncio.run(main())


def test_reconnecting_page_after_restart_sees_only_the_new_call(fakes) -> None:
    calls, _ = _ui_calls(fakes)
    calls.display = WebDisplay(EventServer(calls=calls.controller))

    async def main() -> None:
        server = calls.display.server
        calls.controller.on_change = server.broadcast_app
        await server.start()
        try:
            await _one_call(calls)
            await _one_call(calls)
            async with _connect(server) as ws:
                got = []
                while True:
                    try:
                        got.append(json.loads(await asyncio.wait_for(ws.recv(), 0.5)))
                    except asyncio.TimeoutError:
                        break
            cards = [m for m in got if m.get("type") == "card"]
            assert len(cards) == 1  # only the current call's card is replayed
        finally:
            await calls.close()
            await server.close()

    asyncio.run(main())


# ---------- no keys in start-screen errors ----------


def test_shown_error_with_a_key_in_its_message_is_redacted(fakes, monkeypatch, capsys) -> None:
    calls, _ = _ui_calls(fakes)

    async def boom(*args: Any, **kw: Any) -> None:
        raise cli.SourcesError(f"bad sources file {SECRET_AN} {SECRET_DG}")

    monkeypatch.setattr(cli, "run", boom)

    async def main() -> None:
        await _one_call(calls)
        await asyncio.sleep(0.05)
        text = json.dumps(calls.controller.snapshot())
        assert SECRET_AN not in text and SECRET_DG not in text
        assert "bad sources file" in text
        await calls.close()

    asyncio.run(main())
    err = capsys.readouterr().err
    assert SECRET_AN not in err and SECRET_DG not in err


def test_info_never_contains_a_key_value(fakes, fake_keychain) -> None:
    fake_keychain.values["NOTION_TOKEN"] = "ntn-secret-zzz-1"
    calls, _ = _ui_calls(fakes, keystore=fake_keychain)
    calls.keys_service = cli.KeysService(fake_keychain, cli.os.environ)

    async def main() -> None:
        await _one_call(calls)
        await asyncio.sleep(0.1)  # refresh after the call
        text = json.dumps(calls.controller.snapshot())
        for secret in (SECRET_AN, SECRET_DG, "ntn-secret-zzz-1"):
            assert secret not in text
        await calls.close()

    asyncio.run(main())


# ---------- terminal mode unchanged ----------


def test_terminal_missing_key_still_exit_2_and_no_call(fakes, monkeypatch, capsys) -> None:
    monkeypatch.delenv("DEEPGRAM_API_KEY")
    monkeypatch.setattr(cli, "make_keychain", lambda: FakeKeychain())
    assert cli.main(_replay_args(fakes)) == 2
    err = capsys.readouterr().err
    assert "DEEPGRAM_API_KEY" in err and SECRET_AN not in err
    assert FakeStt.instances == [] and fakes["llm_keys"] == []


def test_terminal_replay_starts_at_once_and_ignores_autostart_irrelevance(fakes, capsys) -> None:
    assert cli.main(_replay_args(fakes)) == 0
    out = capsys.readouterr().out
    assert "press Start" not in out and "ready —" not in out
    assert out.count("ANSWER:") == 1 and out.rstrip().endswith("replay finished")


# ---------- retry 1 probes ----------


def test_wait_and_shutdown_with_a_task_cancelled_before_it_ran() -> None:
    async def call() -> None:
        await asyncio.sleep(10)

    async def main() -> None:
        controller = CallController(call)
        assert controller.start() == "" and controller.stop() == ""
        await asyncio.wait_for(controller.wait(), 2)  # must not spin or hang
        assert controller.state == IDLE and controller.last == STOPPED
        assert controller.start() == "" and controller.stop() == ""
        await asyncio.wait_for(controller.shutdown(), 2)
        assert controller.state == IDLE
        # shutdown with a Start in the same tick (window closed right after Start)
        other = CallController(call)
        assert other.start() == ""
        await asyncio.wait_for(other.shutdown(), 2)
        assert other.state == IDLE
        leftover = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        assert leftover == []

    asyncio.run(main())


def test_autostart_stop_during_first_call_keeps_app_open(fakes) -> None:
    calls, _ = _ui_calls(fakes)
    calls.display = WebDisplay(EventServer(calls=calls.controller))

    async def hang() -> None:
        hang.listening.set()  # type: ignore[attr-defined]
        await asyncio.Event().wait()

    async def main() -> None:
        hang.listening = asyncio.Event()  # type: ignore[attr-defined]
        FakeStt.action = hang
        app = asyncio.create_task(cli.run_app(calls, open_page=lambda url: None,
                                              autostart=True))
        await asyncio.wait_for(hang.listening.wait(), 5)  # type: ignore[attr-defined]
        assert calls.controller.stop() == ""
        await _wait_for(lambda: calls.controller.last == STOPPED, timeout=5)
        await asyncio.sleep(0.1)
        assert not app.done()  # Stop keeps the app on the start screen
        FakeStt.action = None
        assert calls.controller.start() == ""  # a later call ending on its own...
        await _wait_for(lambda: calls.controller.last == FINISHED, timeout=5)
        await asyncio.sleep(0.1)
        assert not app.done()  # ...doesn't exit the app either
        assert any("press Start" in s[1] for s in calls.display.server._statuses)
        app.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(app, 5)
        leftover = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        assert leftover == []

    asyncio.run(main())
    assert len(fakes["closed"]) == 2


def test_window_close_during_knowledge_load_stops_cleanly(fakes, monkeypatch) -> None:
    entered: dict[str, Any] = {}

    async def slow(sources, **kw):
        entered["event"].set()
        await asyncio.Event().wait()

    monkeypatch.setattr(cli, "load_docs_index", slow)
    calls, _ = _ui_calls(fakes)
    calls.display = WebDisplay(EventServer(calls=calls.controller))

    async def main() -> None:
        entered["event"] = asyncio.Event()
        app = asyncio.create_task(cli.run_app(calls, open_page=lambda url: None))
        await _wait_for(lambda: calls.display.server._server is not None, timeout=5)
        assert calls.controller.start() == ""
        await asyncio.wait_for(entered["event"].wait(), 5)
        app.cancel()  # the window's close: run_app is cancelled once
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(app, 5)
        assert calls.controller.state == IDLE
        assert calls.knowledge.current is None
        assert calls.display.server._server is None  # server closed
        leftover = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        assert leftover == []

    asyncio.run(main())
    assert FakeStt.instances == []
    assert len(fakes["closed"]) == 1  # the capture built before the load was closed


def test_settings_and_keys_saved_mid_call_apply_only_at_next_start(
        fakes, monkeypatch, fake_keychain) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    fake_keychain.values["ANTHROPIC_API_KEY"] = "sk-ant-first-1"
    calls, store = _ui_calls(fakes, keystore=fake_keychain)
    calls.settings = cli.SettingsService(store)
    llm = fakes["llm"]

    async def change_mid_call() -> None:
        store.update({"model_preset": "best"})
        fake_keychain.values["ANTHROPIC_API_KEY"] = "sk-ant-second-2"

    async def main() -> None:
        store.update({"model_preset": "fast"})
        FakeStt.action = change_mid_call
        await _one_call(calls)
        assert calls.controller.last == FINISHED, calls.controller.error
        first = [c.model for c in llm.calls]
        assert first and set(first) == {"claude-haiku-5-5"}  # the running call kept its model
        assert calls.settings.current["writer_model"] == "claude-haiku-5-5"
        FakeStt.action = None
        await _one_call(calls)
        second = [c.model for c in llm.calls][len(first):]
        assert second and set(second) == {"claude-sonnet-5-5"}
        assert calls.settings.current["writer_model"] == "claude-sonnet-5-5"
        await calls.close()

    asyncio.run(main())
    assert fakes["llm_keys"] == ["sk-ant-first-1", "sk-ant-second-2"]
