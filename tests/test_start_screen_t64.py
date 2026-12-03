"""T64: start screen. Start / Stop / restart cycles without quitting, guards, errors back on the
start screen, settings + keys re-read per Start, knowledge reused across Starts, WebSocket
control messages gated by token, --no-debug, Keychain presence check without -w.

No network, no pywebview, no display: fake capture/STT/LLM (tests.test_cli fakes) and a local
EventServer driven by a WebSocket client."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from websockets.exceptions import InvalidStatus

from live_answer_assist import cli
from live_answer_assist.call_control import (
    BUSY_MESSAGE,
    FAILED,
    FINISHED,
    IDLE,
    IDLE_MESSAGE,
    RUNNING,
    STOPPED,
    STOPPING,
    STOPPING_MESSAGE,
    CallController,
)
from live_answer_assist.display.web.server import STATIC_DIR, EventServer, WebDisplay
from live_answer_assist.engine.answer import WARMUP_WRITER_USER
from live_answer_assist.events import CardEvent, StatusEvent
from live_answer_assist.keychain import NOT_FOUND, KeysService, SecurityKeychain
from live_answer_assist.settings_store import SettingsService, SettingsStore, UserSettings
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
from tests.test_web_display import _connect, _recv, _wait_for

# ---------- CallController ----------


class Gate:
    """A fake call that runs until released (or cancelled)."""

    def __init__(self) -> None:
        self.started = 0
        self.release = asyncio.Event()
        self.error: BaseException | None = None
        self.cleanups = 0

    async def __call__(self) -> None:
        self.started += 1
        try:
            await self.release.wait()
            if self.error is not None:
                raise self.error
        finally:
            self.cleanups += 1


def _controller(gate: Gate, **kw: Any) -> tuple[CallController, list[dict[str, Any]]]:
    seen: list[dict[str, Any]] = []
    controller = CallController(gate, **kw)
    controller.on_change = lambda: seen.append(controller.snapshot())
    return controller, seen


def test_start_stop_restart_cycles_and_guards() -> None:
    async def main() -> None:
        gate = Gate()
        ends: list[str] = []
        controller, seen = _controller(gate, on_end=ends.append)
        assert controller.stop() == IDLE_MESSAGE  # Stop when idle
        assert controller.start() == ""
        assert controller.state == RUNNING and controller.calls == 1
        assert controller.start() == BUSY_MESSAGE  # double Start
        await asyncio.sleep(0)
        assert gate.started == 1
        assert controller.stop() == ""
        assert controller.state == STOPPING
        assert controller.start() == STOPPING_MESSAGE  # Start during Stop
        assert controller.stop() == ""  # a second Stop is harmless (cancelled once)
        await controller.wait()
        assert controller.state == IDLE and controller.last == STOPPED
        assert gate.cleanups == 1 and ends == [STOPPED]
        # Start again: a new call without quitting
        assert controller.start() == ""
        assert controller.calls == 2
        await asyncio.sleep(0)
        gate.release.set()
        await controller.wait()
        assert controller.last == FINISHED and gate.started == 2 and ends[-1] == FINISHED
        states = [s["state"] for s in seen]
        assert states[:3] == [RUNNING, STOPPING, IDLE]

    asyncio.run(main())


def test_error_during_call_returns_to_idle_with_message() -> None:
    async def main() -> None:
        gate = Gate()
        gate.error = RuntimeError("deepgram went away")
        controller, seen = _controller(gate, describe_error=lambda exc: "the call failed")
        controller.start()
        await asyncio.sleep(0)
        gate.release.set()
        await controller.wait()
        assert controller.state == IDLE and controller.last == FAILED
        assert controller.error == "the call failed"
        assert seen[-1]["error"] == "the call failed"
        # the next Start clears the error
        gate.error = None
        controller.start()
        assert controller.error == ""
        await controller.shutdown()

    asyncio.run(main())


def test_describe_error_failure_falls_back_to_type_name() -> None:
    async def main() -> None:
        gate = Gate()
        gate.error = ValueError("x")
        gate.release.set()

        def broken(exc: BaseException) -> str:
            raise RuntimeError("nope")

        controller, _ = _controller(gate, describe_error=broken)
        controller.start()
        await controller.wait()
        assert controller.error == "ValueError"

    asyncio.run(main())


def test_info_refresh_runs_in_a_thread_and_coalesces() -> None:
    async def main() -> None:
        threads: list[str] = []
        calls = [0]

        def info() -> dict[str, Any]:
            threads.append(threading.current_thread().name)
            calls[0] += 1
            return {"n": calls[0]}

        controller, seen = _controller(Gate(), info=info)
        controller.refresh()
        controller.refresh()  # while the first runs: one more pass, not two
        controller.refresh()
        await _wait_for(lambda: controller.info.get("n") == 2)
        await asyncio.sleep(0.05)
        assert calls[0] == 2
        assert threading.main_thread().name not in threads
        assert seen[-1]["info"] == {"n": 2}

    asyncio.run(main())


def test_shutdown_stops_a_running_call_without_end_callback() -> None:
    async def main() -> None:
        gate = Gate()
        ends: list[str] = []
        controller, _ = _controller(gate, on_end=ends.append)
        controller.start()
        await asyncio.sleep(0)
        await controller.shutdown()
        assert gate.cleanups == 1 and ends == []
        assert controller.start() != ""  # closing: no new call

    asyncio.run(main())


# ---------- server: app messages, start / stop ----------


class FakeCalls:
    def __init__(self) -> None:
        self.state = IDLE
        self.calls = 0
        self.refreshed = 0
        self.log: list[str] = []

    def snapshot(self) -> dict[str, Any]:
        return {"state": self.state, "calls": self.calls, "last": "", "error": "",
                "info": {"keys_missing": []}}

    def start(self) -> str:
        self.log.append("start")
        if self.state != IDLE:
            return BUSY_MESSAGE
        self.state, self.calls = RUNNING, self.calls + 1
        return ""

    def stop(self) -> str:
        self.log.append("stop")
        if self.state != RUNNING:
            return IDLE_MESSAGE
        self.state = IDLE
        return ""

    def refresh(self) -> None:
        self.refreshed += 1


def _serve(test, **kw: Any) -> Any:
    async def main() -> Any:
        server = EventServer(**kw)
        await server.start()
        try:
            return await test(server)
        finally:
            await server.close()

    return asyncio.run(main())


async def _next(ws, kind: str) -> dict[str, Any]:
    while True:
        data = json.loads(await _recv(ws))
        if data.get("type") == kind:
            return data


def test_app_state_is_sent_first_on_connect_and_start_stop_reach_the_backend() -> None:
    calls = FakeCalls()

    async def test(server: EventServer) -> None:
        server.push(StatusEvent(message="ready", state="info"))
        async with _connect(server) as ws:
            first = json.loads(await _recv(ws))
            assert first["type"] == "app" and first["v"] == 1 and first["state"] == IDLE
            await ws.send(json.dumps({"type": "start"}))
            await _wait_for(lambda: calls.log == ["start"])
            server.broadcast_app()
            assert (await _next(ws, "app"))["state"] == RUNNING
            await ws.send(json.dumps({"type": "start"}))  # refused: notice to this page
            refused = await _next(ws, "app")
            assert refused["notice"] == BUSY_MESSAGE and refused["state"] == RUNNING
            await ws.send(json.dumps({"type": "stop"}))
            await _wait_for(lambda: calls.log == ["start", "start", "stop"])

    _serve(test, calls=calls)


def test_refused_start_notice_goes_to_the_sender_only() -> None:
    calls = FakeCalls()
    calls.state = RUNNING

    async def test(server: EventServer) -> None:
        async with _connect(server) as a, _connect(server) as b:
            await _next(a, "app")
            await _next(b, "app")
            await a.send(json.dumps({"type": "start"}))
            assert (await _next(a, "app"))["notice"] == BUSY_MESSAGE
            with pytest.raises(asyncio.TimeoutError):
                await _recv(b, timeout=0.3)

    _serve(test, calls=calls)


def test_start_and_stop_need_the_token_and_origin() -> None:
    calls = FakeCalls()

    async def test(server: EventServer) -> None:
        for token in ("", "wrong"):
            with pytest.raises(InvalidStatus):
                async with _connect(server, token=token):
                    pass
        with pytest.raises(InvalidStatus):
            async with _connect(server, origin="http://evil.example.com"):
                pass
        assert calls.log == []

    _serve(test, calls=calls)


def test_without_calls_backend_no_app_message_and_start_is_ignored() -> None:
    async def test(server: EventServer) -> None:
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "start"}))
            await ws.send(json.dumps({"type": "app_get"}))
            with pytest.raises(asyncio.TimeoutError):
                await _recv(ws, timeout=0.3)

    _serve(test)


def test_reset_call_forgets_the_last_call() -> None:
    async def test(server: EventServer) -> None:
        card = CardEvent(id="c1", question="Q?", say="A.", links=[])
        server.push(card)
        server.push(StatusEvent(message="listening", state="listening"))
        server.reset_call()
        async with _connect(server) as ws:
            with pytest.raises(asyncio.TimeoutError):
                await _recv(ws, timeout=0.3)

    _serve(test)


def test_settings_and_key_changes_refresh_the_start_screen(tmp_path: Path) -> None:
    calls = FakeCalls()
    settings = SettingsService(SettingsStore(tmp_path / "s.json"))
    keys = KeysService(FakeKeychain(), {})

    async def test(server: EventServer) -> None:
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "settings_put", "values": {"strictness": "strict"}}))
            await _wait_for(lambda: calls.refreshed == 1)
            await ws.send(json.dumps({"type": "key_set", "name": "ANTHROPIC_API_KEY",
                                      "value": "sk-ant-abc123"}))
            await _wait_for(lambda: calls.refreshed == 2)

    _serve(test, calls=calls, settings=settings, keys=keys)


def test_slow_keychain_never_blocks_start_or_other_messages() -> None:
    calls = FakeCalls()
    entered, release = threading.Event(), threading.Event()

    class SlowKeys:
        def snapshot(self) -> dict[str, Any]:
            entered.set()
            release.wait(5)
            return {"available": True, "keys": []}

        def set(self, name: Any, value: Any) -> None: ...

        def clear(self, name: Any) -> None: ...

    async def test(server: EventServer) -> None:
        try:
            async with _connect(server) as ws:
                await _next(ws, "app")
                await ws.send(json.dumps({"type": "keys_get"}))
                await _wait_for(entered.is_set)
                await ws.send(json.dumps({"type": "start"}))  # same page, Keychain busy
                await _wait_for(lambda: calls.log == ["start"])
                release.set()
                assert (await _next(ws, "keys"))["type"] == "keys"
        finally:
            release.set()

    _serve(test, calls=calls, keys=SlowKeys())


# ---------- Keychain presence check ----------


def test_presence_check_never_reads_the_value() -> None:
    argvs: list[list[str]] = []

    def runner(argv, **kw):
        argvs.append(list(argv))
        return SimpleNamespace(returncode=0 if argv[-1] == "ANTHROPIC_API_KEY" else NOT_FOUND,
                               stdout="keychain: attributes only", stderr="")

    chain = SecurityKeychain(runner=runner, which=lambda name: "/usr/bin/security",
                             platform="darwin")
    assert chain.has("ANTHROPIC_API_KEY") is True
    assert chain.has("DEEPGRAM_API_KEY") is False
    assert argvs[0] == ["/usr/bin/security", "find-generic-password", "-s", "live-answer-assist",
                        "-a", "ANTHROPIC_API_KEY"]
    assert all("-w" not in argv and "-g" not in argv for argv in argvs)


def test_presence_check_other_status_is_an_error() -> None:
    from live_answer_assist.keychain import KeychainError

    chain = SecurityKeychain(runner=lambda argv, **kw: SimpleNamespace(returncode=51, stdout=""),
                             which=lambda name: "/usr/bin/security", platform="darwin")
    with pytest.raises(KeychainError):
        chain.has("ANTHROPIC_API_KEY")


def test_keys_service_status_uses_has_not_get_and_refresh_rechecks() -> None:
    store = FakeKeychain({"ANTHROPIC_API_KEY": "sk-ant-x1"})
    service = KeysService(store, {})
    service.snapshot()
    assert {method for method, _ in store.calls} == {"has"}
    store.values["DEEPGRAM_API_KEY"] = "dg-x2"
    rows = {r["name"]: r["set"] for r in service.snapshot()["keys"]}
    assert rows["DEEPGRAM_API_KEY"] is False  # cached until refresh
    service.refresh()
    rows = {r["name"]: r["set"] for r in service.snapshot()["keys"]}
    assert rows["DEEPGRAM_API_KEY"] is True


# ---------- --debug / --no-debug, defaults ----------


def _args(*argv: str):
    parser = cli.build_parser()
    args = parser.parse_args(["--replay", "x.wav", *argv])
    package = cli.resolve_package(cli.package_name(args), cli.default_packages_dir(),
                                  cli.default_profiles_dir())
    return args, package


def test_no_debug_turns_off_a_saved_debug_and_is_reported_as_override() -> None:
    args, package = _args("--no-debug")
    assert cli.settings_overrides(args, {})["debug"] == "--no-debug"
    cli.apply_package(args, package, {}, UserSettings(debug=True))
    assert args.debug is False and args.debug_source == "flag"

    args, package = _args()
    assert "debug" not in cli.settings_overrides(args, {})
    cli.apply_package(args, package, {}, UserSettings(debug=True))
    assert args.debug is True and args.debug_source == "settings"

    args, package = _args("--debug")
    assert cli.settings_overrides(args, {})["debug"] == "--debug"
    cli.apply_package(args, package, {}, UserSettings(debug=False))
    assert args.debug is True

    args, package = _args()
    cli.apply_package(args, package, {}, UserSettings())
    assert args.debug is False and args.debug_source == ""


def test_debug_status_line_names_the_settings_file(fakes, capsys, monkeypatch) -> None:
    SettingsStore(environ=cli.os.environ).save(UserSettings(debug=True))
    assert cli.main(_replay_args(fakes)) == 0
    out = capsys.readouterr().out
    assert "debug mode (from the settings file; --no-debug turns it off)" in out
    assert cli.main(_replay_args(fakes, "--no-debug")) == 0
    assert "debug mode" not in capsys.readouterr().out


def test_setting_defaults_mark_the_effective_option() -> None:
    _, package = _args()
    defaults = cli.setting_defaults(package.profile)
    assert defaults["strictness"] == "balanced"  # min score 8 unless the package says else
    assert defaults["model_preset"] in ("fast", "best", None)
    service = cli.make_settings_service(
        SimpleNamespace(knowledge_package=package, writer_model="w", critic_model="c",
                        min_score=8, debug=False, session_log=False),
        SettingsStore(Path("/nonexistent/settings.json")), {}, [])
    assert service.snapshot()["defaults"] == defaults


def test_page_marks_default_option_and_says_next_start() -> None:
    js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert "settings.defaults" in js and '"default"' in js
    assert 'next_call: "next Start"' in js
    assert "used from the next Start" in js


# ---------- UiCalls: real pipeline with fakes ----------


class FakeDisplay(WebDisplay):
    """A WebDisplay whose server never starts (pushes only fill its buffers)."""

    def __init__(self) -> None:
        super().__init__(EventServer())
        self.statuses: list[tuple[str, str]] = []
        self.cards: list[Any] = []
        self.new_calls = 0

    def status(self, msg: str, state: str = "info") -> None:
        self.statuses.append((msg, state))
        super().status(msg, state)

    def show(self, event: Any) -> None:
        self.cards.append(event)
        super().show(event)

    def new_call(self) -> None:
        self.new_calls += 1
        super().new_call()


def _ui_calls(fakes: dict[str, Any], *argv: str, keystore: FakeKeychain | None = None):
    parser = cli.build_parser()
    base = parser.parse_args(_replay_args(fakes, "--ui", "browser", *argv))
    base.brief_notes, base.brief_edits = "", cli.BriefEdits()
    store = SettingsStore(environ=cli.os.environ)
    calls = cli.UiCalls(base, environ=cli.os.environ, store=store,
                        keystore=keystore or FakeKeychain())
    calls.display = FakeDisplay()
    return calls, store


def _count_docs_loads(monkeypatch) -> list[int]:
    loads: list[int] = []
    real = cli.load_docs_index

    async def counting(sources, **kw):
        loads.append(1)
        return await real(sources, **kw)

    monkeypatch.setattr(cli, "load_docs_index", counting)
    return loads


async def _one_call(calls: Any) -> None:
    assert calls.controller.start() == ""
    await calls.controller.wait()


def test_three_calls_without_quitting_reuse_knowledge(fakes, monkeypatch) -> None:
    loads = _count_docs_loads(monkeypatch)
    calls, _ = _ui_calls(fakes)

    async def main() -> None:
        for _ in range(3):
            await _one_call(calls)
            assert calls.controller.last == FINISHED, calls.controller.error
        await calls.close()

    asyncio.run(main())
    display = calls.display
    assert display.new_calls == 3
    assert len([c for c in display.cards if isinstance(c, CardEvent)]) == 3
    assert len(loads) == 1  # docs loaded once, reused by the next two Starts
    messages = [m for m, _ in display.statuses]
    assert sum("knowledge reused from the last call" in m for m in messages) == 2
    assert fakes["closed"] and len(fakes["closed"]) == 3  # every call closed its capture


def test_changed_package_reloads_knowledge(fakes, monkeypatch) -> None:
    loads = _count_docs_loads(monkeypatch)
    calls, store = _ui_calls(fakes)
    packages = cli.available_packages(cli.default_packages_dir())
    other = next(name for name in packages if name != cli.DEFAULT_PACKAGE)

    async def main() -> None:
        await _one_call(calls)
        store.update({"package": other})
        await _one_call(calls)
        await calls.close()

    asyncio.run(main())
    assert len(loads) == 2


def test_settings_are_read_again_at_every_start(fakes) -> None:
    calls, store = _ui_calls(fakes)
    llm = fakes["llm"]

    async def main() -> None:
        store.update({"model_preset": "fast"})
        await _one_call(calls)
        first = [c.model for c in llm.calls]
        store.update({"model_preset": "best"})
        await _one_call(calls)
        second = [c.model for c in llm.calls][len(first):]
        await calls.close()
        assert set(first) == {"claude-haiku-5-5"}
        assert set(second) == {"claude-sonnet-5-5"}

    asyncio.run(main())


def test_keys_are_read_again_at_every_start(fakes, monkeypatch, fake_keychain) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    calls, _ = _ui_calls(fakes, keystore=fake_keychain)

    async def main() -> None:
        await _one_call(calls)
        assert calls.controller.last == FAILED
        assert "Settings → Keys" in calls.controller.error
        assert "Anthropic" in calls.controller.error
        fake_keychain.values["ANTHROPIC_API_KEY"] = "sk-ant-from-keychain-1"
        await _one_call(calls)
        assert calls.controller.last == FINISHED
        await calls.close()

    asyncio.run(main())
    assert fakes["llm_keys"] == ["sk-ant-from-keychain-1"]


def test_error_during_call_shows_on_start_screen_without_secrets(fakes, capsys) -> None:
    from live_answer_assist.engine.stt import SttError

    async def fail() -> None:
        raise SttError(f"connection refused {SECRET_DG}")

    calls, _ = _ui_calls(fakes)
    FakeStt.action = fail
    failed: list[str] = []

    async def main() -> None:
        await _one_call(calls)
        assert calls.controller.state == IDLE and calls.controller.last == FAILED
        failed.append(json.dumps(calls.controller.snapshot()))
        FakeStt.action = None
        await _one_call(calls)  # the app still works
        assert calls.controller.last == FINISHED
        await calls.close()

    asyncio.run(main())
    snapshot = failed[0]
    assert SECRET_DG not in snapshot and SECRET_AN not in snapshot
    assert ("error: SttError", "error") in calls.display.statuses
    err = capsys.readouterr().err
    assert "connection refused ***" in err and SECRET_DG not in err  # details: terminal only
    assert "SttError (details in the terminal)" in snapshot


def test_stop_mid_call_tears_down_and_start_again_works(fakes) -> None:
    calls, _ = _ui_calls(fakes)

    async def main() -> None:
        listening = asyncio.Event()

        async def hang() -> None:
            listening.set()
            await asyncio.Event().wait()

        FakeStt.action = hang
        assert calls.controller.start() == ""
        await asyncio.wait_for(listening.wait(), 5)
        assert calls.controller.stop() == ""
        await calls.controller.wait()
        assert calls.controller.last == STOPPED
        assert ("stopping…", "stopping") in calls.display.statuses
        assert len(fakes["closed"]) == 1  # capture closed by the call's own cleanup
        FakeStt.action = None
        await _one_call(calls)
        assert calls.controller.last == FINISHED
        await calls.close()

    asyncio.run(main())


def test_session_log_is_one_file_per_call(fakes, tmp_path) -> None:
    calls, _ = _ui_calls(fakes, "--session-log")

    async def main() -> None:
        await _one_call(calls)
        await asyncio.sleep(1.1)  # file names are per second
        await _one_call(calls)
        await calls.close()

    asyncio.run(main())
    assert len(list(cli.SESSIONS_DIR.glob("*.jsonl"))) == 2


def test_warm_up_is_skipped_while_the_same_prompt_is_warm(fakes) -> None:
    parser_args = [a for a in _replay_args(fakes) if a != "--no-warmup"]
    parser = cli.build_parser()
    base = parser.parse_args([*parser_args, "--ui", "browser"])
    base.brief_notes, base.brief_edits = "", cli.BriefEdits()
    store = SettingsStore(environ=cli.os.environ)
    calls = cli.UiCalls(base, environ=cli.os.environ, store=store, keystore=FakeKeychain())
    calls.display = FakeDisplay()
    llm = fakes["llm"]

    async def main() -> None:
        await _one_call(calls)
        await _one_call(calls)
        store.update({"model_preset": "best"})  # another prompt -> warm again
        await _one_call(calls)
        await calls.close()

    asyncio.run(main())
    warmups = [c for c in llm.calls if c.user == WARMUP_WRITER_USER]
    assert len(warmups) == 2
    assert any("warm-up skipped" in m for m, _ in calls.display.statuses)


def test_info_shows_status_and_key_presence_only(fakes, fake_keychain, monkeypatch) -> None:
    monkeypatch.delenv("DEEPGRAM_API_KEY")
    fake_keychain.values["NOTION_TOKEN"] = "ntn-secret-value-1"
    calls, _ = _ui_calls(fakes, keystore=fake_keychain)
    calls.keys_service = KeysService(fake_keychain, cli.os.environ)
    info = calls.info()
    text = json.dumps(info)
    assert SECRET_AN not in text and "ntn-secret-value-1" not in text
    assert info["keys_missing"] == ["Deepgram"]
    assert info["package"] == cli.DEFAULT_PACKAGE
    assert info["audio"] == "replay: call.wav"
    assert "critic score ≥ 8" in info["strictness"]
    assert info["knowledge"] == "loaded at Start"
    assert {m for m, _ in fake_keychain.calls} <= {"has"}


def test_info_says_knowledge_is_reused_after_a_call(fakes) -> None:
    calls, _ = _ui_calls(fakes)

    async def main() -> None:
        await _one_call(calls)
        assert calls.info()["knowledge"] == "loaded, reused at Start"
        await calls.close()

    asyncio.run(main())


# ---------- run_app / main ----------


def test_run_app_waits_on_start_screen_until_closed(fakes) -> None:
    calls, _ = _ui_calls(fakes)
    calls.display = WebDisplay(EventServer(calls=calls.controller))

    async def main() -> None:
        task = asyncio.create_task(cli.run_app(calls, open_page=lambda url: None))
        await _wait_for(lambda: calls.controller.info.get("package") is not None)
        assert not task.done() and FakeStt.instances == []  # no call without Start
        server = calls.display.server
        async with _connect(server) as ws:
            first = json.loads(await _recv(ws))
            assert first["type"] == "app" and first["state"] == IDLE
            await ws.send(json.dumps({"type": "start"}))
            await _wait_for(lambda: calls.controller.last == FINISHED, timeout=5)
            assert len(FakeStt.instances) == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())


def test_main_browser_without_keys_opens_and_exits_0(fakes, monkeypatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    seen: dict[str, Any] = {}

    def fake_browser(args, calls, terminal):
        seen["calls"] = calls
        return WebDisplay(EventServer())

    monkeypatch.setattr(cli, "run_browser", fake_browser)
    assert cli.main(_replay_args(fakes, "--ui", "browser")) == 0
    assert isinstance(seen["calls"], cli.UiCalls)
    assert fakes["llm_keys"] == []


def test_main_ui_exit_1_when_the_last_call_failed(fakes, monkeypatch) -> None:
    def fake_window(args, calls, terminal):
        calls.controller.last = FAILED
        return WebDisplay(EventServer()), True

    monkeypatch.setattr(cli, "check_ui", lambda ui: None)
    monkeypatch.setattr(cli, "run_window", fake_window)
    assert cli.main(_replay_args(fakes, "--ui", "window")) == 1


def test_terminal_ui_starts_at_once_without_start_screen(fakes, monkeypatch, capsys) -> None:
    def boom(*args: Any, **kw: Any) -> None:
        raise AssertionError("no start screen in the terminal")

    monkeypatch.setattr(cli, "UiCalls", boom)
    assert cli.main(_replay_args(fakes)) == 0
    assert capsys.readouterr().out.rstrip().endswith("replay finished")


def test_autostart_flag_parses() -> None:
    args = cli.build_parser().parse_args(["--live", "--ui", "window", "--autostart"])
    assert args.autostart is True
    assert cli.build_parser().parse_args(["--live"]).autostart is False


def test_page_start_screen_contract() -> None:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    for element in ('id="start"', 'id="btn-start"', 'id="btn-stop"', 'id="start-info"'):
        assert element in html
    assert 'send({ type: "start" })' in js and 'send({ type: "stop" })' in js
    assert 'event.type === "app"' in js
    assert "Settings → Keys" in js


# ---------- retry 1: Stop before the call task ran, close idempotent, semantic on reuse ----------


async def _never() -> None:
    await asyncio.Event().wait()


def test_wait_with_call_cancelled_before_it_started() -> None:
    async def main() -> None:
        ends: list[str] = []
        controller = CallController(_never, on_end=ends.append)
        assert controller.start() == "" and controller.stop() == ""
        await controller.wait()
        assert controller.state == IDLE and controller.last == STOPPED and ends == [STOPPED]
        assert controller.start() == ""  # not wedged in "stopping"
        await controller.shutdown()

    asyncio.run(asyncio.wait_for(main(), 5))


def test_shutdown_with_call_cancelled_before_it_started() -> None:
    async def main() -> None:
        ends: list[str] = []
        controller = CallController(_never, on_end=ends.append)
        controller.start()
        await controller.shutdown()  # cancels before the task's first step
        assert controller.state == IDLE and controller.last == STOPPED and ends == []

    asyncio.run(asyncio.wait_for(main(), 5))


def test_autostart_stop_during_first_call_keeps_app_open(fakes) -> None:
    calls, _ = _ui_calls(fakes)
    calls.display = WebDisplay(EventServer(calls=calls.controller))

    async def main() -> None:
        listening = asyncio.Event()

        async def hang() -> None:
            listening.set()
            await asyncio.Event().wait()

        FakeStt.action = hang
        app = asyncio.create_task(cli.run_app(calls, open_page=lambda url: None,
                                              autostart=True))
        await asyncio.wait_for(listening.wait(), 5)
        assert calls.controller.stop() == ""
        await _wait_for(lambda: calls.controller.last == STOPPED, timeout=5)
        await asyncio.sleep(0.1)
        assert not app.done()  # Stop during an autostarted call: back to the start screen
        FakeStt.action = None
        assert calls.controller.start() == ""
        await _wait_for(lambda: calls.controller.last == FINISHED, timeout=5)
        await asyncio.sleep(0.1)
        assert not app.done()  # later calls never exit the app
        app.cancel()
        with pytest.raises(asyncio.CancelledError):
            await app

    asyncio.run(asyncio.wait_for(main(), 20))


def test_browser_close_twice_lets_the_call_finish_its_cleanup(fakes, monkeypatch) -> None:
    from websockets.asyncio.client import connect
    from urllib.parse import urlsplit

    state: dict[str, Any] = {"cleaned": False, "opened": []}
    monkeypatch.setattr(cli.webbrowser, "open", state["opened"].append)

    async def slow_cleanup_run(args, keys, display, **kw):
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0.3)  # cleanup that a second cancel would cut short
            state["cleaned"] = True

    async def page() -> None:
        parts = urlsplit(state["opened"][0])
        async with connect(f"ws://{parts.netloc}/ws?{parts.query}",
                           origin=f"http://{parts.netloc}", proxy=None) as ws:
            await ws.send(json.dumps({"type": "close"}))
            await asyncio.sleep(0.1)  # the app is now waiting for the call's cleanup
            await ws.send(json.dumps({"type": "close"}))  # e.g. a double click
            await asyncio.sleep(5)

    real_run = slow_cleanup_run

    async def run_then_page(args, keys, display, **kw):
        asyncio.get_running_loop().create_task(page())
        await real_run(args, keys, display, **kw)

    monkeypatch.setattr(cli, "run", run_then_page)
    assert cli.main(_replay_args(fakes, "--ui", "browser", "--autostart")) == 0
    assert state["cleaned"]


def _semantic_counter(monkeypatch) -> list[Any]:
    from live_answer_assist.engine.semantic import SemanticSearch
    from tests.test_semantic import FakeEmbedder

    made: list[Any] = []

    def make(args, status):
        made.append(SemanticSearch(lambda: FakeEmbedder()))
        return made[-1]

    monkeypatch.setattr(cli, "make_semantic", make)
    return made


def test_first_call_failing_before_semantic_still_gets_semantic_next_start(
        fakes, monkeypatch) -> None:
    made = _semantic_counter(monkeypatch)
    real_cache = cli.make_answer_cache
    fail = {"once": True}

    def failing_cache(*args: Any, **kw: Any):
        if fail.pop("once", False):
            raise RuntimeError("boom after knowledge was kept")
        return real_cache(*args, **kw)

    monkeypatch.setattr(cli, "make_answer_cache", failing_cache)
    calls, _ = _ui_calls(fakes)

    async def main() -> None:
        await _one_call(calls)
        assert calls.controller.last == FAILED
        assert calls.knowledge.current is not None and calls.knowledge.current.semantic is None
        await _one_call(calls)
        assert calls.controller.last == FINISHED
        assert calls.knowledge.current.semantic is made[-1]
        await calls.close()

    asyncio.run(main())
    assert len(made) == 1


def test_errored_semantic_is_rebuilt_at_the_next_start(fakes, monkeypatch) -> None:
    made = _semantic_counter(monkeypatch)
    calls, _ = _ui_calls(fakes)

    async def main() -> None:
        await _one_call(calls)
        first = calls.knowledge.current.semantic
        await _one_call(calls)
        assert calls.knowledge.current.semantic is first  # healthy: reused
        first.error = "query embedding failed (RuntimeError)"
        await _one_call(calls)
        assert calls.knowledge.current.semantic is not first
        assert calls.knowledge.current.semantic.enabled and not first.enabled
        await calls.close()

    asyncio.run(main())
    assert len(made) == 2
