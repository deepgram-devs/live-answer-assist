"""T63: API keys in the macOS Keychain. Never touches the real Keychain or runs `security`."""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from websockets.exceptions import InvalidStatus

from live_answer_assist import cli, keychain
from live_answer_assist.display.web.server import STATIC_DIR, EventServer, WebDisplay
from live_answer_assist.keychain import (
    KEY_NAMES,
    InvalidKeyError,
    KeychainError,
    KeysService,
    NoKeychain,
    SecurityKeychain,
    check_value,
    read_key,
)
from tests.fakes import FakeKeychain
from tests.test_cli import (  # noqa: F401  (fixtures)
    FakeStt,
    _replay_args,
    _restore_logging,
    fakes,
    keys,
)
from tests.test_web_display import _connect, _recv, _wait_for

SECRET = "sk-ant-T63-SECRET-value-0123456789"
OTHER = "dg-T63-OTHER-secret-9876543210"
TOOL = "/usr/bin/security"
REAL_MAKE_KEYCHAIN = cli.make_keychain  # conftest patches it per test


# ---------- real adapter, with a mocked subprocess ----------

class FakeSecurity:
    """Records `security` invocations and plays a tiny in-memory Keychain."""

    def __init__(self, fail_write: bool = False) -> None:
        self.items: dict[tuple[str, str], str] = {}
        self.calls: list[dict[str, Any]] = []
        self.fail_write = fail_write

    def __call__(self, argv: list[str], **kw: Any) -> SimpleNamespace:
        self.calls.append({"argv": list(argv), **kw})
        assert argv[0] == TOOL
        args = argv[1:]
        if args == ["-i"]:
            parts = kw["input"].split()
            assert parts[0] == "add-generic-password"
            opts = dict(zip(parts[1::2], parts[2::2])) if "-U" not in parts else \
                dict(zip(parts[2::2], parts[3::2]))
            if not self.fail_write:
                self.items[(opts["-s"], opts["-a"])] = bytes.fromhex(opts["-X"]).decode()
            return SimpleNamespace(returncode=0, stdout="", stderr="")  # -i is always 0
        command, opts = args[0], dict(zip(args[1::2], args[2::2]))
        key = (opts["-s"], opts["-a"])
        if command == "find-generic-password":
            if key not in self.items:
                return SimpleNamespace(returncode=44, stdout="", stderr="not found")
            return SimpleNamespace(returncode=0, stdout=self.items[key] + "\n", stderr="")
        if command == "delete-generic-password":
            if self.items.pop(key, None) is None:
                return SimpleNamespace(returncode=44, stdout="", stderr="not found")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        raise AssertionError(f"unexpected command {command}")


def _real(runner: Any) -> SecurityKeychain:
    return SecurityKeychain(runner=runner, which=lambda name: TOOL, platform="darwin")


def test_tests_never_run_the_real_security_tool() -> None:
    assert keychain._run is not subprocess.run
    assert not isinstance(cli.make_keychain(), SecurityKeychain)


def test_set_keeps_the_value_off_every_argv_and_reads_it_back() -> None:
    fake = FakeSecurity()
    store = _real(fake)
    store.set("ANTHROPIC_API_KEY", f"  {SECRET}\n")  # surrounding whitespace is trimmed
    assert store.get("ANTHROPIC_API_KEY") == SECRET
    write = fake.calls[0]
    assert write["argv"] == [TOOL, "-i"]  # the command goes on stdin
    assert SECRET not in write["input"]  # hex only, even on stdin
    assert SECRET.encode().hex() in write["input"]
    assert "-s live-answer-assist -a ANTHROPIC_API_KEY" in write["input"]
    assert "-U" in write["input"].split()  # replace, never "already exists"
    for call in fake.calls:
        argv = " ".join(call["argv"])
        assert SECRET not in argv and SECRET.encode().hex() not in argv
        assert call["capture_output"] is True and call["timeout"] > 0
    assert fake.calls[1]["argv"] == [TOOL, "find-generic-password", "-s", "live-answer-assist",
                                     "-a", "ANTHROPIC_API_KEY", "-w"]


def test_get_missing_is_none_and_delete_is_idempotent() -> None:
    store = _real(FakeSecurity())
    assert store.get("NOTION_TOKEN") is None
    store.set("NOTION_TOKEN", SECRET)
    store.delete("NOTION_TOKEN")
    store.delete("NOTION_TOKEN")
    assert store.get("NOTION_TOKEN") is None


def test_write_that_does_not_read_back_is_an_error_without_the_value() -> None:
    store = _real(FakeSecurity(fail_write=True))
    with pytest.raises(KeychainError) as exc:
        store.set("DEEPGRAM_API_KEY", SECRET)
    assert SECRET not in str(exc.value) and "DEEPGRAM_API_KEY" in str(exc.value)


@pytest.mark.parametrize("error", [
    OSError("boom"),
    subprocess.TimeoutExpired(["security"], 10, output=SECRET),
    subprocess.CalledProcessError(1, ["security"], output=SECRET),
])
def test_subprocess_failures_never_carry_the_value(error) -> None:
    def runner(*args: Any, **kw: Any) -> None:
        raise error

    store = _real(runner)
    for call in (lambda: store.set("ANTHROPIC_API_KEY", SECRET),
                 lambda: store.get("ANTHROPIC_API_KEY")):
        with pytest.raises(KeychainError) as exc:
            call()
        assert SECRET not in str(exc.value)
        assert exc.value.__cause__ is None and exc.value.__suppress_context__


def test_read_error_status_is_an_error_without_output() -> None:
    def runner(*args: Any, **kw: Any) -> SimpleNamespace:
        return SimpleNamespace(returncode=51, stdout=SECRET, stderr=SECRET)

    with pytest.raises(KeychainError) as exc:
        _real(runner).get("ANTHROPIC_API_KEY")
    assert SECRET not in str(exc.value)


@pytest.mark.parametrize("platform,tool", [("linux", TOOL), ("darwin", None)])
def test_security_missing_or_not_macos_is_unavailable(platform, tool) -> None:
    def runner(*args: Any, **kw: Any) -> None:
        raise AssertionError("must not run")

    store = SecurityKeychain(runner=runner, which=lambda name: tool, platform=platform)
    assert store.available() is False
    with pytest.raises(KeychainError, match="not available"):
        store.set("ANTHROPIC_API_KEY", SECRET)
    with pytest.raises(KeychainError, match="not available"):
        store.get("ANTHROPIC_API_KEY")


def test_make_keychain_falls_back_when_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(keychain.shutil, "which", lambda name: None)  # `security` missing
    assert isinstance(REAL_MAKE_KEYCHAIN(), NoKeychain)


# ---------- validation ----------

@pytest.mark.parametrize("value,error", [
    ("", "empty"), ("   ", "empty"), (None, "text"), (123, "text"),
    ("sk ant", "spaces"), ("sk\tant", "spaces"), ("sk\x00ant", "control"),
    ("sk\x1bant", "control"), ("sk-ünïcode", "non-ASCII"), ("x" * 513, "too long"),
])
def test_bad_key_values_are_rejected_without_echo(value, error) -> None:
    with pytest.raises(InvalidKeyError, match=error) as exc:
        check_value(value)
    if isinstance(value, str) and value.strip():
        assert value.strip() not in str(exc.value)


def test_good_key_shape() -> None:
    assert check_value(" sk-ant-api03_AbC.def/+= ") == "sk-ant-api03_AbC.def/+="
    assert check_value("x" * 512) == "x" * 512


@pytest.mark.parametrize("name", ["", "OPENAI_API_KEY", "anthropic_api_key", None, 1, SECRET])
def test_unknown_key_names_are_rejected(name) -> None:
    with pytest.raises(InvalidKeyError, match="unknown key") as exc:
        _real(FakeSecurity()).set(name, OTHER)
    assert SECRET not in str(exc.value)


# ---------- precedence ----------

def test_env_wins_over_keychain_then_keychain_then_nothing() -> None:
    store = FakeKeychain({"ANTHROPIC_API_KEY": OTHER, "DEEPGRAM_API_KEY": OTHER})
    env = {"ANTHROPIC_API_KEY": f" {SECRET} "}
    assert read_key("ANTHROPIC_API_KEY", env, store) == (SECRET, "env")
    assert read_key("DEEPGRAM_API_KEY", env, store) == (OTHER, "keychain")
    assert read_key("NOTION_TOKEN", env, store) == ("", "")
    assert read_key("DEEPGRAM_API_KEY", env, None) == ("", "")
    assert ("get", "ANTHROPIC_API_KEY") not in store.calls  # env set: Keychain not read


def test_keychain_read_failure_is_a_warning_without_value(caplog) -> None:
    store = FakeKeychain({"ANTHROPIC_API_KEY": SECRET}, fail=True)
    with caplog.at_level(logging.WARNING):
        assert read_key("ANTHROPIC_API_KEY", {}, store) == ("", "")
    assert "ANTHROPIC_API_KEY" in caplog.text and SECRET not in caplog.text


def test_cli_read_keys_env_first_then_keychain() -> None:
    store = FakeKeychain({"ANTHROPIC_API_KEY": OTHER, "DEEPGRAM_API_KEY": OTHER})
    keys = cli.read_keys({"ANTHROPIC_API_KEY": SECRET}, store)
    assert keys == {"ANTHROPIC_API_KEY": SECRET, "DEEPGRAM_API_KEY": OTHER}


def test_cli_missing_key_error_names_env_and_settings_keys() -> None:
    with pytest.raises(cli.MissingKeysError) as exc:
        cli.read_keys({}, FakeKeychain({"DEEPGRAM_API_KEY": OTHER}))
    message = str(exc.value)
    assert exc.value.names == ["ANTHROPIC_API_KEY"]
    assert "ANTHROPIC_API_KEY" in message and "environment variable" in message
    assert "Settings → Keys" in message and OTHER not in message


def test_main_uses_keychain_keys_when_env_is_empty(fakes, fake_keychain, monkeypatch,
                                                   capsys) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.delenv("DEEPGRAM_API_KEY")
    fake_keychain.values.update({"ANTHROPIC_API_KEY": SECRET, "DEEPGRAM_API_KEY": OTHER})
    assert cli.main(_replay_args(fakes)) == 0
    assert fakes["llm_keys"] == [SECRET]
    out, err = capsys.readouterr()
    assert SECRET not in out + err and OTHER not in out + err


def test_main_env_wins_over_keychain(fakes, fake_keychain) -> None:
    fake_keychain.values.update({"ANTHROPIC_API_KEY": OTHER})
    assert cli.main(_replay_args(fakes)) == 0
    assert fakes["llm_keys"] == [cli.os.environ["ANTHROPIC_API_KEY"]]
    assert OTHER not in fakes["llm_keys"]


def test_main_terminal_missing_keys_still_exit_2(fakes, monkeypatch, capsys) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert cli.main(_replay_args(fakes)) == 2
    err = capsys.readouterr().err
    assert "ANTHROPIC_API_KEY" in err and "Settings → Keys" in err
    assert fakes["llm_keys"] == []


def test_main_ui_missing_keys_opens_start_screen(fakes, monkeypatch, capsys) -> None:
    """T64 replaces the T63 settings-only page: the app opens on its start screen (Start
    disabled until the key is set) and closing it is exit 0."""
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    seen: dict[str, Any] = {}

    def fake_run_browser(args, calls, terminal):
        seen.update(keys_service=args.keys_service, info=calls.info())
        return WebDisplay(EventServer())

    monkeypatch.setattr(cli, "run_browser", fake_run_browser)
    assert cli.main(_replay_args(fakes, "--ui", "browser")) == 0
    assert isinstance(seen["keys_service"], KeysService)
    assert seen["info"]["keys_missing"] == ["Anthropic"]
    assert fakes["llm_keys"] == []


def test_run_app_with_missing_keys_waits_on_start_screen_and_never_runs(monkeypatch) -> None:
    async def boom(*args: Any, **kw: Any) -> None:
        raise AssertionError("no call without Start")

    monkeypatch.setattr(cli, "run", boom)
    statuses: list[str] = []
    calls = SimpleNamespace(controller=cli.CallController(boom), display=None)

    async def close() -> None:
        await calls.controller.shutdown()

    calls.close = close

    async def main() -> None:
        calls.display = WebDisplay(EventServer(calls=calls.controller), echo=statuses.append)
        task = asyncio.create_task(cli.run_app(calls, open_page=lambda url: None))
        await _wait_for(lambda: bool(statuses))
        assert not task.done()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())
    assert "press Start when the call begins" in statuses[0]


# ---------- KeysService ----------

def test_snapshot_reports_status_and_source_never_values() -> None:
    store = FakeKeychain({"ANTHROPIC_API_KEY": SECRET, "DEEPGRAM_API_KEY": OTHER})
    snap = KeysService(store, {"DEEPGRAM_API_KEY": "env-" + SECRET}).snapshot()
    text = json.dumps(snap)
    assert SECRET not in text and OTHER not in text
    by_name = {k["name"]: k for k in snap["keys"]}
    assert [k["name"] for k in snap["keys"]] == list(KEY_NAMES)
    assert by_name["ANTHROPIC_API_KEY"] == {"name": "ANTHROPIC_API_KEY",
                                                 "label": "Anthropic", "set": True,
                                                 "source": "keychain", "in_keychain": True}
    assert by_name["DEEPGRAM_API_KEY"]["source"] == "env"
    assert by_name["DEEPGRAM_API_KEY"]["in_keychain"] is True
    assert by_name["NOTION_TOKEN"]["set"] is False and by_name["NOTION_TOKEN"]["source"] == ""
    assert snap["available"] is True and snap["applies"] == "next_call"


def test_service_unavailable_keychain_shows_not_available() -> None:
    service = KeysService(NoKeychain(), {})
    snap = service.snapshot()
    assert snap["available"] is False and not any(k["set"] for k in snap["keys"])
    with pytest.raises(KeychainError, match="not available"):
        service.set("ANTHROPIC_API_KEY", SECRET)


def test_service_set_and_clear_round_trip() -> None:
    store = FakeKeychain()
    service = KeysService(store, {})
    service.set("NOTION_TOKEN", f"{SECRET}\n")
    assert store.values == {"NOTION_TOKEN": SECRET}
    assert {k["name"]: k["set"] for k in service.snapshot()["keys"]}["NOTION_TOKEN"] is True
    service.clear("NOTION_TOKEN")
    assert store.values == {}
    assert {k["name"]: k["set"] for k in service.snapshot()["keys"]}["NOTION_TOKEN"] is False


# ---------- server ----------

def _serve(store: FakeKeychain, test, environ: dict[str, str] | None = None) -> Any:
    async def main() -> Any:
        server = EventServer(keys=KeysService(store, environ or {}))
        await server.start()
        try:
            return await test(server)
        finally:
            await server.close()
    return asyncio.run(main())


async def _keys_reply(ws, seen: list[str]) -> dict[str, Any]:
    while True:
        raw = await _recv(ws)
        seen.append(raw)
        data = json.loads(raw)
        if data.get("type") == "keys":
            return data


async def _drain(ws, seen: list[str]) -> None:
    try:
        while True:
            seen.append(await _recv(ws, timeout=0.2))
    except asyncio.TimeoutError:
        pass


def test_keys_need_the_token_and_origin() -> None:
    async def test(server: EventServer) -> None:
        for token in ("", "wrong"):
            with pytest.raises(InvalidStatus):
                async with _connect(server, token=token):
                    pass
        with pytest.raises(InvalidStatus):
            async with _connect(server, origin="http://evil.example.com"):
                pass

    _serve(FakeKeychain(), test)


def test_key_set_stores_broadcasts_status_and_never_sends_values(caplog) -> None:
    store = FakeKeychain({"DEEPGRAM_API_KEY": OTHER})
    seen: list[str] = []

    async def test(server: EventServer) -> None:
        async with _connect(server) as a, _connect(server) as b:
            await _wait_for(lambda: len(server._clients) == 2)
            await a.send(json.dumps({"type": "keys_get"}))
            first = await _keys_reply(a, seen)
            assert {k["name"]: k["set"] for k in first["keys"]} == {
                "ANTHROPIC_API_KEY": False, "DEEPGRAM_API_KEY": True, "NOTION_TOKEN": False}
            await a.send(json.dumps({"type": "key_set", "name": "ANTHROPIC_API_KEY",
                                     "value": SECRET}))
            for ws in (a, b):
                data = await _keys_reply(ws, seen)
                assert "error" not in data
                assert {k["name"]: k["source"] for k in data["keys"]}["ANTHROPIC_API_KEY"] \
                    == "keychain"
            await a.send(json.dumps({"type": "key_clear", "name": "DEEPGRAM_API_KEY"}))
            for ws in (a, b):
                data = await _keys_reply(ws, seen)
                assert {k["name"]: k["set"] for k in data["keys"]}["DEEPGRAM_API_KEY"] is False
            for ws in (a, b):
                await _drain(ws, seen)

    with caplog.at_level(logging.DEBUG, logger="live_answer_assist"):
        _serve(store, test)
    assert store.values == {"ANTHROPIC_API_KEY": SECRET}
    assert seen
    for raw in seen:
        assert SECRET not in raw and OTHER not in raw
    assert SECRET not in caplog.text and OTHER not in caplog.text


@pytest.mark.parametrize("message,error", [
    ({"type": "key_set", "name": "OPENAI_API_KEY", "value": SECRET}, "unknown key"),
    ({"type": "key_set", "name": SECRET, "value": SECRET}, "unknown key"),
    ({"type": "key_set", "value": SECRET}, "unknown key"),
    ({"type": "key_set", "name": "ANTHROPIC_API_KEY", "value": SECRET + " x"}, "spaces"),
    ({"type": "key_set", "name": "ANTHROPIC_API_KEY", "value": SECRET + "\x07"}, "control"),
    ({"type": "key_set", "name": "ANTHROPIC_API_KEY", "value": ""}, "empty"),
    ({"type": "key_set", "name": "ANTHROPIC_API_KEY", "value": ["x"]}, "text"),
    ({"type": "key_set", "name": "ANTHROPIC_API_KEY", "value": "y" * 600}, "too long"),
    ({"type": "key_clear", "name": "../x"}, "unknown key"),
])
def test_bad_key_messages_are_rejected_to_the_sender_only(message, error, caplog) -> None:
    store = FakeKeychain()
    seen: list[str] = []

    async def test(server: EventServer) -> None:
        async with _connect(server) as a, _connect(server) as b:
            await _wait_for(lambda: len(server._clients) == 2)
            await a.send(json.dumps(message))
            data = await _keys_reply(a, seen)
            assert error in data["error"]
            with pytest.raises(asyncio.TimeoutError):
                await _recv(b, timeout=0.2)

    with caplog.at_level(logging.DEBUG, logger="live_answer_assist"):
        _serve(store, test)
    # status checks only (T64: presence via `has`, never reading a value for the status)
    assert store.values == {} and not [c for c in store.calls if c[0] not in ("get", "has")]
    for raw in seen:
        assert SECRET not in raw and "y" * 600 not in raw
    assert SECRET not in caplog.text


def test_keychain_failure_is_an_error_reply_without_value(caplog) -> None:
    store = FakeKeychain()
    seen: list[str] = []

    async def test(server: EventServer) -> None:
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "keys_get"}))
            await _keys_reply(ws, seen)
            store.fail = True
            await ws.send(json.dumps({"type": "key_set", "name": "ANTHROPIC_API_KEY",
                                      "value": SECRET}))
            data = await _keys_reply(ws, seen)
            assert data["error"]

    with caplog.at_level(logging.DEBUG, logger="live_answer_assist"):
        _serve(store, test)
    for raw in seen:
        assert SECRET not in raw
    assert SECRET not in caplog.text


def test_backend_error_that_echoes_the_value_is_replaced() -> None:
    class Leaky(KeysService):
        def set(self, name: Any, value: Any) -> None:
            raise ValueError(f"bad key {value}")

    seen: list[str] = []

    async def main() -> None:
        server = EventServer(keys=Leaky(FakeKeychain(), {}))
        await server.start()
        try:
            async with _connect(server) as ws:
                await ws.send(json.dumps({"type": "key_set", "name": "ANTHROPIC_API_KEY",
                                          "value": SECRET}))
                data = await _keys_reply(ws, seen)
                assert data["error"] == "could not save the key"
        finally:
            await server.close()

    asyncio.run(main())
    assert all(SECRET not in raw for raw in seen)


def test_server_never_logs_frame_contents(caplog) -> None:
    """Our side of the socket logs no frames, even at DEBUG / -vv (the test client's own
    websockets logger is outside the app). The message is short enough that websockets would
    log it in full."""
    store = FakeKeychain()
    message = json.dumps({"type": "key_set", "value": SECRET})
    assert len(message) < 75

    async def test(server: EventServer) -> None:
        async with _connect(server) as ws:
            await ws.send(message)
            await _keys_reply(ws, [])

    with caplog.at_level(logging.DEBUG), \
            caplog.at_level(logging.DEBUG, logger="live_answer_assist"):
        _serve(store, test)
    server_records = [r for r in caplog.records if not r.name.startswith("websockets.client")]
    assert server_records  # the server did log (connection open/close), just no frames
    assert all(SECRET not in r.getMessage() for r in server_records)


def test_no_keys_backend_means_no_reply() -> None:
    async def main() -> None:
        server = EventServer()
        await server.start()
        try:
            async with _connect(server) as ws:
                await ws.send(json.dumps({"type": "keys_get"}))
                await ws.send(json.dumps({"type": "key_set", "name": "ANTHROPIC_API_KEY",
                                          "value": SECRET}))
                with pytest.raises(asyncio.TimeoutError):
                    await _recv(ws, timeout=0.2)
        finally:
            await server.close()

    asyncio.run(main())


def test_settings_snapshot_and_file_never_contain_keys(tmp_path: Path) -> None:
    from live_answer_assist.settings_store import SettingsService, SettingsStore

    store = SettingsStore(tmp_path / "settings.json")
    service = SettingsService(store)
    with pytest.raises(ValueError):
        service.update({"ANTHROPIC_API_KEY": SECRET})
    assert not (tmp_path / "settings.json").exists()
    assert SECRET not in json.dumps(service.snapshot())


# ---------- page contract ----------

def test_page_keys_fields_are_write_only() -> None:
    js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert 'id="home-keys"' in html
    assert 'else if (event.type === "keys") renderKeys(event);' in js
    assert 'send({ type: "keys_get" });' in js
    body = js[js.index("function keyRow"):js.index("function renderKeys")]
    assert 'input.type = "password";' in body
    assert 'input.value = ""; // never kept on the page' in body
    assert body.index('input.value = "";') < body.index('send({ type: "key_set"')
    assert 'send({ type: "key_clear", name: key.name })' in body
    render = js[js.index("function renderKeys"):js.index("function toggle(")]
    assert "next_call" in render and "innerHTML" not in js
