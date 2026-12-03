"""T63 edge cases (tester): window-mode missing keys, Ctrl-C exit code, whitespace env,
Keychain-sourced keys redacted from errors. Never touches the real Keychain."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from live_answer_assist import cli
from live_answer_assist.display.web.server import EventServer
from live_answer_assist.keychain import KeysService, read_key
from tests.fakes import FakeKeychain
from tests.test_cli import (  # noqa: F401  (fixtures)
    FakeStt,
    _replay_args,
    _restore_logging,
    fakes,
    keys,
)

SECRET = "sk-ant-T63-EDGE-secret-abcdef012345"
OTHER = "dg-T63-EDGE-other-secret-543210fedc"


class _StubDisplay:
    def __init__(self) -> None:
        self.statuses: list[str] = []

    def status(self, text: str, **kw: Any) -> None:
        self.statuses.append(text)


def test_window_missing_keys_opens_start_screen_and_exits_0_on_close(
    fakes, monkeypatch, capsys
) -> None:
    """T64: missing keys no longer mean a settings-only page and exit 2; the start screen
    disables Start, and closing the window is a normal exit."""
    monkeypatch.delenv("DEEPGRAM_API_KEY")
    monkeypatch.setattr(cli, "check_ui", lambda ui: None)  # no pywebview needed
    seen: dict[str, Any] = {}

    def fake_run_window(args, calls, terminal):
        seen.update(info=calls.info(), service=args.keys_service)
        return _StubDisplay(), True  # the user closed the window

    monkeypatch.setattr(cli, "run_window", fake_run_window)
    assert cli.main(_replay_args(fakes, "--ui", "window")) == 0
    assert seen["info"]["keys_missing"] == ["Deepgram"]
    assert isinstance(seen["service"], KeysService)
    assert fakes["llm_keys"] == []


def test_browser_missing_keys_ctrl_c_is_exit_0(fakes, monkeypatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")

    def interrupted(*args: Any, **kw: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run_browser", interrupted)
    assert cli.main(_replay_args(fakes, "--ui", "browser")) == 0


def test_browser_with_keys_ctrl_c_is_still_exit_0(fakes, monkeypatch) -> None:
    def interrupted(*args: Any, **kw: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run_browser", interrupted)
    assert cli.main(_replay_args(fakes, "--ui", "browser")) == 0


def test_whitespace_only_env_falls_back_to_keychain() -> None:
    store = FakeKeychain({"ANTHROPIC_API_KEY": SECRET})
    assert read_key("ANTHROPIC_API_KEY", {"ANTHROPIC_API_KEY": "   \t"}, store) == (
        SECRET, "keychain")
    service = KeysService(store, {"ANTHROPIC_API_KEY": "  "})
    row = next(k for k in service.snapshot()["keys"] if k["name"] == "ANTHROPIC_API_KEY")
    assert row["source"] == "keychain" and row["set"] is True


def test_keychain_values_with_whitespace_are_trimmed_and_blank_is_missing() -> None:
    store = FakeKeychain({"ANTHROPIC_API_KEY": f"  {SECRET}\n", "DEEPGRAM_API_KEY": "  "})
    assert read_key("ANTHROPIC_API_KEY", {}, store) == (SECRET, "keychain")
    with pytest.raises(cli.MissingKeysError) as exc:
        cli.read_keys({}, store)
    assert exc.value.names == ["DEEPGRAM_API_KEY"]


def test_keychain_unavailable_store_is_not_read() -> None:
    store = FakeKeychain({"ANTHROPIC_API_KEY": SECRET}, available=False)
    assert read_key("ANTHROPIC_API_KEY", {}, store) == ("", "")
    assert store.calls == []


def test_keychain_sourced_key_is_redacted_from_error_output(
    fakes, fake_keychain, monkeypatch, capsys
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.delenv("DEEPGRAM_API_KEY")
    fake_keychain.values.update({"ANTHROPIC_API_KEY": SECRET, "DEEPGRAM_API_KEY": OTHER})

    async def leaky_run(args, keys, display, **kw):
        raise RuntimeError(f"auth failed for {keys['ANTHROPIC_API_KEY']} / "
                           f"{keys['DEEPGRAM_API_KEY']}")

    monkeypatch.setattr(cli, "run", leaky_run)
    assert cli.main(_replay_args(fakes, "-v")) == cli.EXIT_ERROR
    out, err = capsys.readouterr()
    assert "auth failed" in err
    assert SECRET not in out + err and OTHER not in out + err


def test_key_clear_with_a_stray_value_never_echoes_it() -> None:
    """A key_clear carrying a value (malformed page) still never sends the value anywhere."""
    store = FakeKeychain({"NOTION_TOKEN": SECRET})
    server = EventServer(keys=KeysService(store, {}))

    async def main() -> list[str]:
        queue: asyncio.Queue[str] = asyncio.Queue()
        server._clients.add(queue)  # type: ignore[attr-defined]
        await server._on_message(json.dumps(
            {"type": "key_clear", "name": "NOTION_TOKEN", "value": SECRET}), queue)
        await server._on_message(json.dumps(
            {"type": "key_set", "name": SECRET, "value": SECRET}), queue)
        # T64: Keychain work runs in background tasks, off the page's receive loop
        while server._key_tasks:  # type: ignore[attr-defined]
            await asyncio.gather(*server._key_tasks)  # type: ignore[attr-defined]
        out = []
        while not queue.empty():
            out.append(queue.get_nowait())
        return out

    messages = asyncio.run(main())
    assert messages and all(SECRET not in m for m in messages)
    assert "NOTION_TOKEN" not in store.values
    assert json.loads(messages[-1]).get("error")
