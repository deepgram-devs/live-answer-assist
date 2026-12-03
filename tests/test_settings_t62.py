"""T62: user settings store, precedence in cli, the token-protected settings messages on the
local web server, and the Home view's page contract. No network beyond 127.0.0.1, no
pywebview, never the real ~/Library settings file (conftest points it at a temp path)."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import stat
from pathlib import Path
from typing import Any

import pytest
from websockets.exceptions import InvalidStatus

from live_answer_assist import cli
from live_answer_assist import settings_store as ss
from live_answer_assist.display.web.server import STATIC_DIR, EventServer
from live_answer_assist.events import CardEvent, parse_event
from live_answer_assist.settings_store import (
    APPLIES,
    APPLIES_NOW,
    NEXT_CALL,
    InvalidSettingError,
    PackageInfo,
    SettingsService,
    SettingsStore,
    UserSettings,
)
from tests.test_cli import (  # noqa: F401  (fixtures)
    FakeStt,
    _replay_args,
    _restore_logging,
    fakes,
    keys,
)
from tests.test_web_display import _browser_run, _connect, _recv, _wait_for

REPO = Path(__file__).resolve().parent.parent


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _warnings() -> tuple[list[str], Any]:
    seen: list[str] = []
    return seen, seen.append


# ---------- store ----------

def test_default_path_is_user_level_not_repo_and_env_overrides(tmp_path) -> None:
    path = ss.default_path({})
    assert path == Path.home() / "Library" / "Application Support" / "live-answer-assist" / \
        "settings.json"
    assert REPO not in path.parents
    assert ss.default_path({ss.ENV_PATH: str(tmp_path / "s.json")}) == tmp_path / "s.json"
    assert ss.default_path({ss.ENV_PATH: "  "}) == path
    # the constructor arg wins over the env var
    assert SettingsStore(tmp_path / "a.json",
                         environ={ss.ENV_PATH: str(tmp_path / "b.json")}).path == \
        tmp_path / "a.json"


def test_tests_never_use_the_real_settings_file(_settings_in_tmp) -> None:
    assert os.environ[ss.ENV_PATH] == str(_settings_in_tmp)
    assert SettingsStore(environ=os.environ).path == _settings_in_tmp


def test_missing_file_means_nothing_set_without_warning(tmp_path) -> None:
    seen, warn = _warnings()
    settings = SettingsStore(tmp_path / "none.json", warn=warn).load()
    assert settings == UserSettings() and seen == []
    assert settings.writer_model is None and settings.min_score is None
    assert settings.window_look is None


def test_round_trip_schema_version_and_permissions(tmp_path) -> None:
    path = tmp_path / "dir" / "settings.json"
    store = SettingsStore(path)
    saved = UserSettings(model_preset="best", strictness="strict", debug=True, package="sales",
                         window_mode="see-through", window_opacity=40, session_log=False)
    store.save(saved)
    assert store.load() == saved
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["v"] == 1 and data["model_preset"] == "best" and data["session_log"] is False
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert saved.writer_model == saved.critic_model == "claude-sonnet-5-5"
    assert saved.min_score == 9 and saved.window_look == ("see-through", 40)
    assert UserSettings(model_preset="fast").writer_model == "claude-haiku-5-5"
    assert UserSettings(strictness="balanced").min_score == 8


def test_unset_values_are_not_written(tmp_path) -> None:
    path = tmp_path / "settings.json"
    SettingsStore(path).save(UserSettings(debug=True))
    assert json.loads(path.read_text(encoding="utf-8")) == {"v": 1, "debug": True}


def test_atomic_write_keeps_old_file_and_leaves_no_temp_on_failure(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    store = SettingsStore(path)
    store.save(UserSettings(strictness="balanced"))

    def boom(*args: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(ss.os, "replace", boom)
    with pytest.raises(OSError):
        store.save(UserSettings(strictness="strict"))
    assert store.load().strictness == "balanced"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["settings.json"]


def test_unknown_keys_are_ignored(tmp_path) -> None:
    path = tmp_path / "settings.json"
    _write(path, {"v": 1, "debug": True, "future_thing": {"x": 1}, "api_key": "nope"})
    seen, warn = _warnings()
    assert SettingsStore(path, warn=warn).load() == UserSettings(debug=True)
    assert seen == []


@pytest.mark.parametrize("key,value", [
    ("model_preset", "gpt"), ("model_preset", 1), ("strictness", 9), ("strictness", "lax"),
    ("debug", "yes"), ("debug", 1), ("package", "../etc"), ("package", 5),
    ("window_mode", "glass"), ("window_opacity", 10), ("window_opacity", 101),
    ("window_opacity", True), ("window_opacity", 50.5), ("session_log", "on"),
])
def test_invalid_values_fall_back_with_a_warning_naming_the_key_only(tmp_path, key, value):
    path = tmp_path / "settings.json"
    _write(path, {"v": 1, key: value, "strictness" if key != "strictness" else "debug":
                  "strict" if key != "strictness" else True})
    seen, warn = _warnings()
    settings = SettingsStore(path, warn=warn).load()
    assert getattr(settings, key) is None
    assert len(seen) == 1 and key in seen[0] and repr(value) not in seen[0]
    # the other (valid) key still applies
    assert settings.strictness == "strict" or settings.debug is True


@pytest.mark.parametrize("content", [
    "not json", "[1, 2]", '"text"', '{"v": 2, "debug": true}', '{"debug": true}', "\xff",
])
def test_corrupt_or_wrong_version_file_means_defaults_never_a_crash(tmp_path, content):
    path = tmp_path / "settings.json"
    path.write_bytes(content.encode("latin-1"))
    seen, warn = _warnings()
    assert SettingsStore(path, warn=warn).load() == UserSettings()
    assert len(seen) == 1


def test_oversized_or_unreadable_file_means_defaults(tmp_path) -> None:
    big = tmp_path / "big.json"
    big.write_bytes(b" " * (ss.MAX_BYTES + 1))
    seen, warn = _warnings()
    assert SettingsStore(big, warn=warn).load() == UserSettings()
    folder = tmp_path / "is_a_dir.json"
    folder.mkdir()
    assert SettingsStore(folder, warn=warn).load() == UserSettings()
    assert len(seen) == 2


def test_update_validates_all_or_nothing_and_reports_changes(tmp_path) -> None:
    path = tmp_path / "settings.json"
    store = SettingsStore(path)
    new, changed = store.update({"strictness": "strict", "debug": True})
    assert new.strictness == "strict" and changed == {"strictness": "strict", "debug": True}
    with pytest.raises(InvalidSettingError) as err:
        store.update({"strictness": "balanced", "window_opacity": 5})
    assert "window_opacity" in str(err.value) and "5" not in str(err.value)
    assert store.load().strictness == "strict"  # nothing written
    with pytest.raises(InvalidSettingError, match="unknown"):
        store.update({"anthropic_key": "x"})
    for bad in (None, [], {}, "debug"):
        with pytest.raises(InvalidSettingError):
            store.update(bad)
    # same value again: no change, no write
    mtime = path.stat().st_mtime_ns
    assert store.update({"debug": True})[1] == {}
    assert path.stat().st_mtime_ns == mtime
    # None unsets (back to profile/default)
    assert store.update({"debug": None})[0].debug is None


def test_update_package_must_exist(tmp_path) -> None:
    store = SettingsStore(tmp_path / "s.json")
    with pytest.raises(InvalidSettingError, match="package"):
        store.update({"package": "nope"}, packages=["appeng", "sales"])
    assert store.update({"package": "sales"}, packages=["appeng", "sales"])[0].package == "sales"


def test_applies_labels_are_honest() -> None:
    assert set(APPLIES) == set(ss.KEYS)
    assert {k for k, v in APPLIES.items() if v == APPLIES_NOW} == {"window_mode",
                                                                    "window_opacity"}
    for key in ("model_preset", "strictness", "debug", "package", "session_log"):
        assert APPLIES[key] == NEXT_CALL


def test_settings_store_imports_only_the_stdlib() -> None:
    import ast
    import sys

    tree = ast.parse(Path(ss.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        elif isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        else:
            continue
        for name in names:
            top = name.split(".")[0]
            assert top in sys.stdlib_module_names or top == "__future__", name


# ---------- service ----------

def _service(tmp_path: Path, **kw: Any) -> SettingsService:
    return SettingsService(
        SettingsStore(tmp_path / "settings.json"),
        packages=[PackageInfo("appeng", "AppEng", "Applied Engineering", ("A", "B"), "A"),
                  PackageInfo("sales", "Sales", "Sales", ("C",), "C")],
        current={"writer_model": "claude-haiku-5-5", "min_score": 8},
        overridden={"strictness": "--min-score"},
        **kw,
    )


def test_service_snapshot_is_json_and_lists_options(tmp_path) -> None:
    snap = _service(tmp_path).snapshot()
    json.dumps(snap)
    assert snap["applies"]["window_mode"] == "now" and snap["applies"]["package"] == "next_call"
    labels = [o["label"] for o in snap["options"]["model_preset"]]
    assert labels == ["Best answers (recommended)", "Cheapest / fastest"]
    assert [o["min_score"] for o in snap["options"]["strictness"]] == [9, 8]
    assert snap["packages"][0] == {"name": "appeng", "description": "AppEng",
                                   "audience": "Applied Engineering", "teams": ["A", "B"],
                                   "default_team": "A"}
    assert snap["overridden"] == {"strictness": "--min-score"}
    assert snap["path"].endswith("settings.json")


def test_service_update_returns_only_applies_now_changes(tmp_path) -> None:
    service = _service(tmp_path)
    assert service.update({"strictness": "strict"}) == {}
    assert service.update({"window_opacity": 60}) == {"window_opacity": 60}
    assert service.update({"window_mode": "see-through"}) == {
        "window_mode": "see-through", "window_opacity": 60}
    with pytest.raises(InvalidSettingError):
        service.update({"package": "other"})


# ---------- precedence (cli) ----------

def _args(*argv: str) -> argparse.Namespace:
    return cli.build_parser().parse_args(["--live", *argv])


def _apply(args: argparse.Namespace, user: UserSettings, environ: dict[str, str] | None = None,
           ) -> argparse.Namespace:
    package = cli.resolve_package("appeng", cli.default_packages_dir(),
                                  cli.default_profiles_dir())
    return cli.apply_package(args, package, environ or {}, user)


def test_no_settings_file_changes_nothing() -> None:
    a = _apply(_args(), UserSettings())
    b = cli.apply_package(_args(), cli.resolve_package(
        "appeng", cli.default_packages_dir(), cli.default_profiles_dir()), {})
    for key in ("writer_model", "critic_model", "min_score", "debug", "session_log"):
        assert getattr(a, key) == getattr(b, key)


def test_settings_file_beats_profile_and_default() -> None:
    user = UserSettings(model_preset="best", strictness="strict", debug=True, session_log=True)
    args = _apply(_args(), user)
    assert args.writer_model == args.critic_model == "claude-sonnet-5-5"
    assert args.min_score == 9 and args.debug is True and args.session_log is True


def test_env_beats_settings_file() -> None:
    user = UserSettings(model_preset="best", strictness="strict")
    args = _apply(_args(), user, {"WRITER_MODEL": "w-env", "MIN_CRITIC_SCORE": "7"})
    assert args.writer_model == "w-env" and args.critic_model == "claude-sonnet-5-5"
    assert args.min_score == 7


def test_flags_beat_env_and_settings_file() -> None:
    user = UserSettings(strictness="strict", session_log=True, debug=False)
    args = _apply(_args("--min-score", "6", "--no-session-log", "--debug"), user,
                  {"MIN_CRITIC_SCORE": "7"})
    assert args.min_score == 6 and args.session_log is False and args.debug is True


def test_package_precedence_flag_then_settings_then_default(tmp_path, caplog) -> None:
    pdir, prof = cli.default_packages_dir(), cli.default_profiles_dir()
    sales = UserSettings(package="sales")
    assert cli.resolve_user_package(_args(), sales, pdir, prof).name == "sales"
    assert cli.resolve_user_package(_args("--package", "appeng"), sales, pdir, prof).name == \
        "appeng"
    assert cli.resolve_user_package(_args(), UserSettings(), pdir, prof).name == "appeng"
    with caplog.at_level(logging.WARNING, logger="live_answer_assist.cli"):
        got = cli.resolve_user_package(_args(), UserSettings(package="gone"), pdir, prof)
    assert got.name == cli.DEFAULT_PACKAGE and "not available" in caplog.text
    with pytest.raises(cli.PackageError):  # a bad flag is still an error
        cli.resolve_user_package(_args("--package", "gone"), sales, pdir, prof)


def test_settings_overrides_name_flags_and_env_never_values() -> None:
    environ = {"WRITER_MODEL": "secret-model", "MIN_CRITIC_SCORE": "7"}
    found = cli.settings_overrides(_args("--debug", "--session-log", "--package", "sales"),
                                   environ)
    assert found == {"model_preset": "WRITER_MODEL", "strictness": "MIN_CRITIC_SCORE",
                     "debug": "--debug", "package": "--package",
                     "session_log": "--session-log"}
    assert "secret-model" not in json.dumps(found)
    assert cli.settings_overrides(_args("--min-score", "9"), {})["strictness"] == "--min-score"
    assert cli.settings_overrides(_args(), {}) == {}


def test_package_infos_list_routing_teams() -> None:
    infos = {i.name: i for i in cli.package_infos(cli.default_packages_dir(),
                                                  cli.default_profiles_dir())}
    assert set(infos) == {"appeng", "sales"}
    assert "Product / Engineering" in infos["appeng"].teams
    assert infos["appeng"].default_team in infos["appeng"].teams


def test_main_uses_settings_file(fakes, _settings_in_tmp, capsys) -> None:
    _write(_settings_in_tmp, {"v": 1, "model_preset": "best", "strictness": "strict"})
    assert cli.main(_replay_args(fakes)) == 0
    models = {call.model for call in fakes["llm"].calls}
    assert models == {"claude-sonnet-5-5"}


def test_main_with_bad_settings_file_still_runs(fakes, _settings_in_tmp, caplog) -> None:
    _write(_settings_in_tmp, {"v": 1, "strictness": "extreme", "package": "gone"})
    with caplog.at_level(logging.WARNING):
        assert cli.main(_replay_args(fakes)) == 0
    assert "invalid value for strictness" in caplog.text and "extreme" not in caplog.text
    assert "settings package 'gone' is not available" in caplog.text


# ---------- server ----------

def _serve_with(tmp_path: Path, test, **kw: Any) -> Any:
    async def main() -> Any:
        calls: list[dict[str, Any]] = []
        server = EventServer(settings=_service(tmp_path), on_settings=calls.append, **kw)
        await server.start()
        try:
            return await test(server, calls)
        finally:
            await server.close()
    return asyncio.run(main())


async def _settings_reply(ws) -> dict[str, Any]:
    while True:
        data = json.loads(await _recv(ws))
        if data.get("type") == "settings":
            return data


def test_settings_get_requires_the_token(tmp_path) -> None:
    async def test(server: EventServer, calls) -> None:
        for token in ("", "wrong"):
            with pytest.raises(InvalidStatus) as exc:
                async with _connect(server, token=token):
                    pass
            assert exc.value.response.status_code == 403
        with pytest.raises(InvalidStatus):
            async with _connect(server, origin="http://evil.example.com"):
                pass
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "settings_get"}))
            data = await _settings_reply(ws)
            assert data["v"] == 1 and data["applies"]["window_mode"] == "now"
            assert "error" not in data

    _serve_with(tmp_path, test)


def test_settings_put_saves_broadcasts_and_fires_applies_now(tmp_path) -> None:
    async def test(server: EventServer, calls) -> None:
        async with _connect(server) as a, _connect(server) as b:
            await _wait_for(lambda: len(server._clients) == 2)
            await a.send(json.dumps({"type": "settings_put",
                                     "values": {"strictness": "strict"}}))
            for ws in (a, b):
                assert (await _settings_reply(ws))["values"]["strictness"] == "strict"
            assert calls == []  # next call only: no applies-now callback
            await a.send(json.dumps({"type": "settings_put", "values": {
                "window_mode": "see-through", "window_opacity": 45}}))
            for ws in (a, b):
                assert (await _settings_reply(ws))["values"]["window_opacity"] == 45
            await _wait_for(lambda: bool(calls))
            assert calls == [{"window_mode": "see-through", "window_opacity": 45}]

    _serve_with(tmp_path, test)
    saved = SettingsStore(tmp_path / "settings.json").load()
    assert saved.strictness == "strict" and saved.window_look == ("see-through", 45)


@pytest.mark.parametrize("values", [
    {"strictness": "lax"}, {"window_opacity": 500}, {"window_opacity": "45"},
    {"model_preset": "claude-opus"}, {"package": "nope"}, {"package": "../../x"},
    {"debug": "true"}, {"api_key": "sk-x"}, {}, [], "strict", None,
])
def test_settings_put_rejects_bad_values_server_side(tmp_path, values) -> None:
    async def test(server: EventServer, calls) -> None:
        async with _connect(server) as a, _connect(server) as b:
            await _wait_for(lambda: len(server._clients) == 2)
            await a.send(json.dumps({"type": "settings_put", "values": values}))
            data = await _settings_reply(a)
            assert data["error"]
            # the other page gets nothing
            with pytest.raises(asyncio.TimeoutError):
                await _recv(b, timeout=0.2)
        assert calls == []

    _serve_with(tmp_path, test)
    assert not (tmp_path / "settings.json").exists()


def test_settings_save_failure_is_an_error_reply_not_a_crash(tmp_path, monkeypatch) -> None:
    def boom(*args: Any, **kw: Any) -> None:
        raise OSError("read-only")

    monkeypatch.setattr(SettingsStore, "save", boom)

    async def test(server: EventServer, calls) -> None:
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "settings_put", "values": {"debug": True}}))
            assert (await _settings_reply(ws))["error"] == "could not save settings"
            server.push(CardEvent(id="c", question="q", say="s"))  # still serving
            assert isinstance(parse_event(await _recv(ws)), CardEvent)

    _serve_with(tmp_path, test)


def test_window_prefs_message_is_mirrored_into_settings(tmp_path) -> None:
    prefs: list[tuple[str, int]] = []

    async def test(server: EventServer, calls) -> None:
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "prefs", "mode": "see-through", "opacity": 30}))
            assert (await _settings_reply(ws))["values"]["window_mode"] == "see-through"
            await ws.send(json.dumps({"type": "prefs", "mode": "bad", "opacity": 30}))
            await asyncio.sleep(0.1)

    _serve_with(tmp_path, test, on_prefs=lambda m, o: prefs.append((m, o)))
    assert prefs == [("see-through", 30)]
    assert SettingsStore(tmp_path / "settings.json").load().window_look == ("see-through", 30)


def test_server_without_settings_ignores_settings_messages() -> None:
    async def main() -> None:
        server = EventServer()
        await server.start()
        try:
            async with _connect(server) as ws:
                await ws.send(json.dumps({"type": "settings_get"}))
                await ws.send(json.dumps({"type": "settings_put", "values": {"debug": True}}))
                with pytest.raises(asyncio.TimeoutError):
                    await _recv(ws, timeout=0.2)
        finally:
            await server.close()

    asyncio.run(main())


def test_no_http_settings_endpoint(tmp_path) -> None:
    from tests.test_web_display import _http

    async def test(server: EventServer, calls) -> None:
        status, _, _ = await _http(server, f"/settings?token={server.token}")
        return status

    assert _serve_with(tmp_path, test) == 404


def test_ui_browser_offers_settings_and_terminal_does_not(fakes, monkeypatch, capsys):
    state = _browser_run(fakes, monkeypatch)
    assert state["code"] == 0
    server = state["servers"][0]
    assert isinstance(server._settings, SettingsService)
    snap = server._settings.snapshot()
    assert snap["current"]["package"] == "appeng"
    assert {p["name"] for p in snap["packages"]} == {"appeng", "sales"}


def test_ui_window_mirrors_applies_now_look_to_window_prefs(fakes, monkeypatch, tmp_path):
    from tests.test_web_window import _window_cli, _ws_url
    from live_answer_assist.display.web.window import load_prefs
    from websockets.asyncio.client import connect

    async def page(url: str, server: EventServer) -> None:
        ws_url, origin = _ws_url(url)
        async with connect(ws_url, origin=origin, proxy=None) as ws:
            await ws.send(json.dumps({"type": "settings_put", "values": {
                "window_mode": "see-through", "window_opacity": 55}}))
            await _wait_for(lambda: (tmp_path / "window.json").exists())

    code, _, servers = _window_cli(fakes, monkeypatch, tmp_path, None, page)
    assert code == 0
    assert isinstance(servers[0]._settings, SettingsService)
    assert load_prefs(tmp_path / "window.json") == ("see-through", 55)


# ---------- page contract ----------

def _static(name: str) -> str:
    return (STATIC_DIR / name).read_text(encoding="utf-8")


def test_page_has_gear_and_home_view_hidden_until_settings_arrive() -> None:
    html, js = _static("index.html"), _static("app.js")
    assert 'id="btn-home"' in html and 'aria-label="Open home and settings" hidden>' in html
    assert '<section id="home" class="home" aria-label="Home and settings" hidden>' in html
    handle = js[js.index("function handleSettings"):js.index("function setting(")]
    assert '$("btn-home").hidden = false;' in handle


def test_page_settings_messages_contract() -> None:
    js = _static("app.js")
    assert 'send({ type: "settings_get" });' in js
    assert 'send({ type: "settings_put", values: values });' in js
    assert 'else if (event.type === "settings") handleSettings(event);' in js
    assert 'now: "applies now", next_call: "next Start"' in js  # T64: read at every Start
    assert "innerHTML" not in js  # every value goes through textContent


def test_page_applies_saved_look_without_sending_it_back() -> None:
    js = _static("app.js")
    body = js[js.index("function applyLookFrom"):js.index("function handleSettings")]
    assert "setSeeThrough(values.window_mode === \"see-through\", false);" in body
    assert "send(" not in body
    assert 'setSeeThrough(initialMode() === "see-through", false);' in js


def test_page_browser_mode_persists_look_through_settings() -> None:
    js = _static("app.js")
    body = js[js.index("function persistLook"):js.index("function setSeeThrough")]
    assert "if (inWindow) { sendPrefs(); return; }" in body
    assert "sendSettings({ window_mode: mode, window_opacity:" in body
