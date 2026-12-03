"""Rename dg-link-helper -> live-answer-assist: old env vars, user folder, Keychain service and
localStorage keys keep working. Fakes and tmp_path only: never the real home folder, Keychain
or `security` tool."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from live_answer_assist import cli, settings_store
from live_answer_assist.keychain import (
    LEGACY_SERVICE,
    SERVICE,
    KeychainError,
    SecurityKeychain,
)
from live_answer_assist.knowledge_overlay import ENV_DIR, knowledge_root
from live_answer_assist.settings_store import (
    ENV_PATH,
    SettingsStore,
    default_path,
    env_value,
    legacy_env_notes,
    migrate_app_dir,
)
from tests.test_keychain_t63 import TOOL, FakeSecurity

REPO = Path(__file__).resolve().parent.parent
APP_JS = REPO / "live_answer_assist" / "display" / "web" / "static" / "app.js"
SECRET = "sk-ant-RENAME-secret-0123456789"
OLD_SETTINGS, OLD_KNOWLEDGE = "DG_LINK_HELPER_SETTINGS", "DG_LINK_HELPER_KNOWLEDGE"


# ---------- env vars ----------

def test_new_env_names_are_the_documented_ones() -> None:
    assert ENV_PATH == "LIVE_ANSWER_ASSIST_SETTINGS"
    assert ENV_DIR == "LIVE_ANSWER_ASSIST_KNOWLEDGE"


def test_old_env_name_is_a_fallback_and_the_new_one_wins(tmp_path) -> None:
    old, new = str(tmp_path / "old.json"), str(tmp_path / "new.json")
    assert default_path({OLD_SETTINGS: old}) == Path(old)
    assert default_path({OLD_SETTINGS: old, ENV_PATH: new}) == Path(new)
    assert default_path({OLD_SETTINGS: old, ENV_PATH: "  "}) == Path(old)
    assert knowledge_root({OLD_KNOWLEDGE: str(tmp_path / "k")}) == tmp_path / "k"
    assert knowledge_root({OLD_KNOWLEDGE: "x", ENV_DIR: str(tmp_path / "n")}) == tmp_path / "n"
    # Other env vars have no old-name fallback.
    assert env_value({"DG_LINK_HELPER_X": "1"}, "WRITER_MODEL") == ""


def test_deprecation_notes_name_the_vars_never_the_values(tmp_path) -> None:
    value = str(tmp_path / "secret-path")
    notes = legacy_env_notes({OLD_SETTINGS: value, OLD_KNOWLEDGE: " ", ENV_DIR: "x",
                              "DG_LINK_HELPER_KNOWLEDGEX": ""})
    assert notes == [f"{OLD_SETTINGS} is deprecated (still used for now); "
                     f"rename it to {ENV_PATH}"]
    assert value not in " ".join(notes)
    notes = legacy_env_notes({OLD_SETTINGS: value, ENV_PATH: "y"})
    assert notes == [f"{OLD_SETTINGS} is deprecated; rename it to {ENV_PATH}"]
    assert legacy_env_notes({ENV_PATH: "y"}) == []


def test_user_folder_prints_one_note_per_old_env_var(monkeypatch, capsys, tmp_path) -> None:
    environ = {OLD_SETTINGS: str(tmp_path / "s.json"), ENV_DIR: str(tmp_path / "k")}
    assert cli.user_folder(environ) is None  # both overridden: no folder migration
    err = capsys.readouterr().err.splitlines()
    assert err == [f"live-answer-assist: note: {OLD_SETTINGS} is deprecated (still used for "
                   f"now); rename it to {ENV_PATH}"]


# ---------- user folder ----------

def _old_folder(root: Path) -> Path:
    old = root / "dg-link-helper"
    (old / "knowledge" / "appeng").mkdir(parents=True)
    (old / "settings.json").write_text(json.dumps({"v": 1, "strictness": "strict"}))
    (old / "knowledge" / "appeng" / "notes.md").write_text("my notes")
    return old


def test_migration_renames_the_old_folder(tmp_path) -> None:
    old, new = _old_folder(tmp_path), tmp_path / "live-answer-assist"
    lines: list[str] = []
    assert migrate_app_dir(lines.append, new_dir=new, old_dir=old) == new
    assert not old.exists()
    assert (new / "knowledge" / "appeng" / "notes.md").read_text() == "my notes"
    assert SettingsStore(default_path({}, new)).load().strictness == "strict"
    assert knowledge_root({}, new) == new / "knowledge"
    assert len(lines) == 1 and "moved" in lines[0]


def test_migration_is_a_no_op_when_the_new_folder_exists_or_no_old_one(tmp_path) -> None:
    old, new = _old_folder(tmp_path), tmp_path / "live-answer-assist"
    new.mkdir()
    (new / "settings.json").write_text("mine")
    lines: list[str] = []
    assert migrate_app_dir(lines.append, new_dir=new, old_dir=old) == new
    assert (old / "settings.json").exists() and [f.name for f in new.iterdir()] == ["settings.json"]
    assert (new / "settings.json").read_text() == "mine"
    other = tmp_path / "fresh"
    assert migrate_app_dir(lines.append, new_dir=other, old_dir=tmp_path / "missing") == other
    assert not other.exists() and lines == []


def test_migration_copies_when_rename_fails_and_keeps_the_old_folder(tmp_path,
                                                                     monkeypatch) -> None:
    old, new = _old_folder(tmp_path), tmp_path / "live-answer-assist"

    def no_rename(self, target):
        raise OSError("cross-device link")

    monkeypatch.setattr(Path, "rename", no_rename)
    lines: list[str] = []
    assert migrate_app_dir(lines.append, new_dir=new, old_dir=old) == new
    assert (new / "settings.json").read_text() == (old / "settings.json").read_text()
    assert (new / "knowledge" / "appeng" / "notes.md").read_text() == "my notes"
    assert len(lines) == 1 and "copied" in lines[0] and "left in place" in lines[0]


def _temp_folders(parent: Path) -> list[Path]:
    return list(parent.glob(".live-answer-assist-migrate-*"))


def _no_path_rename(monkeypatch, then: Any = None) -> None:
    """Path.rename (old -> new) fails; `then` runs first (e.g. another launch migrating)."""
    def no_rename(self, target):
        if then is not None:
            then()
        raise OSError("denied")

    monkeypatch.setattr(Path, "rename", no_rename)


def test_migration_failure_removes_only_its_temp_folder_and_never_raises(tmp_path,
                                                                         monkeypatch) -> None:
    old, new = _old_folder(tmp_path), tmp_path / "live-answer-assist"
    targets: list[Path] = []

    def half_copy(src, dst, **kw):
        targets.append(Path(dst))
        (Path(dst) / "partial").write_text("x")
        raise shutil.Error([("a", "b", "denied")])

    _no_path_rename(monkeypatch)
    monkeypatch.setattr(settings_store.shutil, "copytree", half_copy)
    lines: list[str] = []
    assert migrate_app_dir(lines.append, new_dir=new, old_dir=old) == old
    assert targets and targets[0].parent == tmp_path and targets[0] != new
    assert targets[0].name.startswith(".live-answer-assist-migrate-")
    assert not targets[0].exists() and _temp_folders(tmp_path) == []
    assert not new.exists()  # never copied straight into the target
    assert (old / "settings.json").exists()
    assert len(lines) == 1 and "still using" in lines[0]
    assert SettingsStore(default_path({}, old)).load().strictness == "strict"


def _other_launch_migrates(new: Path):
    def migrate() -> None:
        new.mkdir()
        (new / "settings.json").write_text("theirs")
    return migrate


def test_migration_race_never_deletes_a_folder_another_launch_just_made(tmp_path,
                                                                        monkeypatch) -> None:
    old, new = _old_folder(tmp_path), tmp_path / "live-answer-assist"
    _no_path_rename(monkeypatch, then=_other_launch_migrates(new))
    lines: list[str] = []
    assert migrate_app_dir(lines.append, new_dir=new, old_dir=old) == new
    assert (new / "settings.json").read_text() == "theirs"
    assert _temp_folders(tmp_path) == [] and (old / "settings.json").exists()


def test_migration_race_during_the_copy_keeps_the_other_copy(tmp_path, monkeypatch) -> None:
    old, new = _old_folder(tmp_path), tmp_path / "live-answer-assist"
    _no_path_rename(monkeypatch)
    real_copytree = shutil.copytree

    def copy_then_race(src, dst, *args, **kw):  # copytree calls itself for subfolders
        result = real_copytree(src, dst, *args, **kw)
        if Path(dst).parent == tmp_path:  # the top-level copy is done
            _other_launch_migrates(new)()  # appears between the copy and the final rename
        return result

    monkeypatch.setattr(settings_store.shutil, "copytree", copy_then_race)
    lines: list[str] = []
    assert migrate_app_dir(lines.append, new_dir=new, old_dir=old) == new
    assert (new / "settings.json").read_text() == "theirs"
    assert _temp_folders(tmp_path) == [] and lines == []


def test_migration_race_with_a_failed_copy_keeps_the_other_copy(tmp_path, monkeypatch) -> None:
    old, new = _old_folder(tmp_path), tmp_path / "live-answer-assist"
    _no_path_rename(monkeypatch)

    def fail_after_race(src, dst, **kw):
        _other_launch_migrates(new)()
        raise OSError("disk full")

    monkeypatch.setattr(settings_store.shutil, "copytree", fail_after_race)
    assert migrate_app_dir(lambda line: None, new_dir=new, old_dir=old) == new
    assert (new / "settings.json").read_text() == "theirs"
    assert _temp_folders(tmp_path) == []


def test_empty_new_folder_counts_as_absent(tmp_path, monkeypatch) -> None:
    old, new = _old_folder(tmp_path), tmp_path / "live-answer-assist"
    new.mkdir()
    lines: list[str] = []
    assert migrate_app_dir(lines.append, new_dir=new, old_dir=old) == new
    assert (new / "knowledge" / "appeng" / "notes.md").read_text() == "my notes"
    assert len(lines) == 1 and "moved" in lines[0]
    # ... also on the copy path
    old2, new2 = _old_folder(tmp_path / "b"), tmp_path / "b" / "live-answer-assist"
    new2.mkdir()
    _no_path_rename(monkeypatch)
    assert migrate_app_dir(lines.append, new_dir=new2, old_dir=old2) == new2
    assert (new2 / "settings.json").exists() and (old2 / "settings.json").exists()
    assert _temp_folders(tmp_path / "b") == []


def test_new_folder_with_only_macos_metadata_counts_as_absent(tmp_path, monkeypatch) -> None:
    old, new = _old_folder(tmp_path), tmp_path / "live-answer-assist"
    new.mkdir()
    (new / ".DS_Store").write_bytes(b"\0\0\0\1Bud1")
    (new / "._settings.json").write_bytes(b"\0")
    lines: list[str] = []
    assert migrate_app_dir(lines.append, new_dir=new, old_dir=old) == new
    assert (new / "settings.json").exists() and not old.exists()
    assert len(lines) == 1 and "moved" in lines[0]
    # ... also on the copy path
    old2, new2 = _old_folder(tmp_path / "b"), tmp_path / "b" / "live-answer-assist"
    new2.mkdir()
    (new2 / ".DS_Store").write_bytes(b"x")
    _no_path_rename(monkeypatch)
    assert migrate_app_dir(lines.append, new_dir=new2, old_dir=old2) == new2
    assert (new2 / "settings.json").exists() and "copied" in lines[-1]


def test_folder_with_real_data_next_to_metadata_is_kept(tmp_path) -> None:
    old, new = _old_folder(tmp_path), tmp_path / "live-answer-assist"
    new.mkdir()
    (new / ".DS_Store").write_bytes(b"x")
    (new / "._dir").mkdir()  # a folder is never treated as metadata
    assert migrate_app_dir(lambda line: None, new_dir=new, old_dir=old) == new
    assert (old / "settings.json").exists() and (new / ".DS_Store").exists()


@pytest.mark.parametrize("error", [BrokenPipeError(), ValueError("closed"), RuntimeError()])
def test_a_failing_status_never_makes_migration_raise(tmp_path, monkeypatch, error) -> None:
    def status(line: str) -> None:
        raise error

    old, new = _old_folder(tmp_path / "a"), tmp_path / "a" / "live-answer-assist"
    assert migrate_app_dir(status, new_dir=new, old_dir=old) == new  # moved
    old, new = _old_folder(tmp_path / "b"), tmp_path / "b" / "live-answer-assist"
    _no_path_rename(monkeypatch)
    assert migrate_app_dir(status, new_dir=new, old_dir=old) == new  # copied
    monkeypatch.setattr(settings_store.shutil, "copytree",
                        lambda *a, **kw: (_ for _ in ()).throw(OSError("full")))
    old, new = _old_folder(tmp_path / "c"), tmp_path / "c" / "live-answer-assist"
    assert migrate_app_dir(status, new_dir=new, old_dir=old) == old  # copy failed


def test_migration_survives_an_unwritable_parent(tmp_path, monkeypatch) -> None:
    old, new = _old_folder(tmp_path), tmp_path / "parent" / "live-answer-assist"

    def no_mkdir(self, *args, **kw):
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "mkdir", no_mkdir)
    lines: list[str] = []
    assert migrate_app_dir(lines.append, new_dir=new, old_dir=old) == old
    assert len(lines) == 1 and "still using" in lines[0]


def test_user_folder_migrates_the_default_folder_when_not_overridden(monkeypatch, capsys,
                                                                     tmp_path) -> None:
    # conftest points APP_DIR / LEGACY_APP_DIR at a temp folder, never the real home.
    old = _old_folder(settings_store.LEGACY_APP_DIR.parent)
    folder = cli.user_folder({ENV_PATH: str(tmp_path / "s.json")})  # knowledge not overridden
    assert folder == settings_store.APP_DIR and folder.is_dir() and not old.exists()
    err = capsys.readouterr().err.splitlines()
    assert len(err) == 1 and err[0].startswith("live-answer-assist: moved your settings folder")


def test_main_reads_settings_from_the_migrated_folder(monkeypatch, tmp_path) -> None:
    _old_folder(settings_store.LEGACY_APP_DIR.parent)
    monkeypatch.delenv(ENV_PATH)
    monkeypatch.delenv(ENV_DIR)
    seen: dict[str, Any] = {}

    def fake_terminal(args, keystore):
        seen["dir"], seen["knowledge"] = args.user_dir, args.user_knowledge_dir
        seen["min_score"] = args.min_score
        return 0

    monkeypatch.setattr(cli, "run_terminal", fake_terminal)
    assert cli.main(["--replay", str(tmp_path / "x.wav")]) == 0
    assert seen["dir"] == settings_store.APP_DIR
    assert seen["knowledge"] == settings_store.APP_DIR / "knowledge"
    assert seen["min_score"] == 9  # "strict" from the migrated settings.json
    assert not settings_store.LEGACY_APP_DIR.exists()


# ---------- Keychain ----------

def _keychain(fake: Any) -> SecurityKeychain:
    return SecurityKeychain(runner=fake, which=lambda name: TOOL, platform="darwin")


def test_keychain_service_names() -> None:
    assert SERVICE == "live-answer-assist" and LEGACY_SERVICE == "dg-link-helper"


def test_old_keychain_entry_is_copied_verified_then_deleted(caplog) -> None:
    fake = FakeSecurity()
    fake.items[(LEGACY_SERVICE, "ANTHROPIC_API_KEY")] = SECRET
    store = _keychain(fake)
    assert store.has("ANTHROPIC_API_KEY")  # seen before any migration
    with caplog.at_level(logging.DEBUG, logger="live_answer_assist"):
        assert store.get("ANTHROPIC_API_KEY") == SECRET
    assert fake.items == {(SERVICE, "ANTHROPIC_API_KEY"): SECRET}
    commands = [c["input"].strip() if c["argv"][1:] == ["-i"] else " ".join(c["argv"][1:])
                for c in fake.calls]
    write = next(i for i, c in enumerate(commands)
                 if c.startswith(f"add-generic-password -s {SERVICE} "))
    verify = next(i for i, c in enumerate(commands)
                  if i > write and c.startswith(f"find-generic-password -s {SERVICE}"))
    delete = next(i for i, c in enumerate(commands) if c.startswith("delete-generic-password"))
    assert write < verify < delete
    assert f"-s {LEGACY_SERVICE}" in commands[delete]
    assert SECRET not in caplog.text and "moved ANTHROPIC_API_KEY" in caplog.text
    # Next read: straight from the new service, nothing left to migrate.
    fake.calls.clear()
    assert store.get("ANTHROPIC_API_KEY") == SECRET and len(fake.calls) == 1


def test_copy_that_reads_back_wrong_is_left_and_the_old_entry_kept(caplog) -> None:
    fake = FakeSecurity()
    fake.items[(LEGACY_SERVICE, "ANTHROPIC_API_KEY")] = SECRET

    def runner(argv: list[str], **kw: Any) -> SimpleNamespace:
        done = fake(argv, **kw)
        if argv[1:] == ["-i"]:  # the write "succeeds" (exit 0) but stores something else
            fake.items[(SERVICE, "ANTHROPIC_API_KEY")] = "sk-garbled"
        return done

    store = _keychain(runner)
    with caplog.at_level(logging.DEBUG, logger="live_answer_assist"):
        assert store.get("ANTHROPIC_API_KEY") == SECRET
    # Old entry kept; the mismatched copy is left in place (the migration never deletes under
    # the new service; the user re-enters the key in Settings).
    assert fake.items == {(LEGACY_SERVICE, "ANTHROPIC_API_KEY"): SECRET,
                          (SERVICE, "ANTHROPIC_API_KEY"): "sk-garbled"}
    assert not any(c["argv"][1] == "delete-generic-password" for c in fake.calls)
    assert SECRET not in caplog.text and "sk-garbled" not in caplog.text
    assert "using the old one" in caplog.text


USER_KEY = "sk-ant-USER-saved-meanwhile-42424242"


def _user_saves_before_migration_write(fake: FakeSecurity, name: str):
    """A runner where the user saves `name` under the new service just before the migration's
    write; a write without -U then finds the entry and exits 45, like `security`."""
    writes: list[str] = []

    def runner(argv: list[str], **kw: Any) -> SimpleNamespace:
        if argv[1:] == ["-i"]:
            writes.append(kw["input"])
            fake.items[(SERVICE, name)] = USER_KEY  # the user's Save lands first
            if "-U" not in kw["input"].split():
                fake.calls.append({"argv": list(argv), **kw})
                return SimpleNamespace(returncode=45, stdout="", stderr="already exists")
        return fake(argv, **kw)

    return runner, writes


def test_migration_never_overwrites_a_key_the_user_saved_meanwhile(caplog) -> None:
    fake = FakeSecurity()
    fake.items[(LEGACY_SERVICE, "ANTHROPIC_API_KEY")] = SECRET
    runner, writes = _user_saves_before_migration_write(fake, "ANTHROPIC_API_KEY")
    with caplog.at_level(logging.DEBUG, logger="live_answer_assist"):
        assert _keychain(runner).get("ANTHROPIC_API_KEY") == USER_KEY
    assert fake.items == {(SERVICE, "ANTHROPIC_API_KEY"): USER_KEY,
                          (LEGACY_SERVICE, "ANTHROPIC_API_KEY"): SECRET}
    assert len(writes) == 1 and "-U" not in writes[0].split()
    assert writes[0].startswith(f"add-generic-password -s {SERVICE} -a ANTHROPIC_API_KEY -X ")
    assert not any(c["argv"][1] == "delete-generic-password" for c in fake.calls)
    assert SECRET not in caplog.text and USER_KEY not in caplog.text
    assert len(caplog.records) == 1 and "ANTHROPIC_API_KEY" in caplog.text


def test_duplicate_with_unreadable_new_entry_returns_the_old_value() -> None:
    fake = FakeSecurity()
    fake.items[(LEGACY_SERVICE, "NOTION_TOKEN")] = SECRET
    runner, _ = _user_saves_before_migration_write(fake, "NOTION_TOKEN")
    seen: list[str] = []

    def flaky(argv: list[str], **kw: Any) -> SimpleNamespace:
        seen.append(argv[1])
        if argv[1] == "find-generic-password" and "-i" in seen:  # read after the write fails
            return SimpleNamespace(returncode=51, stdout="", stderr="")
        return runner(argv, **kw)

    assert _keychain(flaky).get("NOTION_TOKEN") == SECRET
    assert fake.items[(LEGACY_SERVICE, "NOTION_TOKEN")] == SECRET


def test_user_facing_set_still_replaces_with_u() -> None:
    fake = FakeSecurity()
    fake.items[(SERVICE, "ANTHROPIC_API_KEY")] = "sk-old-value"
    _keychain(fake).set("ANTHROPIC_API_KEY", SECRET)
    assert "-U" in fake.calls[0]["input"].split()
    assert fake.items[(SERVICE, "ANTHROPIC_API_KEY")] == SECRET


@pytest.mark.parametrize("legacy", ["sk-has a-space", "x" * 600])
def test_invalid_legacy_value_is_returned_without_writes_or_deletes(caplog, legacy) -> None:
    fake = FakeSecurity()
    fake.items[(LEGACY_SERVICE, "DEEPGRAM_API_KEY")] = legacy
    with caplog.at_level(logging.DEBUG, logger="live_answer_assist"):
        assert _keychain(fake).get("DEEPGRAM_API_KEY") == legacy
    assert fake.items == {(LEGACY_SERVICE, "DEEPGRAM_API_KEY"): legacy}
    assert [c["argv"][1] for c in fake.calls] == ["find-generic-password"] * 2  # no -i, no delete
    assert legacy not in caplog.text and "using the old one" in caplog.text


def test_write_failure_deletes_nothing(caplog) -> None:
    fake = FakeSecurity()
    fake.items[(LEGACY_SERVICE, "ANTHROPIC_API_KEY")] = SECRET

    def runner(argv: list[str], **kw: Any) -> SimpleNamespace:
        if argv[1:] == ["-i"]:
            return SimpleNamespace(returncode=1, stdout=SECRET, stderr=SECRET)
        return fake(argv, **kw)

    with caplog.at_level(logging.DEBUG, logger="live_answer_assist"):
        assert _keychain(runner).get("ANTHROPIC_API_KEY") == SECRET
    assert fake.items == {(LEGACY_SERVICE, "ANTHROPIC_API_KEY"): SECRET}
    assert not any(c["argv"][1] == "delete-generic-password" for c in fake.calls)
    assert SECRET not in caplog.text and "using the old one" in caplog.text


def test_failed_copy_keeps_the_old_entry_and_still_returns_the_key(caplog) -> None:
    fake = FakeSecurity(fail_write=True)  # the copy never reads back
    fake.items[(LEGACY_SERVICE, "DEEPGRAM_API_KEY")] = SECRET
    with caplog.at_level(logging.DEBUG, logger="live_answer_assist"):
        assert _keychain(fake).get("DEEPGRAM_API_KEY") == SECRET
    assert fake.items == {(LEGACY_SERVICE, "DEEPGRAM_API_KEY"): SECRET}
    assert not any(c["argv"][1] == "delete-generic-password" for c in fake.calls)
    assert SECRET not in caplog.text and "using the old one" in caplog.text


def test_failed_delete_of_the_old_entry_keeps_the_new_copy(caplog) -> None:
    fake = FakeSecurity()
    fake.items[(LEGACY_SERVICE, "NOTION_TOKEN")] = SECRET

    def runner(argv: list[str], **kw: Any) -> SimpleNamespace:
        if argv[1] == "delete-generic-password":
            return SimpleNamespace(returncode=51, stdout=SECRET, stderr=SECRET)
        return fake(argv, **kw)

    with caplog.at_level(logging.DEBUG, logger="live_answer_assist"):
        assert _keychain(runner).get("NOTION_TOKEN") == SECRET
    assert fake.items[(SERVICE, "NOTION_TOKEN")] == SECRET
    assert SECRET not in caplog.text and "could not remove the old one" in caplog.text


def test_legacy_read_error_is_a_keychain_error_without_the_value() -> None:
    fake = FakeSecurity()

    def runner(argv: list[str], **kw: Any) -> SimpleNamespace:
        if argv[1] == "find-generic-password" and argv[3] == LEGACY_SERVICE:
            return SimpleNamespace(returncode=51, stdout=SECRET, stderr=SECRET)
        return fake(argv, **kw)

    with pytest.raises(KeychainError) as exc:
        _keychain(runner).get("ANTHROPIC_API_KEY")  # not found under the new service
    assert SECRET not in str(exc.value) and "ANTHROPIC_API_KEY" in str(exc.value)
    assert fake.items == {}


def test_new_entry_wins_and_delete_removes_both_services() -> None:
    fake = FakeSecurity()
    fake.items[(SERVICE, "ANTHROPIC_API_KEY")] = "sk-new"
    fake.items[(LEGACY_SERVICE, "ANTHROPIC_API_KEY")] = "sk-old"
    store = _keychain(fake)
    assert store.get("ANTHROPIC_API_KEY") == "sk-new"
    assert (LEGACY_SERVICE, "ANTHROPIC_API_KEY") in fake.items  # untouched by a read
    store.delete("ANTHROPIC_API_KEY")
    assert fake.items == {}
    assert store.get("ANTHROPIC_API_KEY") is None and not store.has("ANTHROPIC_API_KEY")


def test_tests_never_reach_the_real_security_tool() -> None:
    from live_answer_assist import keychain

    assert keychain._run is not subprocess.run


# ---------- localStorage (web page) ----------

def test_page_uses_new_storage_keys_with_old_ones_as_fallback() -> None:
    js = APP_JS.read_text(encoding="utf-8")
    assert 'const STORE_MODE = "live-answer-assist.mode";' in js
    assert 'const STORE_OPACITY = "live-answer-assist.opacity";' in js
    assert '{ [STORE_MODE]: "dglh.mode", [STORE_OPACITY]: "dglh.opacity" }' in js


def _load_function_js() -> str:
    js = APP_JS.read_text(encoding="utf-8")
    start = js.index("  const STORE_MODE")
    consts = js[start:js.index("  const RECONNECT_MS")]
    body = js[js.index("  function load(key)"):]
    body = body[:body.index("\n  }\n") + 4]
    return consts + body


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_page_load_reads_old_key_then_writes_new_one(tmp_path) -> None:
    script = tmp_path / "check.js"
    script.write_text(
        "const data = new Map([['dglh.mode', 'see-through'], ['dglh.opacity', '40'],\n"
        "  ['live-answer-assist.opacity', '70']]);\n"
        "const localStorage = { getItem: (k) => data.has(k) ? data.get(k) : null,\n"
        "  setItem: (k, v) => data.set(k, String(v)) };\n"
        + _load_function_js()
        + "\nconst out = { mode: load(STORE_MODE), opacity: load(STORE_OPACITY),\n"
        "  other: load('x'), stored: Object.fromEntries(data) };\n"
        "console.log(JSON.stringify(out));\n",
        encoding="utf-8",
    )
    done = subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=30,
                          check=True)
    out = json.loads(done.stdout)
    assert out["mode"] == "see-through"  # from the old key
    assert out["opacity"] == "70"  # the new key wins
    assert out["other"] is None
    assert out["stored"]["live-answer-assist.mode"] == "see-through"  # copied to the new key
    assert out["stored"]["live-answer-assist.opacity"] == "70"
