"""Tester probes for the dg-link-helper -> live-answer-assist rename, end to end through
`cli.main` / `read_key` where the coder's tests stop at the helper. tmp_path and fakes only:
never the real home folder, Keychain or `security` tool; key values are never printed."""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import logging
import os
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from live_answer_assist import cli, settings_store
from live_answer_assist.keychain import (
    LEGACY_SERVICE,
    SERVICE,
    SOURCE_KEYCHAIN,
    SecurityKeychain,
    read_key,
)
from live_answer_assist.knowledge_overlay import ENV_DIR
from live_answer_assist.settings_store import ENV_PATH, migrate_app_dir
from tests.test_keychain_t63 import TOOL, FakeSecurity

REPO = Path(__file__).resolve().parent.parent
PKG = REPO / "live_answer_assist"
SECRET = "sk-ant-TESTER-rename-secret-9876543210"
OLD_SETTINGS, OLD_KNOWLEDGE = "DG_LINK_HELPER_SETTINGS", "DG_LINK_HELPER_KNOWLEDGE"


def _tree_digest(folder: Path) -> dict[str, str]:
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def _write_settings(folder: Path, strictness: str) -> None:
    (folder / "knowledge").mkdir(parents=True, exist_ok=True)
    (folder / "settings.json").write_text(json.dumps({"v": 1, "strictness": strictness}))
    (folder / "knowledge" / "notes.md").write_text(f"{strictness} notes")


def _run_main(monkeypatch, tmp_path) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    def fake_terminal(args, keystore):
        seen.update(dir=args.user_dir, knowledge=args.user_knowledge_dir,
                    min_score=args.min_score)
        return 0

    monkeypatch.setattr(cli, "run_terminal", fake_terminal)
    assert cli.main(["--replay", str(tmp_path / "x.wav")]) == 0
    return seen


# ---------- package / imports ----------

def test_old_package_is_gone() -> None:
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("dg_link_helper")
    assert not (REPO / "dg_link_helper").exists()


def test_no_module_imports_the_old_package_and_import_rule_holds() -> None:
    problems = []
    for path in [*PKG.rglob("*.py"), *(REPO / "scripts").rglob("*.py"),
                 *(REPO / "tests").rglob("*.py")]:
        top = path.relative_to(PKG).parts[0] if PKG in path.parents else ""
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                if name.split(".")[0] == "dg_link_helper":
                    problems.append(f"{path}: {name}")
                if top == "engine" and name.split(".")[:2] in (
                        ["live_answer_assist", x] for x in ("capture", "display", "cli")):
                    problems.append(f"{path}: {name}")
                if (top in ("capture", "display") and name.startswith("live_answer_assist.")
                        and name != "live_answer_assist.events"
                        and not name.startswith(f"live_answer_assist.{top}")):
                    problems.append(f"{path}: {name}")
    assert problems == []


def test_console_script_points_at_the_new_package() -> None:
    text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    assert 'live-answer-assist = "live_answer_assist.cli:main"' in text
    assert "dg-link-helper" not in text and "dg_link_helper" not in text


# ---------- user folder, end to end through main ----------

def test_both_folders_exist_new_wins_and_old_is_byte_for_byte_untouched(monkeypatch,
                                                                         tmp_path) -> None:
    old, new = settings_store.LEGACY_APP_DIR, settings_store.APP_DIR
    _write_settings(old, "strict")  # min_score 9
    _write_settings(new, "balanced")
    before = _tree_digest(old)
    monkeypatch.delenv(ENV_PATH)
    monkeypatch.delenv(ENV_DIR)
    seen = _run_main(monkeypatch, tmp_path)
    assert seen["dir"] == new and seen["knowledge"] == new / "knowledge"
    assert seen["min_score"] == 8  # the new folder's "balanced", not the old "strict"
    assert _tree_digest(old) == before


def test_copy_failure_main_keeps_using_the_old_folder(monkeypatch, tmp_path, capsys) -> None:
    old, new = settings_store.LEGACY_APP_DIR, settings_store.APP_DIR
    _write_settings(old, "strict")
    before = _tree_digest(old)

    def no_rename(self, target):
        raise OSError("denied")

    def no_copy(src, dst, **kw):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "rename", no_rename)
    monkeypatch.setattr(settings_store.shutil, "copytree", no_copy)
    monkeypatch.delenv(ENV_PATH)
    monkeypatch.delenv(ENV_DIR)
    seen = _run_main(monkeypatch, tmp_path)
    assert seen["dir"] == old and seen["knowledge"] == old / "knowledge"
    assert seen["min_score"] == 9  # settings still read from the old folder
    assert not new.exists() and _tree_digest(old) == before
    assert "still using" in capsys.readouterr().err


def test_rename_failure_copy_is_complete_and_main_uses_the_copy(monkeypatch, tmp_path) -> None:
    old, new = settings_store.LEGACY_APP_DIR, settings_store.APP_DIR
    _write_settings(old, "strict")
    before = _tree_digest(old)

    def no_rename(self, target):
        raise OSError("cross-device link")

    monkeypatch.setattr(Path, "rename", no_rename)
    monkeypatch.delenv(ENV_PATH)
    monkeypatch.delenv(ENV_DIR)
    seen = _run_main(monkeypatch, tmp_path)
    assert seen["dir"] == new and seen["min_score"] == 9
    assert _tree_digest(new) == before == _tree_digest(old)


def test_old_file_instead_of_folder_is_ignored(tmp_path) -> None:
    old, new = tmp_path / "dg-link-helper", tmp_path / "live-answer-assist"
    old.write_text("not a folder")
    lines: list[str] = []
    assert migrate_app_dir(lines.append, new_dir=new, old_dir=old) == new
    assert lines == [] and old.read_text() == "not a folder"


# ---------- env vars, end to end through main ----------

def test_old_env_var_only_is_used_with_a_value_free_note(monkeypatch, tmp_path, capsys) -> None:
    secret_dir = tmp_path / "private-SECRETPATH-folder"
    _write_settings(secret_dir, "strict")
    monkeypatch.delenv(ENV_PATH)
    monkeypatch.setenv(OLD_SETTINGS, str(secret_dir / "settings.json"))
    seen = _run_main(monkeypatch, tmp_path)
    assert seen["min_score"] == 9  # read through the old name
    err = capsys.readouterr().err
    assert f"{OLD_SETTINGS} is deprecated (still used for now)" in err
    assert "SECRETPATH" not in err and str(secret_dir) not in err


def test_both_env_vars_set_new_wins(monkeypatch, tmp_path, capsys) -> None:
    old_dir, new_dir = tmp_path / "old-SECRETPATH", tmp_path / "new-SECRETPATH"
    _write_settings(old_dir, "strict")
    _write_settings(new_dir, "balanced")
    monkeypatch.setenv(ENV_PATH, str(new_dir / "settings.json"))
    monkeypatch.setenv(OLD_SETTINGS, str(old_dir / "settings.json"))
    monkeypatch.setenv(ENV_DIR, str(new_dir / "knowledge"))
    monkeypatch.setenv(OLD_KNOWLEDGE, str(old_dir / "knowledge"))
    seen = _run_main(monkeypatch, tmp_path)
    assert seen["min_score"] == 8 and seen["knowledge"] == new_dir / "knowledge"
    assert seen["dir"] is None  # both overridden: no folder migration
    err = capsys.readouterr().err
    assert f"{OLD_SETTINGS} is deprecated; rename it to {ENV_PATH}" in err
    assert f"{OLD_KNOWLEDGE} is deprecated; rename it to {ENV_DIR}" in err
    assert "still used" not in err and "SECRETPATH" not in err


# ---------- Keychain, through read_key ----------

def _keychain(runner: Any) -> SecurityKeychain:
    return SecurityKeychain(runner=runner, which=lambda name: TOOL, platform="darwin")


def test_read_key_migrates_an_old_only_keychain_entry(caplog, capsys) -> None:
    fake = FakeSecurity()
    fake.items[(LEGACY_SERVICE, "DEEPGRAM_API_KEY")] = SECRET
    with caplog.at_level(logging.DEBUG):
        value, source = read_key("DEEPGRAM_API_KEY", {}, _keychain(fake))
    assert value == SECRET and source == SOURCE_KEYCHAIN
    assert fake.items == {(SERVICE, "DEEPGRAM_API_KEY"): SECRET}
    out = capsys.readouterr()
    assert SECRET not in caplog.text + out.out + out.err


def test_read_key_copy_fails_old_entry_kept_and_used(caplog, capsys) -> None:
    fake = FakeSecurity(fail_write=True)
    fake.items[(LEGACY_SERVICE, "ANTHROPIC_API_KEY")] = SECRET
    store = _keychain(fake)
    with caplog.at_level(logging.DEBUG):
        assert read_key("ANTHROPIC_API_KEY", {}, store) == (SECRET, SOURCE_KEYCHAIN)
        # Still works on the next read too (old entry never deleted).
        assert read_key("ANTHROPIC_API_KEY", {}, store) == (SECRET, SOURCE_KEYCHAIN)
    assert fake.items == {(LEGACY_SERVICE, "ANTHROPIC_API_KEY"): SECRET}
    out = capsys.readouterr()
    assert SECRET not in caplog.text + out.out + out.err


def test_env_key_wins_and_old_keychain_entry_is_not_touched() -> None:
    fake = FakeSecurity()
    fake.items[(LEGACY_SERVICE, "ANTHROPIC_API_KEY")] = SECRET
    value, source = read_key("ANTHROPIC_API_KEY", {"ANTHROPIC_API_KEY": "sk-env"},
                             _keychain(fake))
    assert (value, source) == ("sk-env", "env")
    assert fake.calls == [] and (LEGACY_SERVICE, "ANTHROPIC_API_KEY") in fake.items


def test_old_entry_with_unsavable_value_is_still_used_and_kept(caplog) -> None:
    # e.g. a value saved by hand with an inner space: check_value refuses to copy it.
    fake = FakeSecurity()
    fake.items[(LEGACY_SERVICE, "NOTION_TOKEN")] = "secret with space"
    with caplog.at_level(logging.DEBUG):
        assert _keychain(fake).get("NOTION_TOKEN") == "secret with space"
    assert fake.items == {(LEGACY_SERVICE, "NOTION_TOKEN"): "secret with space"}
    assert "secret with space" not in caplog.text


def test_legacy_lookup_skipped_when_disabled() -> None:
    fake = FakeSecurity()
    fake.items[(LEGACY_SERVICE, "NOTION_TOKEN")] = SECRET
    store = SecurityKeychain(legacy_service=None, runner=fake, which=lambda n: TOOL,
                             platform="darwin")
    assert store.get("NOTION_TOKEN") is None and not store.has("NOTION_TOKEN")


def test_conftest_isolates_app_support_folders() -> None:
    real = Path("~/Library/Application Support").expanduser()
    for folder in (settings_store.APP_DIR, settings_store.LEGACY_APP_DIR):
        assert real not in Path(folder).expanduser().parents
    assert shutil is not None  # keep import used


# ---------- follow-up: failed Keychain copies keep the old entry; nothing new is deleted ----------

NAME = "DEEPGRAM_API_KEY"
OTHER = "sk-USER-typed-new-key-5555555555"


class _Scripted(FakeSecurity):
    """FakeSecurity with hooks: `on_write` replaces what `-i` does, `delete_rc` forces a delete
    exit code for one service, `before_verify` runs just before the copy's read-back."""

    def __init__(self, *, write_rc: int = 0, store_as: str | None = None,
                 delete_rc: dict[str, int] | None = None, before_verify: Any = None) -> None:
        super().__init__()
        self.write_rc, self.store_as = write_rc, store_as
        self.delete_rc = delete_rc or {}
        self.before_verify = before_verify
        self._wrote = False

    def __call__(self, argv: list[str], **kw: Any) -> SimpleNamespace:
        args = argv[1:]
        if args == ["-i"]:
            self.calls.append({"argv": list(argv), **kw})
            if self.write_rc == 0:
                value = self.store_as
                if value is None:
                    hexed = kw["input"].split("-X ")[1].split()[0]
                    value = bytes.fromhex(hexed).decode()
                self.items[(SERVICE, NAME)] = value
            self._wrote = True
            return SimpleNamespace(returncode=self.write_rc, stdout="", stderr="")
        if args[0] == "find-generic-password" and self._wrote and self.before_verify:
            hook, self.before_verify = self.before_verify, None
            hook(self)
        if args[0] == "delete-generic-password":
            service = args[args.index("-s") + 1]
            if service in self.delete_rc:
                self.calls.append({"argv": list(argv), **kw})
                return SimpleNamespace(returncode=self.delete_rc[service], stdout="", stderr="")
        return super().__call__(argv, **kw)


def _deleted(fake: FakeSecurity, service: str) -> bool:
    return any(c["argv"][1] == "delete-generic-password" and service in c["argv"]
               for c in fake.calls)


def _no_secret_leak(caplog, capsys, *values: str) -> None:
    out = capsys.readouterr()
    text = caplog.text + out.out + out.err
    for value in values:
        assert value not in text and value.encode().hex() not in text


def test_bad_read_back_through_read_key_keeps_old_and_deletes_nothing(caplog, capsys) -> None:
    fake = _Scripted(store_as="sk-garbled-copy-000000")
    fake.items[(LEGACY_SERVICE, NAME)] = SECRET
    store = _keychain(fake)
    with caplog.at_level(logging.DEBUG):
        assert read_key(NAME, {}, store) == (SECRET, SOURCE_KEYCHAIN)
    # Accepted: the mismatched copy stays (the user re-enters the key in Settings).
    assert fake.items[(SERVICE, NAME)] == "sk-garbled-copy-000000"
    assert fake.items[(LEGACY_SERVICE, NAME)] == SECRET
    assert not _deleted(fake, LEGACY_SERVICE) and not _deleted(fake, SERVICE)
    assert store.has(NAME)
    _no_secret_leak(caplog, capsys, SECRET, "sk-garbled-copy-000000")


# 45 (duplicate item) is the "user saved a key meanwhile" case, see test_rename_migration.py.
@pytest.mark.parametrize("rc", [1, 51, 128])
def test_copy_exit_failure_keeps_old_and_never_deletes_it(caplog, capsys, rc) -> None:
    fake = _Scripted(write_rc=rc)  # write stores the value but reports failure
    fake.items[(LEGACY_SERVICE, NAME)] = SECRET
    with caplog.at_level(logging.DEBUG):
        assert _keychain(fake).get(NAME) == SECRET
    assert fake.items[(LEGACY_SERVICE, NAME)] == SECRET
    assert not _deleted(fake, LEGACY_SERVICE) and not _deleted(fake, SERVICE)
    assert "using the old one" in caplog.text
    _no_secret_leak(caplog, capsys, SECRET)


def test_copy_exit_failure_with_nothing_written_is_harmless(caplog) -> None:
    fake = _Scripted(write_rc=1)
    fake.items[(LEGACY_SERVICE, NAME)] = SECRET

    def runner(argv: list[str], **kw: Any) -> SimpleNamespace:
        if argv[1:] == ["-i"]:
            fake.calls.append({"argv": list(argv), **kw})
            return SimpleNamespace(returncode=1, stdout="", stderr="")
        return fake(argv, **kw)

    with caplog.at_level(logging.DEBUG):
        assert _keychain(runner).get(NAME) == SECRET
    assert fake.items == {(LEGACY_SERVICE, NAME): SECRET}


def test_runner_raising_during_copy_keeps_old(caplog, capsys) -> None:
    fake = FakeSecurity()
    fake.items[(LEGACY_SERVICE, NAME)] = SECRET

    def runner(argv: list[str], **kw: Any) -> SimpleNamespace:
        if argv[1:] == ["-i"]:
            raise subprocess.TimeoutExpired(argv, 5, output=SECRET)
        return fake(argv, **kw)

    with caplog.at_level(logging.DEBUG):
        assert _keychain(runner).get(NAME) == SECRET
    assert fake.items == {(LEGACY_SERVICE, NAME): SECRET}
    _no_secret_leak(caplog, capsys, SECRET)


def test_user_key_set_between_copy_and_verify_is_not_deleted(caplog, capsys) -> None:
    """Race: the user saves a new key (new service) after our write, before our read-back.
    The read-back differs, so the migration fails; it must not delete the user's fresh key."""
    def user_saves(fake: FakeSecurity) -> None:
        fake.items[(SERVICE, NAME)] = OTHER

    fake = _Scripted(before_verify=user_saves)
    fake.items[(LEGACY_SERVICE, NAME)] = SECRET
    store = _keychain(fake)
    with caplog.at_level(logging.DEBUG):
        store.get(NAME)
    _no_secret_leak(caplog, capsys, SECRET, OTHER)
    assert fake.items.get((SERVICE, NAME)) == OTHER, "user's newly saved key was deleted"


# ---------- follow-up: macOS metadata, status errors, stale temp folders ----------

def _old(root: Path) -> Path:
    old = root / "dg-link-helper"
    _write_settings(old, "strict")
    return old


def _fail_path_rename(monkeypatch) -> None:
    def no_rename(self, target):
        raise OSError("denied")

    monkeypatch.setattr(Path, "rename", no_rename)


@pytest.mark.parametrize("names", [[".DS_Store"], [".localized"], ["._settings.json"],
                                   [".DS_Store", ".localized", "._a", "._b"]])
@pytest.mark.parametrize("copy_path", [False, True])
def test_metadata_only_new_folder_is_replaced(tmp_path, monkeypatch, names, copy_path) -> None:
    old, new = _old(tmp_path), tmp_path / "live-answer-assist"
    new.mkdir()
    for name in names:
        (new / name).write_bytes(b"\0meta")
    before = _tree_digest(old)
    if copy_path:
        _fail_path_rename(monkeypatch)
    lines: list[str] = []
    assert migrate_app_dir(lines.append, new_dir=new, old_dir=old) == new
    assert _tree_digest(new) == before  # metadata gone, data complete
    assert len(lines) == 1 and ("copied" if copy_path else "moved") in lines[0]
    assert list(tmp_path.glob(".live-answer-assist-migrate-*")) == []


def test_metadata_only_new_folder_with_unremovable_metadata_keeps_old(tmp_path,
                                                                       monkeypatch) -> None:
    old, new = _old(tmp_path), tmp_path / "live-answer-assist"
    new.mkdir()
    (new / ".DS_Store").write_bytes(b"x")
    before = _tree_digest(old)

    def no_unlink(self, missing_ok=False):
        raise PermissionError("locked")

    monkeypatch.setattr(Path, "unlink", no_unlink)
    lines: list[str] = []
    result = migrate_app_dir(lines.append, new_dir=new, old_dir=old)
    assert result == old and _tree_digest(old) == before
    assert (new / ".DS_Store").exists() and "still using" in lines[-1]
    assert list(tmp_path.glob(".live-answer-assist-migrate-*")) == []


@pytest.mark.parametrize("name", [".DS_Store", ".localized", "._stuff"])
def test_metadata_named_folder_counts_as_data(tmp_path, name) -> None:
    old, new = _old(tmp_path), tmp_path / "live-answer-assist"
    (new / name).mkdir(parents=True)
    before = _tree_digest(old)
    lines: list[str] = []
    assert migrate_app_dir(lines.append, new_dir=new, old_dir=old) == new
    assert (new / name).is_dir() and _tree_digest(old) == before and lines == []


def test_metadata_named_symlink_to_folder_counts_as_data(tmp_path) -> None:
    old, new = _old(tmp_path), tmp_path / "live-answer-assist"
    new.mkdir()
    target = tmp_path / "elsewhere"
    target.mkdir()
    (new / "._link").symlink_to(target, target_is_directory=True)
    assert migrate_app_dir(lambda line: None, new_dir=new, old_dir=old) == new
    assert (new / "._link").is_symlink() and target.is_dir()


def test_metadata_symlink_cleanup_never_touches_its_target(tmp_path, monkeypatch) -> None:
    old, new = _old(tmp_path), tmp_path / "live-answer-assist"
    new.mkdir()
    target = tmp_path / "precious.txt"
    target.write_text("keep me")
    (new / ".DS_Store").symlink_to(target)
    assert migrate_app_dir(lambda line: None, new_dir=new, old_dir=old) == new
    assert target.read_text() == "keep me" and (new / "settings.json").exists()


@pytest.mark.parametrize("error", [OSError(5, "EIO"), BrokenPipeError(), ValueError("closed")])
def test_status_error_on_copy_failure_still_returns_old(tmp_path, monkeypatch, error) -> None:
    def status(line: str) -> None:
        raise error

    old, new = _old(tmp_path), tmp_path / "live-answer-assist"
    _fail_path_rename(monkeypatch)
    monkeypatch.setattr(settings_store.shutil, "copytree",
                        lambda *a, **kw: (_ for _ in ()).throw(OSError("full")))
    assert migrate_app_dir(status, new_dir=new, old_dir=old) == old
    assert not new.exists()


def test_status_oserror_after_rename_does_not_report_old_folder(tmp_path) -> None:
    # An OSError from status (e.g. EIO on stderr) after a successful move must not make the
    # outer handler return the old (now moved-away) folder.
    calls: list[str] = []

    def status(line: str) -> None:
        calls.append(line)
        raise OSError(5, "EIO")

    old, new = _old(tmp_path), tmp_path / "live-answer-assist"
    assert migrate_app_dir(status, new_dir=new, old_dir=old) == new
    assert not old.exists() and len(calls) == 1


def _age(path: Path, seconds: float) -> None:
    t = time.time() - seconds
    os.utime(path, (t, t), follow_symlinks=False)


def test_copy_never_removes_sibling_folders_or_leftover_temps(tmp_path, monkeypatch) -> None:
    """Stale-temp cleanup was dropped (README tells users to delete leftovers by hand), so the
    copy path must leave every sibling alone: old leftovers, look-alikes, symlinks, files."""
    old, new = _old(tmp_path), tmp_path / "live-answer-assist"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "f").write_text("keep")
    dirs = [tmp_path / name for name in (
        ".live-answer-assist-migrate-stale", ".live-answer-assist-migrate-",
        ".live-answer-assist-migrate", ".live-answer-assist-migrated-data",
        "live-answer-assist-migrate-x")]
    for path in dirs:
        (path / "sub").mkdir(parents=True)
        _age(path, 5 * 3600)
    leftover_file = tmp_path / ".live-answer-assist-migrate-file"
    leftover_file.write_text("x")
    links = [tmp_path / ".live-answer-assist-migrate-linkdir",
             tmp_path / ".live-answer-assist-migrate-broken"]
    links[0].symlink_to(outside, target_is_directory=True)
    links[1].symlink_to(tmp_path / "nowhere")
    for path in (leftover_file, *links):
        _age(path, 5 * 3600)
    before = sorted(p.name for p in tmp_path.iterdir())

    _fail_path_rename(monkeypatch)
    assert migrate_app_dir(lambda line: None, new_dir=new, old_dir=old) == new
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([*before, new.name])
    for path in dirs:
        assert (path / "sub").is_dir(), path.name
    assert leftover_file.read_text() == "x" and all(link.is_symlink() for link in links)
    assert (outside / "f").read_text() == "keep"


def test_failed_copy_removes_only_its_own_temp(tmp_path, monkeypatch) -> None:
    old, new = _old(tmp_path), tmp_path / "live-answer-assist"
    leftover = tmp_path / ".live-answer-assist-migrate-earlier"
    leftover.mkdir()
    real_copytree = shutil.copytree
    depth = [0]

    def half_copy(*a, **kw):  # copytree recurses through the patched name
        depth[0] += 1
        try:
            real_copytree(*a, **kw)
        finally:
            depth[0] -= 1
        if depth[0] == 0:
            raise shutil.Error([("a", "b", "disk full")])

    monkeypatch.setattr(settings_store.shutil, "copytree", half_copy)
    _fail_path_rename(monkeypatch)
    lines: list[str] = []
    assert migrate_app_dir(lines.append, new_dir=new, old_dir=old) == old
    assert [p.name for p in tmp_path.glob(".live-answer-assist-migrate-*")] == [leftover.name]
    assert not new.exists() and "still using" in lines[-1]
