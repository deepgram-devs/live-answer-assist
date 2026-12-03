"""Tester probes for the dg-link-helper -> live-answer-assist rename, end to end through
`cli.main` / `read_key` where the coder's tests stop at the helper. tmp_path and fakes only:
never the real home folder, Keychain or `security` tool; key values are never printed."""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import logging
import shutil
from pathlib import Path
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
