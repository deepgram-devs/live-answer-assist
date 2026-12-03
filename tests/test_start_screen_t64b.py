"""T64b: start-screen follow-ups. Notes stamp from the files inside, brief re-read per Start,
per-key Keychain ordering, Home view state assigned on the loop thread, changed sources.csv /
faq.json reload, nested run_app shutdown, no per-Start semantic rebuild without fastembed.

No network, no pywebview, no real Keychain: the T64 fakes (tests.test_cli, tests.test_start_screen_t64)."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from live_answer_assist import cli
from live_answer_assist.call_control import FAILED, FINISHED
from live_answer_assist.display.web.server import EventServer, WebDisplay
from live_answer_assist.engine.semantic import SemanticSearch
from live_answer_assist.settings_store import SettingsStore
from tests.fakes import FakeKeychain
from tests.test_cli import (  # noqa: F401  (fixtures)
    DIAR,
    FakeStt,
    _replay_args,
    _restore_logging,
    fakes,
    keys,
)
from tests.test_packages import faq_doc, write_package
from tests.test_start_screen_t64 import (
    FakeDisplay,
    _count_docs_loads,
    _one_call,
    _ui_calls,
)
from tests.test_web_display import _wait_for

REPO = Path(__file__).resolve().parent.parent
SUPPORT = "https://developers.deepgram.com/support"


def _touch(path: Path, text: str, bump_s: int = 10) -> None:
    """Write `text` and move the mtime forward (coarse file systems)."""
    path.write_text(text, encoding="utf-8")
    later = time.time() + bump_s
    os.utime(path, (later, later))


# ---------- 1. notes stamp ----------


def test_notes_stamp_changes_when_a_note_is_edited_in_place(tmp_path: Path) -> None:
    notes = tmp_path / "notes"
    (notes / "sub").mkdir(parents=True)
    note = notes / "sub" / "a.md"
    _touch(note, "# A\nfirst", bump_s=0)
    dir_stat = os.stat(notes / "sub")
    first = cli._notes_stamp(notes)
    _touch(note, "# A\nsecond, longer")
    assert os.stat(notes / "sub").st_mtime_ns == dir_stat.st_mtime_ns  # the folder alone: same
    edited = cli._notes_stamp(notes)
    assert edited != first and edited[0] == 1
    (notes / "b.md").write_text("# B", encoding="utf-8")
    added = cli._notes_stamp(notes)
    assert added[0] == 2 and added != edited
    os.rename(notes / "b.md", notes / "c.md")
    assert cli._notes_stamp(notes)[3] != added[3]  # renamed: same sizes, other name
    (notes / "c.md").unlink()
    assert cli._notes_stamp(notes)[0] == 1


def test_notes_stamp_ignores_what_the_loader_skips(tmp_path: Path) -> None:
    notes = tmp_path / "notes"
    (notes / ".hidden").mkdir(parents=True)
    (notes / "a.md").write_text("# A", encoding="utf-8")
    first = cli._notes_stamp(notes)
    _touch(notes / ".hidden" / "x.md", "# hidden")
    _touch(notes / ".dot.md", "# hidden")
    _touch(notes / "readme.txt", "not a note")
    (notes / "link.md").symlink_to(notes / "a.md")
    assert cli._notes_stamp(notes) == first
    assert cli._notes_stamp(tmp_path / "missing") is None and cli._notes_stamp(None) is None


def test_notes_stamp_is_bounded_by_the_max_files_cap(tmp_path: Path) -> None:
    for i in range(5):
        (tmp_path / f"n{i}.md").write_text("# N", encoding="utf-8")
    first = cli._notes_stamp(tmp_path, max_files=3)
    assert first[0] == 3
    _touch(tmp_path / "n4.md", "# beyond the cap, never loaded")
    assert cli._notes_stamp(tmp_path, max_files=3) == first


def test_edited_note_reloads_knowledge_at_the_next_start(fakes, monkeypatch, tmp_path) -> None:
    loads = _count_docs_loads(monkeypatch)
    notes = tmp_path / "notes"
    notes.mkdir()
    note = notes / "a.md"
    _touch(note, "# Setup\nUse the widget.", bump_s=0)
    calls, _ = _ui_calls(fakes, "--notes-dir", str(notes))

    async def main() -> None:
        await _one_call(calls)
        await _one_call(calls)
        assert len(loads) == 1  # unchanged: reused
        _touch(note, "# Setup\nUse the widget v2, edited in place.")
        assert calls.info()["knowledge"] == "loaded at Start"
        await _one_call(calls)
        assert calls.controller.last == FINISHED, calls.controller.error
        await calls.close()

    asyncio.run(main())
    assert len(loads) == 2


# ---------- 2. pre-call brief per Start ----------


def _brief_recorder(monkeypatch) -> list[str]:
    seen: list[str] = []

    async def fake_run(args, keys, display, **kw):
        seen.append(getattr(args, "brief_notes", ""))

    monkeypatch.setattr(cli, "run", fake_run)
    return seen


def _brief_calls(fakes: dict[str, Any], *argv: str) -> Any:
    parser = cli.build_parser()
    base = parser.parse_args(_replay_args(fakes, "--ui", "browser", *argv))
    base.brief_notes, base.brief_edits = cli.load_brief_counted(base)  # as main() does
    calls = cli.UiCalls(base, environ=cli.os.environ,
                        store=SettingsStore(environ=cli.os.environ), keystore=FakeKeychain())
    calls.display = FakeDisplay()
    return calls


def test_brief_file_is_read_again_at_every_start(fakes, monkeypatch, tmp_path) -> None:
    seen = _brief_recorder(monkeypatch)
    brief = tmp_path / "brief.txt"
    brief.write_text("Customer A: contact center\n", encoding="utf-8")
    calls = _brief_calls(fakes, "--brief", str(brief))
    assert calls.info()["brief"] == "brief.txt, read again at each Start"

    async def main() -> None:
        await _one_call(calls)
        brief.write_text("Customer B: medical scribe\n", encoding="utf-8")
        await _one_call(calls)
        brief.unlink()
        await _one_call(calls)
        assert calls.controller.last == FAILED
        assert "brief file not found" in calls.controller.error
        await calls.close()

    asyncio.run(main())
    assert len(seen) == 2
    assert "Customer A" in seen[0] and "Customer B" not in seen[0]
    assert "Customer B" in seen[1] and "Customer A" not in seen[1]


def test_brief_text_is_shown_as_from_launch(fakes, monkeypatch) -> None:
    seen = _brief_recorder(monkeypatch)
    calls = _brief_calls(fakes, "--brief-text", "Customer A: contact center")
    assert calls.info()["brief"].startswith("brief from launch")

    async def main() -> None:
        await _one_call(calls)
        await _one_call(calls)
        await calls.close()

    asyncio.run(main())
    assert len(seen) == 2 and seen[0] == seen[1] and "Customer A" in seen[0]


def test_no_brief_has_no_brief_line(fakes) -> None:
    calls, _ = _ui_calls(fakes)
    assert calls.info()["brief"] == ""


def test_info_never_reads_the_brief_file(fakes, tmp_path) -> None:
    brief = tmp_path / "brief.txt"
    brief.write_text("Customer A\n", encoding="utf-8")
    calls = _brief_calls(fakes, "--brief", str(brief))
    brief.unlink()  # a missing brief fails the Start, not the start screen's status
    info = calls.info()
    assert "error" not in info and info["package"]


# ---------- 3. Keychain changes serialized per key name ----------


class SlowKeys:
    """A keys backend whose set is slower than clear (both run in worker threads)."""

    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.order: list[tuple[str, str]] = []
        self.lock = threading.Lock()

    def snapshot(self) -> dict[str, Any]:
        return {"keys": [{"name": n, "set": True} for n in sorted(self.values)]}

    def refresh(self) -> None:
        pass

    def set(self, name: str, value: str) -> None:
        time.sleep(0.3)
        with self.lock:
            self.values[name] = value
            self.order.append(("set", name))

    def clear(self, name: str) -> None:
        with self.lock:
            self.values.pop(name, None)
            self.order.append(("clear", name))


def test_save_then_clear_of_the_same_key_finish_in_order() -> None:
    keys = SlowKeys()
    server = EventServer(keys=keys)

    async def main() -> None:
        queue: asyncio.Queue[str] = asyncio.Queue()
        server._clients.add(queue)  # type: ignore[attr-defined]
        await server._on_message(json.dumps(
            {"type": "key_set", "name": "NOTION_TOKEN", "value": "ntn-x"}), queue)
        await server._on_message(json.dumps({"type": "key_clear", "name": "NOTION_TOKEN"}),
                                 queue)
        while server._key_tasks:  # type: ignore[attr-defined]
            await asyncio.gather(*server._key_tasks)  # type: ignore[attr-defined]

    asyncio.run(main())
    assert keys.order == [("set", "NOTION_TOKEN"), ("clear", "NOTION_TOKEN")]
    assert "NOTION_TOKEN" not in keys.values  # Clear was last: the key stays cleared
    assert server._key_locks == {} and server._key_lock_users == {}  # type: ignore[attr-defined]


def test_changes_to_different_keys_are_not_serialized() -> None:
    keys = SlowKeys()
    server = EventServer(keys=keys)

    async def main() -> None:
        queue: asyncio.Queue[str] = asyncio.Queue()
        await server._on_message(json.dumps(
            {"type": "key_set", "name": "NOTION_TOKEN", "value": "ntn-x"}), queue)
        await server._on_message(json.dumps(
            {"type": "key_clear", "name": "DEEPGRAM_API_KEY"}), queue)
        while server._key_tasks:  # type: ignore[attr-defined]
            await asyncio.gather(*server._key_tasks)  # type: ignore[attr-defined]

    asyncio.run(main())
    assert keys.order == [("clear", "DEEPGRAM_API_KEY"), ("set", "NOTION_TOKEN")]


# ---------- 4. Home view state assigned on the loop thread ----------


class ThreadRecorder:
    """Stands in for the SettingsService: records which thread assigns each attribute."""

    def __init__(self) -> None:
        object.__setattr__(self, "assigned", [])

    def __setattr__(self, name: str, value: Any) -> None:
        self.assigned.append((name, threading.get_ident()))
        object.__setattr__(self, name, value)


def test_info_and_resolve_assign_nothing_in_the_worker_thread(fakes) -> None:
    calls, _ = _ui_calls(fakes)
    recorder = ThreadRecorder()
    calls.settings = recorder  # type: ignore[assignment]
    info = calls.info()  # as the worker thread runs it
    args, overridden, defaults = calls.resolve()
    assert recorder.assigned == []
    assert cli.SETTINGS_VIEW_KEY in info and isinstance(defaults, dict)

    async def main() -> None:
        loop_thread = threading.get_ident()
        calls.controller.refresh()
        await _wait_for(lambda: calls.controller.info.get("package") is not None)
        assert cli.SETTINGS_VIEW_KEY not in calls.controller.info  # never sent to the page
        assert {"overridden", "defaults"} <= {n for n, _ in recorder.assigned}
        await _one_call(calls)
        assert calls.controller.last == FINISHED, calls.controller.error
        assert all(ident == loop_thread for _, ident in recorder.assigned)
        assert recorder.defaults == defaults  # type: ignore[attr-defined]
        await calls.close()

    asyncio.run(main())


# ---------- 6. changed sources.csv / faq.json reload at the next Start ----------


def test_changed_sources_csv_reloads_knowledge_and_allowlist(fakes, monkeypatch,
                                                             tmp_path) -> None:
    loads = _count_docs_loads(monkeypatch)
    sources = tmp_path / "sources.csv"
    text = (REPO / "sources.csv").read_text(encoding="utf-8")
    _touch(sources, text, bump_s=0)
    calls, _ = _ui_calls(fakes, "--sources", str(sources))

    async def main() -> None:
        await _one_call(calls)
        first = calls.knowledge.current
        assert first.allowlist.is_allowed(SUPPORT)
        await _one_call(calls)
        assert calls.knowledge.current is first and len(loads) == 1
        kept = "".join(line for line in text.splitlines(keepends=True)
                       if not line.startswith(SUPPORT + ","))
        assert DIAR in kept and kept != text
        _touch(sources, kept)
        await _one_call(calls)
        assert calls.controller.last == FINISHED, calls.controller.error
        assert calls.knowledge.current is not first
        assert not calls.knowledge.current.allowlist.is_allowed(SUPPORT)  # new allowlist
        assert calls.knowledge.current.allowlist.is_allowed(DIAR)
        await calls.close()

    asyncio.run(main())
    assert len(loads) == 2


def test_changed_faq_json_reloads_knowledge(fakes, monkeypatch, tmp_path) -> None:
    loads = _count_docs_loads(monkeypatch)
    root = tmp_path / "packages"
    folder = write_package(root, "kb", faq_data=faq_doc())
    monkeypatch.setattr(cli, "default_packages_dir", lambda: root)
    calls, _ = _ui_calls(fakes, "--package", "kb")
    faq_file = folder / "data" / "faq.json"

    async def main() -> None:
        await _one_call(calls)
        await _one_call(calls)
        assert len(loads) == 1
        assert calls.knowledge.current.faq_version == "2026-11-14-abcd1234"
        _touch(faq_file, json.dumps(faq_doc(version="2026-11-20-ffff0000")))
        await _one_call(calls)
        assert calls.controller.last == FINISHED, calls.controller.error
        assert calls.knowledge.current.faq_version == "2026-11-20-ffff0000"
        await calls.close()

    asyncio.run(main())
    assert len(loads) == 2


# ---------- 7. run_app shutdown ----------


def test_run_app_closes_the_server_even_if_calls_close_is_cancelled(fakes) -> None:
    calls, _ = _ui_calls(fakes)
    server = EventServer(calls=calls.controller)
    calls.display = WebDisplay(server)
    real_close = calls.close

    async def cancelled_close() -> None:
        await real_close()
        raise asyncio.CancelledError  # a second cancel arriving while the call stops

    calls.close = cancelled_close  # type: ignore[method-assign]

    async def main() -> None:
        task = asyncio.create_task(cli.run_app(calls, open_page=lambda url: None))
        await _wait_for(lambda: calls.controller.info.get("package") is not None)
        assert server.sockets
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())
    assert server.sockets == ()  # closed


# ---------- 8. no semantic rebuild per Start when fastembed is missing ----------


def _real_find_spec():
    return cli.importlib.util.find_spec


def test_missing_fastembed_status_once_not_per_start(fakes, monkeypatch) -> None:
    real = _real_find_spec()
    monkeypatch.setattr(cli.importlib.util, "find_spec",
                        lambda name, *a: None if name == "fastembed" else real(name, *a))
    calls, _ = _ui_calls(fakes, "--semantic")

    async def main() -> None:
        for _ in range(3):
            await _one_call(calls)
            assert calls.controller.last == FINISHED, calls.controller.error
        assert calls.knowledge.current.semantic_missing
        await calls.close()

    asyncio.run(main())
    lines = [m for m, _ in calls.display.statuses if m.startswith("semantic search off")]
    assert len(lines) == 1


def test_fastembed_import_error_at_load_is_not_rebuilt(fakes, monkeypatch) -> None:
    made: list[SemanticSearch] = []

    def broken() -> Any:
        raise ImportError("No module named 'fastembed'")

    def make(args, status):
        made.append(SemanticSearch(broken))
        return made[-1]

    monkeypatch.setattr(cli, "make_semantic", make)
    calls, _ = _ui_calls(fakes, "--semantic")

    async def let_the_load_fail() -> None:
        await asyncio.sleep(0.2)

    FakeStt.action = let_the_load_fail

    async def main() -> None:
        for _ in range(3):
            await _one_call(calls)
            assert calls.controller.last == FINISHED, calls.controller.error
        assert calls.knowledge.current.semantic is None
        assert calls.knowledge.current.semantic_missing
        await calls.close()

    asyncio.run(main())
    assert len(made) == 1 and made[0].error.startswith(cli.FASTEMBED_MISSING_ERROR)
    lines = [m for m, _ in calls.display.statuses if m.startswith("semantic search off")]
    assert len(lines) == 1


def test_other_semantic_errors_are_still_rebuilt(fakes, monkeypatch) -> None:
    made: list[SemanticSearch] = []

    def broken() -> Any:
        raise RuntimeError("model download failed")

    def make(args, status):
        made.append(SemanticSearch(broken))
        return made[-1]

    monkeypatch.setattr(cli, "make_semantic", make)
    calls, _ = _ui_calls(fakes, "--semantic")

    async def let_the_load_fail() -> None:
        await asyncio.sleep(0.2)

    FakeStt.action = let_the_load_fail

    async def main() -> None:
        await _one_call(calls)
        await _one_call(calls)
        assert not calls.knowledge.current.semantic_missing
        await calls.close()

    asyncio.run(main())
    assert len(made) == 2
