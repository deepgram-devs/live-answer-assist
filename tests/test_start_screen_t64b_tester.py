"""T64b tester probes: a brief that turns invalid at a later Start fails only that Start; the
notes stamp stays cheap on a big notes folder; per-key-name Keychain locks are dropped again
whatever names the page sends (no unbounded growth).

No network, no pywebview, no real Keychain."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from live_answer_assist import cli
from live_answer_assist.call_control import FAILED, FINISHED
from live_answer_assist.display.web.server import EventServer
from live_answer_assist.keychain import KEY_NAMES, KeysService
from tests.fakes import FakeKeychain
from tests.test_cli import (  # noqa: F401  (fixtures)
    _restore_logging,
    fakes,
    keys,
)
from tests.test_start_screen_t64 import _one_call
from tests.test_start_screen_t64b import _brief_calls, _brief_recorder


# ---------- brief invalid at a later Start ----------


def _bad_briefs(path: Path) -> list[tuple[str, Any]]:
    many = "".join(f"line {i}\n" for i in range(cli.BRIEF_MAX_LINES + 5))
    return [
        ("not UTF-8", lambda: path.write_bytes(b"\xff\xfe\xfa bad")),
        ("binary data", lambda: path.write_bytes(b"Customer\x00X\n")),
        ("lines (max", lambda: path.write_text(many, encoding="utf-8")),
        ("is empty", lambda: path.write_text("   \n\n", encoding="utf-8")),
        ("not found", lambda: path.unlink()),
    ]


def test_invalid_brief_fails_only_that_start_and_next_valid_start_works(
    fakes, monkeypatch, tmp_path
) -> None:
    seen = _brief_recorder(monkeypatch)
    brief = tmp_path / "brief.txt"
    brief.write_text("Customer A: contact center\n", encoding="utf-8")
    calls = _brief_calls(fakes, "--brief", str(brief))
    expected_errors: list[str] = []

    async def main() -> None:
        await _one_call(calls)
        assert calls.controller.last == FINISHED, calls.controller.error
        for n, (needle, spoil) in enumerate(_bad_briefs(brief)):
            spoil()
            await _one_call(calls)
            assert calls.controller.last == FAILED, needle
            assert needle in calls.controller.error, calls.controller.error
            assert "error" not in calls.info()  # the start screen itself stays usable
            expected_errors.append(needle)
            brief.write_text(f"Customer V{n}: valid again\n", encoding="utf-8")
            await _one_call(calls)
            assert calls.controller.last == FINISHED, calls.controller.error
            assert not calls.controller.error
        await calls.close()

    asyncio.run(main())
    # Only the valid Starts ran a call, each with its own brief (never a stale one).
    assert len(seen) == 1 + len(expected_errors)
    assert "Customer A" in seen[0]
    for n, text in enumerate(seen[1:]):
        assert f"Customer V{n}" in text and "Customer A" not in text


# ---------- notes stamp cost ----------


def test_notes_stamp_on_500_files_is_cheap(tmp_path: Path) -> None:
    notes = tmp_path / "notes"
    for d in range(10):
        sub = notes / f"topic{d}"
        sub.mkdir(parents=True)
        for i in range(50):
            (sub / f"note{i}.md").write_text(f"# Note {d}-{i}\n" + "text " * 200,
                                             encoding="utf-8")
    cli._notes_stamp(notes)  # warm the OS file cache
    runs = []
    for _ in range(5):
        t0 = time.perf_counter()
        stamp = cli._notes_stamp(notes, max_files=1000)
        runs.append(time.perf_counter() - t0)
    assert stamp is not None and stamp[0] == 500
    best = min(runs)
    # Measured ~5-10 ms locally; generous bound so a loaded CI box doesn't flake.
    assert best < 0.25, f"notes stamp took {best * 1000:.1f} ms for 500 files"


# ---------- per-key-name lock cleanup ----------


ODD_NAMES: list[Any] = [
    "", " ", "DEEPGRAM_API_KEY ", "deepgram_api_key", "x" * 10_000, "‮\u0000name",
    "🙂", None, 0, 1.5, True, [], ["DEEPGRAM_API_KEY"], {"a": 1}, "__proto__", "constructor",
]


def _server(keychain: FakeKeychain) -> EventServer:
    return EventServer(keys=KeysService(keychain, {}))


async def _drain(server: EventServer) -> None:
    while server._key_tasks:  # type: ignore[attr-defined]
        await asyncio.gather(*server._key_tasks, return_exceptions=True)  # type: ignore[attr-defined]


def _assert_no_locks(server: EventServer) -> None:
    assert server._key_locks == {}  # type: ignore[attr-defined]
    assert server._key_lock_users == {}  # type: ignore[attr-defined]


def test_key_locks_dropped_after_many_distinct_and_odd_names() -> None:
    keychain = FakeKeychain()
    server = _server(keychain)
    peak: list[int] = []

    async def main() -> None:
        queue: asyncio.Queue[str] = asyncio.Queue()
        server._clients.add(queue)  # type: ignore[attr-defined]
        names: list[Any] = [f"KEY_{i}" for i in range(500)] + ODD_NAMES + list(KEY_NAMES)
        for name in names:
            for kind in ("key_set", "key_clear"):
                msg = {"type": kind, "name": name}
                if kind == "key_set":
                    msg["value"] = "abc123"
                await server._on_message(json.dumps(msg), queue)
        peak.append(len(server._key_locks))  # type: ignore[attr-defined]
        await _drain(server)
        _assert_no_locks(server)
        # A second wave after cleanup still works and is cleaned up again.
        for name in KEY_NAMES:
            await server._on_message(json.dumps(
                {"type": "key_set", "name": name, "value": "abc123"}), queue)
        await _drain(server)
        _assert_no_locks(server)

    asyncio.run(main())
    # Unknown names never reach the Keychain; known ones end as set by the last wave.
    assert {name for _, name in keychain.calls if _ in ("set", "delete")} <= set(KEY_NAMES)
    assert set(keychain.values) == set(KEY_NAMES)
    assert peak and peak[0] <= 500 + len(ODD_NAMES) + len(KEY_NAMES)


def test_key_locks_dropped_when_the_keychain_fails() -> None:
    server = _server(FakeKeychain(fail=True))

    async def main() -> None:
        queue: asyncio.Queue[str] = asyncio.Queue()
        for _ in range(20):
            await server._on_message(json.dumps(
                {"type": "key_set", "name": KEY_NAMES[0], "value": "abc123"}), queue)
            await server._on_message(json.dumps(
                {"type": "key_clear", "name": KEY_NAMES[0]}), queue)
        await _drain(server)
        _assert_no_locks(server)

    asyncio.run(main())


class _BlockingStore(FakeKeychain):
    """set blocks until released, so tasks pile up waiting on one key's lock."""

    def __init__(self) -> None:
        super().__init__()
        import threading

        self.release = threading.Event()

    def set(self, name: str, value: str) -> None:
        self.release.wait(5)
        super().set(name, value)


def test_key_locks_dropped_when_waiting_tasks_are_cancelled() -> None:
    store = _BlockingStore()
    server = _server(store)

    async def main() -> None:
        queue: asyncio.Queue[str] = asyncio.Queue()
        for _ in range(10):
            await server._on_message(json.dumps(
                {"type": "key_set", "name": KEY_NAMES[0], "value": "abc123"}), queue)
        await asyncio.sleep(0.05)
        assert len(server._key_locks) == 1  # type: ignore[attr-defined]
        assert server._key_lock_users[KEY_NAMES[0]] == 10  # type: ignore[attr-defined]
        for task in list(server._key_tasks):  # type: ignore[attr-defined]
            task.cancel()
        store.release.set()  # let the thread already running finish
        await _drain(server)
        _assert_no_locks(server)

    asyncio.run(main())
