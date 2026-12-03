"""T69 probes (tester): the docs check at app launch never blocks Start or the first card, a
check finishing during a running call leaves that call alone, closing the app during the check
exits cleanly, and --refresh-sources skips the launch check. The terminal UI's check (--replay:
only when the cache is 7 days old, T69b) never delays cards.

No network: fake refresh / fake STT / fake LLM, no pywebview."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

import pytest

from live_answer_assist import cli
from live_answer_assist.call_control import FINISHED
from live_answer_assist.engine.docs_index import DocsIndex
from live_answer_assist.events import CardEvent
from tests.test_cli import (  # noqa: F401  (fixtures)
    FakeStt,
    _restore_logging,
    fakes,
    keys,
)
from tests.test_docs_launch_check import _gated_refresh, _launch, _quit, _web_calls
from tests.test_start_screen_t64 import _count_docs_loads, _one_call, _ui_calls
from tests.test_web_display import _wait_for


def _hanging_refresh(monkeypatch) -> dict[str, Any]:
    """`cli.refresh_docs` replaced by a check that never ends on its own (a very slow fetch)."""
    state: dict[str, Any] = {"calls": [], "cancelled": 0}

    async def hanging(sources, **kw):
        state["calls"].append(kw)
        kw["status"]("checking the docs for changed pages in background…")
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            state["cancelled"] += 1
            raise

    monkeypatch.setattr(cli, "refresh_docs", hanging)
    return state


def test_slow_launch_check_never_delays_start_or_the_first_card(
        fakes, monkeypatch, allow_auto_refresh) -> None:
    state = _hanging_refresh(monkeypatch)
    calls = _web_calls(fakes)
    timing: dict[str, float] = {}

    async def main() -> None:
        app = await _launch(calls)
        await _wait_for(lambda: bool(state["calls"]))
        assert calls.knowledge.docs.running == "launch"
        began = time.monotonic()
        await _one_call(calls)
        timing["call"] = time.monotonic() - began
        assert calls.controller.last == FINISHED, calls.controller.error
        assert calls.knowledge.docs.running == "launch"  # still checking after the call
        await _quit(app)

    asyncio.run(main())
    assert timing["call"] < 3.0, timing
    assert len(state["calls"]) == 1  # Start didn't start a second check
    assert state["cancelled"] == 1  # closing the app stopped the check
    assert calls.knowledge.docs.task is None and calls.knowledge.docs.running == ""


def test_window_close_during_launch_check_leaves_no_tasks_or_threads(
        fakes, monkeypatch, allow_auto_refresh) -> None:
    state = _hanging_refresh(monkeypatch)
    calls = _web_calls(fakes)
    threads_before = {t.ident for t in threading.enumerate()}
    leftover: list[Any] = []

    async def main() -> None:
        app = await _launch(calls)
        await _wait_for(lambda: bool(state["calls"]))
        task = calls.knowledge.docs.task
        assert task is not None and not task.done()
        await _quit(app)
        assert task.done()
        await asyncio.sleep(0)
        leftover.extend(t for t in asyncio.all_tasks() if t is not asyncio.current_task())

    asyncio.run(main())
    assert leftover == []
    assert state["cancelled"] == 1
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        new = [t for t in threading.enumerate()
               if t.ident not in threads_before and t.is_alive() and not t.daemon]
        if not new:
            break
        time.sleep(0.05)
    assert new == [], [t.name for t in new]


def test_launch_check_is_skipped_with_refresh_sources(
        fakes, monkeypatch, allow_auto_refresh) -> None:
    state = _gated_refresh(monkeypatch)
    calls = _web_calls(fakes, "--refresh-sources")

    async def main() -> None:
        app = await _launch(calls)
        await _wait_for(lambda: calls.knowledge.docs.running == "")
        await asyncio.sleep(0.05)
        await _quit(app)

    asyncio.run(main())
    assert state["calls"] == []
    assert calls.knowledge.docs.error == ""  # skipping isn't a failure


def test_check_finishing_during_a_running_call_leaves_that_call_alone(
        fakes, monkeypatch, allow_auto_refresh) -> None:
    """Launch check started before any knowledge was loaded; Start during it; the check
    finishes with changed pages while the call is listening: the call still produces its card
    on the docs it started with, and the next Start reloads the knowledge."""
    state = _gated_refresh(monkeypatch, swap=True)
    loads = _count_docs_loads(monkeypatch)
    calls, _ = _ui_calls(fakes)

    async def finish_check_mid_call() -> None:
        state["gate"].set()
        await _wait_for(lambda: calls.knowledge.docs.running == "")
        assert calls.knowledge.outdated

    async def main() -> None:
        state["gate"] = asyncio.Event()
        assert calls.check_docs_at_launch() == ""
        await _wait_for(lambda: bool(state["calls"]))
        FakeStt.action = finish_check_mid_call
        await _one_call(calls)
        assert calls.controller.last == FINISHED, calls.controller.error
        cards_first = [c for c in calls.display.cards if isinstance(c, CardEvent)]
        assert len(cards_first) == 1 and cards_first[0].say
        FakeStt.action = None
        await _one_call(calls)  # reloads (outdated)
        assert not calls.knowledge.outdated
        await _one_call(calls)  # reused
        await calls.close()

    asyncio.run(main())
    assert len(loads) == 2
    cards = [c for c in calls.display.cards if isinstance(c, CardEvent)]
    assert len(cards) == 3


def test_check_started_after_knowledge_loaded_swaps_kept_not_the_running_call(
        fakes, monkeypatch, allow_auto_refresh) -> None:
    """A check started while knowledge is kept swaps the kept index (next Start reuses it,
    no reload); the running call keeps the index it started with."""
    state = _gated_refresh(monkeypatch, swap=True)
    loads = _count_docs_loads(monkeypatch)
    calls, _ = _ui_calls(fakes)
    seen: dict[str, Any] = {}

    async def finish_check_mid_call() -> None:
        seen["before"] = calls.knowledge.current.index
        state["gate"].set()
        await _wait_for(lambda: calls.knowledge.docs.running == "")
        seen["after"] = calls.knowledge.current.index

    async def main() -> None:
        await _one_call(calls)  # loads the knowledge
        state["gate"] = asyncio.Event()
        assert calls.check_docs_at_launch() == ""
        await _wait_for(lambda: bool(state["calls"]))
        FakeStt.action = finish_check_mid_call
        await _one_call(calls)
        assert calls.controller.last == FINISHED, calls.controller.error
        FakeStt.action = None
        assert not calls.knowledge.outdated
        await calls.close()

    asyncio.run(main())
    assert len(loads) == 1
    assert seen["before"] is not seen["after"] and len(seen["after"]) == 0
    assert sum(isinstance(c, CardEvent) for c in calls.display.cards) == 2


def test_terminal_replay_keeps_the_7_day_rule_and_card_is_not_delayed(
        cli_replay, allow_auto_refresh, monkeypatch, capsys) -> None:
    recorded: list[float] = []
    started = asyncio.Event()

    async def hanging(sources, *, status, stale_after_s, **kw):
        recorded.append(stale_after_s)
        started.set()
        await asyncio.Future()

    async def wait_for_check() -> None:
        await asyncio.wait_for(started.wait(), 2)

    monkeypatch.setattr(cli, "refresh_docs", hanging)
    cli_replay["stt"].action = wait_for_check
    began = time.monotonic()
    assert cli.main(cli_replay["argv"]()) == 0
    elapsed = time.monotonic() - began
    out = capsys.readouterr().out
    # T69b: --replay keeps the 7-day rule (no full refetch per replay run)
    assert recorded == [cli.STALE_AFTER_S]
    assert f"Q: {cli_replay['question']}" in out
    assert out.rstrip().endswith("replay finished")
    assert elapsed < 5.0


@pytest.mark.parametrize("flag", ["--no-auto-refresh", "--refresh-sources"])
def test_terminal_replay_flags_skip_the_launch_check(
        cli_replay, allow_auto_refresh, monkeypatch, flag) -> None:
    recorded: list[Any] = []

    async def fake(sources, **kw):
        recorded.append(kw)

    monkeypatch.setattr(cli, "refresh_docs", fake)
    assert cli.main(cli_replay["argv"](flag)) == 0
    assert recorded == []


def test_gear_button_reaches_home_from_start_screen_and_card_view() -> None:
    from pathlib import Path
    static = Path(cli.__file__).resolve().parent / "display" / "web" / "static"
    html = (static / "index.html").read_text()
    js = (static / "app.js").read_text()
    assert html.count('id="btn-home"') == 1
    # the gear sits in the header, outside the start screen and card sections
    header_end = html.index("</header>")
    assert html.index('id="btn-home"') < header_end
    assert '$("btn-home").addEventListener' in js
    assert "Settings</button>" not in html
