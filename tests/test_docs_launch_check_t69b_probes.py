"""T69b probes (tester): a docs check that can't swap its index into the knowledge loaded when
it started marks the knowledge outdated on every real change (pages changed, outcome unknown,
extras added / removed / changed, a load still running), never on a no-op launch check, and a
check that swaps into the kept knowledge never forces a reload.

No network: fake refresh / fake STT / fake LLM, no pywebview."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from live_answer_assist import cli
from live_answer_assist.call_control import FINISHED
from live_answer_assist.engine.docs_index import Chunk, DocsIndex
from live_answer_assist.engine.docs_refresh import RefreshOutcome
from live_answer_assist.engine.extra_sources import EXTRA_URL_PREFIX
from tests.test_cli import _restore_logging, fakes, keys  # noqa: F401  (fixtures)
from tests.test_start_screen_t64 import _count_docs_loads, _one_call, _ui_calls
from tests.test_web_display import _wait_for

EXTRA = Chunk(url=f"{EXTRA_URL_PREFIX}https://example.com/llms.txt", title="Extra",
              text="Extra section text.")


def _fake_refresh(monkeypatch, state: dict[str, Any], build, outcome) -> None:
    """`cli.refresh_docs` replaced by a check that waits for `state["gate"]`, then swaps
    `build(calls)` (if not None) and returns `outcome`."""

    async def fake_refresh(sources, **kw):
        state["calls"].append(kw)
        await state["gate"].wait()
        index = build()
        if index is not None:
            kw["swap"](index)
        return outcome

    monkeypatch.setattr(cli, "refresh_docs", fake_refresh)


def _without_extras(chunks: list[Chunk]) -> list[Chunk]:
    return [c for c in chunks if not c.url.startswith(EXTRA_URL_PREFIX)]


@pytest.mark.parametrize("check_extras, now_extras, changed, outcome_none, outdated", [
    ("same", "with", 0, False, False),   # no-op launch check: nothing to reload
    ("same", "with", 0, True, True),     # outcome unknown (refresh failed after swap)
    ("none", "with", 0, False, True),    # extras removed by the check
    ("with", "none", 0, False, True),    # extras added by the check
    ("none", "none", 0, False, False),   # no extras anywhere, no page changed
    ("none", "none", 1, False, True),    # a page changed
])
def test_check_started_without_knowledge_marks_outdated_only_on_real_changes(
        fakes, monkeypatch, allow_auto_refresh, check_extras, now_extras, changed,
        outcome_none, outdated) -> None:
    state: dict[str, Any] = {"calls": [], "gate": None}
    calls, _ = _ui_calls(fakes)

    def build() -> DocsIndex:
        base = _without_extras(calls.knowledge.current.index.chunks)
        return DocsIndex([*base, *([EXTRA] if check_extras != "none" else [])])

    outcome = None if outcome_none else RefreshOutcome(
        pages=3, changed=changed, failed=0, swapped=True)
    _fake_refresh(monkeypatch, state, build, outcome)

    async def main() -> None:
        state["gate"] = asyncio.Event()
        assert calls.check_docs_at_launch() == ""
        await _wait_for(lambda: bool(state["calls"]))
        assert state["calls"][0]["current"].chunks == []  # no knowledge when it started
        await _one_call(calls)
        kept = calls.knowledge.current
        base = _without_extras(kept.index.chunks)
        kept.swap_index(DocsIndex([*base, *([EXTRA] if now_extras == "with" else [])]))
        state["gate"].set()
        await _wait_for(lambda: calls.knowledge.docs.running == "")
        assert calls.knowledge.outdated is outdated
        assert calls.knowledge.current is kept
        await calls.close()

    asyncio.run(main())


def test_check_finishing_while_a_load_runs_marks_outdated_and_next_start_reloads(
        fakes, monkeypatch, allow_auto_refresh) -> None:
    """The check swaps and ends while a Start's knowledge load is still running (no current
    knowledge): even with 0 changed pages the load may have read the old cache, so the next
    Start loads again."""
    state: dict[str, Any] = {"calls": [], "gate": None}
    loads = _count_docs_loads(monkeypatch)
    counting = cli.load_docs_index
    load_gate: dict[str, Any] = {"entered": None, "release": None}

    async def gated_load(sources, **kw):
        if load_gate["release"] is not None and not load_gate["release"].is_set():
            load_gate["entered"].set()
            await load_gate["release"].wait()
        return await counting(sources, **kw)

    monkeypatch.setattr(cli, "load_docs_index", gated_load)
    calls, _ = _ui_calls(fakes)
    _fake_refresh(monkeypatch, state, lambda: DocsIndex([EXTRA]),
                  RefreshOutcome(pages=3, changed=0, failed=0, swapped=True))

    async def main() -> None:
        state["gate"] = asyncio.Event()
        load_gate["entered"], load_gate["release"] = asyncio.Event(), asyncio.Event()
        assert calls.check_docs_at_launch() == ""
        await _wait_for(lambda: bool(state["calls"]))
        assert calls.controller.start() == ""
        await load_gate["entered"].wait()
        assert calls.knowledge.current is None  # load in progress
        state["gate"].set()
        await _wait_for(lambda: calls.knowledge.docs.running == "")
        assert calls.knowledge.outdated  # marked during the load
        load_gate["release"].set()
        await calls.controller.wait()
        assert calls.controller.last == FINISHED, calls.controller.error
        assert calls.knowledge.outdated  # the load's reset came before, not after
        await _one_call(calls)  # reloads
        assert not calls.knowledge.outdated
        await _one_call(calls)  # reused
        await calls.close()

    asyncio.run(main())
    assert len(loads) == 2


def test_check_swapping_into_the_kept_knowledge_never_forces_a_reload(
        fakes, monkeypatch, allow_auto_refresh) -> None:
    state: dict[str, Any] = {"calls": [], "gate": None}
    loads = _count_docs_loads(monkeypatch)
    calls, _ = _ui_calls(fakes)
    swapped: list[DocsIndex] = []

    def build() -> DocsIndex:
        index = DocsIndex([*calls.knowledge.current.index.chunks, EXTRA])
        swapped.append(index)
        return index

    _fake_refresh(monkeypatch, state, build,
                  RefreshOutcome(pages=3, changed=2, failed=0, swapped=True))

    async def main() -> None:
        await _one_call(calls)  # knowledge loaded before the check
        kept = calls.knowledge.current
        state["gate"] = asyncio.Event()
        state["gate"].set()
        assert calls.refresh_docs() == ""
        await _wait_for(lambda: calls.knowledge.docs.running == "")
        assert kept.index is swapped[0]  # swapped in place
        assert not calls.knowledge.outdated
        await _one_call(calls)
        assert calls.knowledge.current is kept
        await calls.close()

    asyncio.run(main())
    assert len(loads) == 1


def test_check_with_no_knowledge_and_no_start_marks_outdated(
        fakes, monkeypatch, allow_auto_refresh) -> None:
    """No Start during the check: the swap can't go anywhere; marking is harmless (the first
    Start loads anyway) and the first Start's load clears it."""
    state: dict[str, Any] = {"calls": [], "gate": None}
    loads = _count_docs_loads(monkeypatch)
    calls, _ = _ui_calls(fakes)
    _fake_refresh(monkeypatch, state, lambda: DocsIndex([]),
                  RefreshOutcome(pages=3, changed=0, failed=0, swapped=True))

    async def main() -> None:
        state["gate"] = asyncio.Event()
        state["gate"].set()
        assert calls.check_docs_at_launch() == ""
        await _wait_for(lambda: calls.knowledge.docs.running == "")
        assert calls.knowledge.outdated and calls.knowledge.current is None
        await _one_call(calls)
        assert not calls.knowledge.outdated
        await _one_call(calls)
        await calls.close()

    asyncio.run(main())
    assert len(loads) == 1


def test_window_and_browser_launch_check_has_no_age_skip_even_with_replay(
        fakes, monkeypatch, allow_auto_refresh) -> None:
    """T69b only changed the terminal --replay path: the page's launch check (here built from
    --replay args) still passes stale_after_s = 0."""
    state: dict[str, Any] = {"calls": [], "gate": None}
    calls, _ = _ui_calls(fakes)
    _fake_refresh(monkeypatch, state, lambda: None, None)

    async def main() -> None:
        state["gate"] = asyncio.Event()
        state["gate"].set()
        assert calls.check_docs_at_launch() == ""
        await _wait_for(lambda: calls.knowledge.docs.running == "")
        await calls.close()

    asyncio.run(main())
    assert [kw["stale_after_s"] for kw in state["calls"]] == [cli.LAUNCH_CHECK_AFTER_S] == [0.0]
