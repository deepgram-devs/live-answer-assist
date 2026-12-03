"""Docs check at every app launch: the window / browser page checks the public docs for changed
pages in the background before (or without) Start, with no age skip; "last checked", pages
changed and "docs from" are recorded in the docs cache manifest (survive restarts) and shown on
the start screen and Knowledge page, with "checking…" while it runs and a short error if it
fails. The terminal UI checks at every launch too. The start screen's Settings button is gone
(the header gear opens the same Home view).

No network: fake fetchers / fake refresh, a local-only page server, no pywebview."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest

from live_answer_assist import cli
from live_answer_assist.call_control import FINISHED
from live_answer_assist.display.web.server import EventServer, WebDisplay
from live_answer_assist.engine import docs_index
from live_answer_assist.engine.docs_index import MANIFEST_FILE, Chunk, DocsCache, DocsIndex
from live_answer_assist.engine.docs_refresh import RefreshOutcome, check_error, refresh_docs
from live_answer_assist.engine.extra_sources import EXTRA_URL_PREFIX
from live_answer_assist.engine.sources import load_sources
from tests.test_cli import (  # noqa: F401  (fixtures)
    _replay_args,
    _restore_logging,
    fakes,
    keys,
)
from tests.test_docs_refresh import DIAR, REDACT, SOURCES, V1, FakeFetch, _seed
from tests.test_start_screen_t64 import _count_docs_loads, _one_call, _ui_calls
from tests.test_web_display import _wait_for

REPO = Path(__file__).resolve().parent.parent
STATIC = REPO / "live_answer_assist" / "display" / "web" / "static"


# ---------- helpers ----------


def _gated_refresh(monkeypatch, *, swap: bool = False) -> dict[str, Any]:
    """`cli.refresh_docs` replaced by a check that waits for `state["gate"]`."""
    state: dict[str, Any] = {"calls": [], "gate": None}

    async def fake_refresh(sources, **kw):
        state["calls"].append(kw)
        kw["status"]("checking the docs for changed pages in background…")
        await state["gate"].wait()
        if swap:
            kw["swap"](DocsIndex([]))
        kw["status"]("docs refreshed: 3 pages (1 changed, 0 failed)")
        return None

    monkeypatch.setattr(cli, "refresh_docs", fake_refresh)
    return state


def _real_load_with(monkeypatch, fetch: Any) -> None:
    """`cli.load_docs_index` = the real loader with a fake fetcher (no network)."""
    real = docs_index.load_docs_index

    async def load(sources, **kw):
        kw["fetch"] = fetch
        return await real(sources, **kw)

    monkeypatch.setattr(cli, "load_docs_index", load)


def _seed_repo_cache(cache_dir: Path) -> list[str]:
    """A docs cache with every docs page of the repo's sources.csv (no manifest), as a normal
    earlier startup leaves it. Returns the docs URLs."""
    sources = load_sources(REPO / "sources.csv")
    urls = [s.url for s in sources if docs_index.is_docs_url(s.url)]
    cache = DocsCache(cache_dir)
    for url in urls:
        cache.write(url, f"# Page\n\nOld text for {url}.\n")
    return urls


def _web_calls(fakes: dict[str, Any], *argv: str):
    calls, store = _ui_calls(fakes, *argv)
    server = EventServer(calls=calls.controller, knowledge=calls.knowledge_service)
    calls.display = WebDisplay(server)
    return calls


async def _launch(calls: Any) -> asyncio.Task[Any]:
    task = asyncio.create_task(cli.run_app(calls, open_page=lambda url: None))
    await _wait_for(lambda: calls.controller.info.get("package") is not None)
    return task


async def _quit(task: asyncio.Task[Any]) -> None:
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


# ---------- 1. a launch triggers a check, Start isn't blocked ----------


def test_launch_starts_a_check_without_start_and_start_is_not_blocked(
        fakes, monkeypatch, allow_auto_refresh) -> None:
    state = _gated_refresh(monkeypatch)
    calls = _web_calls(fakes)

    async def main() -> None:
        state["gate"] = asyncio.Event()
        app = await _launch(calls)
        await _wait_for(lambda: bool(state["calls"]))
        docs = calls.knowledge.docs
        assert docs.running == "launch" and calls.controller.calls == 0  # no Start pressed
        assert state["calls"][0]["stale_after_s"] == 0.0  # no age skip
        await _wait_for(lambda: "checking for changed pages…" in calls.controller.info["docs"])
        # Start during the check: the call runs on the current docs
        await _one_call(calls)
        assert calls.controller.last == FINISHED, calls.controller.error
        state["gate"].set()
        await _wait_for(lambda: docs.running == "")
        await _wait_for(lambda: "checking" not in calls.controller.info["docs"])
        assert calls.controller.info["docs_warning"] == ""
        await _quit(app)

    asyncio.run(main())
    assert len(state["calls"]) == 1  # the Start's own check was skipped (one was running)


def test_launch_check_is_off_with_no_auto_refresh(fakes, monkeypatch, allow_auto_refresh) -> None:
    state = _gated_refresh(monkeypatch)
    calls = _web_calls(fakes, "--no-auto-refresh")

    async def main() -> None:
        app = await _launch(calls)
        await _wait_for(lambda: calls.knowledge.docs.running == "")
        await _quit(app)

    asyncio.run(main())
    assert state["calls"] == []


def test_check_finishing_after_a_start_loaded_knowledge_reloads_it_next_start(
        fakes, monkeypatch, allow_auto_refresh) -> None:
    state = _gated_refresh(monkeypatch, swap=True)  # the check changed pages
    loads = _count_docs_loads(monkeypatch)
    calls, _ = _ui_calls(fakes)

    async def main() -> None:
        state["gate"] = asyncio.Event()
        assert calls.check_docs_at_launch() == ""
        await _wait_for(lambda: bool(state["calls"]))
        await _one_call(calls)  # loads the knowledge from the current cache
        state["gate"].set()
        await _wait_for(lambda: calls.knowledge.docs.running == "")
        assert calls.knowledge.outdated
        await _one_call(calls)  # picks up the changed pages
        await _one_call(calls)  # nothing changed since: reused
        assert calls.controller.last == FINISHED, calls.controller.error
        await calls.close()

    asyncio.run(main())
    assert len(loads) == 2


EXTRA = Chunk(url=f"{EXTRA_URL_PREFIX}https://example.com/llms.txt", title="Extra",
              text="Extra section text.")


@pytest.mark.parametrize("changed, extras, outdated", [
    (0, "same", False),  # T69b: no page changed, extras as loaded now: nothing to reload
    (0, "other", True),  # the extras differ from the knowledge loaded now
    (2, "same", True),  # pages changed
])
def test_launch_check_with_no_knowledge_marks_outdated_only_on_real_changes(
        fakes, monkeypatch, allow_auto_refresh, changed, extras, outdated) -> None:
    """The launch check started with no knowledge loaded (its extras look changed against an
    empty index); a Start loaded the knowledge during it. Outdated only if pages changed or the
    check's extras differ from the knowledge loaded now."""
    state: dict[str, Any] = {"calls": [], "gate": None}
    calls, _ = _ui_calls(fakes)

    async def fake_refresh(sources, **kw):
        state["calls"].append(kw)
        await state["gate"].wait()
        assert kw["current"].chunks == []  # started with no knowledge loaded
        now = calls.knowledge.current.index.chunks
        extra = [EXTRA] if extras == "same" else [Chunk(EXTRA.url, EXTRA.title, "Changed.")]
        kw["swap"](DocsIndex([*(c for c in now if c.url != EXTRA.url), *extra]))
        return RefreshOutcome(pages=3, changed=changed, failed=0, swapped=True)

    monkeypatch.setattr(cli, "refresh_docs", fake_refresh)

    async def main() -> None:
        state["gate"] = asyncio.Event()
        assert calls.check_docs_at_launch() == ""
        await _wait_for(lambda: bool(state["calls"]))
        await _one_call(calls)  # loads the knowledge during the check
        kept = calls.knowledge.current
        kept.swap_index(DocsIndex([*kept.index.chunks, EXTRA]))  # knowledge with extras
        state["gate"].set()
        await _wait_for(lambda: calls.knowledge.docs.running == "")
        assert calls.knowledge.outdated is outdated
        assert calls.knowledge.current is kept
        await calls.close()

    asyncio.run(main())


# ---------- 2. last checked: 0 changes, failure, persistence ----------


def test_zero_changes_still_updates_last_checked_and_persists(fakes, monkeypatch,
                                                              allow_auto_refresh) -> None:
    urls = _seed_repo_cache(fakes["cache"])
    same = FakeFetch({url: DocsCache(fakes["cache"]).read(url) for url in urls})
    _real_load_with(monkeypatch, same)
    calls = _web_calls(fakes)
    before = DocsCache(fakes["cache"]).manifest()
    assert before is None
    seeded = cli.docs_check_meta(fakes["cache"])
    assert seeded["checked"] == "" and seeded["date"]
    assert "not checked yet" in cli.docs_line(seeded)[0]

    async def main() -> None:
        app = await _launch(calls)
        await _wait_for(lambda: calls.knowledge.docs.running == "", timeout=30)
        await _wait_for(lambda: "last checked" in calls.controller.info["docs"])
        await _quit(app)

    asyncio.run(main())
    assert sorted(same.calls) == sorted(urls)
    manifest = DocsCache(fakes["cache"]).manifest()
    assert manifest is not None and manifest["changed"] == 0
    assert abs(manifest["refreshed_at"] - time.time()) < 60
    line = calls.controller.info["docs"]
    # no earlier manifest: when the docs last changed is unknown, so "docs from" is omitted
    assert "no pages changed" in line and "docs from" not in line
    # a restart (new app, same cache folder) still shows the last check
    restarted, _ = _ui_calls(fakes)
    info = restarted.apply_info(restarted.info())
    assert info["docs"].startswith("last checked ") and "no pages changed" in info["docs"]
    view = restarted.docs_status()
    assert view["checked"] and view["changed"] == 0 and view["docs_from"] == ""
    assert view["check_error"] == "" and view["running"] == ""


def test_failed_check_shows_the_error_and_keeps_the_old_date(fakes, monkeypatch,
                                                             allow_auto_refresh) -> None:
    _seed_repo_cache(fakes["cache"])
    cache = DocsCache(fakes["cache"])
    old = time.time() - 7 * 86400
    cache.write_manifest(old, {DIAR: "fetched"})
    cache.note_check(old, 2, old)
    _real_load_with(monkeypatch, FakeFetch({}))  # every fetch fails
    calls = _web_calls(fakes)

    async def main() -> None:
        app = await _launch(calls)
        await _wait_for(lambda: calls.knowledge.docs.running == "", timeout=30)
        await _wait_for(lambda: bool(calls.controller.info.get("docs_warning")))
        await _quit(app)

    asyncio.run(main())
    assert json.loads((cache.dir / MANIFEST_FILE).read_text())["refreshed_at"] == old
    old_checked = time.strftime("%Y-%m-%d %H:%M", time.localtime(old))
    info = calls.controller.info
    assert info["docs"].startswith(f"last checked {old_checked}")
    assert "2 pages changed" in info["docs"]
    assert info["docs_warning"].startswith("last docs check failed: no page could be fetched")
    view = calls.docs_status()
    assert view["checked"] == old_checked
    assert view["check_error"].startswith("no page could be fetched")


def test_a_later_successful_check_clears_the_error() -> None:
    state = cli.DocsRefreshState()
    status = state.status(lambda line: None)
    status("docs refresh failed: ConnectionError; using cache from 2026-11-23")
    assert state.error == "ConnectionError"
    status("checking the docs for changed pages in background…")
    assert state.error == "ConnectionError"  # not a result line
    status("docs refreshed: 3 pages (no changes, 0 failed)")
    assert state.error == ""


# ---------- 3. the manifest records changes (engine level) ----------


def test_manifest_records_changed_pages_and_when_docs_last_changed(tmp_path: Path) -> None:
    index = _seed(tmp_path)  # no manifest: oldest page mtime is the previous date
    seeded_at = DocsCache(tmp_path).refreshed_at()
    lines: list[str] = []

    def check(pages: dict[str, str], at: float):
        return asyncio.run(refresh_docs(
            SOURCES, cache_dir=tmp_path, current=index, swap=lambda i: None,
            status=lines.append, fetch=FakeFetch(pages), clock=lambda: at, stale_after_s=0.0,
        ))

    t1 = seeded_at + 100
    assert check(V1, t1).changed == 0
    manifest = DocsCache(tmp_path).manifest()
    assert manifest["refreshed_at"] == t1 and manifest["changed"] == 0
    # no earlier manifest: when the docs last changed is unknown, so "docs from" stays unset
    assert "changed_at" not in manifest
    t2 = t1 + 100
    assert check({**V1, DIAR: "# Diarization\n\nNew text.\n"}, t2).changed == 1
    manifest = DocsCache(tmp_path).manifest()
    assert (manifest["refreshed_at"], manifest["changed"], manifest["changed_at"]) == (t2, 1, t2)
    t3 = t2 + 100
    assert check({**V1, DIAR: "# Diarization\n\nNew text.\n"}, t3).changed == 0
    manifest = DocsCache(tmp_path).manifest()
    assert (manifest["refreshed_at"], manifest["changed"], manifest["changed_at"]) == (t3, 0, t2)
    # a failed check leaves the manifest alone
    check({}, t3 + 100)
    assert DocsCache(tmp_path).manifest() == manifest
    # an incomplete check (most pages failed) doesn't reset it either
    check({DIAR: V1[DIAR]}, t3 + 200)  # 1 of 2 pages: under 80%
    assert DocsCache(tmp_path).manifest() == manifest
    assert lines[-1].endswith("too many pages failed, retried next start")


def test_old_manifest_without_changed_at_leaves_docs_from_unset(tmp_path: Path) -> None:
    """T69b: a manifest written before `changed_at` existed: a check with no changed page
    doesn't guess the date (the UI omits "docs from"); a check with a changed page sets it."""
    index = _seed(tmp_path)
    cache = DocsCache(tmp_path)
    old = cache.refreshed_at()
    cache.write_manifest(old, {DIAR: "fetched", REDACT: "fetched"})  # old format
    assert "changed_at" not in cache.manifest()

    def check(pages: dict[str, str], at: float):
        return asyncio.run(refresh_docs(
            SOURCES, cache_dir=tmp_path, current=index, swap=lambda i: None,
            status=lambda line: None, fetch=FakeFetch(pages), clock=lambda: at,
            stale_after_s=0.0,
        ))

    t1 = old + 100
    assert check(V1, t1).changed == 0
    manifest = DocsCache(tmp_path).manifest()
    assert manifest["refreshed_at"] == t1 and manifest["changed"] == 0
    assert "changed_at" not in manifest
    meta = cli.docs_check_meta(tmp_path)
    assert meta["checked"] and meta["docs_from"] == ""
    assert "docs from" not in cli.docs_line(meta)[0]
    t2 = t1 + 100
    assert check({**V1, DIAR: "# Diarization\n\nNew text.\n"}, t2).changed == 1
    assert DocsCache(tmp_path).manifest()["changed_at"] == t2
    assert cli.docs_check_meta(tmp_path)["docs_from"]


def test_note_check_never_annotates_another_checks_manifest(tmp_path: Path) -> None:
    cache = DocsCache(tmp_path)
    assert not cache.note_check(1.0, 0, None)  # no manifest
    cache.write_manifest(5.0, {REDACT: "fetched"})
    assert not cache.note_check(4.0, 3, 4.0)
    assert "changed" not in cache.manifest()
    assert cache.note_check(5.0, 3, None)
    assert cache.manifest()["changed"] == 3 and "changed_at" not in cache.manifest()


@pytest.mark.parametrize("line, expected", [
    ("docs refreshed: 3 pages (no changes, 0 failed)", ""),
    ("docs refreshed: 3 pages (1 changed, 0 failed)", ""),
    ("docs refreshed: 3 pages (no changes, 1 failed); too many pages failed, retried next start",
     "too many pages failed"),
    ("docs refreshed: 3 pages (no changes, 0 failed, 2 not refreshed (deadline))",
     "some pages not fetched in time"),
    ("docs refresh failed: ConnectionError; using cache from 2026-11-23", "ConnectionError"),
    ("docs refresh failed: no page could be fetched (3 failed); using cache from 2026-11-23",
     "no page could be fetched (3 failed)"),
    ("docs refresh failed: SourcesError (details in the terminal)",
     "SourcesError (details in the terminal)"),
    ("docs cache is 8 days old — refreshing in background…", None),
    ("docs not cached yet: they are fetched at the next Start", None),
])
def test_check_error_reads_result_lines(line: str, expected: str | None) -> None:
    assert check_error(line) == expected


def test_docs_line_wording() -> None:
    meta = {"checked": "2026-11-30 09:12", "changed": 0, "docs_from": "2026-11-23",
            "date": "2026-11-30"}
    assert cli.docs_line(meta) == (
        "last checked 2026-11-30 09:12 · no pages changed · docs from 2026-11-23", "")
    assert cli.docs_line({**meta, "changed": 1})[0].startswith(
        "last checked 2026-11-30 09:12 · 1 page changed")
    running = cli.docs_line(meta, running="launch", error="ConnectionError")
    assert running[0].startswith("checking for changed pages… · last checked")
    assert running[1] == ""  # the old error is hidden while a new check runs
    assert cli.docs_line(meta, error="ConnectionError")[1] == (
        "last docs check failed: ConnectionError")
    assert cli.docs_line({"checked": "", "date": "2026-11-23"})[0] == (
        "docs cache from 2026-11-23, not checked yet")
    assert cli.docs_line({})[0] == "docs not cached yet: fetched at Start"


def test_docs_check_meta_ignores_a_bad_manifest(tmp_path: Path) -> None:
    folder = tmp_path / "docs-v1"
    folder.mkdir()
    (folder / MANIFEST_FILE).write_text('{"refreshed_at": "x", "changed": true}')
    meta = cli.docs_check_meta(tmp_path)
    assert meta == {"checked": "", "changed": None, "docs_from": "", "date": ""}
    (folder / MANIFEST_FILE).write_text("[1, 2]")
    assert cli.docs_check_meta(tmp_path)["checked"] == ""


# ---------- 4. terminal UI ----------


def test_terminal_ui_live_checks_the_docs_at_every_launch(fakes, monkeypatch) -> None:
    seen: list[Any] = []

    async def fake_run(args, keys, display, **kw):
        seen.append(args.docs_check_after_s)

    monkeypatch.setattr(cli, "run", fake_run)
    assert cli.main(["--live", "--sources", str(REPO / "sources.csv")]) == 0
    assert seen == [cli.LAUNCH_CHECK_AFTER_S] and cli.LAUNCH_CHECK_AFTER_S == 0.0


def test_terminal_ui_replay_keeps_the_7_day_rule(fakes, monkeypatch) -> None:
    """T69b: --replay checks only a cache older than STALE_AFTER_S (no full refetch per replay
    run, so replay latency checks stay clean)."""
    seen: list[Any] = []

    async def fake_run(args, keys, display, **kw):
        seen.append(args.docs_check_after_s)

    monkeypatch.setattr(cli, "run", fake_run)
    assert cli.main(_replay_args(fakes)) == 0
    assert seen == [cli.STALE_AFTER_S] and cli.STALE_AFTER_S == 7 * 24 * 3600


# ---------- 5. no Settings button on the start screen ----------


def test_start_screen_has_no_settings_button_and_the_hint_points_at_the_gear() -> None:
    html = (STATIC / "index.html").read_text()
    js = (STATIC / "app.js").read_text()
    assert "btn-start-settings" not in html and "btn-start-settings" not in js
    assert 'id="btn-home"' in html  # the gear stays (start screen and card view)
    assert "Add it in Settings → Keys (the gear, top right), then press Start." in js
    assert "info.docs_warning" in js
