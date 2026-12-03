"""T36: background docs refresh (fake fetcher and clock, no network)."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from live_answer_assist import cli
from live_answer_assist.engine.docs_index import (
    MANIFEST_FILE,
    Chunk,
    DocsCache,
    DocsIndex,
    load_docs_index,
)
from live_answer_assist.engine.docs_refresh import (
    DAY_S,
    REFRESH_DEADLINE_S,
    refresh_docs,
)
from live_answer_assist.engine.faq import faq_chunks, faq_hints
from live_answer_assist.engine.knowledge import FetchResult
from live_answer_assist.engine.notes import NOTE_URL_PREFIX, is_faq_chunk
from live_answer_assist.engine.search import CallSearch
from live_answer_assist.engine.sources import Source
from live_answer_assist.events import TranscriptEvent
from live_answer_assist.packages import resolve_package
from live_answer_assist.profiles import ProfileError, load_profile

DIAR = "https://developers.deepgram.com/docs/diarization"
REDACT = "https://developers.deepgram.com/docs/redaction"
SOURCES = [
    Source(url=DIAR, title="Diarization", type="docs", topic="Speech-to-text"),
    Source(url=REDACT, title="Redaction", type="docs", topic="Speech-to-text"),
]
V1 = {DIAR: "# Diarization\n\nSet diarize=true to label speakers.\n",
      REDACT: "# Redaction\n\nSet redact=pci to remove card numbers.\n"}
PROFILE_BASE = 'description = "Test"\naudience_prompt = "aud.md"\nsources = "../s.csv"\n'


class FakeFetch:
    """Serves `pages` (url -> markdown, or None = failure) and records calls."""

    def __init__(self, pages: dict[str, str | None]) -> None:
        self.pages = pages
        self.calls: list[str] = []

    def __call__(self, url: str) -> FetchResult:
        self.calls.append(url)
        text = self.pages.get(url)
        return FetchResult(text) if text else FetchResult("", "HTTPError 503")


def _seed(cache_dir: Path) -> DocsIndex:
    """A cache filled by a normal (non-refresh) startup; returns its index."""
    loaded = asyncio.run(load_docs_index(SOURCES, cache_dir=cache_dir, fetch=FakeFetch(V1)))
    return loaded.index


def _later(days: float):
    now = time.time() + days * DAY_S
    return lambda: now


def _texts(index: DocsIndex) -> str:
    return "\n".join(chunk.text for chunk in index.chunks)


def _refresh(cache_dir: Path, current: DocsIndex, fetch: Any, clock: Any, **kw: Any):
    swapped: list[DocsIndex] = []
    lines: list[str] = []
    kw.setdefault("swap", swapped.append)
    outcome = asyncio.run(refresh_docs(
        SOURCES, cache_dir=cache_dir, current=current, status=lines.append, fetch=fetch,
        clock=clock, **kw,
    ))
    return outcome, swapped, lines


# ---------- age check ----------

def test_fresh_cache_is_not_refreshed(tmp_path: Path) -> None:
    index = _seed(tmp_path)
    fetch = FakeFetch({})
    outcome, swapped, lines = _refresh(tmp_path, index, fetch, _later(6.9))
    assert outcome is None and swapped == [] and lines == [] and fetch.calls == []


def test_empty_cache_is_not_refreshed(tmp_path: Path) -> None:
    fetch = FakeFetch(V1)
    outcome, swapped, lines = _refresh(tmp_path, DocsIndex([]), fetch, _later(30))
    assert outcome is None and lines == [] and fetch.calls == []


def test_stale_cache_refreshes_and_swaps(tmp_path: Path) -> None:
    index = _seed(tmp_path)
    clock = _later(8.5)
    fetch = FakeFetch({**V1, DIAR: "# Diarization\n\nNow on streaming too: diarize=true.\n"})
    outcome, swapped, lines = _refresh(tmp_path, index, fetch, clock)
    assert sorted(fetch.calls) == sorted([DIAR, REDACT])
    assert (outcome.pages, outcome.changed, outcome.failed, outcome.swapped) == (2, 1, 0, True)
    assert lines == ["docs cache is 8 days old — refreshing in background…",
                     "docs refreshed: 2 pages (1 changed, 0 failed)"]
    assert len(swapped) == 1 and "Now on streaming too" in _texts(swapped[0])
    assert "Now on streaming too" not in _texts(index)  # the old index is untouched
    # the manifest records the refresh, so the same clock now sees a fresh cache
    manifest = json.loads((tmp_path / "docs-v1" / MANIFEST_FILE).read_text())
    assert manifest["refreshed_at"] == clock()
    assert _refresh(tmp_path, swapped[0], FakeFetch({}), clock)[0] is None


def test_age_comes_from_manifest_not_page_times(tmp_path: Path) -> None:
    _seed(tmp_path)
    cache = DocsCache(tmp_path)
    old = time.time() - 30 * DAY_S
    for path in cache.dir.glob("*.md"):
        os.utime(path, (time.time(), old))  # old mtime, recent atime
    assert cache.refreshed_at() == pytest.approx(old)
    cache.write_manifest(time.time(), {DIAR: "fetched"})
    assert cache.refreshed_at() == pytest.approx(time.time(), abs=5)
    cache.write_manifest(old, {DIAR: "fetched"})  # pages are new, manifest is old
    for path in cache.dir.glob("*.md"):
        os.utime(path, None)
    assert cache.refreshed_at() == pytest.approx(old)


def test_unchanged_docs_are_not_swapped(tmp_path: Path) -> None:
    index = _seed(tmp_path)
    outcome, swapped, lines = _refresh(tmp_path, index, FakeFetch(V1), _later(10))
    assert outcome.changed == 0 and not outcome.swapped and swapped == []
    assert lines[-1] == "docs refreshed: 2 pages (no changes, 0 failed)"


def test_mostly_failed_refresh_keeps_the_cache_age(tmp_path: Path) -> None:
    # T40: 1 of 2 pages fetched (< 80%): the changed page is swapped in, but the cache age
    # isn't reset, so the next start tries again.
    index = _seed(tmp_path)
    seeded_at = DocsCache(tmp_path).refreshed_at()
    clock = _later(10)
    fetch = FakeFetch({DIAR: "# Diarization\n\nChanged.\n", REDACT: None})  # a 503
    outcome, swapped, lines = _refresh(tmp_path, index, fetch, clock)
    assert lines[-1] == ("docs refreshed: 1 pages (1 changed, 1 failed); too many pages "
                         "failed, retried next start")
    assert "redact=pci" in _texts(swapped[0])  # the failed page keeps its cached copy
    assert not (tmp_path / "docs-v1" / MANIFEST_FILE).exists()
    # no manifest: the age is the oldest (failed, not rewritten) page's, still stale
    assert DocsCache(tmp_path).refreshed_at() == pytest.approx(seeded_at, abs=60)
    assert clock() - DocsCache(tmp_path).refreshed_at() > 7 * DAY_S


# ---------- failures and the deadline ----------

def test_all_fetches_failing_keeps_old_index(tmp_path: Path) -> None:
    index = _seed(tmp_path)
    seeded_at = DocsCache(tmp_path).refreshed_at()
    fetch = FakeFetch({DIAR: None, REDACT: None})
    outcome, swapped, lines = _refresh(tmp_path, index, fetch, _later(10))
    date = datetime.fromtimestamp(seeded_at).strftime("%Y-%m-%d")
    assert swapped == [] and not outcome.swapped
    assert lines[-1] == (f"docs refresh failed: no page could be fetched (2 failed); "
                         f"using cache from {date}")
    assert not (tmp_path / "docs-v1" / MANIFEST_FILE).exists()  # retried next start
    assert "redact=pci" in DocsCache(tmp_path).read(REDACT)


def test_loader_error_never_raises(tmp_path: Path) -> None:
    index = _seed(tmp_path)

    async def broken(*args: Any, **kwargs: Any):
        raise RuntimeError("boom with a secret-looking message")

    outcome, swapped, lines = _refresh(tmp_path, index, None, _later(10), load=broken)
    assert outcome is None and swapped == []
    assert lines[-1].startswith("docs refresh failed: RuntimeError; using cache from ")
    assert "boom" not in lines[-1]


def test_deadline_cut_keeps_the_cache_stale(tmp_path: Path) -> None:
    index = _seed(tmp_path)
    clock = _later(10)
    release = threading.Event()

    def redaction_hangs(url: str) -> FetchResult:
        if url == REDACT:
            release.wait(5)
            return FetchResult("")
        return FetchResult("# Diarization\n\nChanged.\n")

    started = time.monotonic()
    try:
        outcome, swapped, lines = _refresh(tmp_path, index, redaction_hangs, clock,
                                           deadline_s=0.3)
    finally:
        release.set()
    assert time.monotonic() - started < 2
    assert (outcome.pages, outcome.changed, outcome.failed, outcome.timed_out) == (1, 1, 0, 1)
    assert lines[-1] == ("docs refreshed: 1 pages (1 changed, 0 failed, "
                         "1 not refreshed (deadline))")
    assert len(swapped) == 1 and "redact=pci" in _texts(swapped[0])
    # incomplete: no manifest, so the cache is still stale and the next start refreshes again
    assert not (tmp_path / "docs-v1" / MANIFEST_FILE).exists()
    again = FakeFetch({**V1, DIAR: "# Diarization\n\nChanged.\n"})
    outcome, _, _ = _refresh(tmp_path, swapped[0], again, clock)
    assert outcome is not None and sorted(again.calls) == sorted([DIAR, REDACT])
    assert DocsCache(tmp_path).refreshed_at() == clock()


def test_deadline_cutting_every_page_is_a_failure(tmp_path: Path) -> None:
    index = _seed(tmp_path)
    release = threading.Event()

    def hanging(url: str) -> FetchResult:
        release.wait(5)
        return FetchResult("")

    try:
        outcome, swapped, lines = _refresh(tmp_path, index, hanging, _later(10), deadline_s=0.2)
    finally:
        release.set()
    assert swapped == [] and outcome.timed_out == 2 and outcome.failed == 0
    assert lines[-1].startswith("docs refresh failed: no page could be fetched "
                                "(0 failed, 2 not refreshed (deadline))")


# ---------- internal knowledge and swapping ----------

def test_internal_chunks_are_carried_over(tmp_path: Path) -> None:
    docs = _seed(tmp_path)
    note = Chunk(url=f"{NOTE_URL_PREFIX}tips", title="Tips", text="Internal tip.", topic="")
    faq = faq_chunks([{"id": "bbbb222222", "question": "Is there a tip?",
                       "current_answer": "Yes.", "answer_status": "Verified"}])
    current = DocsIndex([*docs.chunks, note, *faq])
    _, swapped, _ = _refresh(tmp_path, current,
                             FakeFetch({**V1, DIAR: "# Diarization\n\nNew.\n"}), _later(10))
    assert note in swapped[0].chunks and faq[0] in swapped[0].chunks
    assert sum(c.url == DIAR for c in swapped[0].chunks) == 1  # docs are replaced, not doubled


def test_faq_chunks_and_hints_survive_a_swap(tmp_path: Path) -> None:
    docs = _seed(tmp_path)
    question = "Which setting labels each speaker in a recording?"
    rows = [{"id": "cccc333333", "question": question,
             "current_answer": "Use speaker labels.", "answer_status": "Verified",
             "doc_hints": [DIAR]}]
    current = DocsIndex([*docs.chunks, *faq_chunks(rows)])
    search, retriever = cli.make_retriever(current, True, faq_hints(rows))
    before = retriever.search(question, 2)
    assert is_faq_chunk(before[0]) and before[1].url == DIAR
    assert "label speakers" in before[1].text
    fetch = FakeFetch({**V1, DIAR: "# Diarization\n\nRefreshed: diarize=true per word.\n"})
    _refresh(tmp_path, current, fetch, _later(10), swap=cli.index_swapper(search, retriever))
    assert search.index is retriever.index and search.index is not current
    after = retriever.search(question, 2)
    assert is_faq_chunk(after[0]) and after[1].url == DIAR  # the hint still resolves
    assert "Refreshed" in after[1].text  # ... to the new page's chunk
    assert any(c in search.index.chunks for c in after[1:])


def _index(word: str, n: int) -> DocsIndex:
    return DocsIndex([
        Chunk(url=f"https://developers.deepgram.com/docs/{word}-{i}", title=f"{word} {i}",
              text=f"diarization speakers {word} {i}", topic="Speech-to-text")
        for i in range(n)
    ])


def test_search_during_rebuild_uses_old_index_then_new(tmp_path: Path) -> None:
    index = _seed(tmp_path)
    search = CallSearch(index)
    gate = threading.Event()
    seen: list[str] = []

    def slow_fetch(url: str) -> FetchResult:
        gate.wait(5)
        return FetchResult(f"# Page\n\nRefreshed diarization text for {url}.\n")

    async def main() -> None:
        task = asyncio.create_task(refresh_docs(
            SOURCES, cache_dir=tmp_path, current=index, swap=search.swap_index,
            status=lambda line: None, fetch=slow_fetch, clock=_later(10)))
        for _ in range(5):  # the refresh is in flight: every search sees the old index
            await asyncio.sleep(0.01)
            seen.extend(c.text for c in search.search("diarization speakers"))
        assert search.swaps == 0
        gate.set()
        await task
        seen.append("--")
        seen.extend(c.text for c in search.search("diarization speakers"))

    asyncio.run(main())
    before, after = "\n".join(seen).split("--")
    assert "Refreshed" not in before and "label speakers" in before
    assert "Refreshed diarization text" in after and search.swaps == 1


def test_concurrent_swaps_never_mix_indexes() -> None:
    old, new = _index("alpha", 9), _index("beta", 3)
    search = CallSearch(old)
    stop = threading.Event()
    mixed: list[set[str]] = []

    def reader() -> None:
        while not stop.is_set():
            words = {c.title.split()[0] for c in search.search("diarization speakers", 6)}
            if len(words) > 1:
                mixed.append(words)

    thread = threading.Thread(target=reader)
    thread.start()
    try:
        for i in range(300):
            search.swap_index(new if i % 2 == 0 else old)
            time.sleep(0.0005)
    finally:
        stop.set()
        thread.join(5)
    assert mixed == []


def test_interim_candidates_from_old_index_are_dropped_after_swap() -> None:
    old, new = _index("alpha", 9), _index("beta", 2)  # old positions don't exist in new
    search = CallSearch(old, debounce_s=0.0)
    search.observe(TranscriptEvent(speaker="customer", text="diarization speakers alpha 8",
                                   is_final=False))
    assert search.candidates
    search.swap_index(new)
    assert search.candidate_chunks() == []
    text = "diarization speakers alpha 8"
    search.observe(TranscriptEvent(speaker="customer", text=text, is_final=True,
                                   utterance_end=True))
    results = search.search(text)
    assert results and all(c.title.startswith("beta") for c in results)


# ---------- cancellation (Ctrl-C) ----------

def test_cancel_during_refresh_returns_fast(tmp_path: Path) -> None:
    index = _seed(tmp_path)
    release = threading.Event()
    called = threading.Event()
    swapped: list[DocsIndex] = []

    def hanging(url: str) -> FetchResult:
        called.set()
        release.wait(10)
        return FetchResult("")

    async def main() -> float:
        task = asyncio.create_task(refresh_docs(
            SOURCES, cache_dir=tmp_path, current=index, swap=swapped.append,
            status=lambda line: None, fetch=hanging, clock=_later(10), deadline_s=None))
        while not called.is_set():
            await asyncio.sleep(0.01)
        started = time.monotonic()
        await cli.stop_task(task)
        assert task.cancelled()
        return time.monotonic() - started

    try:
        elapsed = asyncio.run(main())
    finally:
        release.set()
    assert elapsed < 0.5 and swapped == []


# ---------- settings and cli wiring ----------

def _cli_args(tmp_path: Path, *extra: str):
    args = cli.build_parser().parse_args(["--live", "--cache-dir", str(tmp_path), *extra])
    cli.apply_profile(args, load_profile("appeng", cli.default_profiles_dir()), {})
    return args


def _profile(profiles_dir: Path, name: str, settings: str) -> None:
    directory = profiles_dir / name
    directory.mkdir(parents=True)
    (directory / "profile.toml").write_text(PROFILE_BASE + settings, encoding="utf-8")
    (directory / "aud.md").write_text("Reader\n", encoding="utf-8")
    (profiles_dir / "s.csv").write_text("url,title,type,customer_safe,notes\n", encoding="utf-8")


def test_flag_and_profile_setting(tmp_path: Path) -> None:
    assert _cli_args(tmp_path).auto_refresh is True
    assert _cli_args(tmp_path, "--no-auto-refresh").auto_refresh is False
    _profile(tmp_path / "p", "off", "[settings]\nauto_refresh = false\n")
    profile = load_profile("off", tmp_path / "p")
    args = cli.build_parser().parse_args(["--live"])
    assert cli.apply_profile(args, profile, {}).auto_refresh is False
    _profile(tmp_path / "p", "bad", '[settings]\nauto_refresh = "yes"\n')
    with pytest.raises(ProfileError, match="auto_refresh must be true or false"):
        load_profile("bad", tmp_path / "p")


def test_auto_refresh_setting_reaches_args_through_a_package(tmp_path: Path) -> None:
    profiles, packages_dir = tmp_path / "profiles", tmp_path / "packages"
    _profile(profiles, "quiet", "[settings]\nauto_refresh = false\n")
    (packages_dir / "quiet").mkdir(parents=True)
    (packages_dir / "quiet" / "package.toml").write_text(
        'name = "quiet"\nversion = "1"\ndescription = "Test"\naudience = "Test"\n'
        'profile = "quiet"\n', encoding="utf-8")
    package = resolve_package("quiet", packages_dir, profiles)
    args = cli.build_parser().parse_args(["--live", "--package", "quiet"])
    assert cli.apply_package(args, package, {}).auto_refresh is False
    args = cli.build_parser().parse_args(["--live", "--package", "quiet"])
    assert cli.apply_package(args, resolve_package("appeng", cli.default_packages_dir(),
                                                   cli.default_profiles_dir()),
                             {}).auto_refresh is True


@pytest.mark.parametrize("extra", [("--no-auto-refresh",), ("--refresh-sources",)])
def test_start_docs_refresh_disabled(tmp_path: Path, allow_auto_refresh, extra) -> None:
    args = _cli_args(tmp_path, *extra)
    search = CallSearch(DocsIndex([]))
    assert cli.start_docs_refresh(args, SOURCES, search.index, search.swap_index, print) is None


@pytest.mark.parametrize("flag, deadline", [((), REFRESH_DEADLINE_S),
                                            (("--fetch-deadline", "900"), 900.0)])
def test_start_docs_refresh_wiring(
    tmp_path: Path, allow_auto_refresh, monkeypatch, flag, deadline
) -> None:
    args = _cli_args(tmp_path, *flag)
    search = CallSearch(DocsIndex([]))
    recorded: dict[str, Any] = {}

    async def fake_refresh(sources, **kwargs):
        recorded.update(kwargs, sources=sources)

    monkeypatch.setattr(cli, "refresh_docs", fake_refresh)
    swap = cli.index_swapper(search)

    async def main() -> None:
        await cli.start_docs_refresh(args, SOURCES, search.index, swap, print)

    asyncio.run(main())
    assert recorded["sources"] == SOURCES and recorded["cache_dir"] == tmp_path
    assert recorded["current"] is search.index and recorded["swap"] is swap
    assert recorded["deadline_s"] == deadline  # background budget, not the startup one
    assert recorded["load"] is cli.load_docs_index


def test_index_swapper_swaps_each_target_once() -> None:
    calls: list[str] = []

    class Target:
        def __init__(self, name: str) -> None:
            self.name = name

        def swap_index(self, index: DocsIndex) -> None:
            calls.append(self.name)

    a, b = Target("a"), Target("b")
    cli.index_swapper(a, object(), b, a)(DocsIndex([]))
    assert calls == ["a", "b"]


def test_refresh_starts_after_startup_and_never_blocks_the_card(
    cli_replay, allow_auto_refresh, monkeypatch, capsys
) -> None:
    events: list[str] = []
    started = asyncio.Event()

    async def hanging_refresh(sources, *, status, **kwargs):
        events.append("refresh started")
        status("docs cache is 9 days old — refreshing in background…")
        started.set()
        try:
            await asyncio.Future()  # never finishes on its own
        except asyncio.CancelledError:
            events.append("refresh cancelled")
            raise

    async def wait_for_refresh() -> None:
        await asyncio.wait_for(started.wait(), 2)

    monkeypatch.setattr(cli, "refresh_docs", hanging_refresh)
    cli_replay["stt"].action = wait_for_refresh
    assert cli.main(cli_replay["argv"]()) == 0
    out = capsys.readouterr().out
    assert events == ["refresh started", "refresh cancelled"]
    assert out.index("replaying") < out.index("docs cache is 9 days old")  # after startup
    assert f"Q: {cli_replay['question']}" in out  # the card was not blocked
    assert out.rstrip().endswith("replay finished")


def test_refresh_sources_flag_unchanged(cli_replay, allow_auto_refresh, monkeypatch) -> None:
    calls: list[Any] = []

    async def fake_refresh(*args, **kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(cli, "refresh_docs", fake_refresh)
    assert cli.main(cli_replay["argv"]("--refresh-sources")) == 0
    assert cli_replay["index_kwargs"]["refresh"] is True and calls == []
    assert cli.main(cli_replay["argv"]("--no-auto-refresh")) == 0
    assert cli_replay["index_kwargs"]["refresh"] is False and calls == []
