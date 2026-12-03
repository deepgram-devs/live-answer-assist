"""T36 edge cases: manifest robustness, staleness boundary, swap errors, stop_task, FAQ hint swap.

Fake fetcher and clock only, no network.
"""

from __future__ import annotations

import asyncio
import json
import time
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
from live_answer_assist.engine.docs_refresh import DAY_S, REFRESH_CONCURRENCY, refresh_docs
from live_answer_assist.engine.faq import FaqHintRetriever, faq_chunks, faq_hints
from live_answer_assist.engine.knowledge import FetchResult
from live_answer_assist.engine.search import CallSearch
from live_answer_assist.engine.sources import Source
from live_answer_assist.events import TranscriptEvent

DIAR = "https://developers.deepgram.com/docs/diarization"
REDACT = "https://developers.deepgram.com/docs/redaction"
SOURCES = [
    Source(url=DIAR, title="Diarization", type="docs", topic="Speech-to-text"),
    Source(url=REDACT, title="Redaction", type="docs", topic="Speech-to-text"),
]
V1 = {DIAR: "# Diarization\n\nSet diarize=true to label speakers.\n",
      REDACT: "# Redaction\n\nSet redact=pci to remove card numbers.\n"}


def _fetch(pages: dict[str, str | None]):
    calls: list[str] = []

    def fetch(url: str) -> FetchResult:
        calls.append(url)
        text = pages.get(url)
        return FetchResult(text) if text else FetchResult("", "HTTPError 503")

    fetch.calls = calls  # type: ignore[attr-defined]
    return fetch


def _seed(cache_dir: Path) -> DocsIndex:
    return asyncio.run(load_docs_index(SOURCES, cache_dir=cache_dir, fetch=_fetch(V1))).index


def _run(cache_dir: Path, current: DocsIndex, fetch: Any, clock: Any, **kw: Any):
    swapped: list[DocsIndex] = []
    lines: list[str] = []
    kw.setdefault("swap", swapped.append)
    outcome = asyncio.run(refresh_docs(SOURCES, cache_dir=cache_dir, current=current,
                                       status=lines.append, fetch=fetch, clock=clock, **kw))
    return outcome, swapped, lines


# ---------- manifest ----------

def test_normal_startup_never_writes_a_manifest(tmp_path: Path) -> None:
    _seed(tmp_path)
    assert not (tmp_path / "docs-v1" / MANIFEST_FILE).exists()


def test_refresh_load_writes_manifest_with_counts(tmp_path: Path) -> None:
    asyncio.run(load_docs_index(SOURCES, cache_dir=tmp_path, refresh=True,
                                fetch=_fetch(V1), clock=lambda: 1234.5))
    entry = json.loads((tmp_path / "docs-v1" / MANIFEST_FILE).read_text())
    assert entry["refreshed_at"] == 1234.5 and entry["pages"] == 2
    assert entry["statuses"].get("fetched") == 2 and sum(entry["statuses"].values()) == 2


def test_refresh_load_with_half_the_pages_failed_writes_no_manifest(tmp_path: Path) -> None:
    asyncio.run(load_docs_index(SOURCES, cache_dir=tmp_path, refresh=True,
                                fetch=_fetch({DIAR: V1[DIAR], REDACT: None}),
                                clock=lambda: 1234.5))
    assert not (tmp_path / "docs-v1" / MANIFEST_FILE).exists()  # 1/2 < 80%


@pytest.mark.parametrize("content", ["not json", "{}", '{"refreshed_at": "soon"}',
                                     '{"refreshed_at": null}', "[1, 2]"])
def test_corrupt_manifest_falls_back_to_page_mtime(tmp_path: Path, content: str) -> None:
    _seed(tmp_path)
    cache = DocsCache(tmp_path)
    (cache.dir / MANIFEST_FILE).write_text(content, encoding="utf-8")
    oldest = min(p.stat().st_mtime for p in cache.dir.glob("*.md"))
    assert cache.refreshed_at() == pytest.approx(oldest)


def test_refreshed_at_missing_dir_is_none(tmp_path: Path) -> None:
    assert DocsCache(tmp_path / "nowhere").refreshed_at() is None


def test_stray_manifest_temp_file_is_removed(tmp_path: Path) -> None:
    _seed(tmp_path)
    cache = DocsCache(tmp_path)
    stray = cache.dir / f"{MANIFEST_FILE}.tmp"
    stray.write_text("{}", encoding="utf-8")
    keep = cache.dir / "other.json.tmp"
    keep.write_text("x", encoding="utf-8")
    assert cache.remove_stray_temp_files() == 1
    assert not stray.exists() and keep.exists()


# ---------- staleness boundary and status text ----------

def test_exactly_seven_days_is_stale(tmp_path: Path) -> None:
    index = _seed(tmp_path)
    DocsCache(tmp_path).write_manifest(1000.0, {DIAR: "fetched"})
    outcome, _, lines = _run(tmp_path, index, _fetch(V1), lambda: 1000.0 + 7 * DAY_S)
    assert outcome is not None
    assert lines[0] == "docs cache is 7 days old — refreshing in background…"
    # the first run wrote a fresh manifest at its own clock; rewrite to test the boundary
    DocsCache(tmp_path).write_manifest(1000.0, {DIAR: "fetched"})
    outcome, _, lines = _run(tmp_path, index, _fetch(V1), lambda: 1000.0 + 7 * DAY_S - 1)
    assert outcome is None and lines == []


def test_custom_stale_after_and_concurrency_reach_loader(tmp_path: Path) -> None:
    index = _seed(tmp_path)
    seen: dict[str, Any] = {}

    async def spy_load(sources, **kw):
        seen.update(kw)
        return await load_docs_index(sources, **kw)

    outcome, _, _ = _run(tmp_path, index, _fetch(V1), lambda: time.time() + 2 * DAY_S,
                         stale_after_s=DAY_S, load=spy_load)
    assert outcome is not None
    assert seen["refresh"] is True and seen["concurrency"] == REFRESH_CONCURRENCY


def test_age_check_error_never_raises(tmp_path: Path, monkeypatch) -> None:
    _seed(tmp_path)

    def broken(self):
        raise RuntimeError("disk gone")

    monkeypatch.setattr(DocsCache, "refreshed_at", broken)
    outcome, swapped, lines = _run(tmp_path, DocsIndex([]), _fetch(V1),
                                   lambda: time.time() + 30 * DAY_S)
    assert outcome is None and swapped == [] and lines == []


def test_swap_error_is_reported_not_raised(tmp_path: Path) -> None:
    index = _seed(tmp_path)

    def bad_swap(new: DocsIndex) -> None:
        raise ValueError("nope")

    outcome, _, lines = _run(tmp_path, index, _fetch({**V1, DIAR: "# D\n\nChanged.\n"}),
                             lambda: time.time() + 10 * DAY_S, swap=bad_swap)
    assert outcome is None
    assert lines[-1].startswith("docs refresh failed: ValueError; using cache from ")


def test_non_docs_sources_are_not_fetched(tmp_path: Path) -> None:
    blog = Source(url="https://deepgram.com/learn/some-post", title="Blog", type="blog",
                  topic="Speech-to-text")
    asyncio.run(load_docs_index(SOURCES, cache_dir=tmp_path, fetch=_fetch(V1)))
    fetch = _fetch(V1)
    asyncio.run(refresh_docs([*SOURCES, blog], cache_dir=tmp_path,
                             current=DocsIndex([]), swap=lambda i: None,
                             status=lambda s: None, fetch=fetch,
                             clock=lambda: time.time() + 10 * DAY_S))
    assert sorted(fetch.calls) == sorted([DIAR, REDACT])


# ---------- stop_task ----------

def test_stop_task_none_and_finished_and_failed() -> None:
    async def main() -> None:
        await cli.stop_task(None)

        async def ok() -> int:
            return 1

        async def boom() -> None:
            raise RuntimeError("x")

        done = asyncio.create_task(ok())
        await done
        await cli.stop_task(done)
        failed = asyncio.create_task(boom())
        await asyncio.sleep(0)
        await cli.stop_task(failed)  # swallowed, never raises at shutdown

    asyncio.run(main())


# ---------- search swap details ----------

def _index(word: str, n: int, topic: str = "Speech-to-text") -> DocsIndex:
    return DocsIndex([
        Chunk(url=f"https://developers.deepgram.com/docs/{word}-{i}", title=f"{word} {i}",
              text=f"diarization speakers {word} {i}", topic=topic)
        for i in range(n)
    ])


def test_prepared_candidates_finished_before_swap_are_dropped() -> None:
    old, new = _index("alpha", 9), _index("beta", 2)
    search = CallSearch(old, debounce_s=0.0)
    text = "diarization speakers alpha 8"
    search.observe(TranscriptEvent(speaker="customer", text=text, is_final=False))
    search.observe(TranscriptEvent(speaker="customer", text=text, is_final=True,
                                   utterance_end=True))
    search.swap_index(new)
    results = search.search(text)  # must not index new with old positions (IndexError)
    assert results and all(c.title.startswith("beta") for c in results)


def test_topic_scores_carry_over_a_swap() -> None:
    search = CallSearch(_index("alpha", 3))
    search.search("diarization speakers alpha")
    before = search.topic_scores()
    assert before
    search.swap_index(_index("beta", 3))
    assert search.topic_scores() == before


# ---------- FaqHintRetriever.swap_index ----------

class _Inner:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks

    def search(self, query, k, *, context="", topics=()):
        return list(self.chunks)[:k]


def test_faq_hint_swap_respects_allowed_filter_and_new_pages() -> None:
    rows = [{"id": "dddd444444", "question": "Which setting labels speakers?",
             "current_answer": "Speaker labels.", "answer_status": "Verified",
             "doc_hints": [DIAR, REDACT]}]
    faq = faq_chunks(rows)
    old = DocsIndex([Chunk(url=DIAR, title="Diarization", text="old diarize text",
                           topic="Speech-to-text")])
    retriever = FaqHintRetriever(_Inner(faq), old, faq_hints(rows),
                                 allowed=lambda url: url != REDACT)
    first = retriever.search("labels speakers", 5)
    assert [c.url for c in first[1:]] == [DIAR] and first[1].text == "old diarize text"
    new = DocsIndex([
        Chunk(url=REDACT, title="Redaction", text="redact text", topic="Speech-to-text"),
        Chunk(url=DIAR, title="Diarization", text="new diarize text", topic="Speech-to-text"),
    ])
    retriever.swap_index(new)
    assert retriever.index is new
    after = retriever.search("labels speakers", 5)
    assert [c.url for c in after[1:]] == [DIAR]  # REDACT still filtered after the swap
    assert after[1].text == "new diarize text" and after[1] is new.chunks[1]
