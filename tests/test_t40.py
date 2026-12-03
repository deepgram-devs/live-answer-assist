"""T40: semantic search default on + cold-start fixes, and deferred nits (docs refresh manifest
threshold, FAQ commitment marker, cache prefix, redirect log URL redaction).

Fake embedder, fetcher, clock and LLM only: no model, no download, no network, no keys.
"""

from __future__ import annotations

import asyncio
import os
import re
import time
from pathlib import Path
from typing import Any, Sequence

import pytest

from live_answer_assist import cli
from live_answer_assist.engine import semantic as semantic_mod
from live_answer_assist.engine.answer import CardPipeline, Prompts
from live_answer_assist.engine.docs_index import (
    DOC_FETCH_FAILED,
    DOC_FETCHED,
    DOC_LINK_ONLY,
    DOC_STALE,
    MANIFEST_FILE,
    Chunk,
    DocsCache,
    DocsIndex,
    load_docs_index,
    refresh_complete,
)
from live_answer_assist.engine.docs_refresh import DAY_S, refresh_docs
from live_answer_assist.engine.faq import OMITTED_MARKER, faq_chunk, faq_chunks, strip_commitments
from live_answer_assist.engine.guards import check_card
from live_answer_assist.engine.knowledge import FetchResult
from live_answer_assist.engine.notes import NoteCappedRetriever, with_notes
from live_answer_assist.engine.search import CallSearch
from live_answer_assist.engine.semantic import EmbeddingStore, SemanticSearch
from live_answer_assist.engine.sources import Allowlist, Source, load_sources
from live_answer_assist.events import TranscriptEvent
from live_answer_assist.redirect_log import redact_links
from tests.fakes import FakeLlm, critic_json

REPO = Path(__file__).resolve().parent.parent


# ---------- fakes ----------

class CountingEmbedder:
    """Deterministic vectors; records embedded texts and queries. `on_batch(n)` runs after
    each document batch (n = batches so far)."""

    model = "fake-model"

    def __init__(self, on_batch: Any = None) -> None:
        self.documents: list[str] = []
        self.queries: list[str] = []
        self.batches = 0
        self.on_batch = on_batch

    @staticmethod
    def vector(text: str) -> list[float]:
        return [float(len(text) % 7 + 1), float(sum(map(ord, text)) % 11 + 1), 1.0]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.documents.extend(texts)
        self.batches += 1
        if self.on_batch is not None:
            self.on_batch(self.batches)
        return [self.vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return self.vector(text)


def _chunks(n: int) -> list[Chunk]:
    return [Chunk(url=f"https://developers.deepgram.com/docs/p{i}", title=f"Page {i}",
                  text=f"Feature number {i} works with streaming audio.", seq=0)
            for i in range(n)]


BATCH = semantic_mod.EMBED_BATCH


# ---------- A1: incremental saves ----------

def test_closing_mid_build_keeps_partial_vectors_and_next_build_embeds_the_rest(
    tmp_path: Path,
) -> None:
    store = EmbeddingStore(tmp_path / "emb", "appeng")
    index = DocsIndex(_chunks(BATCH * 3 + 5))
    holder: dict[str, SemanticSearch] = {}

    def close_after_two(batches: int) -> None:
        if batches == 2:
            holder["s"].close()  # e.g. the app quits during the first-run build

    first_embedder = CountingEmbedder(close_after_two)
    first = SemanticSearch(lambda: first_embedder, store=store)
    holder["s"] = first
    assert first.load()
    assert first.build(index) is None  # stopped before finishing
    assert first.error == ""
    assert len(first_embedder.documents) == BATCH * 2
    assert len(store.load("fake-model")) == BATCH * 2  # the partial work is on disk

    second_embedder = CountingEmbedder()
    second = SemanticSearch(lambda: second_embedder, store=store)
    assert second.load()
    assert second.missing_count(index) == BATCH + 5
    assert second.build(index) is not None
    assert len(second_embedder.documents) == BATCH + 5  # only the rest
    assert not set(second_embedder.documents) & set(first_embedder.documents)
    assert len(store.load("fake-model")) == len(index.chunks)


def test_long_build_saves_progress_periodically(tmp_path: Path) -> None:
    store = EmbeddingStore(tmp_path / "emb", "appeng")
    index = DocsIndex(_chunks(BATCH * 4))
    now = [0.0]
    saved_during: list[int] = []

    def tick(batches: int) -> None:
        now[0] += semantic_mod.SAVE_EVERY_S / 2 + 0.1  # a save every second batch
        saved_during.append(len(store.load("fake-model")))

    embedder = CountingEmbedder(tick)
    semantic = SemanticSearch(lambda: embedder, store=store, clock=lambda: now[0])
    assert semantic.load() and semantic.build(index) is not None
    # (read inside the batch, i.e. before that batch's own save)
    assert saved_during == [0, 0, BATCH * 2, BATCH * 2]
    assert len(store.load("fake-model")) == BATCH * 4


def test_missing_count_off_unloaded_and_ready() -> None:
    index = DocsIndex(_chunks(3))
    semantic = SemanticSearch(CountingEmbedder)
    assert semantic.missing_count(index) == 0  # not loaded
    assert semantic.load()
    assert semantic.missing_count(index) == 3
    assert semantic.build(index) is not None
    assert semantic.missing_count(index) == 0


def test_build_error_keeps_vectors_embedded_before_it(tmp_path: Path) -> None:
    store = EmbeddingStore(tmp_path / "emb", "appeng")
    index = DocsIndex(_chunks(BATCH * 2))

    def boom(batches: int) -> None:
        if batches == 2:
            raise RuntimeError("onnx")

    semantic = SemanticSearch(lambda: CountingEmbedder(boom), store=store)
    assert semantic.load() and semantic.build(index) is None
    assert semantic.error.startswith("embedding the docs failed")
    assert len(store.load("fake-model")) == BATCH


# ---------- A2: ONNX thread cap ----------

def test_embed_threads_is_half_the_cores() -> None:
    assert cli.EMBED_THREADS == max(1, (os.cpu_count() or 2) // 2)
    assert cli.EMBED_THREADS >= 1


# ---------- A3/A5: status lines ----------

def test_loading_status_first_run_and_partial() -> None:
    assert cli._loading_status(4947, 4947) == (
        "semantic search loading in background (4947 chunks to embed, first run takes a few "
        "minutes; keyword search until then)")
    assert cli._loading_status(12, 5000) == (
        "semantic search loading in background (12 of 5000 chunks to embed; keyword search "
        "until then)")


def test_prepare_semantic_no_loading_line_when_cached(tmp_path: Path) -> None:
    store = EmbeddingStore(tmp_path / "emb", "appeng")
    index = DocsIndex(_chunks(4))
    assert SemanticSearch(CountingEmbedder, store=store).load()
    warm = SemanticSearch(CountingEmbedder, store=store)
    warm.load()
    warm.build(index)
    lines: list[str] = []
    assert asyncio.run(cli.prepare_semantic(SemanticSearch(CountingEmbedder, store=store),
                                            index, lines.append))
    assert len(lines) == 1 and lines[0].startswith("semantic search ready in ")
    assert lines[0].endswith("(4 docs chunks, 0 newly embedded)")


def test_prepare_semantic_counts_docs_and_internal_chunks() -> None:
    faq = faq_chunks([{"id": "f1", "question": "Can widgets hum?", "current_answer": "Yes.",
                       "answer_status": "Verified"}])
    index = with_notes(DocsIndex(_chunks(3)), faq)
    lines: list[str] = []
    assert asyncio.run(cli.prepare_semantic(SemanticSearch(CountingEmbedder), index,
                                            lines.append))
    assert lines[0] == ("semantic search loading in background (4 chunks to embed, first run "
                        "takes a few minutes; keyword search until then)")
    assert lines[1].endswith("(3 docs + 1 FAQ/notes chunks, 4 newly embedded)")


def test_knowledge_line_says_docs_chunks() -> None:
    from live_answer_assist.engine.docs_index import LoadedDocs
    docs = LoadedDocs(index=DocsIndex(_chunks(2)), statuses={"a": "cached"}, elapsed_s=0.0)
    assert cli._knowledge_status(docs).endswith("; 2 docs chunks)")


# ---------- A4: no prefetch until the current index is embedded ----------

def _customer(text: str, final: bool = False) -> TranscriptEvent:
    return TranscriptEvent(speaker="customer", text=text, is_final=final, utterance_end=False)


def test_interim_prefetch_waits_for_the_current_index() -> None:
    index = DocsIndex(_chunks(3))
    embedder = CountingEmbedder()
    semantic = SemanticSearch(lambda: embedder)
    assert semantic.load()  # loaded, not built: the build would compete with the queries
    search = CallSearch(index, semantic=semantic, clock=lambda: 0.0)
    search.observe(_customer("does streaming"))
    search.observe(_customer("does streaming work", final=True))
    assert embedder.queries == []
    assert semantic.build(index) is not None
    search.observe(_customer("does streaming work with", final=True))
    assert embedder.queries  # ready: interim text is embedded now
    # A refreshed index that isn't embedded yet: no prefetch again.
    embedder.queries.clear()
    search.swap_index(DocsIndex(_chunks(4)))
    search.observe(_customer("and with batch", final=True))
    assert embedder.queries == []


# ---------- A6: default on, extra not installed ----------

def test_default_is_on_in_source() -> None:
    source = (REPO / "live_answer_assist" / "cli.py").read_text(encoding="utf-8")
    assert re.search(r"^DEFAULT_SEMANTIC = True$", source, re.MULTILINE)


def test_default_on_without_fastembed_is_one_line_and_keyword_search(
    cli_replay, monkeypatch, capsys,
) -> None:
    monkeypatch.setattr(cli, "DEFAULT_SEMANTIC", True)
    real_find_spec = cli.importlib.util.find_spec
    monkeypatch.setattr(cli.importlib.util, "find_spec",
                        lambda name: None if name == "fastembed" else real_find_spec(name))
    assert cli.main(cli_replay["argv"]()) == 0
    captured = capsys.readouterr()
    lines = [line for line in captured.out.splitlines() if "semantic" in line]
    assert lines == ["semantic search off: install with pip install -e '.[semantic]' "
                     "(keyword search only)"]
    assert f"Q: {cli_replay['question']}" in captured.out
    assert "Traceback" not in captured.err and "error" not in captured.err.lower()


def test_default_on_passes_thread_cap_to_the_model(cli_replay, monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "DEFAULT_SEMANTIC", True)
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: object())
    seen: list[dict[str, Any]] = []

    def fake(cache_dir: Path, **kw: Any) -> CountingEmbedder:
        seen.append(kw)
        return CountingEmbedder()

    async def settle() -> None:
        await asyncio.sleep(0.2)

    monkeypatch.setattr(cli, "FastEmbedder", fake)
    cli_replay["stt"].action = settle
    assert cli.main(cli_replay["argv"]()) == 0
    out = capsys.readouterr().out
    assert seen == [{"threads": cli.EMBED_THREADS}]
    assert "semantic search loading in background (1 chunks to embed" in out
    assert "semantic search ready in" in out


# ---------- B: docs refresh manifest needs >= 80% fetched ----------

def test_refresh_complete_threshold() -> None:
    five = {f"u{i}": DOC_FETCHED for i in range(5)}
    assert refresh_complete(five, ())
    assert refresh_complete({**five, "u4": DOC_STALE}, ())  # 4/5 = 80%
    assert not refresh_complete({**five, "u3": DOC_STALE, "u4": DOC_FETCH_FAILED}, ())  # 60%
    assert refresh_complete({**five, "x": DOC_LINK_ONLY, "y": DOC_LINK_ONLY}, ())  # not counted
    assert not refresh_complete(five, ("u0",))  # any deadline cut
    assert not refresh_complete({"x": DOC_LINK_ONLY}, ())
    assert not refresh_complete({}, ())


PAGES = [f"https://developers.deepgram.com/docs/page-{i}" for i in range(5)]
FIVE = [Source(url=u, title=f"Page {i}", type="docs", topic="Speech-to-text")
        for i, u in enumerate(PAGES)]


def _fetch(pages: dict[str, str | None]):
    def fetch(url: str) -> FetchResult:
        text = pages.get(url)
        return FetchResult(text) if text else FetchResult("", "HTTPError 503")
    return fetch


def _seed_five(cache_dir: Path) -> DocsIndex:
    pages = {u: f"# Page\n\nOld text {i}.\n" for i, u in enumerate(PAGES)}
    return asyncio.run(load_docs_index(FIVE, cache_dir=cache_dir, fetch=_fetch(pages))).index


def _refresh_five(cache_dir: Path, current: DocsIndex, pages: dict[str, str | None], now: float):
    lines: list[str] = []
    swapped: list[DocsIndex] = []
    outcome = asyncio.run(refresh_docs(FIVE, cache_dir=cache_dir, current=current,
                                       swap=swapped.append, status=lines.append,
                                       fetch=_fetch(pages), clock=lambda: now))
    return outcome, swapped, lines


def test_refresh_with_four_of_five_pages_resets_the_age(tmp_path: Path) -> None:
    index = _seed_five(tmp_path)
    now = time.time() + 10 * DAY_S
    pages = {u: f"# Page\n\nNew text {i}.\n" for i, u in enumerate(PAGES)}
    pages[PAGES[4]] = None
    outcome, swapped, lines = _refresh_five(tmp_path, index, pages, now)
    assert outcome.swapped and lines[-1] == "docs refreshed: 4 pages (4 changed, 1 failed)"
    assert DocsCache(tmp_path).refreshed_at() == now


def test_refresh_with_three_of_five_pages_keeps_the_age(tmp_path: Path) -> None:
    index = _seed_five(tmp_path)
    seeded_at = DocsCache(tmp_path).refreshed_at()
    now = time.time() + 10 * DAY_S
    pages = {u: f"# Page\n\nNew text {i}.\n" for i, u in enumerate(PAGES[:3])}
    outcome, swapped, lines = _refresh_five(tmp_path, index, pages, now)
    assert outcome.swapped  # what did change is still used
    assert lines[-1] == ("docs refreshed: 3 pages (3 changed, 2 failed); too many pages "
                         "failed, retried next start")
    assert not (tmp_path / "docs-v1" / MANIFEST_FILE).exists()
    # no manifest: the age is the oldest page's (a failed page's), still stale next start
    assert DocsCache(tmp_path).refreshed_at() == pytest.approx(seeded_at, abs=60)
    assert now - DocsCache(tmp_path).refreshed_at() > 7 * DAY_S


def test_refresh_carries_over_internal_chunks_only(tmp_path: Path) -> None:
    index = _seed_five(tmp_path)
    faq = faq_chunks([{"id": "f1", "question": "Can widgets hum?", "current_answer": "Yes.",
                       "answer_status": "Verified"}])
    stray = Chunk(url="https://developers.deepgram.com/docs/removed-page", title="Gone",
                  text="A page no longer in the sources.")
    current = with_notes(DocsIndex([*index.chunks, stray]), faq)
    pages = {u: f"# Page\n\nNew text {i}.\n" for i, u in enumerate(PAGES)}
    _, swapped, _ = _refresh_five(tmp_path, current, pages, time.time() + 10 * DAY_S)
    urls = {c.url for c in swapped[0].chunks}
    assert faq[0].url in urls  # FAQ row carried over
    assert stray.url not in urls  # a non-internal, non-source chunk is not


# ---------- B: FAQ commitment marker ----------

def test_strip_commitments_marks_dropped_sentences() -> None:
    assert strip_commitments("Widgets hum. It costs $5 per month.") == (
        f"Widgets hum. {OMITTED_MARKER}")
    assert strip_commitments("Widgets hum. Use lang=eo.") == "Widgets hum. Use lang=eo."
    assert strip_commitments("It costs $5 per month.") == ""  # nothing safe left: no marker
    assert OMITTED_MARKER == "(pricing/roadmap details omitted)"


def test_faq_chunk_with_dropped_sentence_carries_the_marker_once() -> None:
    row = {"id": "f2", "question": "Can widgets hum?", "answer_status": "Verified",
           "current_answer": "Yes. Esperanto is on the roadmap.\nIt costs $5 per month."}
    chunk = faq_chunk(row)
    assert chunk is not None and chunk.text.endswith(f"\nYes. {OMITTED_MARKER}")
    assert chunk.text.count(OMITTED_MARKER) == 1


# ---------- B: prompt-cache prefix is the same with and without an FAQ hit ----------

DIAR = "https://developers.deepgram.com/docs/diarization"
Q_FAQ = "Can the widget endpoint return results in Esperanto?"
Q_DOCS = "How do I turn on speaker diarization?"


def test_cached_system_prefix_identical_for_faq_hit_and_docs_only_call() -> None:
    allowlist = Allowlist(load_sources(REPO / "sources.csv"))
    docs = [Chunk(url=DIAR, title="Speaker Diarization",
                  text="Set diarize=true to label each word with a speaker.")]
    row = {"id": "aaaa111111", "question": Q_FAQ, "answer_status": "Verified",
           "current_answer": "Yes, set lang=eo on the widget endpoint."}
    index = with_notes(DocsIndex(docs), faq_chunks([row]))
    prompts = Prompts(writer="WRITER", critic="CRITIC", writer_faq="FAQ RULES W",
                      critic_faq="FAQ RULES C")

    def calls(question: str, card: str) -> list[Any]:
        llm = FakeLlm(responses=[card, critic_json()])
        pipeline = CardPipeline(llm, knowledge_text="TOC", prompts=prompts,
                                retriever=NoteCappedRetriever(CallSearch(index)),
                                checker=lambda say, links: check_card(say, links, allowlist))
        asyncio.run(pipeline.run(f"[Customer] {question}", question))
        return llm.calls

    faq_calls = calls(Q_FAQ, f"QUESTION: {Q_FAQ}\nSAY THIS: Yes, set lang=eo.\nLINKS:\n"
                             "CONFIDENCE: High — none")
    docs_calls = calls(Q_DOCS, f"QUESTION: {Q_DOCS}\nSAY THIS: Set diarize=true.\nLINKS:\n"
                               f"- Speaker Diarization — {DIAR}\nCONFIDENCE: High — none")
    for faq_call, docs_call in zip(faq_calls, docs_calls):  # writer, then critic
        assert faq_call.system[-1]["text"].startswith("FAQ RULES")
        assert faq_call.system[:-2] == docs_call.system[:-1]  # cached prefix (TOC + rules)
        assert all("cache_control" in block for block in faq_call.system[:-2])
        assert "cache_control" not in faq_call.system[-2]  # retrieved block: not cached
    assert len(faq_calls) == len(docs_calls) == 2


# ---------- B: redirect log URL redaction keeps trailing punctuation ----------

@pytest.mark.parametrize("text, expected", [
    ("see https://evil.example.com/a).", "see [link])."),
    ("go to www.evil.io, then", "go to [link], then"),
    ("(example.com/docs?x=1)!", "([link])!"),
    ("is evil.example.com/path; ok?", "is [link]; ok?"),
    ("visit https://x.io/a:", "visit [link]:"),
    ("ends with x.com/", "ends with [link]"),
])
def test_redact_links_keeps_trailing_punctuation(text: str, expected: str) -> None:
    assert redact_links(text) == expected


def test_redact_links_still_removes_the_whole_url() -> None:
    out = redact_links("try https://evil.example.com/path?q=1&r=2#frag.")
    assert "evil" not in out and "frag" not in out and out.endswith("[link].")
