"""T39 semantic search: RRF fusion, hybrid CallSearch, fallback, embedding cache, index swap,
interim query embedding, latency and CLI wiring. All with a fake embedder (no model, no
download, no network). The real-model test is opt-in: DG_SEMANTIC_REAL=1.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import pytest

from live_answer_assist import cli
from live_answer_assist.engine.docs_index import Chunk, DocsIndex, tokenize
from live_answer_assist.engine.search import CallSearch
from live_answer_assist.engine.semantic import (
    RRF_K,
    EmbeddingStore,
    SemanticSearch,
    chunk_embed_text,
    content_key,
    rrf_merge,
)
from live_answer_assist.eval import scorecard
from live_answer_assist.events import TranscriptEvent
from live_answer_assist.profiles import ProfileError, parse_profile

REPO = Path(__file__).resolve().parent.parent

# Test-only "meaning" of words: words in one group map to the same vector dimension, so the
# fake embedder sees paraphrases that share no keyword. Not used by the product.
CONCEPTS = {
    "profanity": "profanity swear swearing curse bleep",
    "timestamp": "timestamp timestamps time start end",
    "word": "word words",
    "language": "language languages spanish french",
    "stream": "stream streaming live websocket realtime",
    "price": "price pricing cost",
}
_GROUP = {w: n for n, words in enumerate(CONCEPTS.values()) for w in words.split()}
DIM = len(CONCEPTS) + 1


class FakeEmbedder:
    """Bag-of-concepts vectors; counts calls. `fail_query`/`fail_docs` make it raise."""

    def __init__(self, model: str = "fake-model", *, fail_query: bool = False,
                 fail_docs: bool = False) -> None:
        self.model = model
        self.fail_query = fail_query
        self.fail_docs = fail_docs
        self.documents: list[str] = []
        self.queries: list[str] = []

    @staticmethod
    def vector(text: str) -> list[float]:
        vec = [0.0] * DIM
        for word in text.lower().replace("?", " ").split():
            vec[_GROUP.get(word, DIM - 1)] += 1.0 if word in _GROUP else 0.05
        return vec

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if self.fail_docs:
            raise RuntimeError("boom")
        self.documents.extend(texts)
        return [self.vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        if self.fail_query:
            raise RuntimeError("boom")
        self.queries.append(text)
        return self.vector(text)


PROFANITY = Chunk(url="https://developers.deepgram.com/docs/profanity-filter",
                  title="Profanity Filter", text="Set profanity_filter=true to remove profanity.",
                  seq=0)
TIMESTAMPS = Chunk(url="https://developers.deepgram.com/docs/word-timestamps",
                   title="Word timestamps",
                   text="Each word in the words array has start and end values.", seq=0)
LANGUAGE = Chunk(url="https://developers.deepgram.com/docs/language",
                 title="Language", text="Set language=es for Spanish.", seq=0)
STREAMING = Chunk(url="https://developers.deepgram.com/docs/live-streaming-audio",
                  title="Live streaming", text="Open a WebSocket and send audio.", seq=0)
CHUNKS = [PROFANITY, TIMESTAMPS, LANGUAGE, STREAMING]
PARAPHRASE = "how do I bleep out swear words"


def built(chunks: list[Chunk] = CHUNKS, embedder: FakeEmbedder | None = None,
          store: EmbeddingStore | None = None) -> tuple[DocsIndex, SemanticSearch, FakeEmbedder]:
    embedder = embedder or FakeEmbedder()
    semantic = SemanticSearch(lambda: embedder, store=store)
    index = DocsIndex(chunks)
    assert semantic.load()
    assert semantic.build(index) is not None
    return index, semantic, embedder


def customer(text: str, *, final: bool = False, end: bool = False) -> TranscriptEvent:
    return TranscriptEvent(speaker="customer", text=text, is_final=final or end,
                           utterance_end=end)


# ---------- RRF ----------

def test_rrf_merge_math() -> None:
    fused = rrf_merge([[1, 2, 3], [3, 1]], k=60)
    assert fused[1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[2] == pytest.approx(1 / 62)
    assert fused[3] == pytest.approx(1 / 63 + 1 / 61)
    assert sorted(fused, key=lambda i: -fused[i]) == [1, 3, 2]


def test_rrf_merge_defaults_and_edges() -> None:
    assert RRF_K == 60
    assert rrf_merge([]) == {}
    assert rrf_merge([[], [5]]) == {5: pytest.approx(1 / 61)}
    # a chunk ranked first by one list only ties a chunk ranked first by the other
    fused = rrf_merge([[1], [2]])
    assert fused[1] == fused[2]


# ---------- hybrid ranking ----------

def test_semantic_finds_paraphrase_bm25_misses() -> None:
    index, semantic, _ = built()
    bm25 = CallSearch(index).search(PARAPHRASE, 2)
    assert PROFANITY not in bm25  # no shared keyword
    hybrid_search = CallSearch(index, semantic=semantic)
    hybrid = hybrid_search.search(PARAPHRASE, 2)
    assert PROFANITY in hybrid
    assert hybrid_search.hybrid_searches == 1


def test_hybrid_keeps_strong_keyword_match() -> None:
    index, semantic, _ = built()
    results = CallSearch(index, semantic=semantic).search("websocket streaming audio", 1)
    assert results == [STREAMING]


def test_hybrid_keeps_per_page_cap_and_k() -> None:
    page = [Chunk(url=PROFANITY.url, title="Profanity Filter", text=f"profanity part {n}", seq=n)
            for n in range(6)]
    index, semantic, _ = built(page + CHUNKS[1:])
    results = CallSearch(index, semantic=semantic).search(PARAPHRASE, 5)
    assert len(results) <= 5
    assert sum(c.url == PROFANITY.url for c in results) <= index.max_per_page


def test_short_follow_up_is_embedded_with_context() -> None:
    index, semantic, embedder = built()
    CallSearch(index, semantic=semantic).search("what about that?", 3,
                                                context="do you support spanish")
    assert embedder.queries[-1] == "do you support spanish what about that?"
    long_query = "can live streaming transcribe spanish and french audio"
    CallSearch(index, semantic=semantic).search(long_query, 3, context="earlier turn")
    assert embedder.queries[-1] == long_query


# ---------- fallback ----------

def test_not_built_yet_is_bm25_only() -> None:
    embedder = FakeEmbedder()
    semantic = SemanticSearch(lambda: embedder)
    index = DocsIndex(CHUNKS)
    search = CallSearch(index, semantic=semantic)
    assert search.search(PARAPHRASE, 2) == CallSearch(index).search(PARAPHRASE, 2)
    assert search.hybrid_searches == 0
    assert semantic.load()  # loaded but this index not built: still BM25 only
    assert search.search(PARAPHRASE, 2) == CallSearch(index).search(PARAPHRASE, 2)
    assert embedder.queries == []


def test_missing_fastembed_turns_semantic_off() -> None:
    def missing() -> Any:
        raise ImportError("No module named 'fastembed'")

    semantic = SemanticSearch(missing)
    assert semantic.load() is False
    assert semantic.error == "fastembed is not installed (ImportError)"
    index = DocsIndex(CHUNKS)
    assert semantic.build(index) is None
    assert CallSearch(index, semantic=semantic).search(PARAPHRASE, 2) == \
        CallSearch(index).search(PARAPHRASE, 2)


def test_model_load_error_turns_semantic_off() -> None:
    def broken() -> Any:
        raise OSError("download failed")

    semantic = SemanticSearch(broken)
    assert semantic.load() is False and not semantic.enabled
    assert semantic.error == "model could not load (OSError)"


def test_docs_embedding_error_turns_semantic_off() -> None:
    semantic = SemanticSearch(lambda: FakeEmbedder(fail_docs=True))
    assert semantic.load()
    assert semantic.build(DocsIndex(CHUNKS)) is None
    assert semantic.error.startswith("embedding the docs failed")


def test_query_embedding_error_falls_back_without_raising() -> None:
    embedder = FakeEmbedder()
    index, semantic, _ = built(embedder=embedder)
    embedder.fail_query = True
    search = CallSearch(index, semantic=semantic)
    assert search.search(PARAPHRASE, 2) == CallSearch(index).search(PARAPHRASE, 2)
    assert semantic.error.startswith("query embedding failed") and not semantic.enabled
    embedder.fail_query = False
    assert search.search(PARAPHRASE, 2) == CallSearch(index).search(PARAPHRASE, 2)  # stays off


def test_wrong_query_dimension_falls_back() -> None:
    index, semantic, embedder = built()
    embedder.embed_query = lambda text: [1.0, 0.0]  # type: ignore[method-assign]
    assert CallSearch(index, semantic=semantic).search(PARAPHRASE, 2) == \
        CallSearch(index).search(PARAPHRASE, 2)
    assert semantic.error.startswith("semantic ranking failed")


def test_closed_build_stops() -> None:
    semantic = SemanticSearch(FakeEmbedder)
    assert semantic.load()
    semantic.close()
    assert semantic.build(DocsIndex(CHUNKS)) is None
    assert semantic.error == ""  # a shutdown is not an error


# ---------- embedding cache ----------

def test_cache_reuse_and_invalidation_by_content(tmp_path: Path) -> None:
    store = EmbeddingStore(tmp_path / "emb", "appeng")
    _, _, first = built(store=store)
    assert len(first.documents) == len(CHUNKS)
    # A new run: everything comes from the cache.
    _, second_search, second = built(store=store)
    assert second.documents == []
    # One chunk changed: only it is embedded again.
    changed = [CHUNKS[0], Chunk(url=TIMESTAMPS.url, title=TIMESTAMPS.title,
                                text="Word timings changed.", seq=0), *CHUNKS[2:]]
    _, _, third = built(changed, store=store)
    assert third.documents == [chunk_embed_text(changed[1])]
    # Another model: nothing reused.
    _, _, other = built(store=store, embedder=FakeEmbedder("other-model"))
    assert len(other.documents) == len(CHUNKS)


def test_same_run_rebuild_reuses_vectors_in_memory() -> None:
    index, semantic, embedder = built()
    before = len(embedder.documents)
    extra = Chunk(url="note:x", title="Internal note", text="bleep words", seq=0)
    new_index = DocsIndex([*CHUNKS, extra])
    assert semantic.build(new_index) is not None
    assert embedder.documents[before:] == [chunk_embed_text(extra)]
    assert semantic.ready_for(index) is not None and semantic.ready_for(new_index) is not None


def test_cache_file_is_private_and_has_no_text(tmp_path: Path) -> None:
    store = EmbeddingStore(tmp_path / "emb", "appeng")
    secret = Chunk(url="faq:1", title="Internal question", text="SECRETPHRASE answer", seq=0)
    built([*CHUNKS, secret], store=store)
    data = store.path.read_bytes()
    assert b"SECRETPHRASE" not in data and b"Internal question" not in data
    assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
    assert stat.S_IMODE(store.path.parent.stat().st_mode) == 0o700
    assert content_key("fake-model", chunk_embed_text(secret)).encode() in data


def test_corrupt_cache_is_ignored(tmp_path: Path) -> None:
    store = EmbeddingStore(tmp_path / "emb", "appeng")
    store.path.parent.mkdir(parents=True)
    store.path.write_bytes(b"garbage")
    _, _, embedder = built(store=store)
    assert len(embedder.documents) == len(CHUNKS)
    truncated = store.path.read_bytes()[:-8]
    store.path.write_bytes(truncated)
    _, _, again = built(store=store)
    assert len(again.documents) == len(CHUNKS)


def test_store_is_per_package(tmp_path: Path) -> None:
    a = EmbeddingStore(tmp_path, "appeng")
    b = EmbeddingStore(tmp_path, "sales")
    assert a.path != b.path
    assert EmbeddingStore(tmp_path, "../evil").path.parent == tmp_path


# ---------- index swap ----------

def test_swap_uses_new_index_once_built() -> None:
    index, semantic, _ = built()
    search = CallSearch(index, semantic=semantic)
    new_profanity = Chunk(url=PROFANITY.url, title="Profanity Filter",
                          text="profanity_filter=true masks profanity (updated).", seq=0)
    new_index = DocsIndex([new_profanity, *CHUNKS[1:]])
    search.swap_index(new_index)
    results = search.search(PARAPHRASE, 2)
    assert new_profanity not in results and search.hybrid_searches == 0  # BM25 until built
    assert semantic.build(new_index) is not None
    assert new_profanity in search.search(PARAPHRASE, 2)
    assert search.hybrid_searches == 1


def test_cli_semantic_swapper_embeds_then_swaps() -> None:
    index, semantic, embedder = built()
    swapped: list[DocsIndex] = []
    new_index = DocsIndex([*CHUNKS, Chunk(url="u", title="New page", text="new", seq=0)])

    async def scenario() -> None:
        pending: set[asyncio.Task[Any]] = set()
        swap = cli.semantic_swapper(semantic, None, swapped.append, pending)
        swap(new_index)
        assert swapped == []  # not before its vectors are ready
        await asyncio.gather(*pending)

    asyncio.run(scenario())
    assert swapped == [new_index]
    assert semantic.ready_for(new_index) is not None
    assert embedder.documents[-1] == "New page\nnew"


def test_cli_semantic_swapper_waits_for_startup_and_handles_off() -> None:
    swapped: list[DocsIndex] = []
    record = swapped.append
    assert cli.semantic_swapper(None, None, record, set()) is record
    broken = SemanticSearch(lambda: (_ for _ in ()).throw(OSError("no model")))
    index = DocsIndex(CHUNKS)

    async def scenario() -> None:
        startup = asyncio.create_task(cli.prepare_semantic(broken, index, lambda m: None))
        pending: set[asyncio.Task[Any]] = set()
        cli.semantic_swapper(broken, startup, swapped.append, pending)(index)
        await asyncio.gather(*pending)
        assert startup.done()

    asyncio.run(scenario())
    assert swapped == [index]  # semantic off: swapped anyway (BM25)


# ---------- interim query path ----------

def test_interim_transcripts_prefetch_the_query_vector() -> None:
    clock = [0.0]
    index, semantic, embedder = built()
    search = CallSearch(index, semantic=semantic, clock=lambda: clock[0])
    words = PARAPHRASE.split()
    for n in range(1, len(words)):
        clock[0] += 0.1
        search.observe(customer(" ".join(words[:n])))
    interim_queries = list(embedder.queries)
    assert interim_queries and len(interim_queries) < len(words) - 1  # debounced
    clock[0] += 0.05  # inside the debounce window: a segment final still prefetches
    search.observe(customer(PARAPHRASE, final=True))
    assert embedder.queries[-1] == PARAPHRASE
    calls = len(embedder.queries)
    search.observe(customer(PARAPHRASE, end=True))
    assert PROFANITY in search.search(PARAPHRASE, 2)
    assert len(embedder.queries) == calls  # the final search reused the cached vector


def test_rep_turns_and_no_semantic_never_embed() -> None:
    index, semantic, embedder = built()
    search = CallSearch(index, semantic=semantic)
    search.observe(TranscriptEvent(speaker="rep", text="let me check", is_final=True,
                                   utterance_end=True))
    assert embedder.queries == []
    plain = CallSearch(index)
    plain.observe(customer(PARAPHRASE, final=True))  # no semantic: nothing to call


# ---------- latency ----------

def test_hybrid_search_latency_budget_with_fake() -> None:
    pytest.importorskip("numpy")
    words = ["alpha", "beta", "gamma", "delta", "stream", "word", "price", "language"]
    chunks = [Chunk(url=f"https://developers.deepgram.com/docs/p{n // 4}", title=f"Page {n}",
                    text=" ".join(words[(n + j) % len(words)] for j in range(40)), seq=n % 4)
              for n in range(4000)]

    class WideEmbedder(FakeEmbedder):
        @staticmethod
        def vector(text: str) -> list[float]:
            terms = tokenize(text)
            return [float(sum(hash(t) % 384 == d for t in terms)) + 0.01 for d in range(384)]

        def embed_query(self, text: str) -> list[float]:
            return [0.5] * 384

    index, semantic, _ = built(chunks, embedder=WideEmbedder())
    timings = []
    for n in range(30):
        search = CallSearch(index, semantic=semantic)
        started = time.perf_counter()
        search.search(f"does streaming work with word level price {n}", 6)
        timings.append((time.perf_counter() - started) * 1000)
    timings.sort()
    assert timings[len(timings) // 2] < 20.0  # ms, ranking + fusion over 4000 chunks


# ---------- CLI wiring ----------

def _args(**kw: Any) -> argparse.Namespace:
    base = {"semantic": True, "knowledge_package": None}
    base.update(kw)
    return argparse.Namespace(**base)


def test_make_semantic_off_and_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    lines: list[str] = []
    assert cli.make_semantic(_args(semantic=False), lines.append) is None and lines == []
    monkeypatch.setattr(cli.importlib.util, "find_spec",
                        lambda name: None if name == "fastembed" else object())
    assert cli.make_semantic(_args(), lines.append) is None
    assert lines == ["semantic search off: install with pip install -e '.[semantic]' "
                     "(keyword search only)"]


def test_make_semantic_uses_cache_dirs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: object())
    seen: list[Path] = []

    def fake_fastembedder(cache_dir: Path, **kw: Any) -> FakeEmbedder:
        seen.append(cache_dir)
        assert kw == {"threads": cli.EMBED_THREADS}
        return FakeEmbedder()

    monkeypatch.setattr(cli, "FastEmbedder", fake_fastembedder)
    package = argparse.Namespace(name="appeng")
    semantic = cli.make_semantic(
        _args(knowledge_package=package, models_dir=tmp_path / "m",
              embeddings_dir=tmp_path / "e"), lambda m: None)
    assert semantic is not None and semantic.store is not None
    assert semantic.store.path == tmp_path / "e" / "appeng.bin"
    assert semantic.load() and seen == [tmp_path / "m"]


def test_default_dirs_are_under_cache() -> None:
    # The conftest points these at a temp folder, so check the source.
    source = Path(cli.__file__).read_text(encoding="utf-8")
    assert 'MODELS_DIR = Path(".cache") / "models"' in source
    assert 'EMBEDDINGS_DIR = Path(".cache") / "embeddings"' in source


def test_prepare_semantic_status_lines() -> None:
    lines: list[str] = []
    ok = asyncio.run(cli.prepare_semantic(SemanticSearch(FakeEmbedder), DocsIndex(CHUNKS),
                                          lines.append))
    assert ok and len(lines) == 2 and lines[1].startswith("semantic search ready in ")
    assert lines[1].endswith("(4 docs chunks, 4 newly embedded)")
    assert lines[0] == ("semantic search loading in background (4 chunks to embed, first run "
                        "takes a few minutes; keyword search until then)")
    lines.clear()
    broken = SemanticSearch(lambda: (_ for _ in ()).throw(RuntimeError("x")))
    assert asyncio.run(cli.prepare_semantic(broken, DocsIndex(CHUNKS), lines.append)) is False
    assert lines == ["semantic search off: model could not load (RuntimeError); "
                     "keyword search only"]
    assert asyncio.run(cli.prepare_semantic(None, DocsIndex(CHUNKS), lines.append)) is False


def test_make_retriever_passes_semantic() -> None:
    _, semantic, _ = built()
    search, retriever = cli.make_retriever(DocsIndex(CHUNKS), True, None, None, semantic)
    assert search.semantic is semantic
    assert retriever.inner is search  # NoteCappedRetriever wraps the hybrid search


PROFILE_BASE = {"description": "d", "audience_prompt": "../../prompts/audience_appeng.md",
                "sources": "../../sources.csv"}


def test_semantic_flag_and_profile_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    profile = parse_profile("t", REPO / "profiles" / "appeng",
                            {**PROFILE_BASE, "settings": {"semantic": True}})
    parser = cli.build_parser()
    args = cli.apply_profile(parser.parse_args(["--live"]), profile, {})
    assert args.semantic is True
    args = cli.apply_profile(parser.parse_args(["--live", "--no-semantic"]), profile, {})
    assert args.semantic is False
    plain = parse_profile("t", REPO / "profiles" / "appeng", PROFILE_BASE)
    args = cli.apply_profile(parser.parse_args(["--live"]), plain, {})
    assert args.semantic is cli.DEFAULT_SEMANTIC
    monkeypatch.setattr(cli, "DEFAULT_SEMANTIC", True)
    args = cli.apply_profile(parser.parse_args(["--live"]), plain, {})
    assert args.semantic is True
    args = cli.apply_profile(parser.parse_args(["--live", "--semantic"]), plain, {})
    assert args.semantic is True


def test_profile_semantic_must_be_bool() -> None:
    with pytest.raises(ProfileError, match="semantic must be true or false"):
        parse_profile("t", REPO / "profiles" / "appeng",
                      {**PROFILE_BASE, "settings": {"semantic": "yes"}})


def test_replay_with_semantic_and_fake_model(cli_replay, monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(cli, "FastEmbedder", lambda cache_dir, **kw: FakeEmbedder())

    async def settle() -> None:
        await asyncio.sleep(0.2)

    cli_replay["stt"].action = settle
    assert cli.main(cli_replay["argv"]("--semantic")) == 0
    out = capsys.readouterr().out
    assert "semantic search ready in" in out
    assert f"Q: {cli_replay['question']}" in out


def test_replay_with_semantic_model_failure_still_answers(cli_replay, monkeypatch,
                                                          capsys) -> None:
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: object())

    async def settle() -> None:
        await asyncio.sleep(0.2)

    cli_replay["stt"].action = settle
    assert cli.main(cli_replay["argv"]("--semantic")) == 0  # conftest's embedder raises
    out = capsys.readouterr().out
    assert out.count("semantic search off: model could not load") == 1
    assert f"Q: {cli_replay['question']}" in out


def test_replay_without_semantic_mentions_nothing(cli_replay, capsys) -> None:
    assert cli.main(cli_replay["argv"]()) == 0
    assert "semantic search" not in capsys.readouterr().out


def test_scorecard_harness_passes_semantic() -> None:
    _, semantic, _ = built()
    harness = scorecard.Harness(argparse.Namespace(notes_dir=None), None,  # type: ignore[arg-type]
                                index=DocsIndex(CHUNKS), toc="", prompts=None,
                                allowlist=None, semantic=semantic)  # type: ignore[arg-type]
    search, _ = harness.retriever()
    assert search.semantic is semantic


def test_engine_import_does_not_load_fastembed() -> None:
    code = ("import sys, live_answer_assist.engine.semantic, live_answer_assist.engine.search, "
            "live_answer_assist.cli; print('fastembed' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=REPO, check=True)
    assert out.stdout.strip() == "False"


# ---------- opt-in: the real model ----------

REAL = os.environ.get("DG_SEMANTIC_REAL") == "1"


@pytest.mark.skipif(not REAL, reason="real embedding model: set DG_SEMANTIC_REAL=1")
def test_real_model_paraphrase_and_latency() -> None:
    from live_answer_assist.engine.semantic import FastEmbedder

    models = os.environ.get("DG_SEMANTIC_MODELS_DIR") or REPO / ".cache" / "models"
    embedder = FastEmbedder(Path(models), threads=cli.EMBED_THREADS)  # as the app runs it
    semantic = SemanticSearch(lambda: embedder)
    assert semantic.load()
    index = DocsIndex(CHUNKS)
    assert semantic.build(index) is not None
    assert semantic.rank(index, "can it bleep out swear words in the transcript")[0] == 0
    for n in range(30):
        semantic.query_vector(f"does live streaming support spanish {n}")
    times = sorted(semantic.query_ms)
    assert times[len(times) // 2] < 20.0
