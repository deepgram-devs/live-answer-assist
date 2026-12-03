"""Tests for the docs index: chunking, cache, BM25 search, pipeline retrieval. No network."""

from __future__ import annotations

import asyncio
import json
import random
import statistics
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

from live_answer_assist.engine import docs_index as di
from live_answer_assist.engine.answer import (
    DEFAULT_RETRIEVAL_BUDGET_TOKENS,
    NO_RETRIEVED,
    RETRIEVED_HEADER,
    CardPipeline,
    Prompts,
    format_retrieved,
)
from live_answer_assist.engine.docs_index import (
    DOC_CACHED,
    DOC_FETCH_FAILED,
    DOC_FETCH_FAILED_CACHED,
    DOC_FETCHED,
    DOC_LINK_ONLY,
    DOC_STALE,
    Chunk,
    DocsIndex,
    chunk_markdown,
    fallback_chunk,
    load_docs_index,
    retrieval_context,
    tokenize,
)
from live_answer_assist.engine.knowledge import FetchResult
from live_answer_assist.engine.routing import Routing
from live_answer_assist.events import Link
from tests.fakes import FakeLlm, LlmCall, critic_json, instructions_text

REPO = Path(__file__).resolve().parent.parent
FIXTURES = REPO / "tests" / "fixtures" / "docs"
DOCS = "https://developers.deepgram.com/docs"
GITHUB = "https://github.com/deepgram"


@dataclass(frozen=True)
class Src:
    url: str
    title: str
    type: str = "docs"
    notes: str = ""
    topic: str = ""


CORPUS = {
    f"{DOCS}/keyterm": ("Keyterm Prompting", "Speech-to-text", "keyterm.md"),
    f"{DOCS}/diarization": ("Speaker Diarization", "Speech-to-text", "diarization.md"),
    f"{DOCS}/multichannel": ("Multichannel", "Speech-to-text", "multichannel.md"),
    f"{DOCS}/multichannel-vs-diarization": (
        "Multichannel vs Diarization", "Speech-to-text", "multichannel-vs-diarization.md"
    ),
    f"{DOCS}/tts-models": ("Voices and languages", "Text-to-speech", "tts-voices.md"),
    f"{DOCS}/redaction": ("Redaction", "Speech-to-text", "redaction.md"),
    f"{DOCS}/smart-format": ("Smart formatting", "Speech-to-text", "smart-format.md"),
}
SOURCES = [Src(url, title, topic=topic) for url, (title, topic, _) in CORPUS.items()] + [
    Src(GITHUB, "Deepgram on GitHub", type="github", notes="public SDKs and examples")
]


class FakeFetch:
    """Serves fixture pages by URL; records calls; unknown URLs fail with HTTP 404."""

    def __init__(self, pages: dict[str, str] | None = None) -> None:
        self.pages = pages if pages is not None else {
            url: (FIXTURES / name).read_text(encoding="utf-8")
            for url, (_, _, name) in CORPUS.items()
        }
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def __call__(self, url: str) -> FetchResult:
        with self._lock:
            self.calls.append(url)
        text = self.pages.get(url)
        return FetchResult(text) if text else FetchResult("", "HTTP 404")


def _load(tmp_path: Path, fetch=None, sources=SOURCES, **kw) -> di.LoadedDocs:
    return asyncio.run(
        load_docs_index(sources, cache_dir=tmp_path, fetch=fetch or FakeFetch(), **kw)
    )


@pytest.fixture(scope="module")
def index(tmp_path_factory) -> DocsIndex:
    return _load(tmp_path_factory.mktemp("docs")).index


# ---------- chunking ----------

def test_chunks_follow_headings_and_drop_title_h1() -> None:
    md = (FIXTURES / "keyterm.md").read_text(encoding="utf-8")
    chunks = chunk_markdown(md, url="u", title="Keyterm Prompting", topic="Speech-to-text")
    assert [c.heading for c in chunks] == ["", "Keyterms vs Keywords", "Usage", "Usage > Streaming"]
    assert all(c.url == "u" and c.title == "Keyterm Prompting" for c in chunks)
    assert all(c.topic == "Speech-to-text" for c in chunks)
    assert "title: Keyterm Prompting" not in chunks[0].text  # front matter stripped
    assert "Keyterm prompting lets you boost" in chunks[0].text


def test_headings_inside_code_fences_are_text() -> None:
    chunks = chunk_markdown(
        (FIXTURES / "keyterm.md").read_text(encoding="utf-8"), url="u", title="Keyterm Prompting"
    )
    usage = next(c for c in chunks if c.heading == "Usage")
    assert "# Example request" in usage.text
    assert not any("Example request" in c.heading for c in chunks)


def test_h1_kept_when_not_the_title_and_heading_path_resets() -> None:
    md = "# Other\nintro\n## A\na text\n### A1\na1 text\n## B\nb text\n#### Deep\nd"
    chunks = chunk_markdown(md, url="u", title="Page")
    assert [c.heading for c in chunks] == ["Other", "Other > A", "Other > A > A1", "Other > B",
                                           "Other > B > Deep"]


def test_empty_sections_make_no_chunk() -> None:
    chunks = chunk_markdown("# T\n## Empty\n\n## Full\nbody", url="u", title="T")
    assert [(c.heading, c.text) for c in chunks] == [("Full", "body")]
    assert chunk_markdown("   \n", url="u", title="T") == []


def test_long_section_split_under_cap() -> None:
    para = " ".join(["word"] * 120)  # ~600 chars
    md = "## Big\n" + "\n\n".join([para] * 10) + "\n\n" + "x" * 5000
    chunks = chunk_markdown(md, url="u", title="T", max_tokens=300)
    assert len(chunks) > 3
    assert all(len(c.text) <= 300 * 4 for c in chunks)
    assert all(c.heading == "Big" for c in chunks)
    assert sum(c.text.count("word") for c in chunks) == 1200


def test_fallback_chunk_uses_notes_or_title() -> None:
    chunk = fallback_chunk(SOURCES[-1])
    assert (chunk.url, chunk.title, chunk.text) == (GITHUB, "Deepgram on GitHub",
                                                    "public SDKs and examples")
    assert fallback_chunk(Src("u", "Only title")).text == "Only title"


def test_tokenize_stems_and_drops_stopwords() -> None:
    assert tokenize("What are the Voices?") == ["voice"]
    assert tokenize("diarize") == tokenize("Diarization") == ["diariz"]
    assert tokenize("keyterms keyterm") == ["keyterm", "keyterm"]
    assert tokenize("class status") == ["class", "status"]


@pytest.mark.parametrize(
    ("word", "stem"),
    [("keys", "key"), ("sdks", "sdk"), ("tts", "tts"), ("aws", "aws"), ("ums", "um"),
     ("uhs", "uh"), ("endpointing", "endpointing"), ("settings", "setting")],
)
def test_plural_folding_spares_three_letter_words(word, stem) -> None:
    """T24d: plurals fold from 4 letters up (acronyms like tts stay); no -ing/-ed stripping."""
    assert tokenize(word) == [stem]


def test_filler_words_are_searchable() -> None:
    """'um'/'uh' are content words in the filler-words docs, not stopwords (T24d)."""
    index = DocsIndex([
        Chunk(url="https://d/filler", title="Filler words", text="Transcribes uh and um."),
        Chunk(url="https://d/other", title="Smart format", text="Formats numbers and dates."),
    ])
    assert index.search("does it drop every um from the output", 1)[0].url == (
        "https://d/filler")


def test_own_heading_outweighs_parent_headings() -> None:
    a = Chunk(url="https://d/a", title="A", heading="Keepalive > Overview", text="details")
    b = Chunk(url="https://d/b", title="B", heading="Overview > Keepalive", text="details")
    index = DocsIndex([a, b])
    assert index.search("keepalive", 1)[0].url == "https://d/b"


# ---------- startup: fetch + cache ----------

def test_cold_load_fetches_docs_only_and_caches(tmp_path) -> None:
    fetch = FakeFetch()
    loaded = _load(tmp_path, fetch)
    assert sorted(fetch.calls) == sorted(CORPUS)  # github is never fetched
    assert loaded.statuses[GITHUB] == DOC_LINK_ONLY
    assert all(loaded.statuses[u] == DOC_FETCHED for u in CORPUS)
    assert loaded.index.page_count == len(SOURCES)
    cache_files = sorted((tmp_path / f"docs-{di.DOCS_CACHE_VERSION}").glob("*.md"))
    assert len(cache_files) == len(CORPUS)
    github = [c for c in loaded.index.chunks if c.url == GITHUB]
    assert [c.text for c in github] == ["public SDKs and examples"]


def test_warm_load_hits_cache_without_fetching(tmp_path) -> None:
    first = _load(tmp_path)
    fetch = FakeFetch({})
    warm = _load(tmp_path, fetch)
    assert fetch.calls == []
    assert all(warm.statuses[u] == DOC_CACHED for u in CORPUS)
    assert warm.index.chunks == first.index.chunks


def test_cache_version_change_refetches(tmp_path) -> None:
    _load(tmp_path)
    fetch = FakeFetch()
    loaded = _load(tmp_path, fetch, cache_version="v999")
    assert sorted(fetch.calls) == sorted(CORPUS)
    assert all(loaded.statuses[u] == DOC_FETCHED for u in CORPUS)
    assert (tmp_path / "docs-v999").is_dir()


def test_refresh_refetches_and_keeps_stale_copy_on_failure(tmp_path) -> None:
    _load(tmp_path)
    pages = FakeFetch().pages
    pages[f"{DOCS}/keyterm"] = "# Keyterm Prompting\nUPDATED keyterm page"
    del pages[f"{DOCS}/redaction"]
    fetch = FakeFetch(pages)
    loaded = _load(tmp_path, fetch, refresh=True)
    assert sorted(fetch.calls) == sorted(CORPUS)
    assert loaded.statuses[f"{DOCS}/keyterm"] == DOC_FETCHED
    assert loaded.statuses[f"{DOCS}/redaction"] == DOC_STALE
    texts = {c.url: c.text for c in loaded.index.chunks}
    assert texts[f"{DOCS}/keyterm"] == "UPDATED keyterm page"
    assert "credit card" in " ".join(c.text for c in loaded.index.chunks
                                     if c.url == f"{DOCS}/redaction")


def test_failed_fetch_uses_fallback_and_is_negative_cached(tmp_path) -> None:
    now = [1000.0]
    sources = [Src(f"{DOCS}/gone", "Gone page", notes="A page that 404s.")]
    fetch = FakeFetch({})
    loaded = _load(tmp_path, fetch, sources=sources, clock=lambda: now[0])
    assert loaded.statuses[f"{DOCS}/gone"] == DOC_FETCH_FAILED
    assert [c.text for c in loaded.index.chunks] == ["A page that 404s."]
    entry = json.loads(next((tmp_path / "docs-v1").glob("*.failed")).read_text())
    assert entry["reason"] == "HTTP 404"
    # Within the TTL: not retried.
    again = _load(tmp_path, fetch, sources=sources, clock=lambda: now[0] + 60)
    assert len(fetch.calls) == 1
    assert again.statuses[f"{DOCS}/gone"] == DOC_FETCH_FAILED_CACHED
    # After the TTL: retried, and a success clears the failure entry.
    fixed = FakeFetch({f"{DOCS}/gone": "# Gone page\nback now"})
    back = _load(tmp_path, fixed, sources=sources, clock=lambda: now[0] + 4000)
    assert fixed.calls == [f"{DOCS}/gone"]
    assert back.statuses[f"{DOCS}/gone"] == DOC_FETCHED
    assert not list((tmp_path / "docs-v1").glob("*.failed"))


def test_refresh_ignores_recent_failure(tmp_path) -> None:
    sources = [Src(f"{DOCS}/gone", "Gone page")]
    _load(tmp_path, FakeFetch({}), sources=sources)
    fetch = FakeFetch({f"{DOCS}/gone": "# Gone page\nok"})
    loaded = _load(tmp_path, fetch, sources=sources, refresh=True)
    assert fetch.calls == [f"{DOCS}/gone"]
    assert loaded.statuses[f"{DOCS}/gone"] == DOC_FETCHED


def test_raising_fetcher_never_breaks_startup(tmp_path) -> None:
    def boom(url: str) -> str:
        raise RuntimeError("network down")

    loaded = _load(tmp_path, boom)
    assert all(loaded.statuses[u] == DOC_FETCH_FAILED for u in CORPUS)
    assert loaded.index.page_count == len(SOURCES)  # every page still has a fallback chunk


def test_plain_string_fetcher_and_duplicates(tmp_path) -> None:
    sources = [Src(f"{DOCS}/a", "A"), Src(f"{DOCS}/a", "A")]
    loaded = _load(tmp_path, lambda url: "# A\nalpha text", sources=sources)
    assert [c.text for c in loaded.index.chunks] == ["alpha text"]


def test_fetch_concurrency_is_bounded(tmp_path) -> None:
    active, peak = [0], [0]
    lock = threading.Lock()

    def slow(url: str) -> str:
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.02)
        with lock:
            active[0] -= 1
        return "# P\nbody"

    sources = [Src(f"{DOCS}/p{i}", f"P{i}") for i in range(12)]
    _load(tmp_path, slow, sources=sources, concurrency=3)
    assert 1 < peak[0] <= 3


def test_default_fetch_is_fetch_page_with_docs_cap(tmp_path, monkeypatch) -> None:
    seen: list[tuple[str, int, tuple[str, ...]]] = []

    def fake_fetch_page(url: str, *, max_chars: int, allowed_hosts) -> FetchResult:
        seen.append((url, max_chars, allowed_hosts))
        return FetchResult("# A\nalpha")

    monkeypatch.setattr(di, "fetch_page", fake_fetch_page)
    asyncio.run(load_docs_index([Src(f"{DOCS}/a", "A")], cache_dir=tmp_path))
    assert seen == [(f"{DOCS}/a", di.DOCS_MAX_PAGE_CHARS, di.DOCS_HOSTS)]


# ---------- search ----------

def _top_url(index: DocsIndex, query: str, **kw) -> str:
    return index.search(query, 6, **kw)[0].url


@pytest.mark.parametrize(
    ("query", "url"),
    [
        ("Should we still use keyword boosts on Nova-3 for our product names?", "keyterm"),
        ("Can you send me the keyterm docs?", "keyterm"),
        ("Everyone is on one mono recording, how do we know which speaker said what?",
         "diarization"),
        ("Agent and caller are on separate channels, can you transcribe each channel?",
         "multichannel"),
        ("Should we use multichannel or diarization?", "multichannel-vs-diarization"),
        ("What voices do you have for text to speech?", "tts-models"),
        ("Can you remove credit card numbers from the transcript?", "redaction"),
    ],
)
def test_search_ranks_the_right_page(index, query, url) -> None:
    assert _top_url(index, query) == f"{DOCS}/{url}"


def test_search_uses_context_to_resolve_it(index) -> None:
    assert _top_url(index, "Does it work for streaming too?",
                    context="We need speaker labels with diarization") == f"{DOCS}/diarization"


def test_context_does_not_override_a_full_question(index) -> None:
    query = "What voices do you have for text to speech in Spanish?"
    assert _top_url(index, query, context="We use diarization and keyterm prompting today") == (
        f"{DOCS}/tts-models"
    )


def test_search_limits_and_empty_queries(index) -> None:
    assert index.search("", 6) == []
    assert index.search("the and of", 6) == []
    assert index.search("zzqx", 6) == []
    assert index.search("keyterm", 0) == []
    assert len(index.search("enable feature results", 2)) == 2
    assert DocsIndex([]).search("keyterm", 3) == []


def test_search_caps_chunks_per_page(index) -> None:
    results = index.search("keyterm keyterms nova-3 streaming usage boost", 6)
    per_page = [c.url for c in results].count(f"{DOCS}/keyterm")
    assert 1 <= per_page <= di.MAX_CHUNKS_PER_PAGE


def test_topic_hint_boosts_matching_topic() -> None:
    chunks = [
        Chunk(url="a", title="Models", text="voice models overview", topic="Speak"),
        Chunk(url="b", title="Models", text="voice models overview list", topic="Agent"),
    ]
    index = DocsIndex(chunks)
    assert index.search("voice models", 1)[0].url == "a"
    assert index.search("voice models", 1, topics=[" AGENT "])[0].url == "b"


def test_retrieval_context_drops_labels_and_current_utterance() -> None:
    convo = ("# Call context\nCustomer: Acme\n\n[Deepgram - Rep] We support diarization.\n"
             "[Customer] Great.\n[Customer] Does it stream?")
    assert retrieval_context(convo, "Does it stream?") == "We support diarization.\nGreat."
    assert retrieval_context(convo, "Does it stream?", turns=1) == "Great."
    assert retrieval_context(convo, "Does it stream?", turns=0) == ""


def test_search_latency_on_400_page_corpus() -> None:
    rng = random.Random(7)
    vocab = [f"term{i}" for i in range(3000)] + ["audio", "model", "stream", "transcript"] * 50
    chunks = []
    for page in range(400):
        for section in range(10):
            words = rng.choices(vocab, k=250)
            chunks.append(Chunk(url=f"https://d/p{page}", title=f"Page {page} {words[0]}",
                                heading=f"Section {section} {words[1]}", text=" ".join(words),
                                topic=rng.choice(["Speech-to-text", "Text-to-speech"])))
    index = DocsIndex(chunks)
    queries = [
        "how do I stream audio to the model and get a transcript term12 term99",
        "term5 term77 audio transcript model stream term300 term2999",
        "can you send me the docs for term1500 with audio and model",
    ] * 5
    times = []
    for q in queries:
        start = time.perf_counter()
        results = index.search(q, 6, context="audio model stream transcript term42")
        times.append((time.perf_counter() - start) * 1000)
        assert len(results) == 6
    assert statistics.median(times) < 20, times


# ---------- pipeline integration ----------

WRITER_SYS, CRITIC_SYS = "WRITER INSTRUCTIONS", "CRITIC INSTRUCTIONS"
CARD = f"""QUESTION: Keyword boosts on Nova-3?
SAY THIS: On Nova-3, use keyterm prompting instead of keyword boosts.
LINKS:
- Keyterm Prompting — {DOCS}/keyterm
CONFIDENCE: High — none"""


@dataclass
class Check:
    ok: bool
    reasons: list[str]
    links: list[Link]


def _checker(say: str, links: list[Link]) -> Check:
    return Check(ok=True, reasons=[], links=links)


def _pipeline(llm: FakeLlm, retriever, **kw) -> CardPipeline:
    return CardPipeline(llm, prompts=Prompts(writer=WRITER_SYS, critic=CRITIC_SYS),
                        checker=_checker, retriever=retriever, **kw)


def _llm() -> FakeLlm:
    return FakeLlm(handler=lambda call: CARD if instructions_text(call.system) == WRITER_SYS
                   else critic_json())


def test_pipeline_gets_retrieved_chunks_not_all_sources(index) -> None:
    llm = _llm()
    utterance = "Should we still use keyword boosts on Nova-3?"
    result = asyncio.run(_pipeline(llm, index).run(f"[Customer] {utterance}", utterance))
    assert result.reason == "card"
    assert len(llm.calls) == 2
    assert result.retrieved_urls[0] == f"{DOCS}/keyterm"
    assert "retrieve_ms" in result.timings
    for call in llm.calls:
        static, retrieved = call.system
        assert static["cache_control"] == {"type": "ephemeral"}  # instructions stay cached
        assert "cache_control" not in retrieved
        text = retrieved["text"]
        assert text.startswith(
            "# Knowledge sources (retrieved for this question)\n"
            f"{RETRIEVED_HEADER}\n[S1] "
        )
        assert f"URL: {DOCS}/keyterm" in text
        assert f"URL: {DOCS}/tts-models" not in text  # unrelated pages are not sent
        assert GITHUB not in text
    assert llm.calls[0].system[1] == llm.calls[1].system[1]  # critic sees the same sources


def test_pipeline_static_knowledge_stays_cached_before_retrieved(index) -> None:
    llm = _llm()
    pipe = _pipeline(llm, index, knowledge_text="STATIC TOC")
    asyncio.run(pipe.run("[Customer] keyterm?", "keyterm?"))
    static, instructions, retrieved = llm.calls[0].system
    assert static["cache_control"] == {"type": "ephemeral"} and "STATIC TOC" in static["text"]
    assert instructions["cache_control"] == {"type": "ephemeral"}
    assert instructions["text"] == WRITER_SYS + "\n\n" + Routing().prompt_text()
    assert "cache_control" not in retrieved


def test_pipeline_retriever_query_and_context() -> None:
    seen = []

    class Spy:
        def search(self, query, k=6, *, context="", topics=()):
            seen.append((query, k, context))
            return []

    llm = FakeLlm(handler=lambda call: "NO_CARD")
    convo = "[Deepgram - Rep] We have diarization.\n[Customer] Does it stream?"
    result = asyncio.run(_pipeline(llm, Spy(), retrieval_k=4).run(convo, "Does it stream?"))
    assert result.reason == "no_card" and len(llm.calls) == 1
    assert seen == [("Does it stream?", 4, "We have diarization.")]
    assert llm.calls[0].system[-1]["text"].endswith(NO_RETRIEVED)


def test_pipeline_retriever_error_gives_no_card_never_raises() -> None:
    class Broken:
        def search(self, query, k=6, *, context="", topics=()):
            raise RuntimeError("index broken")

    llm = _llm()
    result = asyncio.run(_pipeline(llm, Broken()).run("[Customer] q?", "q?"))
    assert (result.card, result.reason) == (None, "error")
    assert llm.calls == []


def test_format_retrieved_groups_pages_and_respects_budget() -> None:
    a1 = Chunk(url="https://d/a", title="A", text="a1 " * 100, topic="STT", heading="H1")
    a2 = Chunk(url="https://d/a", title="A", text="a2 text", heading="H2")
    big = Chunk(url="https://d/big", title="Big", text="b" * 8000)
    c = Chunk(url="https://d/c", title="C", text="c text")
    text, urls = format_retrieved([a1, big, a2, c], budget_tokens=400)
    assert urls == ["https://d/a", "https://d/c"]  # the over-budget chunk is skipped
    assert text.startswith("[S1] A\nURL: https://d/a\nTopic: STT\n## H1\na1")
    assert "## H2\na2 text" in text
    assert "[S2] C\nURL: https://d/c\nc text" in text
    assert format_retrieved([], 400) == (NO_RETRIEVED, [])


def test_default_budget_keeps_block_small() -> None:
    budget = DEFAULT_RETRIEVAL_BUDGET_TOKENS
    chunks = [Chunk(url=f"https://d/{i}", title=f"T{i}", text="w " * 800) for i in range(10)]
    text, urls = format_retrieved(chunks, budget)
    assert di.estimate_tokens(text) <= budget
    assert 5 <= len(urls) < 10
