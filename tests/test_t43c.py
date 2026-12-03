"""T43c setting-aware retrieval: earlier customer statements (model, deployment, language, ...)
reach the docs search with a lower, recency-decayed weight; a single question with no earlier
customer statement gets exactly the retrieval it got before. Plus the T43a fold-ins
(`Core.idle`, the multiturn retrieval cases). No network, fake embedder."""

from __future__ import annotations

import statistics
import time

import pytest

from live_answer_assist.engine.docs_index import Chunk, DocsIndex
from live_answer_assist.engine import search as search_module
from live_answer_assist.engine.search import (
    SETTING_EMBED_TURNS,
    SETTING_SEMANTIC_WEIGHT,
    SETTING_TURNS,
    CallSearch,
)
from live_answer_assist.engine.semantic import SemanticSearch, rrf_merge
from live_answer_assist.engine.sources import load_sources
from live_answer_assist.events import TranscriptEvent
from tests import retrieval_eval as harness
from tests.test_search import _synthetic_index
from tests.test_semantic import FakeEmbedder, built
from tests.test_split_questions import Check, FakeTime, RecordingPipe, customer, make_core, run

D = "https://developers.deepgram.com/docs"
# Synthetic docs with invented product names (T43e): mechanics only, no eval facts.
ARCHIVE = "https://example.test/docs/archive-engine"
STREAMING = "https://example.test/docs/realtime-captions"
MODELS = "https://example.test/docs/engine-catalog"
ONPREM = "https://example.test/docs/onprem-hardware"
KEYS = "https://example.test/docs/console-keys"

CORPUS = [
    Chunk(url=ARCHIVE, title="Archive engine", seq=0,
          text="The Archive engine handles stored recordings in batches; it has no realtime "
               "mode."),
    Chunk(url=STREAMING, title="Realtime captions", seq=0,
          text="Send realtime audio over a socket and get captions back while people talk."),
    Chunk(url=MODELS, title="Engine catalog", seq=0,
          text="Pick the engine that fits your audio: Archive, Relay or Comet."),
    Chunk(url=ONPREM, title="Comet on premises", seq=0,
          text="Comet on premises needs a recent accelerator; older cards are not supported."),
    Chunk(url=KEYS, title="API keys", seq=0,
          text="Rotate your API keys in the console every quarter."),
]


def _final(speaker: str, text: str) -> list[TranscriptEvent]:
    """A finished utterance: segment final, then utterance end (as the STT adapter sends)."""
    return [TranscriptEvent(speaker=speaker, text=text, is_final=True, utterance_end=False),
            TranscriptEvent(speaker=speaker, text=text, is_final=True, utterance_end=True)]


def _say(search: CallSearch, speaker: str, text: str) -> None:
    for event in _final(speaker, text):
        search.observe(event)


def _urls(chunks: list[Chunk]) -> list[str]:
    return [c.url for c in chunks]


# ---------- what counts as earlier setting ----------

def test_single_question_has_no_setting() -> None:
    search = CallSearch(DocsIndex(CORPUS))
    question = "Can we keep using the same engine for realtime captions?"
    _say(search, "customer", question)
    assert search.earlier(question) == []
    assert search.setting(question) == []
    assert search.setting_query(question) == ""


def test_setting_skips_the_question_its_fragments_and_later_statements() -> None:
    search = CallSearch(DocsIndex(CORPUS))
    _say(search, "customer", "We send stored recordings to the Archive engine.")
    _say(search, "rep", "Okay.")
    _say(search, "customer", "so for the webinars")  # fragments of one merged question
    _say(search, "customer", "can we keep the same engine?")
    _say(search, "customer", "Also we are in Canada.")  # said after the question
    query = "so for the webinars can we keep the same engine?"
    assert search.earlier(query) == ["We send stored recordings to the Archive engine."]


def test_setting_weights_decay_with_recency_and_skip_context_lines() -> None:
    search = CallSearch(DocsIndex(CORPUS), topic_decay=0.5)
    for text in ["We run on premises with older cards.", "We use Comet for a voice bot.",
                 "Our callers are in Spain."]:
        _say(search, "customer", text)
    query = "Will it run on our hardware?"
    _say(search, "customer", query)
    assert search.setting(query) == [("Our callers are in Spain.", 1.0),
                                     ("We use Comet for a voice bot.", 0.5),
                                     ("We run on premises with older cards.", 0.25)]
    # A statement already in the recent-turns context is searched with the context weight.
    context = "Okay.\nOur callers are in Spain."
    assert search.setting(query, context) == [("We use Comet for a voice bot.", 0.5),
                                              ("We run on premises with older cards.", 0.25)]


def test_setting_memory_is_bounded_and_ignores_rep_and_empty_turns() -> None:
    search = CallSearch(DocsIndex(CORPUS), setting_turns=2)
    _say(search, "rep", "We recommend Nova-3.")
    _say(search, "customer", "the")  # no search terms
    for n in range(4):
        _say(search, "customer", f"Statement {n} about Comet.")
    assert search.earlier("A question?") == ["Statement 2 about Comet.", "Statement 3 about Comet."]


def test_setting_query_uses_the_newest_statements_then_the_question() -> None:
    search = CallSearch(DocsIndex(CORPUS))
    said = [f"Statement {n} about Comet." for n in range(SETTING_EMBED_TURNS + 2)]
    for text in said:
        _say(search, "customer", text)
    assert search.setting_query("Does it scale?") == " ".join(
        [*said[-SETTING_EMBED_TURNS:], "Does it scale?"])


# ---------- effect on ranking ----------

def test_earlier_statement_lifts_the_page_for_the_stated_setting() -> None:
    index = DocsIndex(CORPUS)
    question = "Can we keep using the same engine for realtime captions?"

    def ranked(setting_turns: int) -> list[str]:
        search = CallSearch(index, setting_turns=setting_turns)
        _say(search, "customer", "Right now we send our stored recordings to the Archive engine.")
        _say(search, "rep", "Okay.")
        _say(search, "customer", question)
        return _urls(search.search(question, 5, context="Okay."))

    assert ranked(0)[0] == STREAMING  # the question alone
    assert ranked(6)[0] == ARCHIVE  # with the customer's model from earlier in the call


def test_setting_never_brings_in_a_page_the_question_does_not_match() -> None:
    search = CallSearch(DocsIndex(CORPUS))
    _say(search, "customer", "We rotate our API keys in the console every quarter.")
    question = "Does the Archive engine handle stored recordings?"
    _say(search, "customer", question)
    urls = _urls(search.search(question, 10))
    assert KEYS not in urls and urls[0] == ARCHIVE


def test_setting_needs_a_query_match() -> None:
    """Like interim candidates, the setting never stands in for a query that matches nothing."""
    search = CallSearch(DocsIndex(CORPUS))
    _say(search, "customer", "We run Comet on premises with older cards.")
    _say(search, "customer", "Hmm, zzz qqq?")
    assert search.search("Hmm, zzz qqq?", 5) == []


# ---------- single questions: byte-identical retrieval ----------

def _question_only(search: CallSearch, question: str, k: int) -> list[Chunk]:
    clock = search._clock
    harness._customer_turn(search, clock, question)  # interims + final + end, like the app
    return search.search(question, k, context="")


def test_single_questions_get_identical_retrieval_on_the_eval_snapshot() -> None:
    """Every eval question asked on its own (as the held-out/outside scorecard does) gets the
    same chunks, in the same order, as with setting carryover switched off."""
    index = harness.snapshot_index()
    questions = [case["question"]
                 for path in (harness.EVAL_FILE, harness.HELDOUT_FILE, harness.HELDOUT2_FILE)
                 for case in harness.load_eval(path)["cases"]]
    questions += [case["question"] for case in harness.load_multiturn()["cases"]]
    for question in questions:
        new = CallSearch(index, clock=harness._Clock())
        old = CallSearch(index, clock=harness._Clock(), setting_turns=0)
        assert _question_only(new, question, 6) == _question_only(old, question, 6), question


def test_rep_turns_alone_add_no_setting() -> None:
    index = DocsIndex(CORPUS)
    question = "Can we keep using the same engine for realtime captions?"
    results = []
    for turns in (6, 0):
        search = CallSearch(index, setting_turns=turns)
        _say(search, "rep", "Most customers send stored recordings to the Archive engine.")
        _say(search, "customer", question)
        results.append(search.search(question, 5, context="Most customers ..."))
    assert results[0] == results[1]


def test_single_question_hybrid_is_identical_and_embeds_no_setting_query() -> None:
    index, semantic, embedder = built()
    question = "how do I bleep out swear words in a live stream"
    results = []
    for turns in (6, 0):
        search = CallSearch(index, semantic=semantic, setting_turns=turns)
        _say(search, "customer", question)
        results.append(search.search(question, 4))
    assert results[0] == results[1]
    assert set(embedder.queries) == {question}


def test_rrf_merge_default_weights_are_unchanged() -> None:
    rankings = [[3, 1, 2], [2, 3], [5]]
    assert rrf_merge(rankings, 60) == rrf_merge(rankings, 60, [1.0, 1.0, 1.0])
    weighted = rrf_merge([[1], [1, 2]], 60, [1.0, 0.5])
    assert weighted == {1: 1 / 61 + 0.5 / 61, 2: 0.5 / 62}


# ---------- hybrid: third RRF list, prefetched ----------

def test_hybrid_fuses_the_setting_query_with_lower_weight(monkeypatch) -> None:
    index, semantic, embedder = built()
    fusions: list[tuple[list, list | None]] = []

    def spy(rankings, k=60, weights=None):
        fusions.append(([list(r) for r in rankings], weights))
        return rrf_merge(rankings, k, weights)

    monkeypatch.setattr(search_module, "rrf_merge", spy)
    search = CallSearch(index, semantic=semantic)
    _say(search, "customer", "All our calls are in Spanish.")
    _say(search, "rep", "Okay.")  # two later turns: the statement is out of the context
    _say(search, "rep", "Go ahead.")
    question = "how do I bleep out swear words"
    _say(search, "customer", question)
    setting_query = f"All our calls are in Spanish. {question}"
    queries_before = list(embedder.queries)
    assert setting_query in queries_before  # prefetched on the question's segment final
    search.search(question, 4, context="Okay.\nGo ahead.")
    assert embedder.queries == queries_before  # the final search embedded nothing new
    assert search.hybrid_searches == 1 and search.setting_prefetch_misses == 0
    (rankings, weights), = fusions
    assert weights == [1.0, 1.0, SETTING_SEMANTIC_WEIGHT] and SETTING_SEMANTIC_WEIGHT < 1.0
    assert rankings[1] == semantic.rank(index, question)
    pool = {*rankings[0], *rankings[1]}
    assert rankings[2] == [i for i in semantic.rank(index, setting_query) if i in pool]


def test_hybrid_setting_list_is_skipped_when_semantic_is_not_ready() -> None:
    embedder = FakeEmbedder()
    semantic = SemanticSearch(lambda: embedder)
    search = CallSearch(DocsIndex(CORPUS), semantic=semantic)  # never built: BM25 only
    _say(search, "customer", "We send stored recordings to the Archive engine.")
    _say(search, "customer", "Can we keep the same engine for realtime captions?")
    assert search.search("Can we keep the same engine for realtime captions?", 3)
    assert embedder.queries == [] and search.hybrid_searches == 0


# ---------- latency ----------

STATEMENTS = ["we run term10 audio on term200 servers in term33",
              "our callers speak term77 and term78 mostly",
              "we stream model audio from term500 phones",
              "about term900 hours a day of stream audio",
              "we self host term1200 with term1300 limit",
              "the term1500 team owns the term1600 model"]


def _final_search_ms(search: CallSearch, rounds: int) -> list[float]:
    for text in STATEMENTS:
        _say(search, "customer", text)
    words = "how do I stream audio to the model term12 term99 with a limit term300".split()
    timings = []
    for n in range(rounds):
        question = " ".join(words) + f" term{2000 + n}"
        _say(search, "customer", question)
        assert len(search.setting(question)) == SETTING_TURNS - 1  # a full memory
        started = time.perf_counter()
        results = search.search(question, 6, context="audio model stream term42")
        timings.append((time.perf_counter() - started) * 1000)
        assert len(results) == 6
    return timings


def test_final_search_with_setting_latency_on_400_pages() -> None:
    search = CallSearch(_synthetic_index())
    assert statistics.median(_final_search_ms(search, 5)) < 20


def test_hybrid_final_search_with_setting_latency_budget_with_fake() -> None:
    pytest.importorskip("numpy")
    index = _synthetic_index()
    embedder = FakeEmbedder()
    semantic = SemanticSearch(lambda: embedder)
    assert semantic.load() and semantic.build(index) is not None
    search = CallSearch(index, semantic=semantic)
    timings = _final_search_ms(search, 10)
    assert search.hybrid_searches == 10
    assert statistics.median(timings) < 20  # ms: BM25 + setting + 3-list fusion, 4000 chunks


# ---------- T43a fold-ins ----------

def test_core_idle_tracks_held_fragment_and_pending_work() -> None:
    pipe = RecordingPipe(card_if=lambda u: True)
    ft = FakeTime()
    core = make_core(pipe, ft)
    states: list[bool] = []
    assert core.idle()
    run(core, [customer("so for our call center", 0.0, 1.0),  # unpunctuated: held
               Check(lambda: states.append(core.idle())),
               customer("does it support diarization?", 1.5, 2.0),
               Check(lambda: states.append(core.idle()))], ft)
    assert states == [False, True]
    assert pipe.utterances == ["so for our call center does it support diarization?"]
    assert core.idle()


def test_multiturn_retrieval_cases_are_well_formed_and_allowlisted() -> None:
    data = harness.load_multiturn()
    approved = {s.url for s in load_sources(harness.SOURCES_FILE)}  # customer_safe=yes only
    assert data["k"] == 6 and len(data["cases"]) >= 15
    for case in data["cases"]:
        assert case["question"].strip() and case["prior"], case["id"]
        assert set(case["acceptable"]) <= approved, case["id"]
    mt05 = next(c for c in data["cases"] if c["id"] == "mt-05")
    for page in ("text-to-speech-latency", "streaming-the-audio-output", "tts-encoding"):
        assert f"{D}/{page}" in mt05["acceptable"]
    # T43e: the media output settings page doesn't say what the streaming socket returns.
    assert f"{D}/tts-media-output-settings" not in mt05["acceptable"]
