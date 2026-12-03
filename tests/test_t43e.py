"""T43e setting robustness: the hybrid setting list only reorders chunks the question's own
BM25/semantic lists hold, the setting prefetch is skipped when its key will differ and a miss
is counted, and the committed topic-switch retrieval set is well formed. No network, fake
embedder."""

from __future__ import annotations

import pytest

from live_answer_assist.engine import search as search_module
from live_answer_assist.engine.docs_index import Chunk, DocsIndex
from live_answer_assist.engine.search import CallSearch
from live_answer_assist.engine.semantic import SemanticSearch, rrf_merge
from live_answer_assist.engine.sources import load_sources
from tests import retrieval_eval as harness
from tests.test_semantic import CHUNKS, FakeEmbedder, built
from tests.test_split_questions import FakeTime, customer, make_core, rep, run
from tests.test_t43c import CORPUS, _say
from tests.test_t43c_tester import SearchingPipe

QUESTION = "how do I bleep out swear words"
LANGUAGES = "Our callers speak Spanish and French and other languages every day"


@pytest.fixture
def fusions(monkeypatch) -> list[list[list[int]]]:
    """Every RRF fusion's rankings (the real merge still runs)."""
    seen: list[list[list[int]]] = []

    def spy(rankings, k=60, weights=None):
        seen.append([list(r) for r in rankings])
        return rrf_merge(rankings, k, weights)

    monkeypatch.setattr(search_module, "rrf_merge", spy)
    return seen


# ---------- one statement selection for both paths ----------

def test_setting_query_keeps_statements_in_the_context_unlike_bm25() -> None:
    """BM25 skips earlier statements still in the context (scored as context already); the
    semantic setting query keeps them: the question's own embedding has no context (retry 1:
    skipping them there lost multiturn pages in the real pipeline)."""
    search = CallSearch(DocsIndex(CORPUS))
    for text in ["We run Comet on premises.", "Our callers are in Spain.", "We use Relay."]:
        _say(search, "customer", text)
    query = "Does it scale?"
    _say(search, "customer", query)
    context = "Our callers are in Spain.\nWe use Relay."
    assert [t for t, _ in search.setting(query, context)] == ["We run Comet on premises."]
    assert search.setting_query(query) == (
        f"We run Comet on premises. Our callers are in Spain. We use Relay. {query}")


def test_hybrid_setting_in_the_context_is_fused_inside_the_pool(fusions) -> None:
    """A statement still in the context: no BM25 setting, but the semantic setting list is
    fused (prefetched, no miss), holding only chunks of the question's own lists."""
    index, semantic, embedder = built()
    search = CallSearch(index, semantic=semantic)
    _say(search, "customer", LANGUAGES)
    _say(search, "rep", "Okay.")
    _say(search, "customer", QUESTION)
    context = f"{LANGUAGES}\nOkay."
    assert search.setting(QUESTION, context) == []
    assert f"{LANGUAGES} {QUESTION}" in embedder.queries  # prefetched
    search.search(QUESTION, 4, context=context)
    assert search.setting_prefetch_misses == 0
    (lexical, own, setting), = fusions
    assert setting and set(setting) <= {*lexical, *own}


# ---------- the hybrid setting list only reorders ----------

def _depth_one() -> tuple[DocsIndex, SemanticSearch]:
    embedder = FakeEmbedder()
    semantic = SemanticSearch(lambda: embedder, depth=1)
    index = DocsIndex(CHUNKS)
    assert semantic.load() and semantic.build(index) is not None
    return index, semantic


def test_hybrid_setting_list_never_adds_a_chunk_outside_the_question_lists(fusions) -> None:
    index, semantic = _depth_one()  # each list holds its best chunk only
    language = next(i for i, c in enumerate(index.chunks) if "language" in c.url)
    setting_query = f"{LANGUAGES} {QUESTION}"
    assert semantic.rank(index, setting_query) == [language]  # the setting alone points there
    search = CallSearch(index, semantic=semantic)
    _say(search, "customer", LANGUAGES)
    _say(search, "rep", "Okay.")
    _say(search, "rep", "Go ahead.")
    _say(search, "customer", QUESTION)
    urls = [c.url for c in search.search(QUESTION, len(index.chunks), context="Okay.\nGo ahead.")]
    (lexical, own, *rest), = fusions
    assert language not in {*lexical, *own}
    assert all(set(r) <= {*lexical, *own} for r in rest)
    assert index.chunks[language].url not in urls


@pytest.mark.parametrize("prior", [
    ["We're a team of about forty engineers in Toronto.", "Our offices are in Berlin."],
    [LANGUAGES, "We also want a voice agent for appointment reminders later."],
])
def test_hybrid_setting_list_stays_in_the_question_lists_on_the_snapshot(fusions, prior) -> None:
    """Every eval question after unrelated earlier statements (out of the context): the third
    RRF list only holds chunks of the question's own two lists."""
    pytest.importorskip("numpy")
    index = harness.snapshot_index()
    embedder = FakeEmbedder()
    semantic = SemanticSearch(lambda: embedder)
    assert semantic.load() and semantic.build(index) is not None
    questions = [c["question"] for c in harness.load_eval()["cases"] if not c.get("prior")]
    for question in questions:
        search = CallSearch(index, semantic=semantic)
        for text in prior:
            _say(search, "customer", text)
        _say(search, "rep", "Okay.")
        _say(search, "rep", "Go ahead.")
        _say(search, "customer", question)
        search.search(question, 6, context="Okay.\nGo ahead.")
    assert len(fusions) == len(questions)
    for lexical, own, *rest in fusions:
        assert len(rest) == 1 and set(rest[0]) <= {*lexical, *own}


# ---------- setting prefetch ----------

def test_setting_prefetch_is_skipped_when_the_utterance_is_cut() -> None:
    index, semantic, embedder = built()
    search = CallSearch(index, semantic=semantic, max_interim_words=4)
    _say(search, "customer", LANGUAGES)
    _say(search, "rep", "Okay.")
    _say(search, "rep", "Go ahead.")
    question = "so tell me how do I bleep out swear words"  # longer than 4 words
    _say(search, "customer", question)
    assert not [q for q in embedder.queries if q.startswith(LANGUAGES) and q != LANGUAGES]
    search.search(question, 4, context="Okay.\nGo ahead.")
    assert search.setting_prefetch_misses == 1  # embedded by the final search
    assert f"{LANGUAGES} {question}" in embedder.queries


def test_merged_question_counts_a_setting_prefetch_miss_through_the_core() -> None:
    """The Core merges a held fragment with its continuation: the final key differs from the
    prefetched one; the search still fuses the setting list and counts the miss."""
    index, semantic, _ = built()
    search = CallSearch(index, semantic=semantic)
    pipe = SearchingPipe(search)
    ft = FakeTime()
    core = make_core(pipe, ft, observer=search.observe)
    run(core, [
        customer(LANGUAGES, 0.0, 2.0),
        rep("Okay.", 3.0, 3.5),
        rep("Go ahead.", 4.0, 4.5),
        customer("so for the support line", 6.0, 7.0),  # held
        customer(f"{QUESTION}?", 7.3, 8.0),
    ], ft)
    merged = f"so for the support line {QUESTION}?"
    assert [u for u, _ in pipe.seen][-1] == merged
    before = search.hybrid_searches
    assert search.search(merged, 4, context="Go ahead.")
    assert search.hybrid_searches == before + 1
    assert search.setting_prefetch_misses == 1


# ---------- earlier() fallback ----------

def test_earlier_returns_everything_for_a_query_not_yet_remembered() -> None:
    """Before the question's utterance end is observed (the prefetch on its segment final),
    or when its text differs from what was observed, all remembered statements are earlier."""
    search = CallSearch(DocsIndex(CORPUS))
    _say(search, "customer", "We run Comet on premises.")
    _say(search, "customer", "Our callers are in Spain.")
    assert search.earlier("Does it scale?") == ["We run Comet on premises.",
                                                "Our callers are in Spain."]
    question = "Does   it SCALE?"
    _say(search, "customer", question)  # remembered single-spaced; matched case-insensitively
    assert search.earlier("does it scale?") == ["We run Comet on premises.",
                                                "Our callers are in Spain."]
    assert search.earlier("Does it scale well?") == ["We run Comet on premises.",
                                                     "Our callers are in Spain.",
                                                     "Does it SCALE?"]


# ---------- the committed topic-switch set ----------

def _texts(cases) -> set[str]:
    """Customer prior lines (short fillers like 'Thanks.' may repeat anywhere)."""
    return {" ".join(t["text"].lower().split()) for c in cases for t in c.get("prior", [])
            if t["speaker"] == "customer" and len(t["text"].split()) > 3}


def test_topic_switch_cases_are_well_formed_and_written_for_this_set() -> None:
    data = harness.load_topic_switch()
    approved = {s.url for s in load_sources(harness.SOURCES_FILE)}
    assert data["k"] == 6 and len(data["cases"]) >= 20
    ids = [c["id"] for c in data["cases"]]
    assert len(set(ids)) == len(ids)
    bases = {c["id"]: c for path in (harness.EVAL_FILE, harness.HELDOUT_FILE,
                                     harness.HELDOUT2_FILE)
             for c in harness.load_eval(path)["cases"]}
    eval_texts = {" ".join(c["question"].lower().split()) for c in bases.values()}
    eval_texts |= _texts(bases.values())
    multiturn = harness.load_multiturn()["cases"]
    eval_texts |= _texts(multiturn) | {" ".join(c["question"].lower().split())
                                       for c in multiturn}
    for case in data["cases"]:
        base = bases[case["base"]]
        assert not base.get("prior"), case["id"]  # single questions only
        assert (case["question"], case["acceptable"]) == (base["question"], base["acceptable"])
        assert set(case["acceptable"]) <= approved, case["id"]
        assert case["kind"] in ("generic", "cross-topic")
        speakers = [t["speaker"] for t in case["prior"]]
        assert "customer" in speakers and set(speakers) <= {"customer", "rep"}
    assert not _texts(data["cases"]) & eval_texts  # priors are not copied from eval items
    assert {c["kind"] for c in data["cases"]} == {"generic", "cross-topic"}


def test_without_prior_keeps_question_and_pages() -> None:
    data = harness.load_topic_switch()
    bare = harness.without_prior(data)
    assert bare["k"] == data["k"] and all("prior" not in c for c in bare["cases"])
    assert [(c["id"], c["question"], c["acceptable"]) for c in bare["cases"]] == [
        (c["id"], c["question"], c["acceptable"]) for c in data["cases"]]
    assert all(c["prior"] for c in data["cases"])  # the original is untouched
