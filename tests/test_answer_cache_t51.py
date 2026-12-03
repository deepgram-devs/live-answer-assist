"""T51 answer cache: approved cards reused for the same self-contained question with the same
inputs (fake LLM, fake retriever, temp files; no network)."""

from __future__ import annotations

import asyncio
import json
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import pytest

from live_answer_assist import cli
from live_answer_assist.answer_store import FILE_VERSION, FileAnswerCache, read_store, store_path
from live_answer_assist.engine.answer import (
    DEFAULT_RETRIEVAL_BUDGET_TOKENS,
    DEFAULT_RETRIEVAL_K,
    CardPipeline,
    Prompts,
)
from live_answer_assist.engine.answer_cache import (
    AnswerCacheStats,
    MemoryAnswerCache,
    answer_key,
    context_dependent,
    normalize_question,
)
from live_answer_assist.engine.core import Core
from live_answer_assist.engine.docs_index import Chunk
from live_answer_assist.engine.routing import DEFAULT_TEAMS, Routing, Team
from live_answer_assist.engine.sources import Allowlist, Source
from live_answer_assist.engine.speculation import SPECULATIVE_EFFECTS, DeferredEffects
from live_answer_assist.eval import scorecard
from live_answer_assist.events import CardEvent, DebugEvent, EventError, Link, TranscriptEvent
from live_answer_assist.profiles import ProfileError, parse_profile
from tests.fakes import FakeLlm, LlmCall, critic_json, is_redirect

REPO = Path(__file__).resolve().parent.parent
DIAR = "https://developers.deepgram.com/docs/diarization"
OTHER = "https://developers.deepgram.com/docs/keyterm"
APPROVED = {DIAR: "Speaker Diarization", OTHER: "Keyterm Prompting"}
QUESTION = "Does Nova-3 support speaker diarization on streaming audio?"
CONVO = f"[Customer] {QUESTION}"
SAY = "Yes, set diarize=true on pre-recorded and streaming requests."
CARD = (f"QUESTION: {QUESTION}\nSAY THIS: {SAY}\nLINKS:\n- Speaker Diarization — {DIAR}\n"
        "CONFIDENCE: High — none\nASK: Research")
CHUNKS = [Chunk(url=DIAR, title="Speaker Diarization", text="Set diarize=true.", topic="STT",
                seq=0)]
PROMPTS = Prompts(writer="WRITER", critic="CRITIC", writer_faq="WFAQ", critic_faq="CFAQ",
                  writer_quote="WQUOTE", critic_quote="CQUOTE")
REDIRECT_QUESTION = "Does Nova-3 run on a quantum computer cluster?"


@dataclass
class Check:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    links: list[Link] = field(default_factory=list)


@dataclass
class Checker:
    approved: dict[str, str] = field(default_factory=lambda: dict(APPROVED))

    def __call__(self, say: str, links: list) -> Check:
        bad = [f"link not allowlisted: {link.url}" for link in links
               if link.url not in self.approved]
        good = [Link(title=self.approved[link.url], url=link.url) for link in links
                if link.url in self.approved]
        if "discount" in say.lower():
            bad.append("pricing: discount")
        return Check(ok=not bad, reasons=bad, links=good)


class Retriever:
    def __init__(self, chunks: Sequence[Chunk] = CHUNKS) -> None:
        self.chunks = list(chunks)

    def search(self, query: str, k: int = 6, *, context: str = "",
               topics: Sequence[str] = ()) -> Sequence[Chunk]:
        return self.chunks


def _is_writer(call: LlmCall) -> bool:
    return "# Card to review" not in call.user


def _llm(writer: str = CARD, critic: str = critic_json()) -> FakeLlm:
    return FakeLlm(handler=lambda call: writer if _is_writer(call) else critic)


def _pipeline(llm: FakeLlm, cache: Any, **kw: Any) -> CardPipeline:
    options = {"prompts": PROMPTS, "checker": Checker(), "retriever": Retriever(),
               "knowledge_text": "TOC", **kw}
    return CardPipeline(llm, answer_cache=cache, **options)


def _run(pipeline: CardPipeline, utterance: str = QUESTION, **kw: Any):
    return asyncio.run(pipeline.run(f"[Customer] {utterance}", utterance, **kw))


class SpyCache(MemoryAnswerCache):
    """A MemoryAnswerCache that records get/put calls."""

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.gets: list[str] = []
        self.puts: list[dict[str, Any]] = []

    def get(self, scope: str, key: str) -> dict[str, Any] | None:
        self.gets.append(key)
        return super().get(scope, key)

    def put(self, scope: str, key: str, card: Any) -> None:
        self.puts.append(dict(card))
        super().put(scope, key, card)


class AlwaysHit:
    """A cache that always returns a valid card (to prove a lookup never happens)."""

    def __init__(self) -> None:
        self.gets = 0
        self.puts = 0

    def get(self, scope: str, key: str) -> dict[str, Any]:
        self.gets += 1
        return {"question": QUESTION, "say": SAY, "links": [{"title": "D", "url": DIAR}],
                "confidence": 0.9, "ask": "Research"}

    def put(self, scope: str, key: str, card: Any) -> None:
        self.puts += 1


# ---------- hit and miss ----------

def test_miss_stores_then_hit_skips_llm_calls() -> None:
    cache = SpyCache()
    first_llm = _llm()
    first = _run(_pipeline(first_llm, cache))
    assert first.card is not None and not first.card.cached
    assert len(first_llm.calls) == 2 and len(cache.puts) == 1
    stored = cache.puts[0]
    # no utterance; T61 adds the confidence word (the note is omitted when empty)
    assert set(stored) == {"question", "say", "links", "confidence", "ask", "confidence_level"}

    llm = _llm()
    pipeline = _pipeline(llm, cache)
    result = _run(pipeline)
    card = result.card
    assert llm.calls == []  # no writer, no critic
    assert card is not None and card.cached and card.kind == "answer"
    assert card.id != first.card.id
    assert (card.question, card.say, card.links, card.ask) == (
        first.card.question, first.card.say, first.card.links, first.card.ask)
    assert result.reason == "card"
    assert "answer_cache_ms" in result.timings
    assert pipeline.answer_cache_stats == AnswerCacheStats(hits=1, misses=0, stored=0)
    assert CardEvent.from_json(card.to_json()) == card


def test_hit_uses_the_current_utterance_and_normalized_question() -> None:
    cache = MemoryAnswerCache()
    _run(_pipeline(_llm(), cache))
    llm = _llm()
    variant = "um, does nova 3 support speaker diarization on streaming audio"
    result = _run(_pipeline(llm, cache), variant)
    assert llm.calls == [] and result.card.cached
    assert result.card.utterance == variant


def test_hit_through_core_has_real_latency() -> None:
    cache = MemoryAnswerCache()
    _run(_pipeline(_llm(), cache))
    now = [0.0]

    def clock() -> float:  # every reading is 100 ms later
        now[0] += 0.1
        return now[0]

    async def go() -> list[Any]:
        core = Core(_pipeline(_llm(), cache, debug=True), clock=clock, debug=True)

        async def events():
            yield TranscriptEvent(speaker="customer", text=QUESTION, is_final=True,
                                  utterance_end=True)
        return [event async for event in core.run(events())]

    out = asyncio.run(go())
    cards = [e for e in out if isinstance(e, CardEvent)]
    debugs = [e for e in out if isinstance(e, DebugEvent)]
    assert len(cards) == 1 and cards[0].cached and cards[0].latency_ms > 0
    assert len(debugs) == 1 and debugs[0].cached and debugs[0].outcome == "card"
    assert debugs[0].id == cards[0].id and debugs[0].critic_score is None


def _variant(name: str) -> dict[str, Any]:
    """Pipeline kwargs (or a cache namespace / retriever / question) differing in one input."""
    return {
        "question": {"utterance": "Does Nova-3 support speaker diarization on batch audio?"},
        "retrieved_content": {"retriever": Retriever([Chunk(
            url=DIAR, title="Speaker Diarization", text="Set diarize=true now.", topic="STT",
            seq=0)])},
        "retrieved_ids": {"retriever": Retriever([*CHUNKS, Chunk(
            url=OTHER, title="Keyterm Prompting", text="Boost terms.", topic="STT", seq=0)])},
        "writer_prompt": {"prompts": Prompts(writer="WRITER v2", critic="CRITIC",
                                             writer_faq="WFAQ", critic_faq="CFAQ",
                                             writer_quote="WQUOTE", critic_quote="CQUOTE")},
        "critic_prompt": {"prompts": Prompts(writer="WRITER", critic="CRITIC v2",
                                             writer_faq="WFAQ", critic_faq="CFAQ",
                                             writer_quote="WQUOTE", critic_quote="CQUOTE")},
        "faq_addendum": {"prompts": Prompts(writer="WRITER", critic="CRITIC",
                                            writer_faq="WFAQ v2", critic_faq="CFAQ",
                                            writer_quote="WQUOTE", critic_quote="CQUOTE")},
        "quote_addendum": {"prompts": Prompts(writer="WRITER", critic="CRITIC",
                                              writer_faq="WFAQ", critic_faq="CFAQ",
                                              writer_quote="WQUOTE v2", critic_quote="CQUOTE")},
        "toc": {"knowledge_text": "TOC v2"},
        "writer_model": {"writer_model": "claude-other-writer"},
        "critic_model": {"critic_model": "claude-other-critic"},
        "min_score": {"min_score": 7},
        "routing_teams": {"routing": Routing(teams=(*DEFAULT_TEAMS, Team("Partners")))},
        "retrieval_k": {"retrieval_k": DEFAULT_RETRIEVAL_K + 1},
        "retrieval_budget": {"retrieval_budget_tokens": DEFAULT_RETRIEVAL_BUDGET_TOKENS + 100},
        "retrieval_context_turns": {"retrieval_context_turns": 3},
        "package": {"namespace": {"package": "sales", "docs_version": "d1", "faq_version": "f1"}},
        "docs_version": {"namespace": {"package": "appeng", "docs_version": "d2",
                                       "faq_version": "f1"}},
        "faq_version": {"namespace": {"package": "appeng", "docs_version": "d1",
                                      "faq_version": "f2"}},
    }[name]


KEY_COMPONENTS = ("question", "retrieved_content", "retrieved_ids", "writer_prompt",
                  "critic_prompt", "faq_addendum", "quote_addendum", "toc", "writer_model",
                  "critic_model", "min_score", "routing_teams", "retrieval_k",
                  "retrieval_budget", "retrieval_context_turns", "package", "docs_version",
                  "faq_version")
BASE_NAMESPACE = {"package": "appeng", "docs_version": "d1", "faq_version": "f1"}


@pytest.mark.parametrize("component", KEY_COMPONENTS)
def test_every_key_component_changes_the_key(component: str) -> None:
    store: dict[str, Any] = {}
    cache = MemoryAnswerCache(namespace=BASE_NAMESPACE)
    _run(_pipeline(_llm(), cache))
    store.update(cache.entries)
    # Same inputs: a hit.
    llm = _llm()
    assert _run(_pipeline(llm, cache)).card.cached and llm.calls == []

    change = dict(_variant(component))
    utterance = change.pop("utterance", QUESTION)
    namespace = change.pop("namespace", BASE_NAMESPACE)
    other = MemoryAnswerCache(namespace=namespace, entries=store, scope=cache.scope)
    llm = _llm()
    result = _run(_pipeline(llm, other, **change), utterance)
    assert len(llm.calls) == 2, component  # a miss: writer + critic ran again
    assert result.card is not None and not result.card.cached


def test_quote_check_flag_is_part_of_the_key() -> None:
    cache = MemoryAnswerCache()
    _run(_pipeline(_llm(), cache))
    quote_card = CARD.replace("SAY THIS:", "QUOTE: Set diarize=true.\nSAY THIS:")
    llm = _llm(quote_card)
    result = _run(_pipeline(llm, cache, quote_check=True))
    assert len(llm.calls) == 2 and not result.card.cached


def test_answer_key_parts() -> None:
    assert answer_key("Does X work?", "R", "S") == answer_key("does x work", "R", "S")
    assert answer_key("Does X work?", "R", "S") != answer_key("Does X work?", "R2", "S")
    assert answer_key("Does X work?", "R", "S") != answer_key("Does X work?", "R", "S2")
    assert normalize_question("  Um, so DOES Nova-3 work?! ") == "does nova 3 work"


# ---------- context-dependent questions ----------

CONTEXT_DEPENDENT = (
    "Does it support speaker diarization on streaming audio?",   # pronoun
    "Can that model label speakers on streaming audio calls?",   # demonstrative
    "Do they offer speaker labels for streaming audio calls?",   # pronoun
    "Which one handles speaker labels for streaming audio best?",
    "And does Nova-3 support speaker diarization on streaming?",  # continuation
    "What about speaker diarization for streaming audio calls?",
    "How about speaker diarization for streaming audio calls?",
    "Does Nova-2 support speaker diarization on streaming too?",  # comparison
    "Does Nova-2 support speaker diarization on streaming as well?",
    "Speaker labels?",                                             # short ellipsis
    "The streaming rate limit?",
)


@pytest.mark.parametrize("utterance", CONTEXT_DEPENDENT)
def test_context_dependent_questions_never_hit_or_store(utterance: str) -> None:
    assert context_dependent(utterance)
    cache = AlwaysHit()
    llm = _llm()
    pipeline = _pipeline(llm, cache)
    result = _run(pipeline, utterance)
    assert cache.gets == 0 and cache.puts == 0
    assert len(llm.calls) == 2 and not result.card.cached
    assert pipeline.answer_cache_stats.bypassed == 1


def test_brief_makes_every_question_context_dependent() -> None:
    assert context_dependent(QUESTION, brief="Customer runs on-prem.")
    cache = AlwaysHit()
    llm = _llm()
    result = _run(_pipeline(llm, cache), brief="Customer runs on-prem.")
    assert cache.gets == 0 and cache.puts == 0 and not result.card.cached


@pytest.mark.parametrize("utterance", (
    QUESTION,
    "What languages does Nova-3 support for streaming?",
    "What is the max file size for pre-recorded audio?",
    "So, is there a profanity filter for streaming audio?",
))
def test_self_contained_questions_are_cacheable(utterance: str) -> None:
    assert not context_dependent(utterance)


def test_already_answered_question_is_not_served_from_cache() -> None:
    cache = MemoryAnswerCache()
    _run(_pipeline(_llm(), cache))
    llm = _llm()
    result = _run(_pipeline(llm, cache), answered=[QUESTION])
    assert len(llm.calls) == 2 and not result.card.cached


# ---------- never cached ----------

@pytest.mark.parametrize("writer,critic", (
    (CARD, critic_json(score=6)),                                   # under threshold
    (CARD, critic_json(failed=("grounded",))),                      # failed check
    (CARD, "not json"),                                             # critic error
    (CARD.replace(DIAR, "https://evil.example.com/x"), critic_json()),  # allowlist guard
    (CARD.replace(SAY, "We can offer a discount."), critic_json()),     # commitment guard
    (f"QUESTION: {REDIRECT_QUESTION}\nSAY THIS: The approved docs don't cover this.\n"
     "LINKS:\nCONFIDENCE: Low — none\nASK: Research", critic_json()),  # not covered
))
def test_redirects_are_never_cached(writer: str, critic: str) -> None:
    cache = SpyCache()
    result = _run(_pipeline(_llm(writer, critic), cache))
    assert is_redirect(result.card)
    assert cache.puts == [] and cache.entries == {}
    llm = _llm(writer, critic)
    _run(_pipeline(llm, cache))
    assert llm.calls  # asked again, nothing reused


def test_no_card_and_errors_are_never_cached() -> None:
    cache = SpyCache()
    assert _run(_pipeline(_llm("NO_CARD"), cache)).card is None
    assert _run(_pipeline(FakeLlm(responses=[RuntimeError("boom")]), cache)).card is None
    assert cache.puts == []


def test_speculative_run_does_not_store_but_may_hit() -> None:
    cache = SpyCache()

    async def speculative(pipeline: CardPipeline):
        SPECULATIVE_EFFECTS.set(DeferredEffects())
        return await pipeline.run(CONVO, QUESTION)

    result = asyncio.run(speculative(_pipeline(_llm(), cache)))
    assert result.card is not None and cache.puts == []
    _run(_pipeline(_llm(), cache))  # a committed run stores
    llm = _llm()
    hit = asyncio.run(speculative(_pipeline(llm, cache)))
    assert hit.card.cached and llm.calls == []


def test_cached_card_rechecked_by_code_guards() -> None:
    cache = MemoryAnswerCache()
    _run(_pipeline(_llm(), cache))
    llm = _llm()
    narrower = Checker(approved={OTHER: "Keyterm Prompting"})  # DIAR no longer allowlisted
    result = _run(_pipeline(llm, cache, checker=narrower))
    assert llm.calls  # the cached card was not served: the writer ran again
    assert is_redirect(result.card)  # and the fresh draft fails the narrower allowlist


def test_unusable_entry_is_a_miss() -> None:
    cache = AlwaysHit()
    cache.get = lambda scope, key: {"question": QUESTION, "links": "not a list"}  # type: ignore
    llm = _llm()
    result = _run(_pipeline(llm, cache))
    assert len(llm.calls) == 2 and not result.card.cached


def test_cache_errors_never_break_the_card() -> None:
    class Broken:
        def get(self, scope, key):
            raise OSError("disk")

        def put(self, scope, key, card):
            raise OSError("disk")

    result = _run(_pipeline(_llm(), Broken()))
    assert result.card is not None and not result.card.cached


def test_no_cache_means_no_change() -> None:
    llm = _llm()
    pipeline = _pipeline(llm, None)
    assert _run(pipeline).card is not None
    assert _run(pipeline).card is not None
    assert len(llm.calls) == 4 and pipeline.answer_cache_stats == AnswerCacheStats()


# ---------- memory cache: TTL, size cap, invalidation ----------

def test_ttl_expiry() -> None:
    now = [1000.0]
    cache = MemoryAnswerCache(now=lambda: now[0], ttl_s=10)
    cache.put("s", "k", {"question": "q", "say": "a"})
    assert cache.get("s", "k") is not None
    now[0] += 11
    assert cache.get("s", "k") is None and len(cache) == 0


def test_default_ttl_is_seven_days() -> None:
    assert MemoryAnswerCache().ttl_s == 7 * 24 * 3600


def test_size_cap_evicts_oldest() -> None:
    now = [0.0]
    cache = MemoryAnswerCache(now=lambda: now[0], max_entries=2)
    for key in ("a", "b", "c"):
        now[0] += 1
        cache.put("s", key, {"question": key})
    assert set(cache.entries) == {"b", "c"}


def test_scope_change_clears_everything() -> None:
    cache = MemoryAnswerCache(namespace={"faq_version": "1"})
    cache.put("s", "k", {"question": "q"})
    assert cache.get("s2", "k") is None and len(cache) == 0 and cache.cleared == 1
    cache.put("s2", "k", {"question": "q"})
    changed = MemoryAnswerCache(namespace={"faq_version": "2"}, entries=cache.entries,
                                scope=cache.scope)
    assert changed.get("s2", "k") is None and len(changed) == 0


# ---------- file store ----------

def test_file_store_persists_with_private_modes(tmp_path: Path) -> None:
    path = store_path(tmp_path / "answers", "appeng")
    cache = FileAnswerCache(path, namespace=BASE_NAMESPACE)
    _run(_pipeline(_llm(), cache))
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    data = json.loads(path.read_text())
    assert data["version"] == FILE_VERSION and len(data["entries"]) == 1
    assert QUESTION not in json.dumps(list(data["entries"]))  # keys are hashes
    again = FileAnswerCache(path, namespace=BASE_NAMESPACE)
    assert again.loaded == 1
    llm = _llm()
    assert _run(_pipeline(llm, again)).card.cached and llm.calls == []


@pytest.mark.parametrize("content", (
    "{not json", "[]", json.dumps({"version": 99, "scope": "", "entries": {}}),
    json.dumps({"version": FILE_VERSION, "scope": 3, "entries": {}}),
    json.dumps({"version": FILE_VERSION, "scope": "", "entries": []}),
))
def test_corrupt_file_is_ignored(tmp_path: Path, content: str) -> None:
    path = tmp_path / "appeng.json"
    path.write_text(content)
    assert read_store(path) == ("", {})
    cache = FileAnswerCache(path)
    assert cache.loaded == 0
    result = _run(_pipeline(_llm(), cache))  # works, then replaces the file
    assert result.card is not None and not result.card.cached
    assert read_store(path)[1]


def test_corrupt_entries_are_ignored(tmp_path: Path) -> None:
    path = tmp_path / "appeng.json"
    cache = FileAnswerCache(path)
    _run(_pipeline(_llm(), cache))
    data = json.loads(path.read_text())
    key = next(iter(data["entries"]))
    data["entries"] = {key: {"stored_at": "yesterday", "card": {"question": QUESTION}},
                       "x": "junk"}
    path.write_text(json.dumps(data))
    llm = _llm()
    assert not _run(_pipeline(llm, FileAnswerCache(path))).card.cached
    assert len(llm.calls) == 2


def test_namespace_change_clears_the_file(tmp_path: Path) -> None:
    path = tmp_path / "appeng.json"
    _run(_pipeline(_llm(), FileAnswerCache(path, namespace=BASE_NAMESPACE)))
    newer = FileAnswerCache(path, namespace={**BASE_NAMESPACE, "faq_version": "f2"})
    llm = _llm()
    assert not _run(_pipeline(llm, newer)).card.cached
    assert len(read_store(path)[1]) == 1 and newer.cleared == 1


def test_write_failure_keeps_memory_and_warns_once(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("")
    warnings: list[str] = []
    cache = FileAnswerCache(blocker / "answers" / "appeng.json", warn=warnings.append)
    _run(_pipeline(_llm(), cache))
    llm = _llm()
    assert _run(_pipeline(llm, cache)).card.cached
    assert len(warnings) == 1 and "in memory" in warnings[0]


# ---------- events ----------

def test_card_cached_field_is_additive() -> None:
    card = CardEvent(id="a", question="q", say="s")
    assert card.cached is False and "cached" not in card.to_dict()
    cached = CardEvent(id="a", question="q", say="s", cached=True)
    assert json.loads(cached.to_json())["cached"] is True
    assert CardEvent.from_json(cached.to_json()) == cached
    assert CardEvent.from_dict({"id": "a", "question": "q"}).cached is False
    with pytest.raises(EventError):
        CardEvent(id="a", question="q", cached="yes")  # type: ignore[arg-type]
    with pytest.raises(EventError):
        CardEvent(id="a", question="q", kind="no_answer", ask="Support", cached=True)


def test_debug_cached_field_is_additive() -> None:
    debug = DebugEvent(id="a", outcome="card")
    assert "cached" not in debug.to_dict()
    cached = DebugEvent(id="a", outcome="card", cached=True)
    assert DebugEvent.from_json(cached.to_json()) == cached
    with pytest.raises(EventError):
        DebugEvent(id="a", cached=1)  # type: ignore[arg-type]


def test_debug_event_marks_cached_card() -> None:
    cache = MemoryAnswerCache()
    _run(_pipeline(_llm(), cache, debug=True))
    result = _run(_pipeline(_llm(), cache, debug=True))
    assert result.debug.cached and result.debug.outcome == "card"
    assert result.debug.id == result.card.id
    assert result.debug.draft_say == SAY


# ---------- cli ----------

def _replay_question(cli_replay: dict[str, Any]) -> None:
    cli_replay["stt"].events = [TranscriptEvent(speaker="customer", text=QUESTION,
                                                is_final=True, utterance_end=True)]


def test_cli_answer_cache_flag_reuses_card_across_runs(cli_replay, capsys,
                                                       monkeypatch) -> None:
    _replay_question(cli_replay)
    calls: list[Any] = []
    real = cli.AnthropicLlm

    def counting(api_key: str, **kw: Any):
        llm = real(api_key, **kw)
        calls.append(llm)
        return llm

    monkeypatch.setattr(cli, "AnthropicLlm", counting)
    assert cli.main(cli_replay["argv"]("--answer-cache")) == 0
    out = capsys.readouterr().out
    assert "answer cache on: 0 saved answer(s)" in out
    assert "answer cache: 0 hit(s), 1 miss(es), 1 stored" in out
    first_calls = len(calls[0].calls)
    assert first_calls == 2
    assert cli.main(cli_replay["argv"]("--answer-cache")) == 0
    out = capsys.readouterr().out
    assert "answer cache on: 1 saved answer(s)" in out
    assert "answer cache: 1 hit(s), 0 miss(es), 0 stored" in out
    assert len(calls[0].calls) == first_calls  # the same fake: no new calls
    files = list(Path(cli.ANSWERS_DIR).iterdir())
    assert [f.name for f in files] == ["appeng.json"]


def test_cli_answer_cache_default_on(cli_replay, capsys) -> None:
    _replay_question(cli_replay)
    assert cli.DEFAULT_ANSWER_CACHE is True
    assert cli.main(cli_replay["argv"]()) == 0
    out = capsys.readouterr().out
    assert "answer cache on: 0 saved answer(s)" in out
    assert "answer cache: 0 hit(s), 1 miss(es), 1 stored" in out
    # The conftest redirect: the run's file is in a temp folder, never the repo's .cache/.
    assert [f.name for f in Path(cli.ANSWERS_DIR).iterdir()] == ["appeng.json"]
    assert not str(cli.ANSWERS_DIR).startswith(str(REPO / ".cache"))


def test_cli_no_answer_cache_turns_it_off(cli_replay, capsys) -> None:
    _replay_question(cli_replay)
    assert cli.main(cli_replay["argv"]("--no-answer-cache")) == 0
    out = capsys.readouterr().out
    assert "answer cache" not in out
    assert not Path(cli.ANSWERS_DIR).exists()


def _cache_args(tmp_path: Path) -> Any:
    import argparse
    return argparse.Namespace(answer_cache=True, knowledge_package=None,
                              cache_dir=str(tmp_path / "docs"), faq_version="f1")


def _allowlist(*urls: str) -> Allowlist:
    return Allowlist([Source(url=url, title=APPROVED.get(url, "Page"), type="docs")
                      for url in urls])


def test_allowlist_hash_tracks_urls_and_titles() -> None:
    base = cli.allowlist_hash(_allowlist(DIAR, OTHER))
    assert base == cli.allowlist_hash(_allowlist(OTHER, DIAR))  # order does not matter
    assert base != cli.allowlist_hash(_allowlist(DIAR))
    renamed = Allowlist([Source(url=DIAR, title="Diarization v2", type="docs"),
                         Source(url=OTHER, title=APPROVED[OTHER], type="docs")])
    assert base != cli.allowlist_hash(renamed)


def test_allowlist_change_clears_the_cache(tmp_path: Path) -> None:
    args = _cache_args(tmp_path)
    first = cli.make_answer_cache(args, lambda msg: None, _allowlist(DIAR, OTHER))
    _run(_pipeline(_llm(), first))
    assert len(first) == 1
    # Same allowlist: the saved card is served again.
    same = cli.make_answer_cache(args, lambda msg: None, _allowlist(DIAR, OTHER))
    llm = _llm()
    assert _run(_pipeline(llm, same)).card.cached and llm.calls == []
    # A page added to sources.csv: the first lookup clears the saved answers.
    changed = cli.make_answer_cache(args, lambda msg: None,
                                    _allowlist(DIAR, OTHER, "https://deepgram.com/x"))
    assert changed.loaded == 1
    llm = _llm()
    result = _run(_pipeline(llm, changed))
    assert len(llm.calls) == 2 and not result.card.cached
    assert changed.namespace["allowlist"] != same.namespace["allowlist"]


def test_cli_no_answer_cache_beats_profile(monkeypatch) -> None:
    parser = cli.build_parser()
    profile = parse_profile("t", REPO / "profiles" / "appeng", {
        "description": "t", "audience_prompt": "../../prompts/audience_appeng.md",
        "sources": "../../sources.csv", "settings": {"answer_cache": True}})
    args = parser.parse_args(["--replay", "x.wav"])
    assert cli.apply_profile(args, profile, {}).answer_cache is True
    args = parser.parse_args(["--replay", "x.wav", "--no-answer-cache"])
    assert cli.apply_profile(args, profile, {}).answer_cache is False


def test_profile_answer_cache_must_be_bool() -> None:
    with pytest.raises(ProfileError, match="answer_cache must be true or false"):
        parse_profile("t", REPO / "profiles" / "appeng", {
            "description": "t", "audience_prompt": "../../prompts/audience_appeng.md",
            "sources": "../../sources.csv", "settings": {"answer_cache": "yes"}})


# ---------- scorecard ----------

def test_scorecard_parser_answer_cache_flag() -> None:
    parser = scorecard.build_parser()
    assert parser.parse_args(["run"]).answer_cache is False
    assert parser.parse_args(["run", "--answer-cache"]).answer_cache is True


def test_scorecard_sequential_repeats_never_overlap() -> None:
    active: dict[str, int] = {}
    overlaps: list[str] = []

    async def ask(question: str, context: Any = ()) -> scorecard.Capture:
        active[question] = active.get(question, 0) + 1
        if active[question] > 1:
            overlaps.append(question)
        await asyncio.sleep(0.01)
        active[question] -= 1
        return scorecard.Capture()

    async def judge(*args: Any) -> Any:
        raise AssertionError("no judge for empty captures")

    records = [{"id": f"q{n}", "question": f"question {n}"} for n in range(3)]
    todo = scorecard.jobs({"outside": records}, 3, None)
    for sequential in (True, False):
        overlaps.clear()
        state = scorecard.RunState()
        asyncio.run(scorecard.run_jobs(todo, ask, judge, None, state, concurrency=9,
                                       sequential_repeats=sequential))
        assert len(state.results) == 9
        assert bool(overlaps) is not sequential
        assert all(r["cached"] is False for r in state.results)


def test_scorecard_summary_counts_cached_runs() -> None:
    rows = [{"set": "outside", "id": "a", "outcome": "correct", "cached": True,
             "latency_ms": 5.0, "timings": {}},
            {"set": "outside", "id": "a", "outcome": "correct", "cached": False,
             "latency_ms": 9.0, "timings": {}}]
    assert scorecard.summarize_set(rows)["cached"] == 1


def test_scorecard_harness_has_no_cache_by_default(tmp_path: Path) -> None:
    import argparse
    args = argparse.Namespace(answer_cache=True)  # a profile setting alone never adds one
    harness = scorecard.Harness(args, FakeLlm(), index=None, toc="", prompts=PROMPTS,
                                allowlist=None)
    assert getattr(harness.args, "answer_cache_store", None) is None


def test_cached_text_is_sanitized_again() -> None:
    cache = AlwaysHit()
    cache.get = lambda scope, key: {  # type: ignore[method-assign]
        "question": "See evil.example.com now?", "say": "Set\x1b[31m diarize=true.",
        "links": [{"title": "Diar\x07", "url": DIAR}], "confidence": 0.9, "ask": "Not a team"}
    result = _run(_pipeline(_llm(), cache))
    card = result.card
    assert card.cached
    assert "evil.example.com" not in card.question
    assert "\x1b" not in card.say and "\x07" not in card.links[0].title
    assert card.ask == "Product / Engineering"  # not on the list -> the default team


# ---------- scorecard consistency: a hit has the storing run's retrieval hash ----------

def test_scorecard_cache_hit_reports_the_storing_runs_retrieval_hash() -> None:
    cache = scorecard.ScorecardAnswerCache()
    storer = scorecard._RunInputs(scorecard.RetrievalRecorder(FakeLlm()))
    storer.recorder.blocks.append("retrieved block")
    token = scorecard._CURRENT_RUN.set(storer)
    try:
        cache.put("s", "k", {"question": QUESTION, "say": SAY})
    finally:
        scorecard._CURRENT_RUN.reset(token)
    hit = scorecard._RunInputs(scorecard.RetrievalRecorder(FakeLlm()))
    token = scorecard._CURRENT_RUN.set(hit)
    try:
        assert cache.get("s", "k") is not None
        assert cache.get("s", "missing") is None
    finally:
        scorecard._CURRENT_RUN.reset(token)
    assert hit.cached_retrieval_hash == scorecard.input_hash(["retrieved block"])


def test_scorecard_answer_cache_run_counts_hits_as_same_input(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    from live_answer_assist.engine.answer import WARMUP_CRITIC_USER, WARMUP_WRITER_USER
    from live_answer_assist.engine.docs_index import DocsIndex
    from tests.test_scorecard import (
        ALLOWLIST, FAQ, KEYTERM, PROFANITY, _committed, _verdict, es,
    )

    for name in ("WRITER_MODEL", "CRITIC_MODEL", "WRITER_EFFORT", "CRITIC_EFFORT",
                 "MIN_CRITIC_SCORE", "JUDGE_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    writer_calls: list[str] = []

    def handler(call: LlmCall) -> str:
        if call.system == scorecard.JUDGE_SYSTEM:
            return _verdict("correct")
        if call.user in (WARMUP_WRITER_USER, WARMUP_CRITIC_USER):
            return "NO_CARD" if call.user == WARMUP_WRITER_USER else "{}"
        if "# Card to review" in call.user:
            return critic_json()
        utterance = call.user.split("# Latest customer utterance\n", 1)[1]
        if "swear" not in utterance:
            return "NO_CARD"
        writer_calls.append(utterance)
        return ("QUESTION: How do I bleep out swear words?\nSAY THIS: Set "
                f"profanity_filter=true.\nLINKS:\n- Profanity filtering — {PROFANITY}\n"
                "CONFIDENCE: High — none\nASK: Product / Engineering")

    fake = FakeLlm(handler=handler)
    monkeypatch.setattr(scorecard, "AnthropicLlm", lambda key: fake)
    index = DocsIndex([
        Chunk(url=PROFANITY, title="Profanity filtering", text="profanity_filter=true masks "
              "swear words in the transcript.", topic="STT"),
        Chunk(url=KEYTERM, title="Keyterm Prompting", text="keyterm boosts rare product "
              "names.", topic="STT"),
    ])

    async def fake_index(args: Any, sources: Any, status: Any) -> DocsIndex:
        return index

    monkeypatch.setattr(cli, "load_index", fake_index)
    frozen = tmp_path / "eval"
    es.freeze(FAQ, frozen, ALLOWLIST, now="2026-01-01T00:00:00Z")
    committed = _committed(tmp_path, "outside.jsonl")
    out_dir = tmp_path / "out"
    code = scorecard.main(["run", "--eval-dir", str(frozen), "--committed-dir", str(committed),
                           "--sets", "outside", "--repeat", "3", "--concurrency", "2",
                           "--answer-cache", "--out-dir", str(out_dir),
                           "--cache-dir", str(tmp_path / "nocache")])
    assert code == scorecard.EXIT_OK, capsys.readouterr()
    (report_path,) = out_dir.glob("*.json")
    report = json.loads(report_path.read_text())
    swear = sorted((r for r in report["results"] if r["id"] == "out-fx-1"),
                   key=lambda r: r["run"])
    assert len(writer_calls) == 1  # one fresh card, then two cache hits
    assert [r["cached"] for r in swear] == [False, True, True]
    hashes = {r["retrieval_hash"] for r in swear}
    assert len(hashes) == 1 and "" not in hashes
    assert scorecard._input_kind(swear) == "same"


# ---------- displays: a calm "cached" label ----------

def _cached_card(cached: bool) -> CardEvent:
    return CardEvent(id="c1", question=QUESTION, say=SAY,
                     links=[Link(title="Speaker Diarization", url=DIAR)], confidence=0.9,
                     latency_ms=120.0, utterance=QUESTION, cached=cached)


def test_terminal_card_shows_cached_label_only_when_cached() -> None:
    from live_answer_assist.display.terminal import render_card
    assert render_card(_cached_card(True)).splitlines()[-1] == "High · 0.1s · cached"
    assert "cached" not in render_card(_cached_card(False))


def test_terminal_debug_shows_cached_line_only_when_cached() -> None:
    from live_answer_assist.display.terminal import CACHED_DEBUG_LINE, render_debug
    event = DebugEvent(id="c1", question=QUESTION, utterance=QUESTION, draft_say=SAY,
                       outcome="card", cached=True)
    assert CACHED_DEBUG_LINE in render_debug(event).splitlines()
    event.cached = False
    assert CACHED_DEBUG_LINE not in render_debug(event)


def test_web_page_labels_cached_cards_and_debug_panels() -> None:
    static = REPO / "live_answer_assist" / "display" / "web" / "static"
    js, css = (static / "app.js").read_text(), (static / "app.css").read_text()
    assert 'card.cached === true && card.kind !== "no_answer"' in js
    assert 'el("span", "cached", "cached")' in js
    assert "event.cached === true" in js
    assert "cached — reused approved card, no new draft or critic call" in js
    assert ".meta .cached, .debug .cached { color: var(--faint); font-size: 12px;" in css
