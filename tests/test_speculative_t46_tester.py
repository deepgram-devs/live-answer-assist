"""T46 tester: adversarial checks of speculative cards (Flux EagerEndOfTurn). Fake clock,
FakeLlm-backed CardPipelines and gated fakes; no network."""

from __future__ import annotations

import asyncio
import copy
import json
import random
from typing import Any

import pytest

from live_answer_assist import cli
from live_answer_assist.engine.answer import PipelineResult
from live_answer_assist.engine.core import Core
from live_answer_assist.engine.docs_index import Chunk, DocsIndex
from live_answer_assist.engine.search import CallSearch
from live_answer_assist.events import CardEvent, DebugEvent, TranscriptEvent
from tests.fakes import FakeLlm, LlmCall, critic_json, instructions_text
from tests.test_answer import CARD_TEXT, PASS_JSON, WRITER_SYS, _pipeline
from tests.test_speculative_t46 import (
    SPEC_BOOKKEEPING,
    Clock,
    GatedPipe,
    Harness,
    core_snapshot,
    eager,
    final,
    flux_core,
    resumed,
    settle,
)

Q = "How do I get speaker labels?"
NO_DOCS = "QUESTION: How to get speaker labels\nSAY THIS: The approved docs don't cover this.\n" \
    "LINKS:\nCONFIDENCE: Low — none"


def _strip(event: Any) -> dict:
    d = json.loads(event.to_json())
    d.pop("id", None)
    d.pop("latency_ms", None)
    d.pop("timings", None)
    return d


class SlowLlm:
    """Writer/critic replies from a script; a reply "SLOW" sleeps far past any deadline."""

    def __init__(self, writer: Any, critic: Any) -> None:
        self.writer, self.critic = writer, critic
        self.calls: list[tuple[str, str]] = []

    async def complete_with_meta(self, *, system: Any, user: str, **kw: Any):
        from live_answer_assist.engine.llm import LlmResult

        role = "writer" if instructions_text(system) == WRITER_SYS else "critic"
        self.calls.append((role, user))
        reply = self.writer if role == "writer" else self.critic
        if reply == "SLOW":
            await asyncio.sleep(30)
        if isinstance(reply, BaseException):
            raise reply
        return LlmResult(text=reply)


SCRIPTS = {
    "card": (CARD_TEXT, PASS_JSON),
    "critic_fail": (CARD_TEXT, critic_json(score=3, passes=False, failed=("grounded",))),
    "below_threshold": (CARD_TEXT, critic_json(score=6, passes=False)),
    "no_card": ("NO_CARD", PASS_JSON),
    "not_covered": (NO_DOCS, PASS_JSON),
    "writer_error": (RuntimeError("boom"), PASS_JSON),
    "critic_error": (CARD_TEXT, RuntimeError("boom")),
    "critic_bad_json": (CARD_TEXT, "not json"),
    "writer_timeout": ("SLOW", PASS_JSON),
    "critic_timeout": (CARD_TEXT, "SLOW"),
}


def _run_script(name: str, speculative: bool, debug: bool = True) -> tuple[list[dict], list]:
    writer, critic = SCRIPTS[name]
    llm = SlowLlm(writer, critic)
    pipe = _pipeline(llm, deadline_s=0.2, debug=debug)
    clock = Clock(10.0)
    core = flux_core(pipe, clock, debug=debug, speculative=speculative)

    async def go() -> list[Any]:
        async with Harness(core) as h:
            await h.send(final("We record support calls.", 0.0, 1.0, speaker="rep"))
            if speculative:
                await h.send(eager(Q, 1.5, 2.5))
                await asyncio.sleep(0.01)
            await h.send(final(Q, 1.5, 2.5))
            out = await h.finish()
        return out

    out = asyncio.run(asyncio.wait_for(go(), 10))
    return [_strip(e) for e in out], llm.calls


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_used_speculative_result_equals_the_normal_run(name: str) -> None:
    """Same FakeLlm script: the eager-started (and used) run gives exactly the events and LLM
    messages of a normal run, incl. errors, timeouts and redirects."""
    plain, plain_calls = _run_script(name, speculative=False)
    spec, spec_calls = _run_script(name, speculative=True)
    assert spec == plain
    assert spec_calls == plain_calls


def test_redirect_and_nothing_outcomes_are_the_expected_ones() -> None:
    """Sanity of the equivalence matrix: the scripts hit card / redirect / nothing."""
    kinds = {}
    for name in SCRIPTS:
        out, _ = _run_script(name, speculative=True)
        cards = [e for e in out if e["type"] == "card"]
        kinds[name] = cards[0]["kind"] if cards else "nothing"
        for card in cards:
            if card["kind"] == "no_answer":
                assert card["say"] == "" and card["links"] == []
    assert kinds["card"] == "answer"
    assert kinds["critic_fail"] == kinds["below_threshold"] == "no_answer"
    assert kinds["critic_error"] == kinds["critic_timeout"] == "no_answer"
    assert kinds["no_card"] == kinds["writer_error"] == kinds["writer_timeout"] == "nothing"


# ---------- nothing before the commit ----------

def test_no_card_or_debug_before_the_end_event_even_after_many_eagers() -> None:
    llm = FakeLlm(handler=lambda c: CARD_TEXT if instructions_text(c.system) == WRITER_SYS
                  else PASS_JSON)
    core = flux_core(_pipeline(llm, debug=True), debug=True)
    emitted_at: list[int] = []

    async def go() -> None:
        sent = 0
        async with Harness(core) as h:
            for i in range(5):
                await h.send(eager(Q if i % 2 else Q.lower()))
                await asyncio.sleep(0.01)
                assert h.out == []  # finished runs never surface on their own
            await h.send(resumed(Q))
            await h.send(eager(Q))
            await asyncio.sleep(0.01)
            assert h.out == []
            sent = 1
            await h.send(final(Q))
            emitted_at.extend([sent] * len(h.out))
            out = await h.finish()
        assert [type(e) for e in out] == [CardEvent, DebugEvent]
        assert emitted_at == [1, 1]

    asyncio.run(go())


def test_cancelled_runs_never_leak_a_card_or_debug_event() -> None:
    """Finished runs for discarded texts (resumed, newer eager, different final) produce no
    event; only the committed text's card + debug show, with no trace of the earlier drafts."""
    def handler(call: LlmCall) -> str:
        if instructions_text(call.system) != WRITER_SYS:
            return PASS_JSON
        if "ZEBRA" in call.user.splitlines()[-1] or "ZEBRA" in call.user[-200:]:
            return CARD_TEXT.replace("Turn on diarization", "ZEBRA draft")
        return CARD_TEXT

    llm = FakeLlm(handler=handler)
    core = flux_core(_pipeline(llm, debug=True), debug=True)

    async def go() -> list[Any]:
        async with Harness(core) as h:
            await h.send(eager("ZEBRA one?"))
            await asyncio.sleep(0.01)
            await h.send(resumed("ZEBRA one?"))
            await h.send(eager("ZEBRA two?"))
            await asyncio.sleep(0.01)
            await h.send(final(Q))
            return await h.finish()

    out = asyncio.run(go())
    assert [type(e) for e in out] == [CardEvent, DebugEvent]
    assert all("ZEBRA" not in e.to_json() for e in out)
    stats = core.spec_stats()
    assert stats.started == 2 and stats.used == 0 and stats.cancelled + stats.discarded == 2


def test_eager_then_end_of_input_with_finished_run_emits_nothing() -> None:
    llm = FakeLlm(handler=lambda c: CARD_TEXT if instructions_text(c.system) == WRITER_SYS
                  else PASS_JSON)
    core = flux_core(_pipeline(llm, debug=True), debug=True)

    async def go() -> list[Any]:
        async with Harness(core) as h:
            await h.send(eager(Q))
            await asyncio.sleep(0.01)
            return await h.finish()

    assert asyncio.run(go()) == []
    assert core.spec_stats().discarded == 1


# ---------- dry-run prediction leaves no state ----------

def _core_state(core: Core) -> Any:
    """All of `vars(core)` except the speculation bookkeeping the eager signal itself changes
    (T46b: a new attribute is covered without editing this list), plus derived views."""
    return (core_snapshot(core, skip=SPEC_BOOKKEEPING),
            core._timer is None or core._timer.done(), core.conversation(), core.answered())


def test_prediction_dry_run_changes_no_core_state_with_hold_and_merge() -> None:
    """Hold (unpunctuated fragment waiting) + merge: an eager continuation predicts the merged
    job without touching the held turn, timer, queue, answered list or carded set; the commit
    then uses the run and the card equals a normal run's."""
    async def never(_s: float) -> None:
        await asyncio.Event().wait()

    def run(speculative: bool) -> tuple[list[dict], list[str]]:
        pipe = GatedPipe()
        core = Core(pipe, clock=Clock(), speculative=speculative, hold_s=1.0, merge_gap_s=2.0,
                    sleep=never, debug=True)

        async def go() -> list[Any]:
            async with Harness(core) as h:
                await h.send(final("We record calls", 0.0, 1.0))  # held (no punctuation)
                assert pipe.calls == []
                before = _core_state(core)
                if speculative:
                    await h.send(eager("and how do we redact names?", 1.2, 2.5))
                    assert _core_state(core) == before
                    assert pipe.utterances == ["We record calls and how do we redact names?"]
                await h.send(final("and how do we redact names?", 1.2, 2.5))
                pipe.release()
                await settle()
                out = await h.finish()
            if speculative:
                assert core.spec_stats().used == 1 and len(pipe.calls) == 1
            return out

        out = asyncio.run(go())
        return [_strip(e) for e in out], pipe.utterances

    assert run(True) == run(False)


def test_prediction_after_a_card_changes_no_answered_or_carded_state() -> None:
    pipe = GatedPipe()
    core = flux_core(pipe, debug=True)

    async def go() -> None:
        async with Harness(core) as h:
            await h.send(final("What is Nova-3?", 0.0, 1.0))
            pipe.release(0)
            await settle()
            assert len(h.cards) == 1
            before = _core_state(core)
            await h.send(eager("And does it stream?", 1.2, 2.0))  # merges with a carded part
            assert _core_state(core) == before
            assert pipe.utterances[-1] == "And does it stream?"  # only the continuation
            await h.send(resumed("And does it stream?", 1.2, 2.0))
            assert _core_state(core) == before
            await h.finish()

    asyncio.run(go())


# ---------- exceptions inside a speculative run ----------

class RaisingPipe:
    """Speculative (first) run raises; later runs return a card."""

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc
        self.calls: list[str] = []

    async def run(self, conversation: str, utterance: str, answered=None) -> PipelineResult:
        self.calls.append(utterance)
        await asyncio.sleep(0)
        if len(self.calls) == 1:
            raise self.exc
        card = CardEvent(id="c", question=utterance, say="ok", utterance=utterance)
        return PipelineResult(card=card, reason="card")


@pytest.mark.parametrize("exc, reruns", [
    (RuntimeError("x"), False),  # error outcome is used: nothing, like a normal run
    (ValueError("x"), False),
    (asyncio.CancelledError(), True),  # self-cancelled run: the job runs normally
])
def test_exception_in_speculative_run_never_crashes_the_core(exc: BaseException,
                                                             reruns: bool) -> None:
    pipe = RaisingPipe(exc)
    core = flux_core(pipe)

    async def go() -> list[Any]:
        async with Harness(core) as h:
            await h.send(eager(Q))
            await asyncio.sleep(0.01)
            await h.send(final(Q))
            await asyncio.sleep(0.01)
            await h.send(final("Let me pull up the redaction docs for you now.", 2.1, 2.9,
                               speaker="rep"))
            await h.send(final("And what about redaction?", 30.0, 31.0))  # core still works
            await asyncio.sleep(0.01)
            return await h.finish()

    out = asyncio.run(asyncio.wait_for(go(), 5))
    utterances = [c.utterance for c in out if isinstance(c, CardEvent)]
    if reruns:
        assert utterances == [Q, "And what about redaction?"]
    else:
        assert utterances == ["And what about redaction?"]


# ---------- many flips: bounded tasks, nothing left at close ----------

def test_rapid_eager_resumed_flips_keep_at_most_one_run_and_leave_no_tasks() -> None:
    pipe = GatedPipe()
    core = flux_core(pipe, debug=True)
    rng = random.Random(46)

    async def go() -> None:
        base = {t for t in asyncio.all_tasks()}
        async with Harness(core) as h:
            for i in range(300):
                text = f"Question number {rng.randint(0, 5)}?"
                await h.queue.put(eager(text) if rng.random() < 0.6 else resumed(text))
                if i % 7 == 0:
                    await settle()
                live = len(pipe.calls) - len(pipe.cancelled) - len(pipe.finished)
                assert live <= 1
            await settle()
            live = len(pipe.calls) - len(pipe.cancelled) - len(pipe.finished)
            assert live <= 1
            out = await h.finish()
        assert out == []
        await settle()
        leftover = {t for t in asyncio.all_tasks() if not t.done()} - base
        assert leftover == set()
        stats = core.spec_stats()
        assert stats.used == 0 and stats.started == stats.cancelled + stats.discarded

    asyncio.run(asyncio.wait_for(go(), 10))


def test_rep_eager_alone_starts_nothing() -> None:
    pipe = GatedPipe()
    core = flux_core(pipe)

    async def go() -> None:
        async with Harness(core) as h:
            await h.send(eager("Does that make sense?", speaker="rep"))
            await h.send(resumed("Does that make sense?"))
            assert pipe.calls == []
            assert await h.finish() == []
        assert core.spec_stats().started == 0

    asyncio.run(go())


def test_nova_options_never_enable_speculation() -> None:
    assert "speculative" not in cli.stt_core_options("nova")
    # retry 1 (leader decision): speculation is its own opt-in, off by default even for Flux
    assert "speculative" not in cli.stt_core_options("nova", speculative=True)
    assert "speculative" not in cli.stt_core_options("flux")
    assert cli.stt_core_options("flux", speculative=True)["speculative"] is True
    assert Core(GatedPipe()).speculative is False


# ---------- CallSearch: Nova behaviour identical to the pre-T46 code ----------

class PreT46Search(CallSearch):
    """CallSearch without the T46 fallback (the only T46 change to search.py: a search of the
    utterance still in progress uses its live candidates)."""

    def _in_progress(self, query: str) -> bool:
        return False


CHUNKS = [
    Chunk(url=f"https://d/{i}", title=f"P{i}", topic=f"t{i % 4}",
          text=" ".join(w for w in ["diarization speaker labels", "streaming websocket",
                                    "redaction pii names", "batch prerecorded",
                                    "language detection", "keyterms boost"][i % 6].split())
          + f" extra{i}")
    for i in range(18)
]
WORDS = "diarization speaker labels streaming websocket redaction pii names batch language " \
        "detection keyterms boost extra3 the a how do i".split()


@pytest.mark.parametrize("seed", range(25))
def test_callsearch_nova_sequences_match_pre_t46_code(seed: int) -> None:
    """Random Nova-style traffic (interims, finals, utterance ends, rep turns; searches only
    after a customer utterance end, sometimes while the next utterance is in progress, or for
    text never prepared): identical results and topic state with and without the T46 change."""
    rng = random.Random(seed)
    clock_a, clock_b = Clock(0.0), Clock(0.0)
    new = CallSearch(DocsIndex(CHUNKS), clock=clock_a)
    old = PreT46Search(DocsIndex(CHUNKS), clock=clock_b)
    pending: list[str] = []
    for step in range(120):
        t = step * 0.2
        clock_a.now = clock_b.now = t
        roll = rng.random()
        text = " ".join(rng.choice(WORDS) for _ in range(rng.randint(1, 6)))
        speaker = "customer" if rng.random() < 0.8 else "rep"
        if roll < 0.35:
            ev = TranscriptEvent(speaker=speaker, text=text)
        elif roll < 0.55:
            ev = TranscriptEvent(speaker=speaker, text=text, is_final=True)
        elif roll < 0.8:
            ev = TranscriptEvent(speaker=speaker, text=text, is_final=True, utterance_end=True)
            if speaker == "customer":
                pending.append(text)
        else:
            if pending and rng.random() < 0.7:
                query = pending.pop(0)
            else:
                query = text  # never prepared (e.g. a merged job)
            ctx = "[Customer] " + " ".join(rng.choice(WORDS) for _ in range(3))
            a = new.search(query, 4, context=ctx)
            b = old.search(query, 4, context=ctx)
            assert [c.url for c in a] == [c.url for c in b]
            assert new.topic_scores() == old.topic_scores()
            continue
        new.observe(ev)
        old.observe(ev)
    assert new.topic_scores() == old.topic_scores()


# ---------- CallSearch state across a cancelled speculative run ----------

def _search_run(speculative: bool) -> dict[str, float]:
    """eager "X" (searched) -> resumed -> committed "Y": the call's topic state afterwards."""
    llm = FakeLlm(handler=lambda c: "NO_CARD" if instructions_text(c.system) == WRITER_SYS
                  else PASS_JSON)
    search = CallSearch(DocsIndex(CHUNKS), clock=Clock(0.0))
    pipe = _pipeline(llm, retriever=search)
    core = flux_core(pipe, observer=search.observe, speculative=speculative)

    async def go() -> None:
        async with Harness(core) as h:
            if speculative:
                await h.send(eager("redaction pii names", 1.0, 2.0))
                await asyncio.sleep(0.01)
                await h.send(resumed("redaction pii names", 1.0, 2.0))
            await h.send(final("redaction pii names and streaming websocket?", 1.0, 3.0))
            await asyncio.sleep(0.01)
            await h.finish()

    asyncio.run(go())
    return search.topic_scores()


def test_cancelled_speculative_search_does_not_change_the_call_topics() -> None:
    """A speculative run that searched and was then discarded must not leave its turn in the
    call's topic state (it would decay/shift the topic hints of every later search)."""
    assert _search_run(speculative=True) == _search_run(speculative=False)


def _used_search_run(speculative: bool, queued_first: bool) -> tuple[dict, list[str]]:
    """Committed "Y" (eager first when speculative): topic state and the writer messages
    (which carry the retrieved docs). `queued_first`: an earlier customer question is still
    queued behind a running one when Y's eager arrives."""
    gate = asyncio.Event()
    writer_users: list[str] = []

    class Llm:
        async def complete_with_meta(self, *, system: Any, user: str, **kw: Any):
            from live_answer_assist.engine.llm import LlmResult

            if instructions_text(system) == WRITER_SYS:
                writer_users.append(user)
                if "first" in user.splitlines()[-1] or "first" in user[-120:]:
                    await gate.wait()
                return LlmResult(text="NO_CARD")
            return LlmResult(text=PASS_JSON)

    search = CallSearch(DocsIndex(CHUNKS), clock=Clock(0.0))
    pipe = _pipeline(Llm(), retriever=search)
    core = flux_core(pipe, observer=search.observe, speculative=speculative)
    y = "redaction pii names and streaming websocket?"

    async def go() -> None:
        async with Harness(core) as h:
            if queued_first:
                await h.send(final("batch prerecorded first?", 0.0, 1.0))
                await h.send(final("Let me check that for you right now.", 1.1, 2.0, speaker="rep"))
                await h.send(final("language detection second?", 5.0, 6.0))
                await h.send(final("Sure, one moment while I look.", 6.1, 7.0, speaker="rep"))
            if speculative:
                await h.send(eager(y, 10.0, 11.0))
                await asyncio.sleep(0.01)
            await h.send(final(y, 10.0, 11.0))
            gate.set()
            await asyncio.sleep(0.05)
            await h.finish()

    asyncio.run(go())
    return search.topic_scores(), sorted(writer_users)


def test_used_speculative_run_searches_like_the_normal_run() -> None:
    assert _used_search_run(True, False) == _used_search_run(False, False)


def test_used_speculative_run_with_earlier_job_queued_searches_like_the_normal_run() -> None:
    """Y's eager arrives while an earlier question is still queued (not yet searched); the
    committed Y coalesces that queued job, so the normal run never searches it either."""
    assert _used_search_run(True, True) == _used_search_run(False, True)


# ---------- retry 1: deferred search effects (engine.speculation) ----------

from live_answer_assist.engine import speculation  # noqa: E402
from live_answer_assist.engine.llm import LLM_TALLY  # noqa: E402


class SpySearch(CallSearch):
    """CallSearch that records, per search, whether it ran inside a speculative context."""

    def __init__(self, *a: Any, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.ctx: list[tuple[str, bool, bool]] = []

    def search(self, query: str, *a: Any, **kw: Any):
        self.ctx.append((query, speculation.SPECULATIVE_EFFECTS.get() is not None,
                         LLM_TALLY.get() is not None))
        return super().search(query, *a, **kw)


def _scenario(steps: list[tuple[str, Any]], speculative: bool, writer: str = "NO_CARD"):
    """Run `steps` ("send", event) / ("tick", None) through a core whose pipeline searches a
    SpySearch; eager/resumed steps are skipped when not speculative. Returns the search, the
    sorted writer messages and the core."""
    writer_users: list[str] = []

    def handler(call: LlmCall) -> str:
        if instructions_text(call.system) == WRITER_SYS:
            writer_users.append(call.user)
            return writer
        return PASS_JSON

    search = SpySearch(DocsIndex(CHUNKS), clock=Clock(0.0))
    pipe = _pipeline(FakeLlm(handler=handler), retriever=search)
    core = flux_core(pipe, observer=search.observe, speculative=speculative)

    async def go() -> None:
        async with Harness(core) as h:
            for kind, ev in steps:
                if kind == "tick":
                    await asyncio.sleep(0.01)
                elif ev.turn in ("eager", "resumed") and not speculative:
                    continue
                else:
                    await h.send(ev)
            await asyncio.sleep(0.02)
            await h.finish()

    asyncio.run(asyncio.wait_for(go(), 5))
    return search, sorted(writer_users), core


def _same_state(steps: list[tuple[str, Any]], writer: str = "NO_CARD", messages: bool = True):
    """Same call topics and recorded candidates as a normal run; with `messages`, every
    writer message of the normal run was also sent by the speculative core (which may send
    extra ones for wasted runs)."""
    spec, spec_users, core = _scenario(steps, True, writer)
    plain, plain_users, _ = _scenario(steps, False, writer)
    assert spec.topic_scores() == plain.topic_scores()
    assert list(spec._prepared) == list(plain._prepared)
    if messages:
        assert set(plain_users) <= set(spec_users)
    return spec, plain, core


def test_used_run_after_a_wasted_one_leaves_the_normal_state() -> None:
    x, y = "redaction pii names?", "streaming websocket diarization speaker labels?"
    spec, _, core = _same_state([
        ("send", eager(x, 1.0, 2.0)), ("tick", None), ("send", resumed(x, 1.0, 2.0)),
        ("send", eager(y, 1.0, 3.0)), ("tick", None), ("send", final(y, 1.0, 3.0)),
    ])
    stats = core.spec_stats()
    assert stats.started == 2 and stats.used == 1
    assert [q for q, in_spec, _ in spec.ctx if in_spec] == [x, y]  # both searched speculatively


def test_two_spec_runs_in_flight_with_different_text_apply_only_the_used_one() -> None:
    """B's run is committed and waits behind A (gated writer is not needed: A is still
    queued behind nothing, so both finish); C's run is in flight at the same time and is then
    wasted by a resumed. Only B's deferred effects apply."""
    a, b, c = "batch prerecorded?", "redaction pii names?", "language detection keyterms?"
    rep = "Let me check that for you right now."
    spec, _, core = _same_state([
        ("send", final(a, 0.0, 1.0)),
        ("send", final(rep, 1.1, 2.0, speaker="rep")),
        ("send", eager(b, 5.0, 6.0)), ("send", final(b, 5.0, 6.0)),
        ("send", final(rep, 6.1, 7.0, speaker="rep")),
        ("send", eager(c, 10.0, 11.0)), ("tick", None), ("send", resumed(c, 10.0, 11.0)),
    ])
    stats = core.spec_stats()
    assert stats.started == 2 and stats.used == 1 and stats.cancelled + stats.discarded == 1


def test_case_and_punctuation_difference_removes_the_committed_prepared_entry() -> None:
    """Eager text differs from the committed one only in case/punctuation: the run is used and
    the candidates recorded under the committed text are consumed, like a normal search."""
    committed = "Redaction PII  names streaming websocket?"
    steps = [
        ("send", TranscriptEvent(speaker="customer", text="redaction pii names")),
        ("send", eager("redaction pii names streaming websocket", 1.0, 2.0)), ("tick", None),
        ("send", final(committed, 1.0, 2.0)),
    ]
    # The used run was given the eager wording, so its writer message differs from a normal
    # run's by design (normalized match); state must still be the normal run's.
    spec, plain, core = _same_state(steps, messages=False)
    assert core.spec_stats().used == 1
    assert committed not in spec._prepared and committed not in plain._prepared


def test_deferred_effects_never_used_on_the_nova_path(monkeypatch) -> None:
    """Default (non-speculative) core, and a speculative core fed Nova events (no eager):
    no DeferredEffects is created or applied and every search runs outside a spec context."""
    made: list[Any] = []
    orig_init = speculation.DeferredEffects.__init__

    def spy_init(self) -> None:
        made.append(self)
        orig_init(self)

    monkeypatch.setattr(speculation.DeferredEffects, "__init__", spy_init)
    monkeypatch.setattr(speculation.DeferredEffects, "apply",
                        lambda self, u: pytest.fail("deferred effects applied on Nova"))
    text = "redaction pii names?"
    for speculative in (False, True):
        search, _, core = _scenario([
            ("send", TranscriptEvent(speaker="customer", text="redaction pii")),
            ("send", final(text, 1.0, 2.0)),
            ("send", final("Let me check that for you right now.", 2.1, 3.0, speaker="rep")),
            ("send", final("streaming websocket?", 4.0, 5.0)),
        ], speculative)
        assert search.ctx and all(not s and not t for _, s, t in search.ctx)
        assert core.spec_stats().started == 0
    assert made == []


def test_context_vars_do_not_leak_into_normal_runs_or_later_tasks() -> None:
    """A speculative run that is wasted, then a normal run of the committed (different) text,
    then a task created afterwards: only the speculative search sees the spec context."""
    search, _, _ = _scenario([
        ("send", eager("redaction pii names?", 1.0, 2.0)), ("tick", None),
        ("send", final("streaming websocket diarization?", 1.0, 3.0)),
    ], True)
    assert [(q, s) for q, s, _ in search.ctx] == [
        ("redaction pii names?", True), ("streaming websocket diarization?", False)]
    assert [t for _, _, t in search.ctx] == [True, False]

    async def later() -> tuple[Any, Any]:
        return speculation.SPECULATIVE_EFFECTS.get(), LLM_TALLY.get()

    assert asyncio.run(later()) == (None, None)
    assert speculation.SPECULATIVE_EFFECTS.get() is None and LLM_TALLY.get() is None
