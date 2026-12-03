"""T46: speculative card on Flux's eager end of turn. Fake clock, gated fake pipelines and
FakeLlm-backed CardPipelines; no network."""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import json
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import pytest

from live_answer_assist import cli
from live_answer_assist.engine import guards, sources
from live_answer_assist.engine.answer import CardPipeline, PipelineResult, load_prompts
from live_answer_assist.engine.core import (
    Core,
    SpecStats,
    aiter_events,
    normalize_turn_text,
    transcript_events_from_text,
)
from live_answer_assist.engine.llm import LLM_TALLY, LlmResult, LlmTally, complete_with_meta
from live_answer_assist.events import CardEvent, DebugEvent, TranscriptEvent
from tests.fakes import FakeLlm, LlmCall, instructions_text
from tests.test_answer import CARD_TEXT, PASS_JSON, WRITER_SYS, _pipeline
from tests.test_core_golden import FIXTURES, GOLDEN, NAMES, REPO
from tests.test_pipeline_golden import PASS_JSON as GOLDEN_PASS_JSON
from tests.test_pipeline_golden import WRITER as GOLDEN_WRITER

Q = "Does Nova-3 support diarization?"


# ---------- helpers ----------

class Clock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


@dataclass
class GatedPipe:
    """Fake pipeline: each run waits until the test releases it; records starts, cancels."""

    calls: list[tuple[str, str]] = field(default_factory=list)
    answered: list[Any] = field(default_factory=list)
    gates: list[asyncio.Event] = field(default_factory=list)
    cancelled: list[str] = field(default_factory=list)
    finished: list[str] = field(default_factory=list)
    card: bool = True

    async def run(self, conversation: str, utterance: str, answered=None) -> PipelineResult:
        self.calls.append((conversation, utterance))
        self.answered.append(answered)
        gate = asyncio.Event()
        self.gates.append(gate)
        try:
            await gate.wait()
        except asyncio.CancelledError:
            self.cancelled.append(utterance)
            raise
        self.finished.append(utterance)
        debug = DebugEvent(id=f"d{len(self.calls)}", utterance=utterance, outcome="card",
                           reason="card")
        if not self.card:
            return PipelineResult(card=None, reason="no_card", debug=debug)
        card = CardEvent(id=f"c{len(self.calls)}", question=utterance, say="ok",
                         utterance=utterance)
        return PipelineResult(card=card, reason="card", timings={"total_ms": 1.0}, debug=debug)

    @property
    def utterances(self) -> list[str]:
        return [u for _, u in self.calls]

    def release(self, index: int = -1) -> None:
        self.gates[index].set()


async def settle() -> None:
    for _ in range(30):
        await asyncio.sleep(0)


class Harness:
    """Feeds events to a running core one by one and collects what it yields."""

    def __init__(self, core: Core) -> None:
        self.core = core
        self.queue: asyncio.Queue = asyncio.Queue()
        self.out: list[Any] = []
        self._task: asyncio.Task | None = None

    async def __aenter__(self) -> Harness:
        async def source():
            while True:
                event = await self.queue.get()
                if event is None:
                    return
                yield event

        async def consume():
            async for item in self.core.run(source()):
                self.out.append(item)

        self._task = asyncio.create_task(consume())
        return self

    async def send(self, *events: TranscriptEvent) -> None:
        for event in events:
            await self.queue.put(event)
            await settle()

    async def finish(self) -> list[Any]:
        await self.queue.put(None)
        assert self._task is not None
        await asyncio.wait_for(self._task, 5)
        return self.out

    async def __aexit__(self, *exc: Any) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    @property
    def cards(self) -> list[CardEvent]:
        return [e for e in self.out if isinstance(e, CardEvent)]


def eager(text: str, start: float = 1.0, end: float = 2.0,
          speaker: str = "customer") -> TranscriptEvent:
    return TranscriptEvent(speaker=speaker, text=text, start=start, end=end, turn="eager")


def resumed(text: str, start: float = 1.0, end: float = 2.0) -> TranscriptEvent:
    return TranscriptEvent(speaker="customer", text=text, start=start, end=end, turn="resumed")


def final(text: str, start: float = 1.0, end: float = 2.0,
          speaker: str = "customer") -> TranscriptEvent:
    return TranscriptEvent(speaker=speaker, text=text, is_final=True, utterance_end=True,
                           start=start, end=end, turn="end")


def flux_core(pipe: Any, clock: Clock | None = None, **kw: Any) -> Core:
    opts = {**cli.stt_core_options("flux", speculative=True), **kw}
    return Core(pipe, clock=clock or Clock(), **opts)


# Speculation bookkeeping that an eager/resumed signal itself changes (not intake state).
SPEC_BOOKKEEPING = frozenset({"_spec", "_spec_stats", "_spec_tasks", "_wasted"})


PLAIN_SCALARS = (type(None), bool, int, float, str, bytes)
PLAIN_CONTAINERS = (list, tuple, set, frozenset, deque)


def _plain(value: Any) -> bool:
    """Plain data: scalars, containers and dataclass instances made only of plain data."""
    if isinstance(value, PLAIN_SCALARS):
        return True
    if isinstance(value, PLAIN_CONTAINERS):
        return all(_plain(item) for item in value)
    if isinstance(value, dict):
        return all(_plain(k) and _plain(v) for k, v in value.items())
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return all(_plain(getattr(value, f.name)) for f in dataclasses.fields(value))
    return False


def core_snapshot(core: Core, skip: frozenset[str] = frozenset()) -> dict[str, Any]:
    """Every Core attribute (`vars(core)`) except `skip`, so a new attribute is covered
    without editing this helper: its identity (not rebound) and, for plain data, a deep copy
    of its contents. Collaborators (tasks, asyncio events, clocks, the pipeline, loggers) are
    checked by identity only (the pipeline too: a speculative run legitimately uses it)."""
    return {
        name: (id(value), copy.deepcopy(value) if _plain(value) and name != "_pipeline" else None)
        for name, value in vars(core).items() if name not in skip
    }


# ---------- normalization ----------

@pytest.mark.parametrize("a, b", [
    ("Does Nova-3 support diarization?", "does nova-3 support diarization"),
    ("  So,   is it   fast?! ", "so, is it fast"),
    ("¿Qué tal?", "qué tal"),
    ("\"Quoted.\"", "quoted"),
    ("...", ""),
])
def test_normalize_turn_text(a: str, b: str) -> None:
    assert normalize_turn_text(a) == b


def test_normalize_keeps_inner_punctuation_and_words() -> None:
    assert normalize_turn_text("Nova-3, really?") != normalize_turn_text("Nova 3 really?")
    assert normalize_turn_text("llama three") != normalize_turn_text("Nova-3")


# ---------- speculative runs ----------

def test_eager_then_matching_end_while_writer_in_flight_uses_the_run() -> None:
    clock = Clock(10.0)
    pipe = GatedPipe()
    core = flux_core(pipe, clock)

    async def go() -> None:
        async with Harness(core) as h:
            await h.send(eager(Q))
            assert pipe.utterances == [Q]  # started on the eager signal
            clock.now = 11.0
            await h.send(final(Q))
            assert h.cards == []  # still in flight: nothing shown
            clock.now = 11.4
            pipe.release()
            await settle()
            [card] = h.cards
            assert card.utterance == Q and card.latency_ms == pytest.approx(400.0)
            await h.finish()
        assert pipe.utterances == [Q]  # one pipeline run in total
        stats = core.spec_stats()
        assert (stats.started, stats.used, stats.cancelled, stats.discarded) == (1, 1, 0, 0)

    asyncio.run(go())


def test_finished_speculative_result_waits_for_the_commit() -> None:
    clock = Clock(10.0)
    pipe = GatedPipe()
    core = flux_core(pipe, clock)

    async def go() -> None:
        async with Harness(core) as h:
            await h.send(eager(Q))
            pipe.release()
            await settle()
            assert pipe.finished == [Q] and h.out == []  # done, but never before the commit
            clock.now = 12.0
            await h.send(final(Q))
            [card] = h.cards
            assert card.latency_ms == 0.0  # measured from the commit, not the eager signal
            await h.finish()
        assert core.spec_stats().used == 1 and len(pipe.calls) == 1

    asyncio.run(go())


def test_normalized_match_keeps_the_run() -> None:
    pipe = GatedPipe()
    core = flux_core(pipe)

    async def go() -> None:
        async with Harness(core) as h:
            await h.send(eager("does nova-3   support diarization"))
            await h.send(final(Q))
            pipe.release()
            await settle()
            assert len(h.cards) == 1
            await h.finish()
        assert len(pipe.calls) == 1 and core.spec_stats().used == 1

    asyncio.run(go())


def test_different_final_text_cancels_and_reruns() -> None:
    pipe = GatedPipe()
    core = flux_core(pipe)
    longer = "Does Nova-3 support diarization for streaming?"

    async def go() -> None:
        async with Harness(core) as h:
            await h.send(eager("Does Nova-3 support diarization"))
            await h.send(final(longer))
            assert pipe.cancelled == ["Does Nova-3 support diarization"]  # in-flight cancel
            assert pipe.utterances[-1] == longer
            pipe.release()
            await settle()
            [card] = h.cards
            assert card.utterance == longer
            await h.finish()
        stats = core.spec_stats()
        assert (stats.started, stats.used, stats.cancelled) == (1, 0, 1)

    asyncio.run(go())


def test_eager_resumed_eager_end() -> None:
    pipe = GatedPipe()
    core = flux_core(pipe)
    first, second = "Does Nova-3 support", "Does Nova-3 support diarization?"

    async def go() -> None:
        async with Harness(core) as h:
            await h.send(eager(first))
            await h.send(resumed(first))
            assert pipe.cancelled == [first]
            await h.send(eager(second))
            await h.send(final(second))
            pipe.release()
            await settle()
            [card] = h.cards
            assert card.utterance == second
            await h.finish()
        assert pipe.utterances == [first, second]
        stats = core.spec_stats()
        assert (stats.started, stats.used, stats.cancelled, stats.discarded) == (2, 1, 1, 0)

    asyncio.run(go())


def test_resumed_after_finished_run_discards_it_and_shows_nothing() -> None:
    pipe = GatedPipe()
    core = flux_core(pipe)

    async def go() -> None:
        async with Harness(core) as h:
            await h.send(eager("Is it fast"))
            pipe.release()
            await settle()
            await h.send(resumed("Is it fast"))
            out = await h.finish()
        assert out == []  # the finished run's card never leaks
        stats = core.spec_stats()
        assert (stats.started, stats.used, stats.discarded) == (1, 0, 1)

    asyncio.run(go())


def test_two_eagers_with_different_text_keep_only_the_newest() -> None:
    pipe = GatedPipe()
    core = flux_core(pipe)

    async def go() -> None:
        async with Harness(core) as h:
            await h.send(eager("Is batch"))
            await h.send(eager("Is batch faster?"))
            await h.send(eager("is batch faster"))  # same normalized text: no new run
            assert pipe.cancelled == ["Is batch"] and len(pipe.calls) == 2
            await h.send(final("Is batch faster?"))
            pipe.release()
            await settle()
            assert [c.utterance for c in h.cards] == ["Is batch faster?"]
            await h.finish()
        stats = core.spec_stats()
        assert (stats.started, stats.used, stats.cancelled) == (2, 1, 1)

    asyncio.run(go())


def test_end_without_eager_runs_normally() -> None:
    pipe = GatedPipe()
    core = flux_core(pipe)

    async def go() -> None:
        async with Harness(core) as h:
            await h.send(final(Q))
            pipe.release()
            await settle()
            assert len(h.cards) == 1
            await h.finish()
        assert core.spec_stats() == SpecStats()

    asyncio.run(go())


def test_rep_speech_between_eager_and_end_cancels_the_run() -> None:
    pipe = GatedPipe()
    core = flux_core(pipe)

    async def go() -> None:
        async with Harness(core) as h:
            await h.send(eager(Q))
            await h.send(eager("mm", speaker="rep"))  # rep eager signals are ignored
            assert pipe.cancelled == []
            await h.send(final("Mm-hm.", start=2.1, end=2.3, speaker="rep"))
            assert pipe.cancelled == [Q]
            await h.send(final(Q, start=1.0, end=2.5))
            pipe.release()
            await settle()
            assert len(h.cards) == 1
            await h.finish()
        conversation, utterance = pipe.calls[-1]
        assert utterance == Q and "[Deepgram - Rep] Mm-hm." in conversation
        assert core.spec_stats().cancelled == 1

    asyncio.run(go())


def test_run_started_before_an_earlier_card_is_stale_and_reruns_only_the_new_part() -> None:
    """Merge interaction (T42): eager B while A's job is in flight predicts the merged "A B";
    A then gets a card, so B's committed job is only "B": the run is stale, never shown."""
    pipe = GatedPipe()
    core = flux_core(pipe)
    a, b = "Can I use the SDK?", "And does it stream?"

    async def go() -> None:
        async with Harness(core) as h:
            await h.send(final(a, 0.0, 1.0))
            await h.send(eager(b, 1.5, 2.5))
            assert pipe.utterances == [a, f"{a} {b}"]
            pipe.release(0)  # A's card is shown
            await settle()
            await h.send(final(b, 1.5, 2.5))
            assert pipe.cancelled == [f"{a} {b}"]
            assert pipe.utterances[-1] == b
            pipe.release()
            await settle()
            assert [c.utterance for c in h.cards] == [a, b]
            await h.finish()
        assert core.spec_stats().used == 0

    asyncio.run(go())


def test_merged_prediction_matches_merged_commit() -> None:
    """The prediction follows the same merge: an eager continuation (no card yet for the first
    part) predicts the joined text, and the committed joined job uses the run."""
    pipe = GatedPipe(card=False)
    core = flux_core(pipe)
    a, b = "So we record calls", "how do we redact names?"

    async def go() -> None:
        async with Harness(core) as h:
            await h.send(final(a, 0.0, 1.0))
            pipe.release(0)  # no card for A
            await settle()
            await h.send(eager(b, 1.5, 3.0))
            await h.send(final(b, 1.5, 3.0))
            pipe.release()
            await settle()
            await h.finish()
        assert pipe.utterances == [a, f"{a} {b}"]
        assert core.spec_stats().used == 1

    asyncio.run(go())


def test_ready_run_of_a_coalesced_job_is_cancelled() -> None:
    pipe = GatedPipe()
    core = flux_core(pipe)

    async def go() -> None:
        async with Harness(core) as h:
            await h.send(final("First question?", 0.0, 1.0))  # occupies the worker
            await h.send(final("Ok.", 1.1, 1.5, speaker="rep"))
            await h.send(eager("Second question?", 5.0, 6.0))
            await h.send(final("Second question?", 5.0, 6.0))  # queued, its run attached
            await h.send(final("Ok.", 6.1, 6.5, speaker="rep"))
            await h.send(final("Third question?", 10.0, 11.0))  # coalesces the second
            assert "Second question?" in pipe.cancelled
            pipe.release(0)
            await settle()
            pipe.release()
            await settle()
            assert [c.utterance for c in h.cards] == ["First question?", "Third question?"]
            await h.finish()
        stats = core.spec_stats()
        assert (stats.started, stats.used, stats.cancelled) == (1, 0, 1)

    asyncio.run(go())


def test_uncommitted_run_is_cancelled_at_end_of_input() -> None:
    pipe = GatedPipe()
    core = flux_core(pipe)

    async def go() -> None:
        async with Harness(core) as h:
            await h.send(eager(Q))
            out = await h.finish()
        assert out == [] and pipe.cancelled == [Q]

    asyncio.run(go())


def test_closing_the_core_cancels_in_flight_runs_without_leaking() -> None:
    pipe = GatedPipe()
    core = flux_core(pipe)

    async def go() -> None:
        events = asyncio.Queue()

        async def source():
            while True:
                yield await events.get()

        gen = core.run(source())
        task = asyncio.ensure_future(gen.__anext__())
        await events.put(eager(Q))
        await settle()
        await events.put(final(Q))
        await settle()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await gen.aclose()
        assert pipe.cancelled == [Q] and pipe.finished == []
        assert core.spec_stats().cancelled == 1

    asyncio.run(go())


def test_held_eager_text_starts_no_run() -> None:
    """With a hold (Nova-style settings), an unpunctuated eager text would be held: no run."""
    pipe = GatedPipe()
    core = Core(pipe, clock=Clock(), speculative=True, hold_s=1.0, merge_gap_s=2.0)

    async def go() -> None:
        async with Harness(core) as h:
            await h.send(eager("So is that gonna"))
            assert pipe.calls == [] and core.spec_stats().started == 0
            await h.send(eager("So is that gonna be slow?"))
            assert len(pipe.calls) == 1
            await h.send(resumed("So is that gonna be slow?"))
            await h.finish()

    asyncio.run(go())


def test_prediction_leaves_state_and_logs_untouched(caplog) -> None:
    pipe = GatedPipe()
    core = flux_core(pipe)

    async def go() -> None:
        async with Harness(core) as h:
            await h.send(final("We use Twilio", 0.0, 1.0))
            pipe.release(0)
            await settle()
            before = (core.conversation(), list(core._pending), core._seq, core.earlier())
            with caplog.at_level(logging.INFO, logger="live_answer_assist.core"):
                await h.send(eager("and what about media streams?", 1.5, 2.5))
            after = (core.conversation(), list(core._pending), core._seq, core.earlier())
            assert before == after
            assert "merged customer fragments" not in caplog.text
            assert "speculative run started" in caplog.text
            assert not logging.getLogger("live_answer_assist.core").disabled
            await h.send(resumed("and what about media streams?", 1.5, 2.5))
            await h.finish()

    asyncio.run(go())


async def _never(_s: float) -> None:
    await asyncio.Event().wait()


# Intake state `_predict` must restore; each must be compared by content, not identity only.
INTAKE_STATE = ("_turns", "_earlier", "_turn", "_pending", "_seq", "_deadline", "_answered",
                "_carded", "_dry")


def _merged_turn_core() -> Core:
    """Open customer turn of two merged fragments, a rep backchannel after it, and a small
    window so earlier lines have been retired."""
    core = flux_core(GatedPipe(), max_turns=3)
    core._on_event(final("We are a call center.", 0.0, 0.5))
    core._on_event(final("Hi there, welcome.", 0.6, 1.0, speaker="rep"))
    core._on_event(final("Hello, thanks for having us.", 1.1, 1.5))
    core._on_event(final("We use Twilio", 5.0, 6.0))  # retires the first customer line
    core._on_event(final("and also Plivo for some calls", 6.2, 7.0))
    core._on_event(final("Mm-hmm", 7.1, 7.2, speaker="rep"))  # backchannel: turn stays open
    turn = core._turn
    assert turn is not None and len(turn.fragments) == 2 and turn.after == 1
    assert core.earlier() == ["We are a call center."] and core._pending
    # The window is now [Hello..., merged turn, Mm-hmm]: a new turn retires "Hello...".
    assert core._turns[0].endswith("Hello, thanks for having us.")
    return core


def _held_turn_core() -> Core:
    """Open customer turn whose unpunctuated fragment is held (hold timer running)."""
    core = Core(GatedPipe(), clock=Clock(), speculative=True, hold_s=1.0, merge_gap_s=2.0,
                sleep=_never, max_turns=2)
    core._on_event(final("Hi.", 0.0, 0.5, speaker="rep"))
    core._on_event(final("Hello, how are you today?", 0.6, 1.0))
    core._on_event(final("We record calls", 2.0, 3.0))
    assert core._turn is not None and core._turn.held and core._timer is not None
    return core


@pytest.mark.parametrize("make, events", [
    (_merged_turn_core, [eager("how do we redact names?", 7.3, 8.0),  # merges
                         eager("New topic: what about SOC 2?", 30.0, 31.0),  # closes the turn
                         eager("Hm", 7.3, 7.5, speaker="customer")]),
    (_held_turn_core, [eager("and how do we redact names?", 3.2, 4.0),  # merges, sends
                       eager("and also", 3.2, 3.5),  # would stay held: no job
                       eager("Separately, is SOC 2 covered?", 30.0, 31.0)]),  # flushes held
])
def test_predict_restores_every_core_attribute(make: Any, events: list) -> None:
    """`_predict` restores a hand-maintained list of attributes. The snapshot covers all of
    `vars(core)`, so an attribute `_on_event` starts to change that the list misses fails
    here (see the note in `Core._on_event`)."""
    async def go() -> None:
        core = make()
        try:
            before = core_snapshot(core)
            for name in INTAKE_STATE:
                assert before[name][1] is not None or getattr(core, name) is None, name
            jobs = []
            for event in events:
                jobs.append(core._predict(event))
                assert core_snapshot(core) == before
            assert jobs[0] is not None and "redact names" in jobs[0].utterance
            assert " ".join(core._turn.fragments) in jobs[0].utterance  # merged prediction
        finally:
            if core._timer is not None:
                core._timer.cancel()
                await asyncio.gather(core._timer, return_exceptions=True)

    asyncio.run(go())


def test_predict_snapshot_catches_a_forgotten_attribute(monkeypatch) -> None:
    """Meta-check: if `_on_event` changed an attribute `_predict` doesn't save, the snapshot
    used above would differ."""
    original = Core._on_event

    def on_event(self: Core, event: TranscriptEvent) -> None:
        original(self, event)
        self._new_intake_state = [*getattr(self, "_new_intake_state", []), event.text]

    async def go() -> None:
        core = _merged_turn_core()
        monkeypatch.setattr(Core, "_on_event", on_event)
        core._new_intake_state = []
        before = core_snapshot(core)
        assert core._predict(eager("how do we redact names?", 7.3, 8.0)) is not None
        assert core_snapshot(core) != before

    asyncio.run(go())


def test_debug_event_of_used_run_gets_commit_latency() -> None:
    clock = Clock(10.0)
    pipe = GatedPipe()
    core = flux_core(pipe, clock, debug=True)

    async def go() -> None:
        async with Harness(core) as h:
            await h.send(eager(Q))
            clock.now = 11.0
            await h.send(final(Q))
            clock.now = 11.25
            pipe.release()
            await settle()
            card, debug = h.out
            assert isinstance(card, CardEvent) and isinstance(debug, DebugEvent)
            assert card.latency_ms == debug.timings["latency_ms"] == pytest.approx(250.0)
            await h.finish()

    asyncio.run(go())


def test_non_speculative_core_never_runs_on_eager() -> None:
    pipe = GatedPipe()
    core = Core(pipe, clock=Clock(), **cli.stt_core_options("nova"))

    async def go() -> None:
        async with Harness(core) as h:
            await h.send(eager(Q))
            assert pipe.calls == []
            await h.send(resumed(Q))
            await h.finish()
        assert core.spec_stats() == SpecStats()

    asyncio.run(go())


# ---------- wasted LLM calls ----------

class GatedLlm:
    """FakeLlm-like client: writer replies at once (with token counts); the critic waits."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.critic_gate = asyncio.Event()
        self.critic_cancelled = 0

    async def complete_with_meta(self, *, system: Any, **kwargs: Any) -> LlmResult:
        role = "writer" if instructions_text(system) == WRITER_SYS else "critic"
        self.calls.append(role)
        if role == "writer":
            return LlmResult(text=CARD_TEXT, input_tokens=100, output_tokens=40,
                             cache_read_input_tokens=1000, cache_creation_input_tokens=0)
        try:
            await self.critic_gate.wait()
        except asyncio.CancelledError:
            self.critic_cancelled += 1
            raise
        return LlmResult(text=PASS_JSON, input_tokens=120, output_tokens=30,
                         cache_read_input_tokens=1000)


def test_wasted_run_counts_calls_tokens_and_cancels_the_inflight_critic() -> None:
    llm = GatedLlm()
    core = flux_core(_pipeline(llm))

    async def go() -> None:
        async with Harness(core) as h:
            await h.send(eager("How do I get speaker labels"))
            assert llm.calls == ["writer", "critic"]  # critic in flight
            await h.send(resumed("How do I get speaker labels"))
            assert llm.critic_cancelled == 1
            await h.finish()
        stats = core.spec_stats()
        w = stats.wasted
        assert (stats.started, stats.cancelled, w.calls, w.finished, w.in_flight) == (
            1, 1, 2, 1, 1)
        assert (w.input_tokens, w.output_tokens, w.cache_read_input_tokens) == (100, 40, 1000)
        line = stats.summary()
        assert "wasted=1" in line and "wasted LLM calls=2 (cut off in flight=1)" in line
        assert "input=100" in line and "output=40" in line

    asyncio.run(go())


def test_used_run_is_not_counted_as_wasted() -> None:
    llm = FakeLlm(handler=lambda call: CARD_TEXT if instructions_text(call.system) == WRITER_SYS
                  else PASS_JSON)
    core = flux_core(_pipeline(llm))
    q = "How do I get speaker labels?"

    async def go() -> None:
        async with Harness(core) as h:
            await h.send(eager(q))
            await h.send(final(q))
            out = await h.finish()
        assert len([e for e in out if isinstance(e, CardEvent)]) == 1

    asyncio.run(go())
    stats = core.spec_stats()
    assert stats.used == 1 and stats.wasted == LlmTally() and len(llm.calls) == 2


def test_llm_tally_only_counts_inside_its_context() -> None:
    llm = FakeLlm(responses=[LlmResult(text="a", input_tokens=5, output_tokens=2), "b"])
    tally = LlmTally()

    async def counted() -> None:
        LLM_TALLY.set(tally)
        await complete_with_meta(llm, model="m", system="s", user="u", max_tokens=5)

    async def go() -> None:
        await asyncio.create_task(counted())
        await complete_with_meta(llm, model="m", system="s", user="u", max_tokens=5)

    asyncio.run(go())
    assert (tally.calls, tally.finished, tally.input_tokens, tally.output_tokens) == (1, 1, 5, 2)
    assert LlmTally.total([tally, tally]).input_tokens == 10


# ---------- the Nova path is unchanged ----------

def _golden_run(name: str, speculative: bool) -> tuple[dict, list[str]]:
    """tests/test_core_golden.py's run, optionally with a speculative core."""
    text = (FIXTURES / f"{name}.txt").read_text(encoding="utf-8")
    last = [l for l in text.strip().splitlines() if l.startswith("[Customer")][-1]
    last = last.split("] ", 1)[1]
    prompts = load_prompts(REPO / "prompts")
    writer_calls: list[str] = []

    def handler(call: LlmCall) -> str:
        if instructions_text(call.system) == prompts.writer:
            writer_calls.append(call.user)
            turns = [l for l in call.user.splitlines() if l.startswith("[")]
            return GOLDEN_WRITER[name] if turns and last in turns[-1] else "NO_CARD"
        return GOLDEN_PASS_JSON

    allowlist = guards.Allowlist(sources.load_sources(REPO / "sources.csv"))
    pipe = CardPipeline(FakeLlm(handler=handler), knowledge_text="(knowledge)", prompts=prompts,
                        checker=lambda say, links: guards.check_card(say, links, allowlist))

    async def collect():
        events = transcript_events_from_text(text)
        core = Core(pipe, speculative=speculative)
        return [c async for c in core.run(aiter_events(events))]

    cards = asyncio.run(asyncio.wait_for(collect(), timeout=5))
    out = []
    for c in cards:
        d = json.loads(c.to_json())
        d.pop("id"), d.pop("latency_ms")
        out.append(d)
    return {"writer_calls": len(writer_calls), "cards": out}, writer_calls


@pytest.mark.parametrize("name", NAMES)
def test_nova_events_identical_with_speculation_on(name: str) -> None:
    """Nova events carry no eager signal: a speculative core gives the golden cards and the
    exact same writer messages as the default core."""
    plain, plain_calls = _golden_run(name, speculative=False)
    spec, spec_calls = _golden_run(name, speculative=True)
    assert plain == spec == json.loads((GOLDEN / f"{name}.json").read_text(encoding="utf-8"))
    assert plain_calls == spec_calls


# ---------- docs search before the utterance end (speculative retrieval) ----------

def test_search_of_the_utterance_in_progress_uses_its_live_candidates() -> None:
    """A speculative run searches before the utterance end: it gets the interim candidates
    the utterance end would have recorded (same ranking as the committed search), without
    consuming them. Any other query (or none in progress) gets none."""
    from live_answer_assist.engine.docs_index import Chunk, DocsIndex
    from live_answer_assist.engine.search import CallSearch

    chunks = [
        Chunk(url="https://d/a", title="Page one", text="beta delta"),
        Chunk(url="https://d/b", title="Page two", text="beta gamma"),
    ]
    customer = lambda text, **kw: TranscriptEvent(speaker="customer", text=text, **kw)  # noqa: E731

    def interim_then(final_kw: dict) -> CallSearch:
        """"gamma" narrows the candidates; "beta" arrives inside the debounce window."""
        clock = Clock(0.0)
        search = CallSearch(DocsIndex(chunks), clock=clock)
        search.observe(customer("gamma"))
        clock.now = 0.1
        search.observe(customer("beta", **final_kw))
        return search

    plain = CallSearch(DocsIndex(chunks))
    assert plain.search("beta", 2)[0].url == "https://d/a"  # no candidates: tie -> first
    committed = interim_then({"is_final": True, "utterance_end": True})
    assert committed.search("beta", 2)[0].url == "https://d/b"  # candidates merged
    early = interim_then({"turn": "eager"})  # what a speculative core passes on
    assert early.search("Beta", 2)[0].url == "https://d/b"  # the same, before the end
    assert early.candidates  # not consumed: the utterance end still records them
    assert interim_then({"turn": "eager"}).search("delta beta", 2)[0].url == "https://d/a"


# ---------- scripts/stt_latency.py: word ends only, fallback counted ----------

def _latency_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location("stt_latency", REPO / "scripts" / "stt_latency.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_flux_word_end_tap_matches_emitted_finals() -> None:
    from collections import deque

    from live_answer_assist.engine.flux import FluxTurnAssembler
    from tests.test_flux import turn

    module = _latency_script()

    class Conn:
        def __init__(self, messages):
            self._messages = messages

        async def messages(self):
            for message in self._messages:
                yield message

    messages = [
        turn("Update", "Hi there", [("Hi", 0.5, 0.7), ("there", 0.7, 1.0)]),
        turn("EndOfTurn", "Hi there", [("Hi", 0.5, 0.7), ("there", 0.7, 1.2)]),
        turn("EndOfTurn", "", []),  # no open turn: no final, nothing queued
        turn("Update", "So is it", [("So", 2.0, 2.2), ("it", 2.4, 2.6)]),
        turn("EndOfTurn", "", []),  # empty: the last Update is committed
        turn("Update", "Untimed", []),
        turn("TurnResumed", "Untimed", []),
        turn("EndOfTurn", "Untimed words", [], window=(3.0, 4.0)),  # fallback
    ]
    ends: deque = deque()
    tap = module.FluxWordEndTap(Conn(messages), ends)
    assembler = FluxTurnAssembler("customer")

    async def go():
        finals = []
        async for message in tap.messages():
            finals += [e for e in assembler.handle(message) if e.utterance_end]
        return finals

    finals = asyncio.run(go())
    assert [e.text for e in finals] == ["Hi there", "So is it", "Untimed words"]
    assert list(ends) == [1.2, 2.6, None]
    assert module.turn_word_end("flux", 0, {}, ends) == 1.2
    assert module.turn_word_end("nova", 1, {1: 3.5}, deque()) == 3.5
    assert module.turn_word_end("nova", 1, {}, deque()) is None


def test_latency_summary_reports_fallback_turns() -> None:
    module = _latency_script()
    line = module.summary("flux", [100.0, 300.0], fallback=2)
    assert "turns   2" in line and "p50    100 ms" in line and "fallback 2 (not measured)" in line
    assert "no measured customer turns" in module.summary("nova", [], fallback=1)


# ---------- Flux keep-alive failure is logged (type only) ----------

def test_flux_keepalive_failure_is_logged_with_type_only(caplog) -> None:
    from live_answer_assist.engine.flux import FluxStt
    from tests.test_flux import FakeFlux, _stereo, chunks

    class BrokenKeepAlive(FakeFlux):
        async def keep_alive(self) -> None:
            self.calls.append("keep_alive")
            raise RuntimeError("secret detail")

    rep, cust = BrokenKeepAlive([]), BrokenKeepAlive([])
    pending = [rep, cust]
    adapter = FluxStt(api_key="", sample_rate=16000, keepalive_s=0.02,
                      connection_factory=lambda o: pending.pop(0))

    async def go():
        async for _ in adapter.stream(chunks(_stereo([0], [0]), _stereo([0], [0]), pause=0.1)):
            pass

    with caplog.at_level(logging.WARNING, logger="live_answer_assist.engine.flux"):
        asyncio.run(asyncio.wait_for(go(), 5))
    assert "Flux rep keep-alive failed: RuntimeError" in caplog.text
    assert "Flux customer keep-alive failed: RuntimeError" in caplog.text
    assert "secret detail" not in caplog.text
    assert rep.calls.count("keep_alive") == 1  # the failed lane stops bridging


# ---------- retry 1: no call-state change until used; task tracking; log tag ----------

def _search_core(speculative_end: str):
    """eager "beta" (search runs, gated LLM) then a committed `speculative_end`."""
    from live_answer_assist.engine.docs_index import Chunk, DocsIndex
    from live_answer_assist.engine.search import CallSearch

    chunks = [Chunk(url=f"https://d/{i}", title=f"P{i}", topic=f"t{i}", text=text)
              for i, text in enumerate(["beta delta", "beta gamma", "alpha"])]
    search = CallSearch(DocsIndex(chunks), clock=Clock(0.0))
    llm = FakeLlm(handler=lambda call: "NO_CARD")
    core = flux_core(_pipeline(llm, retriever=search), observer=search.observe)
    return search, core


def test_used_run_consumes_the_committed_prepared_entry_and_notes_the_turn_once() -> None:
    search, core = _search_core("Beta?")

    async def go() -> None:
        async with Harness(core) as h:
            await h.send(TranscriptEvent(speaker="customer", text="gamma", start=1.0, end=1.5))
            await h.send(eager("beta"))
            assert search.topic_scores() == {}  # searched, but no call state changed yet
            await h.send(final("Beta?"))  # normalized match; utterance end records candidates
            await h.finish()

    asyncio.run(go())
    assert core.spec_stats().used == 1
    assert search._prepared == {}  # the committed text's entry was consumed on use
    assert search.topic_scores()  # the turn was noted once the run was used


def test_wasted_run_leaves_prepared_and_topics_alone() -> None:
    search, core = _search_core("unused")

    async def go() -> None:
        async with Harness(core) as h:
            await h.send(eager("beta"))
            await h.send(resumed("beta"))
            await h.finish()

    asyncio.run(go())
    assert core.spec_stats().used == 0 and search.topic_scores() == {}


def test_stop_specs_awaits_runs_cancelled_earlier() -> None:
    """A cancelled run that is still unwinding (it catches the cancel and awaits) is tracked
    and awaited at close, never left pending."""
    tasks: list[asyncio.Task] = []

    class SlowUnwind(GatedPipe):
        async def run(self, conversation, utterance, answered=None):
            tasks.append(asyncio.current_task())
            try:
                return await super().run(conversation, utterance, answered)
            except asyncio.CancelledError:
                await asyncio.sleep(10)  # still unwinding when the call ends
                raise

    pipe = SlowUnwind()
    core = flux_core(pipe)

    async def go() -> None:
        async with Harness(core) as h:
            await h.send(eager("Is it fast"))
            await h.send(resumed("Is it fast"))
            assert not tasks[0].done()  # cancelled once, still unwinding
            await h.finish()
        assert tasks[0].done() and core._spec_tasks == set()

    asyncio.run(asyncio.wait_for(go(), 5))


def test_speculative_pipeline_log_line_is_tagged(caplog) -> None:
    llm = FakeLlm(handler=lambda call: "NO_CARD")
    core = flux_core(_pipeline(llm))

    async def go() -> None:
        async with Harness(core) as h:
            await h.send(eager("Is it fast"))
            await h.send(resumed("Is it fast"))
            await h.send(final("Something else entirely?", 5.0, 6.0))
            await h.finish()

    with caplog.at_level(logging.INFO, logger="live_answer_assist.engine.answer"):
        asyncio.run(go())
    lines = [r.getMessage() for r in caplog.records if "card pipeline: reason" in r.getMessage()]
    assert len(lines) == 2
    assert lines[0].endswith(" speculative") and not lines[1].endswith("speculative")


def test_is_speculative_only_inside_a_speculative_context() -> None:
    from contextvars import copy_context

    from live_answer_assist.engine.speculation import (
        SPECULATIVE_EFFECTS,
        DeferredEffects,
        is_speculative,
    )

    def inside() -> bool:
        SPECULATIVE_EFFECTS.set(DeferredEffects())
        return is_speculative()

    assert is_speculative() is False
    assert copy_context().run(inside) is True
    assert is_speculative() is False  # the set stayed in the copied context
