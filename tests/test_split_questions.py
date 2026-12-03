"""T42 split questions: the core holds unpunctuated customer fragments for a continuation and
merges consecutive customer fragments into one utterance. No network; fake clock and sleep."""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Callable

import pytest

from live_answer_assist import cli
from live_answer_assist.engine.answer import CardPipeline, PipelineResult, Prompts
from live_answer_assist.engine.core import (
    DEFAULT_HOLD_S,
    DEFAULT_MERGE_GAP_S,
    Core,
    ends_sentence,
)
from live_answer_assist.engine.docs_index import Chunk, DocsIndex
from live_answer_assist.eval import scorecard as sc
from live_answer_assist.events import CardEvent, DebugEvent, Link, TranscriptEvent
from tests.fakes import FakeLlm, LlmCall, critic_json, instructions_text

WRITER_SYS = "WRITER INSTRUCTIONS"
CRITIC_SYS = "CRITIC INSTRUCTIONS"
LATENCY_URL = "https://developers.deepgram.com/docs/pre-recorded-audio"

FRAG_1 = "If I were to process a million short files, is that gonna"
FRAG_2 = "lead to latency?"
MERGED = f"{FRAG_1} {FRAG_2}"


# ---------- helpers ----------

class FakeTime:
    """Fake clock + sleep: sleepers wake only when the test advances time."""

    def __init__(self, now: float = 100.0) -> None:
        self.now = now
        self.sleeps: list[float] = []
        self._sleepers: list[asyncio.Future] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, delay: float) -> None:
        self.sleeps.append(delay)
        future = asyncio.get_running_loop().create_future()
        self._sleepers.append(future)
        await future

    def advance(self, seconds: float) -> None:
        self.now += seconds
        sleepers, self._sleepers = self._sleepers, []
        for future in sleepers:
            if not future.done():
                future.set_result(None)


async def settle() -> None:
    """Let every ready task run."""
    for _ in range(20):
        await asyncio.sleep(0)


@dataclass
class Advance:
    """A feed step: advance the fake time, then let the core react."""

    seconds: float


@dataclass
class Check:
    """A feed step: run an assertion (or anything) at this point of the feed."""

    fn: Callable[[], Any]


@dataclass
class RecordingPipe:
    """Records each run; shows a card when `card_if(utterance)` is true."""

    clock: Callable[[], float] | None = None
    card_if: Callable[[str], bool] = lambda u: u.rstrip().endswith("?")
    took_s: float = 0.0
    time: FakeTime | None = None
    calls: list[tuple[str, str]] = field(default_factory=list)
    called_at: list[float] = field(default_factory=list)

    async def run(self, conversation: str, utterance: str, answered=None) -> PipelineResult:
        self.calls.append((conversation, utterance))
        if self.time is not None:
            self.called_at.append(self.time.now)
            self.time.now += self.took_s
        debug = DebugEvent(id="d", utterance=utterance, outcome="no_card", reason="no_card")
        if not self.card_if(utterance):
            return PipelineResult(card=None, reason="no_card", debug=debug)
        card = CardEvent(id="c", question=utterance, say="ok", utterance=utterance)
        return PipelineResult(card=card, reason="card", debug=debug)

    @property
    def utterances(self) -> list[str]:
        return [u for _, u in self.calls]


def customer(text: str, start: float = 0.0, end: float = 0.0, **kw) -> TranscriptEvent:
    return TranscriptEvent(speaker="customer", text=text, is_final=True, utterance_end=True,
                           start=start, end=end, **kw)


def interim(text: str, start: float = 0.0, end: float = 0.0) -> TranscriptEvent:
    return TranscriptEvent(speaker="customer", text=text, start=start, end=end)


def rep(text: str, start: float = 0.0, end: float = 0.0) -> TranscriptEvent:
    return TranscriptEvent(speaker="rep", text=text, is_final=True, utterance_end=True,
                           start=start, end=end)


def make_core(pipeline, ft: FakeTime, **kw) -> Core:
    opts = {"hold_s": DEFAULT_HOLD_S, "merge_gap_s": DEFAULT_MERGE_GAP_S, **kw}
    return Core(pipeline, clock=ft.clock, sleep=ft.sleep, **opts)


def run(core: Core, steps: list, ft: FakeTime | None = None) -> list:
    """Feed `steps` (events, Advance, Check) to the core; return everything it yields."""

    async def feed():
        for step in steps:
            if isinstance(step, Advance):
                ft.advance(step.seconds)
                await settle()
            elif isinstance(step, Check):
                await settle()
                step.fn()
            else:
                yield step
                await settle()

    async def scenario():
        return [e async for e in core.run(feed())]

    return asyncio.run(asyncio.wait_for(scenario(), timeout=5))


def cards(events: list) -> list[CardEvent]:
    return [e for e in events if isinstance(e, CardEvent)]


# ---------- ends_sentence ----------

@pytest.mark.parametrize("text", [
    "Does Nova-3 support diarization?", "That's it.", "Wow!", '  He said "ok."  ',
    "Is it 'fast?'", "(see the docs.)", "日本語ですか？",
])
def test_ends_sentence_true(text):
    assert ends_sentence(text)


@pytest.mark.parametrize("text", [
    FRAG_1, "", "   ", "so is that gonna...", "so is that gonna…", "the rate is 3,", "well -",
])
def test_ends_sentence_false(text):
    assert not ends_sentence(text)


# ---------- the live bug: two fragments, real CardPipeline + FakeLlm ----------

def _latest_utterance(user: str) -> str:
    return user.split("# Latest customer utterance\n", 1)[1].split("\n", 1)[0]


def test_two_fragment_question_gives_one_writer_call_and_card():
    card_text = (
        "QUESTION: Will a million short files add latency?\n"
        "SAY THIS: Many short files can run in parallel; each request has small overhead.\n"
        "DETAILS:\nLINKS:\n"
        f"- Pre-recorded audio — {LATENCY_URL}\n"
        "CONFIDENCE: High — none"
    )
    writer_inputs: list[str] = []

    def handler(call: LlmCall) -> str:
        if instructions_text(call.system) != WRITER_SYS:
            return critic_json()
        latest = _latest_utterance(call.user)
        writer_inputs.append(latest)
        # Each fragment alone is not a question the writer can answer.
        return card_text if latest == MERGED else "NO_CARD"

    llm = FakeLlm(handler=handler)

    @dataclass
    class Ok:
        ok: bool = True
        reasons: list = field(default_factory=list)
        links: list = field(default_factory=list)

    def checker(say, links):
        return Ok(links=[Link(title="Pre-recorded", url=LATENCY_URL)])

    pipeline = CardPipeline(llm, knowledge_text="[S1] knowledge",
                            prompts=Prompts(writer=WRITER_SYS, critic=CRITIC_SYS), checker=checker)
    ft = FakeTime()
    events = run(make_core(pipeline, ft), [
        interim("If I were to process", 0.0, 1.5),
        customer(FRAG_1, 0.0, 3.0),
        Advance(0.5),  # the pause
        interim("lead to", 3.6, 4.0),
        customer(FRAG_2, 3.6, 4.4),
    ], ft)
    assert writer_inputs == [MERGED]
    shown = cards(events)
    assert len(shown) == 1
    assert shown[0].utterance == MERGED
    assert shown[0].links[0].url == LATENCY_URL
    writer_users = [c.user for c in llm.calls if instructions_text(c.system) == WRITER_SYS]
    assert f"[Customer] {MERGED}" in writer_users[0]
    assert f"[Customer] {FRAG_1}\n" not in writer_users[0]  # one merged line, not two


# ---------- merge rules ----------

def test_rep_turn_between_fragments_breaks_merge():
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        rep("Mm-hm, go on.", 3.1, 3.4),
        customer(FRAG_2, 3.6, 4.4),
    ], ft)
    assert pipe.utterances == [FRAG_1, FRAG_2]
    assert ft.now == 100.0  # the rep turn sent the held fragment at once, no hold expiry


def test_rep_interim_does_not_break_merge():
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        TranscriptEvent(speaker="rep", text="mm", start=3.1, end=3.2),
        customer(FRAG_2, 3.6, 4.4),
    ], ft)
    assert pipe.utterances == [MERGED]


def test_gap_over_limit_breaks_merge():
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        Advance(1.1),  # hold expires: the fragment is sent alone (no card)
        customer(FRAG_2, 5.5, 6.0),  # 2.5 s after the first fragment ended
    ], ft)
    assert pipe.utterances == [FRAG_1, FRAG_2]  # not merged with the earlier fragment


def test_gap_falls_back_to_arrival_time_without_transcript_times():
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        customer(FRAG_1),
        Advance(2.5),  # hold expired after 1 s; 2.5 s later the next fragment arrives
        customer(FRAG_2),
    ], ft)
    assert pipe.utterances == [FRAG_1, FRAG_2]


def test_gap_within_limit_by_arrival_time_merges():
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        customer(FRAG_1),
        Advance(1.5),  # hold expired after 1 s (no card); continuation 1.5 s after
        customer(FRAG_2),
    ], ft)
    assert pipe.utterances == [FRAG_1, MERGED]


def test_three_fragments_merge_into_one_call():
    ft = FakeTime()
    pipe = RecordingPipe()
    events = run(make_core(pipe, ft), [
        customer("So if we send", 0.0, 1.0),
        Advance(0.4),
        customer("a million short files", 1.5, 2.5),
        Advance(0.4),
        customer("does that add latency?", 3.0, 4.0),
    ], ft)
    full = "So if we send a million short files does that add latency?"
    assert pipe.utterances == [full]
    assert [c.utterance for c in cards(events)] == [full]
    assert pipe.calls[0][0] == f"[Customer] {full}"


# ---------- hold timing ----------

def test_punctuated_question_is_not_held():
    ft = FakeTime()
    pipe = RecordingPipe(time=ft)

    def check():
        assert pipe.utterances == ["Does Nova-3 support diarization?"]

    run(make_core(pipe, ft), [customer("Does Nova-3 support diarization?", 0.0, 2.0),
                              Check(check)], ft)
    assert ft.sleeps == []
    assert pipe.called_at == [100.0]


def test_hold_expires_without_continuation_processed_once():
    ft = FakeTime()
    pipe = RecordingPipe(time=ft, card_if=lambda u: True)

    def not_yet():
        assert pipe.calls == []

    events = run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        Check(not_yet),
        Advance(0.5),
        Check(not_yet),
        Advance(0.6),  # past the 1 s hold
        Check(lambda: None),
    ], ft)
    assert pipe.utterances == [FRAG_1]
    assert pipe.called_at == [pytest.approx(101.1)]
    assert ft.sleeps[0] == pytest.approx(DEFAULT_HOLD_S)
    # latency counts from the fragment's utterance end, so it includes the hold
    assert cards(events)[0].latency_ms == pytest.approx(1100.0)


def test_interim_continuation_extends_the_hold():
    ft = FakeTime()
    pipe = RecordingPipe()

    def not_yet():
        assert pipe.calls == []

    run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        Advance(0.6),
        interim("lead to", 3.6, 4.0),
        Advance(0.6),  # 1.2 s after the fragment, but only 0.6 s after the interim
        Check(not_yet),
        customer(FRAG_2, 3.6, 4.4),
    ], ft)
    assert pipe.utterances == [MERGED]


def test_latency_measured_from_last_fragment():
    ft = FakeTime()
    pipe = RecordingPipe(time=ft, took_s=0.5)
    events = run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        Advance(0.8),
        customer(FRAG_2, 3.6, 4.4),
    ], ft)
    assert cards(events)[0].latency_ms == pytest.approx(500.0)


def test_end_of_input_flushes_held_fragment():
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [customer(FRAG_1, 0.0, 3.0)], ft)
    assert pipe.utterances == [FRAG_1]
    assert ft.now == 100.0  # sent at end of input, not after the hold


def test_unpunctuated_continuation_after_hold_is_held_again():
    ft = FakeTime()
    pipe = RecordingPipe()

    def not_yet():
        assert pipe.calls == []

    run(make_core(pipe, ft), [
        customer("So if we send", 0.0, 1.0),
        customer("a million short files", 1.5, 2.5),
        Check(not_yet),
        Advance(1.1),
        Check(lambda: None),
    ], ft)
    assert pipe.utterances == ["So if we send a million short files"]


# ---------- earlier fragment already sent ----------

def test_punctuated_fragment_no_card_then_continuation_merges():
    ft = FakeTime()
    pipe = RecordingPipe()  # cards only for text ending in "?"
    first = "So we process a million short files."
    run(make_core(pipe, ft), [
        customer(first, 0.0, 3.0),
        Advance(0.5),
        customer("Is that gonna lead to latency?", 3.6, 5.0),
    ], ft)
    assert pipe.utterances == [first, f"{first} Is that gonna lead to latency?"]


def test_punctuated_fragment_with_card_then_continuation_sent_alone():
    ft = FakeTime()
    pipe = RecordingPipe()
    events = run(make_core(pipe, ft), [
        customer("Does Nova-3 support diarization?", 0.0, 2.0),
        Advance(0.5),
        customer("And for streaming?", 2.6, 3.4),
    ], ft)
    assert pipe.utterances == ["Does Nova-3 support diarization?", "And for streaming?"]
    assert len(cards(events)) == 2  # no duplicate card for the first question
    # the context still shows the whole turn
    assert pipe.calls[1][0] == "[Customer] Does Nova-3 support diarization? And for streaming?"


def test_continuation_after_redirect_card_sent_alone():
    ft = FakeTime()
    pipe = RecordingPipe(card_if=lambda u: True)
    run(make_core(pipe, ft), [
        customer("Can you do HIPAA?", 0.0, 2.0),
        customer("Also SOC 2?", 2.5, 3.0),
        customer("And GDPR?", 3.5, 4.0),
    ], ft)
    assert pipe.utterances == ["Can you do HIPAA?", "Also SOC 2?", "And GDPR?"]


@dataclass
class GatedPipe(RecordingPipe):
    """First run blocks until `gate` is set."""

    gate: asyncio.Event | None = None
    started: asyncio.Event | None = None

    async def run(self, conversation: str, utterance: str, answered=None) -> PipelineResult:
        if self.started is not None and not self.started.is_set():
            self.started.set()
            await self.gate.wait()
        return await super().run(conversation, utterance, answered)


@pytest.mark.parametrize("first_gets_card, expected_second", [
    (False, "Okay so the files are short. Is that gonna lead to latency?"),
    (True, "Is that gonna lead to latency?"),
])
def test_in_flight_fragment_decides_at_run_time(first_gets_card, expected_second):
    first = "Okay so the files are short."
    second = "Is that gonna lead to latency?"

    async def scenario():
        ft = FakeTime()
        pipe = GatedPipe(card_if=lambda u: first_gets_card or u.endswith("?"),
                         gate=asyncio.Event(), started=asyncio.Event())
        core = make_core(pipe, ft)

        async def feed():
            yield customer(first, 0.0, 2.0)
            await pipe.started.wait()  # first fragment in flight
            yield customer(second, 2.5, 4.0)
            await settle()
            pipe.gate.set()

        events = [e async for e in core.run(feed())]
        return pipe, events

    pipe, events = asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    assert pipe.utterances == [first, expected_second]
    assert [c.utterance for c in cards(events)][-1] == expected_second


def test_pending_fragment_superseded_by_continuation(caplog):
    first, second = "Okay so the files are short.", "Is that a problem?"
    third = "Thanks."

    async def scenario():
        ft = FakeTime()
        pipe = GatedPipe(gate=asyncio.Event(), started=asyncio.Event())
        core = make_core(pipe, ft)

        async def feed():
            yield customer("Hi.", 0.0, 0.5)
            await pipe.started.wait()  # "Hi." in flight
            yield rep("Hello!", 1.0, 1.5)
            yield customer(first, 2.0, 3.0)  # pending
            yield customer(second, 3.5, 4.0)  # supersedes the pending one
            yield rep("Good question.", 5.0, 6.0)
            yield customer(third, 7.0, 7.5)
            await settle()
            pipe.gate.set()

        return pipe, [e async for e in core.run(feed())]

    with caplog.at_level(logging.INFO, logger="live_answer_assist.core"):
        pipe, _ = asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    # newest job wins (as before T42); the continuation superseded its own pending fragment
    assert pipe.utterances == ["Hi.", third]
    assert "pending fragment superseded by its continuation" in caplog.text


# ---------- debug, min chars, defaults, validation ----------

def test_debug_event_sees_merged_text():
    ft = FakeTime()
    pipe = RecordingPipe(card_if=lambda u: False)
    events = run(make_core(pipe, ft, debug=True), [
        customer(FRAG_1, 0.0, 3.0),
        customer(FRAG_2, 3.6, 4.4),
    ], ft)
    debug = [e for e in events if isinstance(e, DebugEvent)]
    assert [d.utterance for d in debug] == [MERGED]


def test_min_question_chars_applies_to_merged_text():
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft, min_question_chars=12), [
        customer("Which", 0.0, 0.5),
        customer("model?", 0.8, 1.2),
        rep("Nova-3.", 2.0, 2.5),
        customer("Diarization?", 3.0, 4.0),
    ], ft)
    assert pipe.utterances == ["Which model?", "Diarization?"]


def test_merge_off_by_default():
    ft = FakeTime()
    pipe = RecordingPipe()
    core = Core(pipe, clock=ft.clock, sleep=ft.sleep)
    assert core.hold_s == 0.0 and core.merge_gap_s is None
    run(core, [customer(FRAG_1, 0.0, 3.0), customer(FRAG_2, 3.6, 4.4)], ft)
    assert pipe.utterances == [FRAG_1, FRAG_2]
    assert ft.sleeps == []


def test_merge_without_hold_merges_after_no_card():
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft, hold_s=0.0), [
        customer(FRAG_1, 0.0, 3.0),
        customer(FRAG_2, 3.6, 4.4),
    ], ft)
    assert pipe.utterances == [FRAG_1, MERGED]
    assert ft.sleeps == []


@pytest.mark.parametrize("kw", [
    {"hold_s": 1.0},  # a hold needs merging
    {"hold_s": -1.0, "merge_gap_s": 2.0},
    {"merge_gap_s": -0.1},
])
def test_invalid_split_settings(kw):
    with pytest.raises(ValueError):
        Core(RecordingPipe(), **kw)


def test_observer_still_sees_every_event():
    ft = FakeTime()
    seen: list[str] = []
    core = make_core(RecordingPipe(), ft, observer=lambda e: seen.append(e.text))
    run(core, [customer(FRAG_1, 0.0, 3.0), interim("lead", 3.6, 3.8),
               customer(FRAG_2, 3.6, 4.4)], ft)
    assert seen == [FRAG_1, "lead", FRAG_2]


# ---------- app + scorecard wiring ----------

def test_cli_core_options_turn_split_questions_on():
    assert cli.core_options() == {"hold_s": DEFAULT_HOLD_S, "merge_gap_s": DEFAULT_MERGE_GAP_S}
    assert DEFAULT_HOLD_S == 1.0 and DEFAULT_MERGE_GAP_S == 2.0


@pytest.mark.parametrize("question", [
    "Does Nova-3 support diarization?",
    "how do I bleep out swear words",  # unpunctuated: end of input sends it at once
])
def test_scorecard_single_question_unchanged_and_not_delayed(question, monkeypatch):
    pipe = RecordingPipe()
    harness = sc.Harness.__new__(sc.Harness)
    harness.args = type("A", (), {"notes_dir": None})()
    harness._index = DocsIndex([Chunk(url=LATENCY_URL, title="d", text="diarization")])
    harness._llm = FakeLlm()
    harness.timeout_s = 5.0
    harness.pipeline = lambda llm, retriever: pipe
    sleeps: list[float] = []
    real_init = Core.__init__

    async def no_sleep(delay: float) -> None:
        sleeps.append(delay)

    def init(self, *args, **kw):
        real_init(self, *args, **{**kw, "sleep": no_sleep})

    monkeypatch.setattr(Core, "__init__", init)
    capture = asyncio.run(harness.ask(question))
    assert sleeps == []  # the hold never waited: end of input sent the question at once
    assert capture.error == ""
    assert pipe.utterances == [question]
