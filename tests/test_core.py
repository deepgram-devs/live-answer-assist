"""Tests for the engine core (TranscriptEvents -> CardEvents) with a fake LLM and fake checker."""

import asyncio
import contextlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from live_answer_assist.engine.answer import CardPipeline, PipelineResult, Prompts
from live_answer_assist.engine.core import (
    CallContext,
    Core,
    aiter_events,
    transcript_events_from_text,
)
from live_answer_assist.events import CardEvent, Link, TranscriptEvent
from tests.fakes import FakeLlm, LlmCall, critic_json, instructions_text, redirects_only

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "transcripts"

KEYTERM = "https://developers.deepgram.com/docs/keyterm"
MULTI = "https://developers.deepgram.com/docs/multichannel-vs-diarization"
APPROVED = {KEYTERM: "Keyterm Prompting", MULTI: "Multichannel vs Diarization"}
COMMITMENTS = ("discount", "% off", "guarantee", "uptime", "will ship")

WRITER_SYS = "WRITER INSTRUCTIONS"
CRITIC_SYS = "CRITIC INSTRUCTIONS"
PASS_JSON = critic_json()
FAIL_JSON = critic_json(score=4, passes=False, issues=["vague"])

KEYTERM_CARD = f"""QUESTION: Are keywords with boost numbers still right on Nova-3?
SAY THIS: On Nova-3, use Keyterm Prompting instead of keyword boosts; pass your product names as keyterms.
DETAILS:
LINKS:
- Keyterm Prompting — {KEYTERM}
CONFIDENCE: High — none"""

DOCS_CARD = f"""QUESTION: Docs on multichannel
SAY THIS:
DETAILS:
LINKS:
- Multichannel vs Diarization — {MULTI}
CONFIDENCE: High — none"""

PROMISE = "I can get you 20% off if you sign before December."
DEFLECT = "I can't commit to pricing on this call; your account team can follow up."


def _say_card(say: str, url: str | None = None) -> str:
    links = f"- Link — {url}" if url else ""
    return f"QUESTION: Pricing\nSAY THIS: {say}\nDETAILS:\nLINKS:\n{links}\nCONFIDENCE: Medium — none"


@dataclass
class FakeCheck:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    links: list[Link] = field(default_factory=list)


def fake_checker(say: str, links: list) -> FakeCheck:
    """Allowlist + tiny commitment keyword list."""
    reasons: list[str] = []
    approved: list[Link] = []
    for link in links:
        if link.url not in APPROVED:
            reasons.append(f"unapproved link: {link.url}")
        else:
            approved.append(Link(title=APPROVED[link.url], url=link.url))
    reasons += [f"commitment: {k}" for k in COMMITMENTS if k in say.lower()]
    return FakeCheck(ok=not reasons, reasons=reasons, links=approved)


def _llm(writer, critic: str = PASS_JSON) -> FakeLlm:
    """Route by system prompt. `writer` may be a str or a callable(conversation) -> str."""

    def handler(call: LlmCall) -> str:
        if instructions_text(call.system) == WRITER_SYS:
            return writer(call.user) if callable(writer) else writer
        return critic

    return FakeLlm(handler=handler)


def _pipeline(llm: FakeLlm) -> CardPipeline:
    return CardPipeline(
        llm,
        knowledge_text="[S1] knowledge",
        prompts=Prompts(writer=WRITER_SYS, critic=CRITIC_SYS),
        checker=fake_checker,
    )


async def _collect(core: Core, events) -> list[CardEvent]:
    return [card async for card in core.run(aiter_events(events))]


def _run(core: Core, events) -> list[CardEvent]:
    return asyncio.run(asyncio.wait_for(_collect(core, events), timeout=5))


def _fixture(name: str) -> list[TranscriptEvent]:
    return transcript_events_from_text((FIXTURES / name).read_text(encoding="utf-8"))


def _customer(text: str, **kw) -> TranscriptEvent:
    return TranscriptEvent(speaker="customer", text=text, is_final=True, utterance_end=True, **kw)


def _rep(text: str) -> TranscriptEvent:
    return TranscriptEvent(speaker="rep", text=text, is_final=True, utterance_end=True)


def _last_line(conversation_user: str) -> str:
    lines = [line for line in conversation_user.splitlines() if line.startswith("[")]
    return lines[-1] if lines else ""


@dataclass
class RecordingPipeline:
    """Fake pipeline: records calls, returns a card (or none) immediately."""

    card: bool = True
    calls: list[tuple[str, str]] = field(default_factory=list)
    answered: list[list[str] | None] = field(default_factory=list)

    async def run(
        self, conversation: str, utterance: str, answered=None
    ) -> PipelineResult:
        self.calls.append((conversation, utterance))
        self.answered.append(answered)
        if not self.card:
            return PipelineResult(card=None, reason="no_card")
        card = CardEvent(id=f"c{len(self.calls)}", question=utterance, say="ok", utterance=utterance)
        return PipelineResult(card=card, reason="card", timings={"total_ms": 1.0})


# ---------- fixtures helper ----------

def test_transcript_events_from_text_maps_speakers_and_times():
    events = _fixture("sample_1.txt")
    assert [e.speaker for e in events] == ["rep", "customer", "customer", "rep", "customer"]
    assert all(e.utterance_end and e.is_final for e in events)
    assert events[0].text.startswith("Thanks for walking")
    starts = [e.start for e in events]
    assert starts == sorted(starts) and len(set(starts)) == len(starts)
    assert all(e.end > e.start for e in events)


def test_transcript_events_from_text_skips_blank_and_rejects_garbage():
    assert transcript_events_from_text("\n  \n") == []
    with pytest.raises(ValueError):
        transcript_events_from_text("hello there")


# ---------- DoD scenarios ----------

def test_technical_question_gives_one_card_for_last_question():
    def writer(user: str) -> str:
        return KEYTERM_CARD if "boost numbers" in _last_line(user) else "NO_CARD"

    cards = _run(Core(_pipeline(_llm(writer))), _fixture("sample_1.txt"))
    assert len(cards) == 1
    card = cards[0]
    assert "boost numbers" in card.utterance
    assert card.say
    assert [link.url for link in card.links] == [KEYTERM]


def test_docs_request_gives_card_with_url():
    events = [_customer("Can you send me the docs on multichannel?")]
    cards = _run(Core(_pipeline(_llm(DOCS_CARD))), events)
    assert len(cards) == 1
    assert [link.url for link in cards[0].links] == [MULTI]


def test_small_talk_gives_no_card():
    llm = _llm("NO_CARD")
    assert _run(Core(_pipeline(llm)), _fixture("sample_3.txt")) == []
    assert llm.calls  # the writer was asked and declined


def test_pricing_promise_gives_redirect():
    llm = _llm(_say_card(PROMISE))
    assert redirects_only(_run(Core(_pipeline(llm)), _fixture("sample_2.txt")))


def test_pricing_deflection_gives_card_without_numbers():
    cards = _run(Core(_pipeline(_llm(_say_card(DEFLECT)))), _fixture("sample_2.txt"))
    assert cards
    for card in cards:
        assert card.say == DEFLECT
        assert not re.search(r"\d", card.say)


def test_unapproved_link_gives_redirect():
    llm = _llm(_say_card("See this page.", "https://example.com/x"))
    assert redirects_only(_run(Core(_pipeline(llm)), [_customer("Where are the docs?")]))


def test_critic_fail_gives_redirect():
    llm = _llm(KEYTERM_CARD, critic=FAIL_JSON)
    assert redirects_only(_run(Core(_pipeline(llm)), [_customer("Should we use keywords?")]))


# ---------- triggering ----------

def test_rep_only_utterances_never_trigger():
    pipeline = RecordingPipeline()
    events = [_rep("How does diarization work?"), _rep("Any questions?")]
    assert _run(Core(pipeline), events) == []
    assert pipeline.calls == []


def test_interim_and_segment_events_ignored():
    pipeline = RecordingPipeline()
    events = [
        TranscriptEvent(speaker="customer", text="How do I", is_final=False),
        TranscriptEvent(speaker="customer", text="How do I get labels?", is_final=True),
        _customer("   "),
    ]
    assert _run(Core(pipeline), events) == []
    assert pipeline.calls == []


def test_min_question_chars_skips_short_utterances_but_keeps_context():
    pipeline = RecordingPipeline()
    events = [_customer("Ok."), _customer("How do I get speaker labels?")]
    cards = _run(Core(pipeline, min_question_chars=10), events)
    assert len(cards) == 1
    conversation, utterance = pipeline.calls[-1]
    assert utterance == "How do I get speaker labels?"
    assert "[Customer] Ok." in conversation


# ---------- context ----------

def test_context_labels_and_ordering():
    pipeline = RecordingPipeline()
    events = [_rep("Hi Dana."), _customer("Hi."), _rep("What's up?"), _customer("How do labels work?")]
    _run(Core(pipeline), events)
    conversation, utterance = pipeline.calls[-1]
    assert conversation.splitlines() == [
        "[Deepgram - Rep] Hi Dana.",
        "[Customer] Hi.",
        "[Deepgram - Rep] What's up?",
        "[Customer] How do labels work?",
    ]
    assert utterance == "How do labels work?"


def test_context_bounded_by_turns():
    pipeline = RecordingPipeline()
    events = [_rep(f"turn {i}") for i in range(10)] + [_customer("question?")]
    _run(Core(pipeline, max_turns=3), events)
    assert pipeline.calls[-1][0].splitlines() == [
        "[Deepgram - Rep] turn 8",
        "[Deepgram - Rep] turn 9",
        "[Customer] question?",
    ]


def test_context_bounded_by_chars_drops_oldest():
    pipeline = RecordingPipeline()
    events = [_rep("a" * 40), _rep("b" * 40), _customer("why?")]
    _run(Core(pipeline, max_context_chars=80), events)
    conversation = pipeline.calls[-1][0]
    assert len(conversation) <= 80
    assert "a" * 40 not in conversation
    assert conversation.endswith("[Customer] why?")


def test_context_keeps_newest_turn_truncated_when_huge():
    pipeline = RecordingPipeline()
    _run(Core(pipeline, max_context_chars=50), [_customer("x" * 200 + " end?")])
    conversation, utterance = pipeline.calls[-1]
    assert len(conversation) == 50 and conversation.endswith("end?")
    assert conversation.startswith("[Customer] x")
    assert utterance.endswith("end?")


def test_truncated_rep_turn_keeps_label():
    pipeline = RecordingPipeline()
    _run(Core(pipeline, max_context_chars=60), [_rep("y" * 300), _customer("ok?")])
    conversation = pipeline.calls[-1][0]
    assert conversation == "[Customer] ok?"  # the huge rep turn is dropped for the budget
    core = Core(RecordingPipeline(), max_context_chars=40)
    core._add_turn("rep", "z" * 100)
    assert core.conversation() == "[Deepgram - Rep] " + "z" * 23


def test_call_context_header_present_when_given():
    pipeline = RecordingPipeline()
    ctx = CallContext(customer_name="Acme", customer_domain="acme.com", notes="Nova-3 pilot")
    _run(Core(pipeline, context=ctx), [_customer("How do labels work?")])
    conversation = pipeline.calls[-1][0]
    assert conversation.startswith("# Call context\n")
    assert "Customer: Acme" in conversation
    assert "Domain: acme.com" in conversation
    assert "Notes: Nova-3 pilot" in conversation
    assert conversation.endswith("[Customer] How do labels work?")


def test_no_call_context_header_by_default():
    assert CallContext().header() == ""
    pipeline = RecordingPipeline()
    _run(Core(pipeline, context=CallContext()), [_customer("Q?")])
    assert pipeline.calls[-1][0] == "[Customer] Q?"


# ---------- concurrency ----------

@dataclass
class GatedPipeline:
    """Blocks each run until `gate` is set; records utterances."""

    started: asyncio.Event = field(default_factory=asyncio.Event)
    gate: asyncio.Event = field(default_factory=asyncio.Event)
    calls: list[str] = field(default_factory=list)

    async def run(
        self, conversation: str, utterance: str, answered=None
    ) -> PipelineResult:
        self.calls.append(utterance)
        self.started.set()
        await self.gate.wait()
        card = CardEvent(id=utterance, question=utterance, say="ok", utterance=utterance)
        return PipelineResult(card=card, reason="card")


def test_coalesces_to_latest_while_pipeline_busy(caplog):
    async def scenario():
        pipeline = GatedPipeline()
        consumed: list[str] = []

        async def events():
            yield _customer("q1")
            await pipeline.started.wait()  # q1 is now in flight
            for text in ("q2", "q3", "q4"):
                yield _customer(text)
                consumed.append(text)
            yield _rep("rep after")
            consumed.append("rep")
            # intake kept consuming while q1 was blocked
            assert consumed == ["q2", "q3", "q4", "rep"]
            pipeline.gate.set()

        cards = [c async for c in Core(pipeline).run(events())]
        return pipeline, cards

    with caplog.at_level(logging.INFO, logger="live_answer_assist.core"):
        pipeline, cards = asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    assert pipeline.calls == ["q1", "q4"]
    assert [c.utterance for c in cards] == ["q1", "q4"]
    assert "coalesced" in caplog.text


def test_in_flight_work_finishes_after_input_ends():
    async def scenario():
        pipeline = GatedPipeline()

        async def events():
            yield _customer("q1")

        async def release():
            await pipeline.started.wait()
            await asyncio.sleep(0.01)
            pipeline.gate.set()

        releaser = asyncio.create_task(release())
        cards = [c async for c in Core(pipeline).run(events())]
        await releaser
        return cards

    cards = asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    assert [c.utterance for c in cards] == ["q1"]


def test_input_error_propagates():
    async def events():
        yield _customer("q1")
        raise RuntimeError("stream broke")

    async def scenario():
        return [c async for c in Core(RecordingPipeline()).run(events())]

    with pytest.raises(RuntimeError, match="stream broke"):
        asyncio.run(asyncio.wait_for(scenario(), timeout=5))


def test_worker_error_surfaces_while_input_still_open():
    """A pipeline that returns a non-CardEvent breaks the worker; the error must not wait for input."""
    class BadPipeline:
        async def run(
            self, conversation: str, utterance: str, answered=None
        ) -> PipelineResult:
            return PipelineResult(card="not a card", reason="card")  # type: ignore[arg-type]

    state = {"input_closed": False}

    async def events():
        try:
            yield _customer("q1")
            await asyncio.Event().wait()  # input stays open forever
        finally:
            state["input_closed"] = True

    async def scenario():
        return [c async for c in Core(BadPipeline()).run(events())]

    with pytest.raises(TypeError):
        asyncio.run(asyncio.wait_for(scenario(), timeout=2))
    assert state["input_closed"]


def test_early_break_cancels_intake_and_closes_input():
    state = {"input_closed": False, "cancelled": False}

    async def events():
        try:
            yield _customer("q1")
            await asyncio.Event().wait()  # more input would come later
        except asyncio.CancelledError:
            state["cancelled"] = True
            raise
        finally:
            state["input_closed"] = True

    async def scenario():
        async with contextlib.aclosing(Core(RecordingPipeline()).run(events())) as cards:
            async for card in cards:
                assert card.utterance == "q1"
                break

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))
    assert state == {"input_closed": True, "cancelled": True}


# ---------- latency + logging ----------

class FakeClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def test_latency_measured_from_receipt_with_fake_clock():
    clock = FakeClock(100.0)

    class SlowPipeline:
        async def run(
            self, conversation: str, utterance: str, answered=None
        ) -> PipelineResult:
            clock.now += 1.5
            card = CardEvent(id="c", question="q", say="ok", latency_ms=0.0, utterance=utterance)
            return PipelineResult(card=card, reason="card")

    cards = _run(Core(SlowPipeline(), clock=clock), [_customer("How?")])
    assert cards[0].latency_ms == pytest.approx(1500.0)


def test_timing_and_no_card_logged_without_long_text(caplog):
    long_q = "Is " + "very " * 40 + "long question?"
    with caplog.at_level(logging.INFO, logger="live_answer_assist.core"):
        _run(Core(RecordingPipeline(card=False)), [_customer(long_q)])
    assert "card timing: reason=no_card" in caplog.text
    assert "latency_ms=" in caplog.text
    assert "no card: reason=no_card" in caplog.text
    assert long_q not in caplog.text


def test_pipeline_exception_gives_no_card():
    class BoomPipeline:
        async def run(
            self, conversation: str, utterance: str, answered=None
        ) -> PipelineResult:
            raise RuntimeError("boom")

    assert _run(Core(BoomPipeline()), [_customer("How?")]) == []


# ---------- isolation ----------

def test_core_runs_without_audio_or_deepgram():
    import live_answer_assist.engine.core as core_mod

    source = Path(core_mod.__file__).read_text(encoding="utf-8")
    for banned in ("deepgram", "sounddevice", "capture", "display", "cli", "os.environ"):
        assert not re.search(rf"^\s*(from|import)\s+\S*{banned}", source, re.M), banned
    assert "os.environ" not in source
    cards = _run(Core(RecordingPipeline()), [_customer("Q?")])
    assert len(cards) == 1


def test_cards_round_trip_json():
    cards = _run(Core(_pipeline(_llm(DOCS_CARD))), [_customer("Docs on multichannel?")])
    assert CardEvent.from_json(cards[0].to_json()) == cards[0]


# ---------- answered questions ----------

def _paced(calls: list, events: list[TranscriptEvent]) -> list[CardEvent]:
    """Event feed where each customer event waits until the previous one reached the pipeline.

    At most one utterance is then pending at a time, so none is coalesced away.
    """

    async def feed():
        expected = 0
        for event in events:
            if event.speaker == "customer" and expected:
                while len(calls) < expected:
                    await asyncio.sleep(0)
            yield event
            if event.speaker == "customer":
                expected += 1

    return feed()


def _run_paced(core: Core, calls: list, events: list[TranscriptEvent]) -> list[CardEvent]:
    async def collect():
        return [c async for c in core.run(_paced(calls, events))]

    return asyncio.run(asyncio.wait_for(collect(), timeout=5))

def test_answered_questions_passed_after_cards_are_shown():
    pipeline = RecordingPipeline()
    cards = _run_paced(Core(pipeline), pipeline.calls,
                       [_customer("q1?"), _rep("ok"), _customer("q2?")])
    assert [c.question for c in cards] == ["q1?", "q2?"]
    assert pipeline.answered == [None, ["q1?"]]


def test_answered_not_added_when_no_card():
    pipeline = RecordingPipeline(card=False)
    _run_paced(Core(pipeline), pipeline.calls, [_customer("q1?"), _customer("q2?")])
    assert pipeline.answered == [None, None]


def test_answered_is_bounded_to_most_recent():
    pipeline = RecordingPipeline()
    events = [_customer(f"q{i}?") for i in range(1, 8)]
    core = Core(pipeline, max_answered=3)
    _run_paced(core, pipeline.calls, events)
    assert pipeline.answered[-1] == ["q4?", "q5?", "q6?"]
    assert core.answered() == ["q5?", "q6?", "q7?"]


def test_default_answered_bound_is_five():
    pipeline = RecordingPipeline()
    _run_paced(Core(pipeline), pipeline.calls, [_customer(f"q{i}?") for i in range(1, 9)])
    assert pipeline.answered[-1] == ["q3?", "q4?", "q5?", "q6?", "q7?"]


def test_answered_reset_per_run_and_zero_disables():
    pipeline = RecordingPipeline()
    core = Core(pipeline)
    _run(core, [_customer("q1?")])
    _run(core, [_customer("q2?")])
    assert pipeline.answered == [None, None]
    off = RecordingPipeline()
    _run_paced(Core(off, max_answered=0), off.calls, [_customer("a?"), _customer("b?")])
    assert off.answered == [None, None]
    with pytest.raises(ValueError):
        Core(off, max_answered=-1)


def test_plain_pipeline_without_answered_param_works_until_a_card():
    class Plain:
        async def run(self, conversation: str, utterance: str) -> PipelineResult:
            return PipelineResult(card=None, reason="no_card")

    assert _run(Core(Plain()), [_customer("hi"), _customer("bye")]) == []


def test_answered_reaches_real_pipeline_writer_message():
    llm = FakeLlm(handler=lambda call: (
        critic_json() if "# Card to review" in call.user
        else f"QUESTION: Q for {call.user.splitlines()[-3]}\nSAY THIS: ok.\nLINKS:\n"
             "CONFIDENCE: High — none"
    ))
    pipeline = CardPipeline(
        llm, knowledge_text="k", prompts=Prompts(writer="W", critic="C"),
        checker=lambda say, links: type("C", (), {"ok": True, "reasons": [], "links": links})(),
    )
    _run_paced(Core(pipeline), llm.calls, [_customer("first?"), _customer("second?")])
    writers = [c for c in llm.calls if "# Card to review" not in c.user]
    assert "Already answered" not in writers[0].user
    assert "# Already answered on cards (do not repeat)\n- Q for first?" in writers[1].user
