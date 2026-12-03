"""T42b split-question follow-ups: rep backchannels, flushed held fragments never coalesced
away, hold-timer errors logged, `_carded` pruned. No network; fake clock and sleep."""

import asyncio
import logging

import pytest

from live_answer_assist.engine.core import Core, is_backchannel
from tests.test_split_questions import (
    FRAG_1,
    FRAG_2,
    MERGED,
    Advance,
    Check,
    FakeTime,
    GatedPipe,
    RecordingPipe,
    customer,
    make_core,
    rep,
    run,
    settle,
)

QUESTION = "Does Nova-3 support diarization?"


# ---------- is_backchannel ----------

@pytest.mark.parametrize("text", [
    "mm-hm", "Mm-hmm.", "Sure,", "Right.", "okay", "Yeah.", "Okay, yeah.", "uh-huh", "Got it.",
    "I see", "Yep!", "hmm…",
])
def test_is_backchannel_true(text):
    assert is_backchannel(text)


@pytest.mark.parametrize("text", [
    "", "  ", "Right?", "Okay?", "Okay, yeah, sure.",  # question / more than two words
    "Nova three", "Sure, batch", "No.", "Go on.", "Mm-hm, go on.", "okay 5",
])
def test_is_backchannel_false(text):
    assert not is_backchannel(text)


# ---------- backchannels don't break a merge ----------

def test_rep_backchannel_between_fragments_merges_and_context_keeps_it():
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        rep("Hi, thanks for joining.", 0.0, 1.0),
        customer(FRAG_1, 1.5, 3.0),
        rep("Mm-hm.", 3.1, 3.3),
        customer(FRAG_2, 3.6, 4.4),
    ], ft)
    assert pipe.utterances == [MERGED]
    # lines in order of when they ended: the merged customer line comes after the backchannel
    assert pipe.calls[0][0] == (
        "[Deepgram - Rep] Hi, thanks for joining.\n"
        "[Deepgram - Rep] Mm-hm.\n"
        f"[Customer] {MERGED}"
    )


def test_two_backchannels_and_three_fragments_merge():
    ft = FakeTime()
    pipe = RecordingPipe()
    full = "So if we send a million short files does that add latency?"
    run(make_core(pipe, ft), [
        customer("So if we send", 0.0, 1.0),
        rep("Yeah.", 1.1, 1.3),
        customer("a million short files", 1.5, 2.5),
        rep("Okay, sure.", 2.6, 2.8),
        customer("does that add latency?", 3.0, 4.0),
    ], ft)
    assert pipe.utterances == [full]
    assert pipe.calls[0][0] == (
        "[Deepgram - Rep] Yeah.\n[Deepgram - Rep] Okay, sure.\n" f"[Customer] {full}"
    )


def test_backchannel_after_punctuated_fragment_keeps_turn_open():
    ft = FakeTime()
    pipe = RecordingPipe()
    first = "So we process a million short files."
    run(make_core(pipe, ft), [
        customer(first, 0.0, 3.0),
        rep("Right.", 3.1, 3.3),
        customer("Is that gonna lead to latency?", 3.6, 5.0),
    ], ft)
    assert pipe.utterances == [first, f"{first} Is that gonna lead to latency?"]


@pytest.mark.parametrize("rep_text", [
    "Right?",  # a question
    "Okay, yeah, sure.",  # more than two words
    "Nova three.",  # short but substantive
])
def test_substantive_rep_final_still_breaks_merge(rep_text):
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        rep(rep_text, 3.1, 3.3),
        customer(FRAG_2, 3.6, 4.4),
    ], ft)
    assert pipe.utterances == [FRAG_1, FRAG_2]
    assert pipe.calls[1][0].endswith(f"[Deepgram - Rep] {rep_text}\n[Customer] {FRAG_2}")


def test_backchannel_does_not_extend_the_hold():
    ft = FakeTime()
    pipe = RecordingPipe()

    def not_yet():
        assert pipe.calls == []

    run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        Advance(0.6),
        rep("Mm-hm.", 3.1, 3.3),
        Check(not_yet),
        Advance(0.5),  # 1.1 s after the fragment: the hold expired
        Check(lambda: None),
    ], ft)
    assert pipe.utterances == [FRAG_1]


def test_backchannel_with_merge_off_is_just_context():
    ft = FakeTime()
    pipe = RecordingPipe()
    core = Core(pipe, clock=ft.clock, sleep=ft.sleep)
    run(core, [customer(FRAG_1, 0.0, 3.0), rep("Mm-hm.", 3.1, 3.3),
               customer(FRAG_2, 3.6, 4.4)], ft)
    assert pipe.utterances == [FRAG_1, FRAG_2]


def test_context_char_budget_dropping_turn_line_does_not_drop_other_lines():
    ft = FakeTime()
    pipe = RecordingPipe()
    first = "x" * 50
    run(make_core(pipe, ft, max_context_chars=80), [
        customer(first, 0.0, 1.0),
        rep("Mm-hm.", 1.1, 1.3),
        customer("and y?", 1.5, 2.0),
    ], ft)
    assert pipe.utterances == [f"{first} and y?"]
    convo = pipe.calls[0][0]
    assert convo.endswith(f"[Customer] {first} and y?")
    assert convo.count("[Customer]") == 1


# ---------- a flushed held fragment is never coalesced away ----------

def test_gap_close_then_new_question_in_same_event_keeps_held_fragment():
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),  # held
        customer(QUESTION, 6.0, 7.0),  # gap 3 s: closes the held turn and starts a new job
    ], ft)
    assert pipe.utterances == [FRAG_1, QUESTION]


def test_flushed_held_fragment_survives_later_burst_ordinary_jobs_still_coalesce(caplog):
    third = "Thanks for that."

    async def scenario():
        ft = FakeTime()
        pipe = GatedPipe(gate=asyncio.Event(), started=asyncio.Event())
        core = make_core(pipe, ft)

        async def feed():
            yield customer("Hi.", 0.0, 0.5)
            await pipe.started.wait()  # "Hi." in flight
            yield customer(FRAG_1, 3.0, 5.0)  # new turn (gap 2.5 s), held
            yield customer(QUESTION, 8.0, 9.0)  # closes it: FRAG_1 flushed, QUESTION queued
            yield customer(third, 12.0, 13.0)  # ordinary burst: drops QUESTION only
            await settle()
            pipe.gate.set()

        return pipe, [e async for e in core.run(feed())]

    with caplog.at_level(logging.INFO, logger="live_answer_assist.core"):
        pipe, _ = asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    assert pipe.utterances == ["Hi.", FRAG_1, third]
    assert "coalesced: dropping pending" in caplog.text


# ---------- hold timer errors are logged ----------

def test_hold_timer_submit_error_is_logged_without_text_and_flushed_later(caplog, monkeypatch):
    ft = FakeTime()
    pipe = RecordingPipe()
    core = make_core(pipe, ft)
    real_submit = core._submit
    failed: list[bool] = []

    def flaky_submit(turn, keep=False):
        if not failed:
            failed.append(True)
            raise RuntimeError("boom")
        real_submit(turn, keep)

    monkeypatch.setattr(core, "_submit", flaky_submit)
    with caplog.at_level(logging.INFO, logger="live_answer_assist.core"):
        run(core, [customer(FRAG_1, 0.0, 3.0), Advance(1.1), Check(lambda: None)], ft)
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "RuntimeError" in warnings[0].getMessage()
    assert "short files" not in warnings[0].getMessage()
    assert pipe.utterances == [FRAG_1]  # end of input still sent it


# ---------- _carded pruned to the open turn ----------

def test_carded_pruned_to_open_turn():
    ft = FakeTime()
    pipe = RecordingPipe()
    core = make_core(pipe, ft)
    seen: list[set[int]] = []
    run(core, [
        customer("Can you do HIPAA?", 0.0, 1.0),
        rep("Let me check that for you.", 1.5, 2.5),
        customer("What about SOC 2?", 3.0, 4.0),
        Check(lambda: seen.append(set(core._carded))),
        rep("Good question, one moment.", 4.5, 5.5),
        customer("And GDPR?", 6.0, 7.0),
        Check(lambda: seen.append(set(core._carded))),
    ], ft)
    assert seen == [{2}, {3}]
    assert len(pipe.utterances) == 3


def test_flushed_continuation_after_card_still_sends_only_new_part():
    """A queued job of a closed turn keeps its carded chain alive through pruning."""
    ft = FakeTime()
    pipe = RecordingPipe(card_if=lambda u: True)
    run(make_core(pipe, ft), [
        customer(QUESTION, 0.0, 2.0),  # card
        customer("and for streaming", 2.5, 3.5),  # held continuation
        customer("What about Nova-2?", 7.0, 8.0),  # gap: flushes it, new job too
    ], ft)
    assert pipe.utterances == [QUESTION, "and for streaming", "What about Nova-2?"]
