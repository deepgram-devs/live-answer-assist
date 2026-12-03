"""T42b tester's adversarial cases: rep backchannels, flushed held fragments (keep jobs),
_carded pruning, log hygiene. No network; fake clock and sleep."""

import asyncio
import logging

import pytest

from live_answer_assist.engine.core import LOG_TEXT_CHARS, is_backchannel
from tests.test_split_questions import (
    FRAG_1,
    FRAG_2,
    MERGED,
    Advance,
    Check,
    FakeTime,
    GatedPipe,
    RecordingPipe,
    cards,
    customer,
    make_core,
    rep,
    run,
    settle,
)
from tests.test_split_questions_tester import rep_segment

LOGGER = "live_answer_assist.core"


# ---------- is_backchannel edge cases ----------

@pytest.mark.parametrize("text", [
    "Mm-hm.", "mm-hm", "MM-HMM", "Mhm.", "Okay, okay", "okay okay.", "Yeah, yeah", "Uh-huh.",
    "  sure  ", "Right!", "Got it!", "i see.", "“Okay.”", "Okay…", "Hmm.", "Yep", "Alright.", "Oh, okay.",
])
def test_backchannel_variants_true(text):
    assert is_backchannel(text)


@pytest.mark.parametrize("text", [
    "", " ", "\n\t", ".", "...", "…", "-", "?", "yeah?", "Okay?", "Mm-hm?",
    "Sure？",  # full-width question mark
    "Right, right?", "yeah so the API", "Yeah so the API supports that.",
    "Okay so", "Got it, thanks.",  # 3 words
    "I see it", "sí", "ja", "好的", "d'accord", "123", "okay 5", "Nova-3", "No",
    "Wait.", "Sorry?", "API.",
])
def test_backchannel_variants_false(text):
    assert not is_backchannel(text)


def test_backchannel_handles_odd_unicode_without_error():
    for text in ["​", "mm‑hm", "﻿okay", "\U0001f44d", "okay\x00"]:
        assert isinstance(is_backchannel(text), bool)


# ---------- substantive rep turns starting with an acknowledgement still break ----------

@pytest.mark.parametrize("rep_text", [
    "Yeah so the API supports that.",
    "yeah so the API",
    "Okay, so streaming works too.",
    "Mm-hm, and batch?",
    "Sure, but",
])
def test_rep_turn_starting_with_ack_breaks_merge(rep_text):
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        rep(rep_text, 3.1, 3.3),
        customer(FRAG_2, 3.6, 4.4),
    ], ft)
    assert pipe.utterances == [FRAG_1, FRAG_2]


def test_rep_segments_ack_then_substance_break_merge():
    """STT splits 'Yeah. So the API...' into finals; the substantive segment closes the turn."""
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        rep_segment("Yeah.", 3.1, 3.3),
        rep_segment("So the API supports that.", 3.4, 3.9),
        rep("Yeah. So the API supports that.", 3.1, 3.9),
        customer(FRAG_2, 4.2, 4.8),
    ], ft)
    assert pipe.utterances == [FRAG_1, FRAG_2]
    assert pipe.calls[1][0].endswith(
        f"[Deepgram - Rep] Yeah. So the API supports that.\n[Customer] {FRAG_2}")


def test_rep_backchannel_segment_then_matching_utterance_end_merges_once():
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        rep_segment("Mm-hm.", 3.1, 3.3),
        rep("Mm-hm.", 3.1, 3.3),
        customer(FRAG_2, 3.6, 4.4),
    ], ft)
    assert pipe.utterances == [MERGED]
    convo = pipe.calls[0][0]
    assert convo == f"[Deepgram - Rep] Mm-hm.\n[Customer] {MERGED}"


@pytest.mark.parametrize("rep_text", ["yeah?", "Okay?", "...", "好的"])
def test_question_or_unknown_rep_token_breaks_merge(rep_text):
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        rep(rep_text, 3.1, 3.3),
        customer(FRAG_2, 3.6, 4.4),
    ], ft)
    assert pipe.utterances == [FRAG_1, FRAG_2]


def test_empty_rep_final_adds_no_context_and_does_not_break():
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        rep("   ", 3.1, 3.3),
        customer(FRAG_2, 3.6, 4.4),
    ], ft)
    assert pipe.utterances == [MERGED]
    assert pipe.calls[0][0] == f"[Customer] {MERGED}"


def test_backchannel_with_no_open_turn_is_just_context():
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        rep("Okay.", 0.0, 0.5),
        customer("Does Nova-3 support diarization?", 1.0, 2.0),
    ], ft)
    assert pipe.calls[0][0] == (
        "[Deepgram - Rep] Okay.\n[Customer] Does Nova-3 support diarization?")


def test_backchannel_does_not_bridge_a_long_gap():
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        rep("Mm-hm.", 3.1, 3.3),
        customer(FRAG_2, 8.0, 9.0),  # 5 s gap > merge gap
    ], ft)
    assert pipe.utterances == [FRAG_1, FRAG_2]


def test_many_backchannels_evicting_turn_line_never_drop_wrong_line():
    """max_turns eviction: the customer line falls out; the merge must not delete a rep line."""
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft, max_turns=3), [
        customer(FRAG_1, 0.0, 1.0),
        rep("Mm-hm.", 1.1, 1.2),
        rep("Yeah.", 1.3, 1.4),
        rep("Okay.", 1.5, 1.6),
        customer(FRAG_2, 1.8, 2.4),
    ], ft)
    assert pipe.utterances == [MERGED]
    convo = pipe.calls[0][0]
    assert convo.count("[Customer]") == 1
    assert convo.endswith(f"[Customer] {MERGED}")
    assert "[Deepgram - Rep] Okay." in convo


def test_backchannel_after_merge_then_third_fragment_context_order():
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        customer("So if we send", 0.0, 1.0),
        customer("a million short files", 1.2, 2.0),  # merged, no rep between
        rep("Right.", 2.1, 2.2),
        customer("does that add latency?", 2.5, 3.5),
    ], ft)
    full = "So if we send a million short files does that add latency?"
    assert pipe.utterances == [full]
    assert pipe.calls[0][0] == f"[Deepgram - Rep] Right.\n[Customer] {full}"


# ---------- keep jobs: no starvation, no duplicates, bounded ----------

def _burst_scenario(n_turns: int, close_with_rep: bool):
    """While one job is in flight, `n_turns` held fragments are each closed."""

    seen_pending: list[int] = []

    async def scenario():
        ft = FakeTime()
        pipe = GatedPipe(card_if=lambda u: True, gate=asyncio.Event(), started=asyncio.Event())
        core = make_core(pipe, ft)

        async def feed():
            t = 0.0
            yield customer("Hi there.", t, t + 0.5)
            await pipe.started.wait()
            for i in range(n_turns):
                t += 5.0  # past the merge gap from the last customer line
                yield customer(f"fragment number {i} about streaming", t, t + 1.0)
                if close_with_rep:
                    yield rep(f"Let me look that up for item {i}.", t + 1.1, t + 1.5)
            t += 5.0
            yield customer("Final question?", t, t + 1.0)
            await settle()
            pending = len(core._pending)
            pipe.gate.set()
            seen_pending.append(pending)

        events = [e async for e in core.run(feed())]
        return pipe, events, seen_pending[0]

    return asyncio.run(asyncio.wait_for(scenario(), timeout=5))


@pytest.mark.parametrize("close_with_rep", [True, False])
def test_burst_of_closes_keeps_only_newest_flushed_fragment(close_with_rep):
    """T42c: kept jobs are capped, so only the newest flushed fragment runs before the newest
    question (each one ahead would add a full pipeline run to its latency)."""
    n = 5
    pipe, events, pending = _burst_scenario(n, close_with_rep)
    expected = ["Hi there.", f"fragment number {n - 1} about streaming", "Final question?"]
    assert pipe.utterances == expected  # none duplicated, newest question not starved
    assert len(cards(events)) == len(expected)
    assert len({c.utterance for c in cards(events)}) == len(expected)
    # queue holds the newest flushed fragment + one newest ordinary job, nothing extra
    assert pending == 2


def test_ordinary_jobs_still_coalesce_around_keep_jobs():
    async def scenario():
        ft = FakeTime()
        pipe = GatedPipe(gate=asyncio.Event(), started=asyncio.Event())
        core = make_core(pipe, ft)

        async def feed():
            yield customer("Hi.", 0.0, 0.5)
            await pipe.started.wait()
            yield customer("First full question?", 3.0, 4.0)
            yield customer("held fragment about", 7.0, 8.0)
            yield rep("Let me check on that.", 8.1, 8.5)  # flush: keep job
            yield customer("Second full question?", 11.0, 12.0)
            yield customer("Third full question?", 15.0, 16.0)
            await settle()
            assert [j.keep for j in core._pending] == [True, False]
            pipe.gate.set()

        return pipe, [e async for e in core.run(feed())]

    pipe, _ = asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    assert pipe.utterances == ["Hi.", "held fragment about", "Third full question?"]


def test_flushed_fragment_is_not_rerun_by_end_of_input():
    ft = FakeTime()
    pipe = RecordingPipe(card_if=lambda u: True)
    events = run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        Advance(1.1),  # hold expires: sent
        rep("Let me check.", 4.5, 5.0),  # closes the (no longer held) turn
    ], ft)
    assert pipe.utterances == [FRAG_1]
    assert len(cards(events)) == 1


def test_pending_list_empty_after_run():
    ft = FakeTime()
    pipe = RecordingPipe()
    core = make_core(pipe, ft)
    run(core, [customer(FRAG_1, 0.0, 3.0), rep("Okay, let me check.", 3.1, 3.5),
               customer("Another one?", 6.0, 7.0)], ft)
    assert core._pending == []


# ---------- no duplicate cards after pruning ----------

def test_carded_continuation_in_flight_queue_no_duplicate_card():
    """Q carded while its continuation waits in the queue; pruning keeps the chain alive, so
    the continuation is sent alone and the question isn't carded twice."""
    question = "Does Nova-3 support diarization?"

    async def scenario():
        ft = FakeTime()
        pipe = GatedPipe(card_if=lambda u: True, gate=asyncio.Event(), started=asyncio.Event())
        core = make_core(pipe, ft)

        async def feed():
            yield customer(question, 0.0, 2.0)
            await pipe.started.wait()  # question in flight
            yield customer("and for streaming", 2.5, 3.5)  # held continuation
            yield rep("Let me check that one.", 3.6, 4.0)  # flush: keep job, chain -> question
            yield customer("Unrelated other question?", 7.0, 8.0)
            await settle()
            pipe.gate.set()

        return pipe, [e async for e in core.run(feed())], core

    pipe, events, core = asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    assert pipe.utterances == [question, "and for streaming", "Unrelated other question?"]
    shown = [c.utterance for c in cards(events)]
    assert shown.count(question) == 1
    assert core._carded == set()  # nothing open, nothing queued at the end


def test_carded_stays_bounded_over_long_call():
    ft = FakeTime()
    pipe = RecordingPipe(card_if=lambda u: True)
    core = make_core(pipe, ft)
    steps = []
    sizes: list[int] = []
    t = 0.0
    for i in range(30):
        steps.append(customer(f"Question number {i}?", t, t + 1.0))
        steps.append(rep("Here's what the docs say about that.", t + 1.5, t + 2.5))
        steps.append(Check(lambda: sizes.append(len(core._carded))))
        t += 5.0
    run(core, steps, ft)
    assert len(pipe.utterances) == 30
    assert max(sizes) <= 1


# ---------- logs never carry utterance text beyond the existing truncated INFO lines ----------

SECRET = "Our customer ZetaCorpConfidential processes forty thousand calls"


def test_new_log_lines_carry_no_utterance_text(caplog, monkeypatch):
    ft = FakeTime()
    pipe = RecordingPipe(card_if=lambda u: True)
    core = make_core(pipe, ft)
    real_submit = core._submit
    failed: list[bool] = []

    def flaky(turn, keep=False):
        if not failed:
            failed.append(True)
            raise ValueError(SECRET)
        real_submit(turn, keep)

    monkeypatch.setattr(core, "_submit", flaky)
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        run(core, [
            customer(SECRET, 0.0, 3.0),
            Advance(1.1),  # hold timer: submit raises
            rep("Mm-hm.", 3.1, 3.3),
            rep("Let me look into that for you.", 3.4, 4.0),  # flush keep job
        ], ft)
    assert pipe.utterances == [SECRET]
    for record in caplog.records:
        if record.levelno >= logging.WARNING:
            assert "ZetaCorp" not in record.getMessage()
    assert "ValueError" in caplog.text


def test_info_logs_only_truncated_text(caplog):
    """Pre-existing convention: INFO lines may quote at most LOG_TEXT_CHARS of an utterance."""
    long_tail = "x" * 200

    async def scenario():
        ft = FakeTime()
        pipe = GatedPipe(gate=asyncio.Event(), started=asyncio.Event())
        core = make_core(pipe, ft)

        async def feed():
            yield customer("Hi.", 0.0, 0.5)
            await pipe.started.wait()
            yield customer(f"First question {long_tail}?", 3.0, 4.0)
            yield customer("Second question?", 7.0, 8.0)  # coalesces the first
            await settle()
            pipe.gate.set()

        return [e async for e in core.run(feed())]

    with caplog.at_level(logging.INFO, logger=LOGGER):
        asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    assert "coalesced" in caplog.text
    assert "x" * LOG_TEXT_CHARS not in caplog.text
