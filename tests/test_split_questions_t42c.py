"""T42c split-question hardening: kept (flushed) jobs capped, hold-timer failure keeps the
fragment, wider backchannel vocabulary, rep segment / utterance-end interleaving. No network;
fake clock and sleep."""

import asyncio
import logging

import pytest

from live_answer_assist.engine.core import DEFAULT_MAX_KEPT_AGE_S, Core, is_backchannel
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
from tests.test_split_questions_tester import rep_segment

LOGGER = "live_answer_assist.core"


def _gated_run(feed_steps, **core_kw):
    """Run a core whose first pipeline run blocks until the feed is done.

    `feed_steps(core, ft)` is an async generator of events; it may advance `ft` directly.
    Returns (pipe, events, pending keep flags seen right before the gate opens).
    """
    seen: list[list[bool]] = []

    async def scenario():
        ft = FakeTime()
        pipe = GatedPipe(card_if=lambda u: True, gate=asyncio.Event(), started=asyncio.Event())
        core = make_core(pipe, ft, **core_kw)

        async def feed():
            yield customer("Hi there.", 0.0, 0.5)
            await pipe.started.wait()
            async for event in feed_steps(core, ft):
                yield event
                await settle()
            await settle()
            seen.append([job.keep for job in core._pending])
            pipe.gate.set()

        events = [e async for e in core.run(feed())]
        return pipe, events

    pipe, events = asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    return pipe, events, seen[0]


# ---------- (1) kept jobs are capped ----------

def test_max_kept_age_default_and_validation():
    assert DEFAULT_MAX_KEPT_AGE_S == pytest.approx(5.0)
    with pytest.raises(ValueError):
        Core(RecordingPipe(), max_kept_age_s=-1)


def test_only_newest_kept_job_stays_ahead_of_newer_job(caplog):
    async def steps(core, ft):
        yield customer("first fragment about streaming", 3.0, 4.0)  # held
        yield rep("Let me check on that.", 4.1, 4.5)  # flush: kept job A
        yield customer("second fragment about batch", 8.0, 9.0)  # held
        yield rep("One moment please.", 9.1, 9.5)  # flush: kept job B (A still ahead)
        yield customer("Final question?", 13.0, 14.0)  # A dropped, B kept

    with caplog.at_level(logging.INFO, logger=LOGGER):
        pipe, _, pending = _gated_run(steps)
    assert pending == [True, False]
    assert pipe.utterances == ["Hi there.", "second fragment about batch", "Final question?"]
    drops = [r.getMessage() for r in caplog.records if "dropped kept" in r.getMessage()]
    assert drops == ["dropped kept fragment: reason=newer_kept"]
    assert "first fragment" not in drops[0]


def test_two_kept_jobs_in_a_row_both_stay_until_a_newer_job():
    """B is queued while A is pending: A is the newest kept job ahead of B, so it stays."""

    async def steps(core, ft):
        yield customer("first fragment about streaming", 3.0, 4.0)
        yield rep("Let me check on that.", 4.1, 4.5)
        yield customer("second fragment about batch", 8.0, 9.0)
        yield rep("One moment please.", 9.1, 9.5)

    pipe, _, pending = _gated_run(steps)
    assert pending == [True, True]
    assert pipe.utterances == [
        "Hi there.", "first fragment about streaming", "second fragment about batch",
    ]


def test_kept_job_older_than_max_age_dropped_when_newer_job_queued(caplog):
    async def steps(core, ft):
        yield customer("held fragment about streaming", 3.0, 4.0)
        yield rep("Let me check on that.", 4.1, 4.5)  # flush: kept job
        ft.advance(DEFAULT_MAX_KEPT_AGE_S + 1.0)
        yield customer("New question?", 12.0, 13.0)

    with caplog.at_level(logging.INFO, logger=LOGGER):
        pipe, _, pending = _gated_run(steps)
    assert pending == [False]
    assert pipe.utterances == ["Hi there.", "New question?"]
    drops = [r.getMessage() for r in caplog.records if "dropped kept" in r.getMessage()]
    assert drops == ["dropped kept fragment: reason=too_old"]


def test_kept_job_within_configured_age_is_kept():
    async def steps(core, ft):
        yield customer("held fragment about streaming", 3.0, 4.0)
        yield rep("Let me check on that.", 4.1, 4.5)
        ft.advance(DEFAULT_MAX_KEPT_AGE_S + 1.0)
        yield customer("New question?", 12.0, 13.0)

    pipe, _, pending = _gated_run(steps, max_kept_age_s=30.0)
    assert pending == [True, False]
    assert pipe.utterances == ["Hi there.", "held fragment about streaming", "New question?"]


def test_old_kept_job_that_is_the_newest_work_still_runs():
    """No newer job: an old kept job is never dropped (nothing replaces it)."""

    async def steps(core, ft):
        yield customer("held fragment about streaming", 3.0, 4.0)
        yield rep("Let me check on that.", 4.1, 4.5)
        ft.advance(DEFAULT_MAX_KEPT_AGE_S * 3)

    pipe, _, pending = _gated_run(steps)
    assert pending == [True]
    assert pipe.utterances == ["Hi there.", "held fragment about streaming"]


def test_old_held_fragment_flushed_at_end_of_input_runs():
    async def steps(core, ft):
        yield customer("held fragment about streaming", 3.0, 4.0)  # held, never closed
        ft.advance(0.5)

    pipe, _, _ = _gated_run(steps, hold_s=60.0)
    assert pipe.utterances == ["Hi there.", "held fragment about streaming"]


# ---------- (2) hold-timer failure inside the real _submit keeps the fragment ----------

def test_hold_expiry_failure_in_real_submit_keeps_fragment_held(caplog, monkeypatch):
    ft = FakeTime()
    pipe = RecordingPipe()
    core = make_core(pipe, ft)
    real_conversation = core.conversation
    failed: list[bool] = []
    held_after: list[bool] = []

    def flaky_conversation() -> str:
        if not failed:
            failed.append(True)
            raise RuntimeError("boom")
        return real_conversation()

    monkeypatch.setattr(core, "conversation", flaky_conversation)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        run(core, [
            customer(FRAG_1, 0.0, 3.0),
            Advance(1.1),  # hold expires: real _submit raises inside conversation()
            Check(lambda: held_after.append(core._turn is not None and core._turn.held)),
        ], ft)
    assert failed == [True]
    assert held_after == [True]  # not lost: still held after the failure
    assert pipe.utterances == [FRAG_1]  # end of input sent it
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "RuntimeError" in warnings[0]
    assert "short files" not in warnings[0]


def test_submit_failure_does_not_consume_a_seq_or_mark_sent(monkeypatch):
    ft = FakeTime()
    core = make_core(RecordingPipe(), ft)
    seen: list[tuple[int, int]] = []

    def broken() -> str:
        raise RuntimeError("boom")

    run(core, [
        customer(FRAG_1, 0.0, 3.0),
        Check(lambda: monkeypatch.setattr(core, "conversation", broken)),
        Advance(1.1),
        Check(lambda: seen.append((core._seq, len(core._turn.sent)))),
        Check(lambda: monkeypatch.undo()),
    ], ft)
    assert seen == [(0, 0)]


# ---------- (3) backchannel vocabulary ----------

@pytest.mark.parametrize("text", [
    "uh huh", "Uh huh.", "Uh-huh.", "huh", "Mhm.", "mhmm", "Mmhmm.", "mm-hmm",
    "Thanks.", "Thank you.", "Makes sense.", "That makes sense.", "No worries.", "Of course.",
    "Gotcha.", "Cool.", "Okay, thanks.", "Yes.", "Sounds good.", "Cool, cool.",
])
def test_backchannel_vocabulary_true(text):
    assert is_backchannel(text)


@pytest.mark.parametrize("text", [
    "No.", "no", "No, no.", "Huh?", "Thanks?", "Makes sense?", "Of course?",
    "Thank you so much.",  # 4 words, not a listed phrase
    "Okay, thank you.",  # 3 words, not a listed phrase: generic limit stays 2
    "That makes sense to me.", "Got it, thanks.", "Cool, but batch", "Thanks, Nova-3",
])
def test_backchannel_vocabulary_false(text):
    assert not is_backchannel(text)


def test_listed_backchannel_keeps_turn_open():
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        rep("Uh huh.", 3.1, 3.3),
        customer(FRAG_2, 3.6, 4.4),
    ], ft)
    assert pipe.utterances == [MERGED]


def test_bare_no_from_rep_ends_the_customer_turn():
    ft = FakeTime()
    pipe = RecordingPipe(card_if=lambda u: True)
    run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        rep("No.", 3.1, 3.3),
        customer(FRAG_2, 3.6, 4.4),
    ], ft)
    assert pipe.utterances == [FRAG_1, FRAG_2]


# ---------- (4) rep segment before the continuation, its utterance end after the merge ----------

def test_rep_segment_before_continuation_utterance_end_after_merge():
    ft = FakeTime()
    pipe = RecordingPipe(card_if=lambda u: True)
    later = "And what about batch?"
    run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),  # held
        rep_segment("Yeah.", 3.1, 3.3),  # final segment, no utterance end: keeps the turn open
        customer(FRAG_2, 3.6, 4.4),  # merged, punctuated: sent now
        rep("Yeah.", 3.1, 3.3),  # the rep's utterance end arrives after the merge
        customer(later, 10.0, 11.0),  # past the merge gap: a new turn
    ], ft)
    assert pipe.utterances == [MERGED, later]
    # The rep line entered the context at its utterance end, after the merged customer line.
    assert pipe.calls[0][0] == f"[Customer] {MERGED}"
    assert pipe.calls[1][0] == (
        f"[Customer] {MERGED}\n[Deepgram - Rep] Yeah.\n[Customer] {later}"
    )


def test_rep_utterance_end_between_held_fragments_then_third_fragment_merges():
    ft = FakeTime()
    pipe = RecordingPipe()
    full = "So if we send a million short files does that add latency?"
    run(make_core(pipe, ft), [
        customer("So if we send", 0.0, 1.0),  # held
        rep_segment("Yeah.", 1.1, 1.3),
        customer("a million short files", 1.5, 2.5),  # merged, still held
        rep("Yeah.", 1.1, 1.3),  # rep's utterance end, after the merged line
        customer("does that add latency?", 3.0, 4.0),  # merged again, sent
    ], ft)
    assert pipe.utterances == [full]
    # One customer line (the old merged line is replaced), the rep line kept once.
    assert pipe.calls[0][0] == f"[Deepgram - Rep] Yeah.\n[Customer] {full}"


def test_held_merge_sent_on_expiry_includes_late_rep_line():
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        customer("So if we send", 0.0, 1.0),
        rep_segment("Yeah.", 1.1, 1.3),
        customer("a million short files", 1.5, 2.5),  # merged, held
        rep("Yeah.", 1.1, 1.3),
        Advance(1.1),  # hold expires
    ], ft)
    assert pipe.utterances == ["So if we send a million short files"]
    assert pipe.calls[0][0] == (
        "[Customer] So if we send a million short files\n[Deepgram - Rep] Yeah."
    )
