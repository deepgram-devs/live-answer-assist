"""T42c tester: adversarial checks for the kept-job cap, hold-expiry failure, carded-chain
interplay, log hygiene and backchannel false positives. No network; fake clock and sleep."""

import asyncio
import logging
import random

import pytest

from live_answer_assist.engine.core import DEFAULT_MAX_KEPT_AGE_S, is_backchannel
from tests.test_split_questions import (
    FRAG_1,
    FRAG_2,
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

LOGGER = "live_answer_assist.core"
SECRET = "ZetaCorpConfidential forty thousand calls"


def _gated(feed_steps, card_if=lambda u: True, **core_kw):
    """First pipeline run ("Hi there.") blocks until `feed_steps` is done.

    `feed_steps(core, ft)` yields events (or None to just settle) and may advance `ft` or record
    state. Returns (pipe, events, core)."""

    async def scenario():
        ft = FakeTime()
        pipe = GatedPipe(card_if=card_if, gate=asyncio.Event(), started=asyncio.Event())
        core = make_core(pipe, ft, **core_kw)

        async def feed():
            yield customer("Hi there.", 0.0, 0.5)
            await pipe.started.wait()
            async for event in feed_steps(core, ft):
                if event is not None:
                    yield event
                await settle()
            await settle()
            pipe.gate.set()

        events = [e async for e in core.run(feed())]
        return pipe, events, core

    return asyncio.run(asyncio.wait_for(scenario(), timeout=5))


# ---------- a question never waits behind more than one stale fragment ----------

@pytest.mark.parametrize("seed", range(25))
def test_random_calls_question_never_queued_behind_more_than_one_kept_job(seed):
    """Randomized call: after every step, at most one job is queued ahead of the newest one,
    and anything ahead of it is a kept (flushed) fragment received within max_kept_age_s of
    the moment the newest job was queued. No utterance ever runs twice."""
    rng = random.Random(seed)
    violations: list[str] = []
    submit_times: dict[int, float] = {}

    async def steps(core, ft):
        t = 1.0
        for i in range(40):
            kind = rng.choice(["frag", "question", "rep", "ack", "advance", "advance_big"])
            t += rng.choice([0.3, 1.0, 2.5, 5.0])
            if kind == "frag":
                yield customer(f"fragment {i} about streaming", t, t + 0.5)
            elif kind == "question":
                yield customer(f"Question {i} about batch?", t, t + 0.5)
            elif kind == "rep":
                yield rep(f"Here is reply number {i}.", t, t + 0.5)
            elif kind == "ack":
                yield rep("Mm-hm.", t, t + 0.2)
            elif kind == "advance":
                ft.advance(rng.choice([0.5, 1.5]))
                yield None
            else:
                ft.advance(DEFAULT_MAX_KEPT_AGE_S + 1)
                yield None
            await settle()
            pending = list(core._pending)
            if pending:
                newest = pending[-1]
                submit_times.setdefault(newest.seq, ft.now)
                ahead = pending[:-1]
                if len(ahead) > 1:
                    violations.append(f"step {i}: {len(ahead)} jobs ahead")
                for job in ahead:
                    if not job.keep:
                        violations.append(f"step {i}: non-kept job ahead")
                    if submit_times[newest.seq] - job.received > DEFAULT_MAX_KEPT_AGE_S:
                        violations.append(f"step {i}: stale kept job ahead")

    pipe, events, core = _gated(steps)
    assert violations == []
    assert len(pipe.utterances) == len(set(pipe.utterances))
    utterances = [c.utterance for c in cards(events)]
    assert len(utterances) == len(set(utterances))
    assert core._pending == []


def test_question_after_burst_of_stale_fragments_runs_right_after_in_flight_job():
    """Each flushed fragment ages past the limit before the question: none runs ahead of it."""

    async def steps(core, ft):
        t = 3.0
        for i in range(4):
            yield customer(f"fragment {i} about streaming", t, t + 1.0)
            yield rep(f"Let me look that up for item {i}.", t + 1.1, t + 1.5)
            ft.advance(DEFAULT_MAX_KEPT_AGE_S + 0.5)
            t += 10.0
        yield customer("The real question?", t, t + 1.0)

    pipe, _, _ = _gated(steps)
    assert pipe.utterances == ["Hi there.", "The real question?"]


def test_kept_job_exactly_at_max_age_is_kept():
    async def steps(core, ft):
        yield customer("held fragment about streaming", 3.0, 4.0)
        yield rep("Let me check on that.", 4.1, 4.5)
        ft.advance(DEFAULT_MAX_KEPT_AGE_S)
        yield customer("New question?", 12.0, 13.0)

    pipe, _, _ = _gated(steps)
    assert pipe.utterances == ["Hi there.", "held fragment about streaming", "New question?"]


def test_zero_max_age_drops_any_kept_job_once_time_moves():
    async def steps(core, ft):
        yield customer("held fragment about streaming", 3.0, 4.0)
        yield rep("Let me check on that.", 4.1, 4.5)
        ft.advance(0.01)
        yield customer("New question?", 12.0, 13.0)

    pipe, _, _ = _gated(steps, max_kept_age_s=0.0)
    assert pipe.utterances == ["Hi there.", "New question?"]


# ---------- a kept job that is the newest work always runs ----------

def test_old_kept_job_not_dropped_by_events_that_queue_nothing():
    """Rep replies, backchannels, empty finals and too-short customer text queue no job, so an
    old kept job is still the newest work and runs."""

    async def steps(core, ft):
        yield customer("held fragment about streaming", 3.0, 4.0)
        yield rep("Let me check on that.", 4.1, 4.5)  # flush: kept job
        ft.advance(DEFAULT_MAX_KEPT_AGE_S * 4)
        yield rep("Anything else on your side?", 5.0, 6.0)
        yield rep("Mm-hm.", 6.1, 6.2)
        yield customer("", 7.0, 7.5)
        yield customer("Ok", 10.0, 10.3)  # too short with min_question_chars=5

    pipe, _, _ = _gated(steps, min_question_chars=5)
    assert pipe.utterances == ["Hi there.", "held fragment about streaming"]


def test_old_kept_job_replaced_by_newer_kept_job_newest_runs(caplog):
    async def steps(core, ft):
        yield customer("first held fragment about streaming", 3.0, 4.0)
        yield rep("Let me check on that.", 4.1, 4.5)  # kept A
        ft.advance(DEFAULT_MAX_KEPT_AGE_S + 1)
        yield customer("second held fragment about batch", 12.0, 13.0)
        yield rep("One moment please.", 13.1, 13.5)  # kept B queued: A too old
        ft.advance(DEFAULT_MAX_KEPT_AGE_S * 3)  # B ages too, but it is the newest work

    with caplog.at_level(logging.INFO, logger=LOGGER):
        pipe, _, _ = _gated(steps)
    assert pipe.utterances == ["Hi there.", "second held fragment about batch"]
    drops = [r.getMessage() for r in caplog.records if "dropped kept" in r.getMessage()]
    assert drops == ["dropped kept fragment: reason=too_old"]


def test_held_continuation_of_queued_question_flushed_at_end_runs_once():
    async def steps(core, ft):
        yield customer("old question about streaming?", 3.0, 4.0)  # coalescable job
        yield customer("then a held fragment", 4.5, 5.0)  # continuation, held
        ft.advance(0.1)

    pipe, _, _ = _gated(steps, hold_s=120.0)
    # The held continuation merges with the queued question (superseding it), then is
    # flushed at end of input: the merged text runs exactly once.
    assert pipe.utterances == ["Hi there.", "old question about streaming? then a held fragment"]


# ---------- no duplicate cards / lost carded-chain state when kept jobs are dropped ----------

def test_dropped_kept_continuation_of_carded_question_no_duplicate_and_carded_pruned(caplog):
    question = "Does Nova-3 support diarization?"
    snapshots: list[set[int]] = []

    async def scenario():
        ft = FakeTime()
        pipe = GatedPipe(card_if=lambda u: True, gate=asyncio.Event(), started=asyncio.Event())
        core = make_core(pipe, ft)

        async def feed():
            yield customer(question, 0.0, 2.0)
            await pipe.started.wait()  # question in flight
            yield customer("and for streaming", 2.5, 3.5)  # held continuation
            yield rep("Let me check that one.", 3.6, 4.0)  # kept K1, chain -> question
            await settle()
            yield customer("another held fragment", 9.0, 10.0)
            yield rep("Sure thing, one sec.", 10.1, 10.5)  # kept K2
            await settle()
            yield customer("Unrelated other question?", 15.0, 16.0)  # K1 dropped
            await settle()
            assert [j.keep for j in core._pending] == [True, False]
            pipe.gate.set()
            await settle()
            snapshots.append(set(core._carded))

        return pipe, [e async for e in core.run(feed())], core

    with caplog.at_level(logging.INFO, logger=LOGGER):
        pipe, events, core = asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    assert pipe.utterances == [question, "another held fragment", "Unrelated other question?"]
    shown = [c.utterance for c in cards(events)]
    assert shown.count(question) == 1
    assert len(shown) == len(set(shown))
    assert all(len(s) <= 1 for s in snapshots)
    # The dropped chain's carded seq (the question, seq 1) is pruned; only the last turn's own
    # job may remain (it was still open at its last prune). Bounded.
    assert 1 not in core._carded and len(core._carded) <= 1
    assert any("reason=newer_kept" in r.getMessage() for r in caplog.records)


def test_kept_continuation_survives_cap_and_sends_only_new_part():
    """The kept continuation is the newest kept job: it stays, and since its first part got a
    card while queued, only the continuation is sent (carded state not lost by the cap)."""
    question = "Does Nova-3 support diarization?"

    async def scenario():
        ft = FakeTime()
        pipe = GatedPipe(card_if=lambda u: True, gate=asyncio.Event(), started=asyncio.Event())
        core = make_core(pipe, ft)

        async def feed():
            yield customer(question, 0.0, 2.0)
            await pipe.started.wait()
            yield customer("first unrelated held bit", 2.5, 3.0)  # continuation of question
            yield rep("Hmm, let me look.", 3.1, 3.5)  # kept K1 (chain -> question)
            yield customer("New question one?", 8.0, 9.0)
            yield customer("New question two?", 12.0, 13.0)  # coalesces one; K1 kept
            await settle()
            assert [j.keep for j in core._pending] == [True, False]
            pipe.gate.set()

        return pipe, [e async for e in core.run(feed())]

    pipe, events = asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    assert pipe.utterances == [question, "first unrelated held bit", "New question two?"]
    assert [c.utterance for c in cards(events)].count(question) == 1


def test_cap_does_not_touch_chain_superseding_within_open_turn():
    """An ordinary queued fragment superseded by its own continuation is not counted as a kept
    drop, and an existing kept job ahead stays."""

    async def steps(core, ft):
        yield customer("held fragment about streaming", 3.0, 4.0)
        yield rep("Let me check on that.", 4.1, 4.5)  # kept K
        yield customer("So the files are short.", 8.0, 9.0)  # ordinary job J1
        yield customer("Is that gonna lead to latency?", 9.5, 10.0)  # supersedes J1

    pipe, _, _ = _gated(steps, card_if=lambda u: u.endswith("?"))
    assert pipe.utterances == [
        "Hi there.", "held fragment about streaming",
        "So the files are short. Is that gonna lead to latency?",
    ]


# ---------- logs never carry fragment text ----------

def test_kept_drop_logs_carry_no_text_at_any_level(caplog):
    async def steps(core, ft):
        yield customer(f"first {SECRET}", 3.0, 4.0)
        yield rep("Let me check on that.", 4.1, 4.5)
        yield customer(f"second {SECRET}", 8.0, 9.0)
        yield rep("One moment please.", 9.1, 9.5)
        ft.advance(DEFAULT_MAX_KEPT_AGE_S + 1)
        yield customer(f"third {SECRET}", 13.0, 14.0)
        yield rep("Got it, checking.", 14.1, 14.5)
        yield customer("Final question?", 20.0, 21.0)

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        _gated(steps)
    drops = [r for r in caplog.records if "dropped kept" in r.getMessage()]
    assert {r.getMessage() for r in drops} >= {
        "dropped kept fragment: reason=newer_kept", "dropped kept fragment: reason=too_old",
    }
    for record in drops:
        assert not record.args
        for word in ("ZetaCorp", "thousand", "first", "second", "third"):
            assert word not in record.getMessage()


def test_hold_expiry_failure_warning_has_type_only(caplog, monkeypatch):
    ft = FakeTime()
    core = make_core(RecordingPipe(), ft)

    def broken() -> str:
        raise RuntimeError(SECRET)

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        run(core, [
            customer(f"held {SECRET}", 0.0, 3.0),
            Check(lambda: monkeypatch.setattr(core, "conversation", broken)),
            Advance(1.1),
            Check(lambda: monkeypatch.undo()),
        ], ft)
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert warnings and all("ZetaCorp" not in w for w in warnings)


# ---------- hold-expiry failure deeper in _submit (the cap) ----------

def test_cap_failure_on_expiry_loses_neither_kept_job_nor_held_fragment(monkeypatch):
    """A failure inside the cap leaves the queue and the held turn untouched; the next rep
    turn flushes the fragment and both run."""
    state: list[tuple] = []

    async def steps(core, ft):
        yield customer("held fragment about streaming", 3.0, 4.0)
        yield rep("Let me check on that.", 4.1, 4.5)  # kept K
        real_cap = core._cap_kept

        def broken(kept):
            monkeypatch.setattr(core, "_cap_kept", real_cap)
            raise RuntimeError("boom")

        monkeypatch.setattr(core, "_cap_kept", broken)
        yield customer("second fragment about batch", 8.0, 9.0)  # held
        ft.advance(1.1)  # expiry: _submit fails inside the cap
        yield None
        state.append((
            [j.utterance for j in core._pending],
            core._turn is not None and core._turn.held,
            core._seq,
        ))
        yield rep("One moment please.", 9.5, 10.0)  # flushes the held fragment (keep)

    pipe, _, _ = _gated(steps)
    pending, held, seq = state[0]
    assert pending == ["held fragment about streaming"]
    assert held is True
    assert seq == 2  # "Hi there." and K only: the failed submit consumed no seq
    assert pipe.utterances == [
        "Hi there.", "held fragment about streaming", "second fragment about batch",
    ]


# ---------- backchannel false positives ----------

@pytest.mark.parametrize("text", [
    "of course not", "Of course not.", "no, batch only", "No, batch only.", "thanks, and?",
    "Thanks, and", "Thanks, but", "Of course, but", "Makes sense, but", "Sure, but not batch",
    "Yes, batch only.", "Yeah, no.", "Right, no.", "Okay so", "Sure, no.", "No worries?",
    "Not really.", "Yes and no.", "Sounds good, but", "Of course, of course.",
    "That makes no sense.", "Thanks. Next question?", "Mm-hm, streaming only.", "Nope.",
])
def test_substantive_short_rep_answers_are_not_backchannels(text):
    assert not is_backchannel(text)


@pytest.mark.parametrize("answer", [
    "Of course not.", "No, batch only.", "Thanks, and?", "Yeah, no.", "Sure, but not batch.",
])
def test_substantive_short_rep_answer_breaks_customer_merge(answer):
    ft = FakeTime()
    pipe = RecordingPipe(card_if=lambda u: True)
    run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        rep(answer, 3.1, 3.3),
        customer(FRAG_2, 3.6, 4.4),
    ], ft)
    assert pipe.utterances == [FRAG_1, FRAG_2]
    assert f"[Deepgram - Rep] {answer}" in pipe.calls[1][0]


@pytest.mark.parametrize("ack", ["Thanks.", "Of course.", "That makes sense.", "Uh huh."])
def test_new_phrase_backchannels_keep_merge_and_stay_in_context(ack):
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        rep(ack, 3.1, 3.3),
        customer(FRAG_2, 3.6, 4.4),
    ], ft)
    assert pipe.utterances == [f"{FRAG_1} {FRAG_2}"]
    assert pipe.calls[0][0] == f"[Deepgram - Rep] {ack}\n[Customer] {FRAG_1} {FRAG_2}"


def test_backchannel_with_no_open_turn_is_an_ordinary_rep_line():
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        rep("Thanks.", 0.0, 0.3),
        customer("Does it support batch?", 1.0, 2.0),
    ], ft)
    assert pipe.calls[0][0] == "[Deepgram - Rep] Thanks.\n[Customer] Does it support batch?"
