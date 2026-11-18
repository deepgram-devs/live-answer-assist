"""T43a retry tester: adversarial checks of `_Turn.in_window` (the open customer turn's own
line is never retired into the earlier block, and `_drop_turn_line` never deletes another
line) and of the scorecard's position-based context skip (`_Recording.armed`,
`_settle_context`). No network, fake LLM, fake clock for the core tests."""

from __future__ import annotations

import asyncio
import random

import pytest

from dg_link_helper.engine.core import LABELS, Core, is_backchannel
from dg_link_helper.eval import scorecard as sc
from tests.test_split_questions import (
    Advance,
    Check,
    FakeTime,
    RecordingPipe,
    customer,
    make_core,
    rep,
    run,
)
from tests.test_t43a import _harness, short_hold  # noqa: F401 (fixture)

CUST = LABELS["customer"]
REP = LABELS["rep"]
BCS = ["Mm-hm.", "Okay.", "Yeah.", "Right.", "Sure.", "Got it."]


def _own_line_ok(core: Core) -> None:
    """Invariant: an open turn whose line is in the window has it exactly at
    len - 1 - after, and that line is the turn's joined text (so `_drop_turn_line`
    deletes the right line). The earlier block never holds the open turn's text."""
    turn = core._turn
    if turn is None:
        return
    joined = " ".join(turn.fragments)
    if turn.in_window:
        index = len(core._turns) - 1 - turn.after
        assert index >= 0
        line = core._turns[index]
        assert line.startswith(f"{CUST} ")
        assert joined.endswith(line[len(CUST) + 1:])  # may be cut by the char budget
        for later in list(core._turns)[index + 1:]:
            assert later.startswith(f"{REP} ")  # only rep backchannels follow it
    for kept in core.earlier():
        for fragment in turn.fragments:
            assert " ".join(fragment.split()) not in kept


def _count(core: Core, needle: str) -> int:
    return core.conversation().count(needle)


# ---------- in_window: held turn pushed out by many backchannels ----------

def test_long_run_of_backchannels_while_held_then_merge():
    pipe = RecordingPipe(card_if=lambda u: True)
    ft = FakeTime()
    core = make_core(pipe, ft, max_turns=4)
    steps = [customer("We run Nova-3 in our own cluster.", 0.0, 1.0), Advance(5.0),
             rep("Great, noted that down for later.", 6.0, 7.0), Advance(5.0),
             customer("so for the call center part", 20.0, 21.0)]  # held
    t = 21.0
    for n in range(12):  # many rep backchannels inside the merge gap: the turn stays open
        steps += [rep(BCS[n % len(BCS)], t + 0.05, t + 0.1), Check(lambda: _own_line_ok(core))]
        t += 0.1
    steps.append(customer("does it support diarization?", t + 0.2, t + 1.0))
    steps.append(Check(lambda: _own_line_ok(core)))
    run(core, steps, ft)
    merged = "so for the call center part does it support diarization?"
    assert pipe.utterances[-1] == merged
    window = list(core._turns)
    assert window[-1] == f"{CUST} {merged}"
    assert len(window) == 4 and all(line.startswith(f"{REP} ") for line in window[:-1])
    # the held fragment is in neither the earlier block nor twice in the recent turns
    assert core.earlier() == ["We run Nova-3 in our own cluster."]
    assert _count(core, "so for the call center part") == 1


def test_merge_with_own_line_still_in_window_deletes_only_it():
    pipe = RecordingPipe(card_if=lambda u: True)
    ft = FakeTime()
    core = make_core(pipe, ft, max_turns=8)
    run(core, [customer("We run Nova-3 on prem.", 0.0, 1.0), Advance(5.0),
               rep("Got it, thanks for that.", 6.0, 7.0), Advance(5.0),
               customer("and for streaming", 20.0, 21.0),
               rep("Mm-hm.", 21.1, 21.2), rep("Okay.", 21.3, 21.4),
               Check(lambda: _own_line_ok(core)),
               customer("what is the latency?", 21.5, 22.0)], ft)
    assert list(core._turns) == [
        f"{CUST} We run Nova-3 on prem.", f"{REP} Got it, thanks for that.",
        f"{REP} Mm-hm.", f"{REP} Okay.", f"{CUST} and for streaming what is the latency?"]
    assert core.earlier() == []


def test_older_lines_popped_while_own_line_stays_then_merge():
    """Pops at the front while the turn's line is not the oldest: the line deleted on merge is
    still the turn's own, and the popped customer statement is retired once."""
    pipe = RecordingPipe(card_if=lambda u: True)
    ft = FakeTime()
    core = make_core(pipe, ft, max_turns=3)
    run(core, [customer("We self-host the hum model.", 0.0, 1.0), Advance(5.0),
               rep("Nice, thanks for sharing that.", 6.0, 7.0), Advance(5.0),
               customer("and our callers", 20.0, 21.0),  # held; window [A, R, F]
               rep("Mm-hm.", 21.1, 21.2),  # pops A (retired)
               Check(lambda: _own_line_ok(core)),
               rep("Okay.", 21.3, 21.4),  # pops R (rep, dropped)
               Check(lambda: _own_line_ok(core)),
               customer("speak Spanish, is that supported?", 21.5, 22.0)], ft)
    assert core.earlier() == ["We self-host the hum model."]
    assert list(core._turns) == [f"{REP} Mm-hm.", f"{REP} Okay.",
                                 f"{CUST} and our callers speak Spanish, is that supported?"]


def test_char_budget_pushes_out_own_line_then_merge():
    pipe = RecordingPipe(card_if=lambda u: True)
    ft = FakeTime()
    fragment = "so about the deployment we have " + "x" * 30
    core = make_core(pipe, ft, max_context_chars=len(CUST) + 1 + len(fragment) + 20)
    steps = [customer(fragment, 0.0, 1.0)]
    for n in range(4):
        steps += [rep(BCS[n], 1.0 + n * 0.1, 1.05 + n * 0.1), Check(lambda: _own_line_ok(core))]
    steps.append(customer("is it supported?", 1.6, 2.0))
    run(core, steps, ft)
    assert pipe.utterances[-1] == f"{fragment} is it supported?"
    assert core.earlier() == []
    assert _count(core, "so about the deployment") <= 1  # once (or cut), never twice
    assert core._turns[-1].endswith("is it supported?")


def test_three_fragments_each_pushed_out_merge_once():
    pipe = RecordingPipe(card_if=lambda u: True)
    ft = FakeTime()
    core = make_core(pipe, ft, max_turns=2)
    steps, t = [], 0.0
    for fragment in ["so we have", "about ten thousand callers", "a day in Spanish"]:
        steps.append(customer(fragment, t, t + 0.5))
        t += 0.5
        for bc in ["Mm-hm.", "Okay.", "Yeah."]:  # 3 > max_turns: the line leaves the window
            steps += [rep(bc, t + 0.01, t + 0.05), Check(lambda: _own_line_ok(core))]
            t += 0.05
    steps.append(customer("can you handle that?", t + 0.1, t + 0.5))
    run(core, steps, ft)
    merged = "so we have about ten thousand callers a day in Spanish can you handle that?"
    assert pipe.utterances[-1] == merged
    assert core.earlier() == []
    assert list(core._turns) == [f"{REP} Yeah.", f"{CUST} {merged}"]
    for fragment in ["so we have", "ten thousand", "in Spanish"]:
        assert _count(core, fragment) == 1


def test_merged_line_retires_once_after_the_turn_closes():
    """After a merge re-added the line, a closed turn's line retires normally (once)."""
    pipe = RecordingPipe(card_if=lambda u: True)
    ft = FakeTime()
    core = make_core(pipe, ft, max_turns=2)
    steps = [customer("we run Nova-3 on prem", 0.0, 1.0),
             rep("Mm-hm.", 1.1, 1.2), rep("Okay.", 1.3, 1.4), rep("Yeah.", 1.5, 1.6),
             customer("for our call center.", 1.8, 2.5), Advance(5.0),
             customer("Separate topic, how do I rotate keys?", 30.0, 31.0), Advance(5.0),
             rep("Let me find the page on key rotation.", 40.0, 41.0), Advance(5.0),
             rep("Here it is in the docs.", 45.0, 46.0)]
    run(core, steps, ft)
    merged = "we run Nova-3 on prem for our call center."
    assert core.earlier() == [merged, "Separate topic, how do I rotate keys?"]
    assert core.conversation().count("Nova-3 on prem") == 1


@pytest.mark.xfail(strict=True, reason=(
    "T43a gap: an open (already sent, not held) customer turn whose own line is pushed out of "
    "the window by rep backchannels gets in_window=False and is never retired; when the turn "
    "then closes without a merge its statement is in neither the earlier block nor the "
    "window. Needs >= max_turns (default 12) rep backchannels before the next customer turn."))
def test_open_turn_pushed_out_then_closed_without_merge_is_not_lost():
    pipe = RecordingPipe(card_if=lambda u: True)
    ft = FakeTime()
    core = make_core(pipe, ft, max_turns=3)
    steps = [customer("We self-host the hum model for Esperanto audio.", 0.0, 1.0)]
    for n in range(4):
        steps.append(rep(BCS[n], 1.1 + n * 0.1, 1.15 + n * 0.1))
    steps += [Advance(5.0), customer("Does it support diarization?", 30.0, 31.0)]
    run(core, steps, ft)
    assert "We self-host the hum model for Esperanto audio." in core.conversation()


@pytest.mark.parametrize("seed", range(40))
def test_random_calls_keep_own_line_and_earlier_invariants(seed: int):
    """Random calls (customer fragments with and without punctuation, small and large gaps,
    rep backchannels and real rep turns, small windows): after every step the open turn's
    line is where `_drop_turn_line` expects it, the earlier block never holds the open turn's
    text, holds no rep line or backchannel, and stays bounded."""
    rng = random.Random(seed)
    pipe = RecordingPipe(card_if=lambda u: rng.random() < 0.3)
    ft = FakeTime()
    core = make_core(pipe, ft, max_turns=rng.choice([2, 3, 4, 6]),
                     max_context_chars=rng.choice([120, 300, 4000]),
                     max_earlier_chars=rng.choice([0, 200, 1500]))
    steps, t = [], 0.0
    for n in range(60):
        kind = rng.random()
        if kind < 0.45:
            punct = rng.choice(["", ".", "?"])
            text = f"CUST{n} " + " ".join(rng.choice(["we", "run", "model", "on", "prem",
                                                      "calls", "spanish"])
                                          for _ in range(rng.randint(1, 8))) + punct
            gap = rng.choice([0.1, 0.5, 1.5, 3.0, 10.0])
            steps.append(customer(text, t + gap, t + gap + 0.5))
            t += gap + 0.5
        elif kind < 0.8:
            steps.append(rep(rng.choice(BCS), t + 0.05, t + 0.1))
            t += 0.1
        else:
            steps.append(rep(f"REP{n} here is a longer answer about that.", t + 0.2, t + 1.0))
            t += 1.0
        if rng.random() < 0.2:
            steps.append(Advance(rng.choice([0.5, 2.0, 6.0])))

        def check() -> None:
            _own_line_ok(core)
            earlier = core.earlier()
            assert sum(len(x) for x in earlier) <= core.max_earlier_chars
            for x in earlier:
                assert "REP" not in x and not is_backchannel(x)
            # no window line appears twice among the customer lines
            cust = [line for line in core._turns if line.startswith(f"{CUST} ")]
            assert len(cust) == len(set(cust))
        steps.append(Check(check))
    run(core, steps, ft)


# ---------- scorecard: armed / position-based context skip ----------

def test_held_context_fragments_split_by_backchannels_never_reach_pipeline(short_hold):
    pipe = RecordingPipe(card_if=lambda u: True)
    context = [{"speaker": "customer", "text": "so we run the hum model"},
               {"speaker": "rep", "text": "Mm-hm."},
               {"speaker": "customer", "text": "on our own servers"},
               {"speaker": "rep", "text": "Okay."},
               {"speaker": "customer", "text": "for Esperanto audio"}]
    capture = asyncio.run(_harness(pipe).ask("Does it support diarization?", context=context))
    assert capture.error == ""
    assert pipe.utterances == ["Does it support diarization?"]
    conversation = pipe.calls[0][0]
    for text in ["so we run the hum model", "on our own servers", "for Esperanto audio"]:
        assert conversation.count(text) == 1


def test_context_ending_on_rep_backchannel_with_held_fragment(short_hold):
    pipe = RecordingPipe(card_if=lambda u: True)
    context = [{"speaker": "customer", "text": "we stream from a call center"},
               {"speaker": "rep", "text": "Mm-hm."}]
    asyncio.run(_harness(pipe).ask("What latency should we expect?", context=context))
    assert pipe.utterances == ["What latency should we expect?"]


def test_unpunctuated_question_after_context_runs_exactly_once(short_hold):
    pipe = RecordingPipe(card_if=lambda u: True)
    context = [{"speaker": "customer", "text": "We run Nova-3."},
               {"speaker": "rep", "text": "Great."}]
    capture = asyncio.run(_harness(pipe).ask("does it support diarization", context=context))
    assert pipe.utterances == ["does it support diarization"]
    assert capture.card is not None


def test_question_equal_to_last_context_turn_runs_once(short_hold):
    pipe = RecordingPipe(card_if=lambda u: True)
    question = "Does it support diarization?"
    context = [{"speaker": "rep", "text": "Any questions?"},
               {"speaker": "customer", "text": question}]
    asyncio.run(_harness(pipe).ask(question, context=context))
    assert pipe.utterances == [question]


def test_long_context_beyond_window_question_once_with_earlier_block(short_hold):
    pipe = RecordingPipe(card_if=lambda u: True)
    context = []
    for n in range(20):
        context.append({"speaker": "customer", "text": f"Statement {n} about our setup."})
        context.append({"speaker": "rep", "text": f"Rep reply number {n}."})
    asyncio.run(_harness(pipe).ask("Can it mask swear words?", context=context))
    assert pipe.utterances == ["Can it mask swear words?"]
    assert "said earlier" in pipe.calls[0][0]


def test_context_card_never_becomes_the_capture(short_hold):
    """Only the question's result is captured, even if the pipeline would card a context
    line (it never runs for one)."""
    pipe = RecordingPipe(card_if=lambda u: "context" in u)
    context = [{"speaker": "customer", "text": "A context question?"}]
    capture = asyncio.run(_harness(pipe).ask("The real question?", context=context))
    assert pipe.utterances == ["The real question?"]
    assert capture.card is None


@pytest.mark.xfail(strict=True, reason=(
    "T43a robustness: the context skip depends on timing, not position. _settle_context waits "
    "hold_s + 0.1 s of wall time; if a held context fragment is not flushed by then (slow event "
    "loop, e.g. high --concurrency), the question's arrival flushes it as a kept job after "
    "`armed` is set and the context fragment runs the real pipeline (extra LLM call, and its "
    "card can become the capture)."))
def test_late_hold_timer_still_skips_context(short_hold, monkeypatch):
    monkeypatch.setattr(sc, "CONTEXT_SETTLE_MARGIN_S", -0.049)  # simulate a late hold timer
    pipe = RecordingPipe(card_if=lambda u: True)
    context = [{"speaker": "customer", "text": "we run the hum model on prem"}]
    asyncio.run(_harness(pipe).ask("Does it support diarization?", context=context))
    assert pipe.utterances == ["Does it support diarization?"]
