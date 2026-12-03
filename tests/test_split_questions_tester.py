"""T42 split questions: tester's adversarial cases (no network, fake clock and sleep)."""

import asyncio
import json

import pytest

from live_answer_assist import cli
from live_answer_assist.engine.core import DEFAULT_HOLD_S, Core
from live_answer_assist.events import CardEvent, DebugEvent, TranscriptEvent
from tests.conftest import CLI_DIAR
from tests.fakes import FakeLlm, critic_json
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
    interim,
    make_core,
    rep,
    run,
    settle,
)


def rep_segment(text: str, start: float = 0.0, end: float = 0.0) -> TranscriptEvent:
    """What the STT adapter emits mid-turn: a finalized segment, no utterance end."""
    return TranscriptEvent(speaker="rep", text=text, is_final=True, start=start, end=end)


def customer_segment(text: str, start: float = 0.0, end: float = 0.0) -> TranscriptEvent:
    return TranscriptEvent(speaker="customer", text=text, is_final=True, start=start, end=end)


# ---------- punctuated questions are never delayed ----------

@pytest.mark.parametrize("question", [
    "Does Nova-3 support diarization?", "Send me the docs.", 'Is it "fast?"', "Wow!",
])
def test_punctuated_question_sent_immediately_after_rep_turn(question):
    ft = FakeTime()
    pipe = RecordingPipe(time=ft)
    run(make_core(pipe, ft), [
        rep("Hi, thanks for joining.", 0.0, 1.0),
        customer(question, 1.5, 3.0),
        Check(lambda: None),
    ], ft)
    assert pipe.utterances == [question]
    assert pipe.called_at == [100.0]
    assert ft.sleeps == []


def test_punctuated_continuation_of_held_fragment_does_not_wait_for_hold():
    ft = FakeTime()
    pipe = RecordingPipe(time=ft)
    run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        Advance(0.3),
        customer(FRAG_2, 3.4, 4.0),
        Check(lambda: None),
    ], ft)
    assert pipe.utterances == [MERGED]
    assert pipe.called_at == [pytest.approx(100.3)]  # at the continuation, not hold expiry


# ---------- rep events ----------

def test_rep_final_segment_without_utterance_end_breaks_merge():
    """The STT adapter emits is_final segments before the utterance end; one substantive
    segment is enough (T42b: a short acknowledgement like "Sure," no longer breaks it)."""
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        rep_segment("Sure, that depends on", 3.1, 3.3),
        customer(FRAG_2, 3.6, 4.4),
    ], ft)
    assert pipe.utterances == [FRAG_1, FRAG_2]


def test_rep_backchannel_final_segment_does_not_break_merge():
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        rep_segment("Sure,", 3.1, 3.3),
        customer(FRAG_2, 3.6, 4.4),
    ], ft)
    assert pipe.utterances == [MERGED]


def test_rep_empty_final_does_not_break_merge():
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        TranscriptEvent(speaker="rep", text="  ", is_final=True, utterance_end=True),
        customer(FRAG_2, 3.6, 4.4),
    ], ft)
    assert pipe.utterances == [MERGED]


def test_rep_interim_does_not_extend_the_hold():
    ft = FakeTime()
    pipe = RecordingPipe()

    def not_yet():
        assert pipe.calls == []

    def sent():
        assert pipe.utterances == [FRAG_1]

    run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        Advance(0.6),
        TranscriptEvent(speaker="rep", text="mm-hm", start=3.1, end=3.3),
        Check(not_yet),
        Advance(0.5),  # 1.1 s after the fragment: expired despite the rep interim
        Check(sent),
    ], ft)
    assert pipe.utterances == [FRAG_1]


def test_customer_final_segment_extends_the_hold():
    ft = FakeTime()
    pipe = RecordingPipe()

    def not_yet():
        assert pipe.calls == []

    run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        Advance(0.7),
        customer_segment("lead to", 3.6, 4.0),
        Advance(0.7),  # 1.4 s after the fragment, 0.7 s after the segment
        Check(not_yet),
        customer(FRAG_2, 3.6, 4.4),
    ], ft)
    assert pipe.utterances == [MERGED]


def test_empty_customer_interim_does_not_extend_the_hold():
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        Advance(0.6),
        interim("", 3.1, 3.2),
        Advance(0.5),
        Check(lambda: None),
    ], ft)
    assert pipe.utterances == [FRAG_1]


# ---------- timestamps ----------

def test_out_of_order_timestamps_merge():
    """A continuation whose start is before the previous end (negative gap) still merges."""
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [customer(FRAG_1, 0.0, 3.0), customer(FRAG_2, 2.5, 3.5)], ft)
    assert pipe.utterances == [MERGED]


@pytest.mark.parametrize("first, second", [
    ((0.0, 3.0), (0.0, 0.0)),  # continuation without times
    ((0.0, 0.0), (5.0, 6.0)),  # first fragment without times
])
def test_missing_times_on_one_side_fall_back_to_arrival(first, second):
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        customer(FRAG_1, *first),
        Advance(0.5),
        customer(FRAG_2, *second),
    ], ft)
    assert pipe.utterances == [MERGED]

    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        customer(FRAG_1, *first),
        Advance(2.5),
        customer(FRAG_2, *second),
    ], ft)
    assert pipe.utterances == [FRAG_1, FRAG_2]


def test_gap_exactly_at_limit_merges():
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        customer(FRAG_1, 0.0, 3.0),
        Advance(1.1),
        customer(FRAG_2, 5.0, 5.5),  # gap 2.0 s == merge_gap_s
    ], ft)
    assert pipe.utterances == [FRAG_1, MERGED]


# ---------- no duplicate cards ----------

def test_card_then_held_continuation_then_question_sends_only_new_parts():
    ft = FakeTime()
    pipe = RecordingPipe()
    events = run(make_core(pipe, ft), [
        customer("Does Nova-3 support diarization?", 0.0, 2.0),
        Advance(0.3),
        customer("and what about", 2.4, 3.0),
        Advance(0.3),
        customer("streaming?", 3.3, 3.8),
    ], ft)
    assert pipe.utterances == ["Does Nova-3 support diarization?", "and what about streaming?"]
    shown = cards(events)
    assert [c.utterance for c in shown] == pipe.utterances
    assert sum("diarization" in c.utterance for c in shown) == 1


def test_card_then_held_continuation_expiring_sends_only_continuation():
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [
        customer("Does Nova-3 support diarization?", 0.0, 2.0),
        Advance(0.3),
        customer("and what about", 2.4, 3.0),
        Advance(1.1),
        Check(lambda: None),
    ], ft)
    assert pipe.utterances == ["Does Nova-3 support diarization?", "and what about"]


def test_two_carded_parts_then_continuation_sends_only_the_last_part():
    ft = FakeTime()
    pipe = RecordingPipe(card_if=lambda u: True)
    run(make_core(pipe, ft), [
        customer("Does Nova-3 do diarization?", 0.0, 1.0),
        customer("Is HIPAA covered?", 1.5, 2.5),
        customer("What about SOC 2?", 3.0, 4.0),
    ], ft)
    assert pipe.utterances == [
        "Does Nova-3 do diarization?", "Is HIPAA covered?", "What about SOC 2?"]


def test_debug_event_after_card_has_only_the_continuation():
    ft = FakeTime()
    pipe = RecordingPipe(card_if=lambda u: u.startswith("Does"))
    events = run(make_core(pipe, ft, debug=True), [
        customer("Does Nova-3 support diarization?", 0.0, 2.0),
        customer("And for streaming?", 2.5, 3.0),
    ], ft)
    debug = [e for e in events if isinstance(e, DebugEvent)]
    assert [d.utterance for d in debug] == [
        "Does Nova-3 support diarization?", "And for streaming?"]


# ---------- hold timer reuse ----------

def test_timer_from_closed_turn_does_not_expire_the_next_held_turn_early():
    ft = FakeTime()
    pipe = RecordingPipe(time=ft)

    def only_first():
        assert pipe.utterances == ["So the files are"]

    run(make_core(pipe, ft), [
        customer("So the files are", 0.0, 1.0),  # held, deadline 101.0
        Advance(0.4),
        rep("Go on.", 1.2, 1.5),  # sends the held fragment now
        Advance(0.2),
        customer("and is that slow", 2.0, 3.0),  # held, deadline 101.6
        Advance(0.5),  # 101.1: past the first deadline, not the second
        Check(only_first),
        Advance(0.6),
        Check(lambda: None),
    ], ft)
    assert pipe.utterances == ["So the files are", "and is that slow"]
    assert pipe.called_at == [pytest.approx(100.4), pytest.approx(101.7)]


def test_hold_latency_counts_from_fragment_end():
    ft = FakeTime()
    pipe = RecordingPipe(time=ft, card_if=lambda u: True)
    events = run(make_core(pipe, ft), [
        customer("send me the diarization docs", 0.0, 2.0),
        Advance(1.2),
        Check(lambda: None),
    ], ft)
    assert cards(events)[0].latency_ms == pytest.approx(1200.0)


# ---------- shutdown, cancellation, errors ----------

def test_consumer_closing_while_held_cleans_up_without_leaking_tasks():
    async def scenario():
        ft = FakeTime()
        pipe = RecordingPipe()
        core = make_core(pipe, ft)
        gate = asyncio.Event()

        async def feed():
            yield customer("Does Nova-3 support diarization?", 0.0, 2.0)
            yield customer(FRAG_1, 3.0, 5.0)  # held
            await gate.wait()  # input stays open

        gen = core.run(feed())
        first = await gen.__anext__()
        await settle()
        assert core._turn is not None and core._turn.held
        await gen.aclose()
        await settle()
        others = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        return first, others, pipe

    first, others, pipe = asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    assert isinstance(first, CardEvent)
    assert others == []
    assert pipe.utterances == ["Does Nova-3 support diarization?"]


def test_input_error_while_held_still_processes_fragment_and_raises():
    ft = FakeTime()
    pipe = RecordingPipe(card_if=lambda u: True)

    async def feed():
        yield customer(FRAG_1, 0.0, 3.0)
        await settle()
        raise RuntimeError("stt died")

    async def scenario():
        return [e async for e in make_core(pipe, ft).run(feed())]

    with pytest.raises(RuntimeError, match="stt died"):
        asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    assert pipe.utterances == [FRAG_1]  # the held fragment was not lost


def test_held_fragment_sent_once_when_hold_expiry_and_end_of_input_coincide():
    ft = FakeTime()
    pipe = RecordingPipe()
    run(make_core(pipe, ft), [customer(FRAG_1, 0.0, 3.0), Advance(DEFAULT_HOLD_S)], ft)
    assert pipe.utterances == [FRAG_1]


def test_second_run_does_not_merge_with_first_runs_turn():
    ft = FakeTime()
    pipe = RecordingPipe()
    core = make_core(pipe, ft)
    run(core, [customer(FRAG_1, 0.0, 3.0)], ft)
    run(core, [customer(FRAG_2, 3.5, 4.0)], ft)
    assert pipe.utterances == [FRAG_1, FRAG_2]


def test_continuation_while_first_fragment_in_flight_and_held_part_after():
    """In flight + a held continuation: the held part waits, then goes with the merged text."""
    async def scenario():
        ft = FakeTime()
        pipe = GatedPipe(card_if=lambda u: False, gate=asyncio.Event(),
                         started=asyncio.Event())
        core = make_core(pipe, ft)

        async def feed():
            yield customer("Okay so the files are short.", 0.0, 2.0)
            await pipe.started.wait()
            yield customer("is that gonna", 2.5, 3.0)  # held
            await settle()
            pipe.gate.set()
            await settle()
            assert pipe.utterances == ["Okay so the files are short."]
            yield customer("lead to latency?", 3.5, 4.0)

        events = [e async for e in core.run(feed())]
        return pipe, events

    pipe, _ = asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    assert pipe.utterances == [
        "Okay so the files are short.",
        "Okay so the files are short. is that gonna lead to latency?",
    ]


# ---------- cli replay path with fakes ----------

def _latest(user: str) -> str:
    return user.split("# Latest customer utterance\n", 1)[1].split("\n", 1)[0]


def _split_llm(writer_seen: list[str], critic: str) -> FakeLlm:
    card = (f"QUESTION: Will a million short files add latency?\n"
            f"SAY THIS: Files run in parallel.\nDETAILS:\nLINKS:\n"
            f"- Speaker Diarization — {CLI_DIAR}\nCONFIDENCE: High — none")

    def handler(call):
        if "# Card to review" in call.user:
            return critic
        latest = _latest(call.user)
        writer_seen.append(latest)
        return card if latest == MERGED else "NO_CARD"

    return FakeLlm(handler=handler)


SPLIT_EVENTS = [
    TranscriptEvent(speaker="customer", text="If I were to", start=0.0, end=1.0),
    TranscriptEvent(speaker="customer", text=FRAG_1, is_final=True, utterance_end=True,
                    start=0.0, end=3.0),
    TranscriptEvent(speaker="customer", text=FRAG_2, is_final=True, utterance_end=True,
                    start=3.6, end=4.4),
]


def test_cli_replay_merges_split_question_into_one_card(cli_replay, monkeypatch, capsys):
    seen: list[str] = []
    monkeypatch.setattr(cli, "AnthropicLlm",
                        lambda api_key, **kw: _split_llm(seen, critic_json()))
    cli_replay["stt"].events = list(SPLIT_EVENTS)
    assert cli.main(cli_replay["argv"]()) == 0
    out = capsys.readouterr().out
    assert seen == [MERGED]
    assert out.count("ANSWER:") == 1


def test_cli_replay_redirect_log_records_merged_utterance(cli_replay, monkeypatch, capsys):
    seen: list[str] = []
    monkeypatch.setattr(cli, "AnthropicLlm", lambda api_key, **kw: _split_llm(
        seen, critic_json(score=5, passes=False)))
    cli_replay["stt"].events = list(SPLIT_EVENTS)
    assert cli.main(cli_replay["argv"]("--debug")) == 0
    out = capsys.readouterr().out
    assert seen == [MERGED]
    assert out.count("No approved answer") >= 1
    files = sorted(cli.REDIRECTS_DIR.glob("*.jsonl"))
    records = [json.loads(line) for f in files for line in f.read_text().splitlines()]
    assert len(records) == 1
    # the writer only drafts for the merged utterance, so this record comes from it
    assert records[0]["question"] == "Will a million short files add latency?"
    assert records[0]["reason"] == "critic_rejected"


def test_harness_core_uses_cli_options(monkeypatch):
    """The scorecard builds its Core with exactly the app's split settings."""
    seen: dict = {}
    real = Core.__init__

    def spy(self, *args, **kw):
        seen.update(kw)
        real(self, *args, **kw)

    monkeypatch.setattr(Core, "__init__", spy)
    from live_answer_assist.eval import scorecard as sc
    from live_answer_assist.engine.docs_index import Chunk, DocsIndex

    pipe = RecordingPipe()
    harness = sc.Harness.__new__(sc.Harness)
    harness.args = type("A", (), {"notes_dir": None})()
    harness._index = DocsIndex([Chunk(url=CLI_DIAR, title="d", text="diarization")])
    harness._llm = FakeLlm()
    harness.timeout_s = 5.0
    harness.pipeline = lambda llm, retriever: pipe
    asyncio.run(harness.ask("so is that gonna..."))
    assert {k: seen[k] for k in ("hold_s", "merge_gap_s")} == cli.core_options()
    assert pipe.utterances == ["so is that gonna..."]


# ---------- fixtures with the app's settings vs the default-Core goldens ----------

@pytest.mark.parametrize("name", ["sample_1", "sample_2", "sample_3"])
def test_core_goldens_with_app_split_settings(name, monkeypatch):
    """Goldens are recorded with the default Core (split off). With the app's settings only
    sample_2 differs: its two back-to-back customer lines merge into one utterance; the card
    (question, say, links, guards) and the single writer call are unchanged."""
    import functools

    import tests.test_core_golden as golden

    monkeypatch.setattr(golden, "Core", functools.partial(Core, **cli.core_options()))
    actual = golden._run(name)
    expected = json.loads((golden.GOLDEN / f"{name}.json").read_text(encoding="utf-8"))
    if name == "sample_2":
        lines = [l.split("] ", 1)[1] for l in
                 (golden.FIXTURES / "sample_2.txt").read_text().strip().splitlines()
                 if l.startswith("[Customer")]
        expected["cards"][0]["utterance"] = " ".join(lines)
    assert actual == expected
