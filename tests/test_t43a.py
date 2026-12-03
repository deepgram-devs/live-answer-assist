"""T43a conversation context: what the customer said earlier in the call reaches the writer
(bounded, no extra LLM call, outside the cached prompt prefix); live addenda; the committed
multiturn eval set and its scorecard wiring; `_close_turn` keeps a held fragment when sending
fails. No network: fake LLMs, fake clock."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import pytest

from live_answer_assist import cli
from live_answer_assist.engine.answer import (
    WARMUP_CRITIC_USER,
    WARMUP_WRITER_USER,
    CardPipeline,
    Prompts,
)
from live_answer_assist.engine.core import (
    DEFAULT_MAX_EARLIER_CHARS,
    EARLIER_HEADER,
    EARLIER_LINE_CHARS,
    Core,
)
from live_answer_assist.engine.docs_index import Chunk, DocsIndex, retrieval_context
from live_answer_assist.engine.guards import check_card
from live_answer_assist.engine.search import CallSearch
from live_answer_assist.engine.sources import Allowlist, load_sources
from live_answer_assist.eval import scorecard as sc
from live_answer_assist.eval import sets as es
from live_answer_assist.events import CardEvent
from tests.fakes import FakeLlm, LlmCall, critic_json
from tests.test_scorecard import (  # noqa: F401 (frozen is a fixture)
    ALLOWLIST,
    DIAR,
    PROFANITY,
    _committed,
    _verdict,
    frozen,
)
from tests.test_split_questions import (
    Advance,
    FakeTime,
    RecordingPipe,
    customer,
    make_core,
    rep,
    run,
)

REPO = Path(__file__).resolve().parent.parent
PROMPTS = REPO / "prompts"
COMMITTED = REPO / "tests" / "eval"
INTERNAL_MARKERS = ("notion.so", "slack.com", "avoma.com", "collection://")
SETTING = "We self-host the hum model for Esperanto call-center audio."


def _conversation_after(turns: list[tuple[str, str]], **core_kw) -> Core:
    """A core that has seen `turns` ((speaker, text) finished utterances); no pipeline runs
    are awaited (merging off, so each customer line is its own turn)."""
    core = Core(RecordingPipe(card_if=lambda u: False), **core_kw)
    for speaker, text in turns:
        event = customer(text) if speaker == "customer" else rep(text)
        core._on_event(event)
    return core


# ---------- (1) earlier customer context in the conversation text ----------

def test_no_earlier_block_while_everything_fits_the_window():
    core = _conversation_after([("customer", SETTING), ("rep", "Okay."),
                                ("customer", "Does it support diarization?")])
    assert core.earlier() == []
    assert core.conversation() == (
        f"[Customer] {SETTING}\n[Deepgram - Rep] Okay.\n[Customer] Does it support diarization?")


def test_customer_lines_leaving_the_window_stay_as_earlier_context():
    turns = [("customer", SETTING), ("rep", "Okay, thanks.")]
    turns += [("rep", f"Rep line {n}.") for n in range(4)]
    turns.append(("customer", "Does it support diarization?"))
    core = _conversation_after(turns, max_turns=4)
    assert core.earlier() == [SETTING]
    text = core.conversation()
    assert text.startswith(f"{EARLIER_HEADER}\n- {SETTING}\n\n")
    recent = text.split("\n\n", 1)[1].splitlines()
    assert recent[-1] == "[Customer] Does it support diarization?"
    assert len(recent) == 4 and SETTING not in "\n".join(recent)
    # rep lines that leave the window are not kept
    assert "Okay, thanks." not in text


def test_char_budget_also_retires_lines_into_earlier_context():
    core = _conversation_after([("customer", SETTING), ("customer", "x" * 70)],
                               max_context_chars=90)
    assert core.earlier() == [SETTING]


def test_backchannels_and_rep_lines_are_not_kept():
    turns = [("customer", "Mm-hm."), ("rep", "We support many models."),
             ("customer", SETTING), ("rep", "Great."), ("rep", "Next."), ("rep", "And more.")]
    core = _conversation_after(turns, max_turns=2)
    assert core.earlier() == [SETTING]


def test_earlier_block_is_bounded_oldest_first():
    lines = [f"Statement number {n} about our setup, which is fairly long." for n in range(40)]
    turns = [("customer", line) for line in lines] + [("rep", "r1."), ("rep", "r2.")]
    core = _conversation_after(turns, max_turns=2)
    earlier = core.earlier()
    assert sum(len(t) for t in earlier) <= DEFAULT_MAX_EARLIER_CHARS
    assert earlier[-1] == lines[-1] and earlier == lines[-len(earlier):]  # newest kept, in order


def test_long_earlier_line_is_cut_and_zero_budget_disables():
    long_line = "Our setup: " + "very " * 200 + "long."
    core = _conversation_after([("customer", long_line), ("rep", "a."), ("rep", "b.")],
                               max_turns=2)
    (kept,) = core.earlier()
    assert len(kept) == EARLIER_LINE_CHARS and kept.endswith("...")
    off = _conversation_after([("customer", SETTING), ("rep", "a."), ("rep", "b.")],
                              max_turns=2, max_earlier_chars=0)
    assert off.earlier() == [] and EARLIER_HEADER not in off.conversation()


def test_max_earlier_chars_validation():
    with pytest.raises(ValueError):
        Core(RecordingPipe(), max_earlier_chars=-1)


def test_call_context_header_comes_first():
    from live_answer_assist.engine.core import CallContext

    core = _conversation_after([("customer", SETTING), ("rep", "a."), ("rep", "b.")],
                               max_turns=2, context=CallContext(customer_name="Acme"))
    text = core.conversation()
    assert text.index("# Call context") < text.index(EARLIER_HEADER) < text.index("[Deepgram")


def test_retrieval_context_ignores_the_earlier_block():
    core = _conversation_after([("customer", SETTING), ("rep", "a."), ("rep", "b.")],
                               max_turns=2)
    assert retrieval_context(core.conversation(), "q?", turns=5) == "a.\nb."


def test_pipeline_gets_earlier_context_when_the_question_arrives():
    pipe = RecordingPipe()
    ft = FakeTime()
    core = make_core(pipe, ft, max_turns=3)
    steps = [customer(SETTING, 0.0, 1.0), rep("Okay.", 5.0, 5.5), rep("Sure.", 6.0, 6.5),
             rep("Anything else?", 7.0, 7.5),
             customer("Does it support diarization?", 12.0, 13.0)]
    run(core, steps, ft)
    conversation, utterance = pipe.calls[-1]
    assert utterance == "Does it support diarization?"
    assert conversation.startswith(f"{EARLIER_HEADER}\n- {SETTING}")


def test_open_turn_line_leaving_the_window_is_not_kept_twice():
    """A held customer fragment pushed out of the window by rep backchannels is not copied
    into the earlier block: its text comes back merged in the recent turns."""
    pipe = RecordingPipe(card_if=lambda u: True)
    ft = FakeTime()
    core = make_core(pipe, ft, max_turns=2)
    run(core, [customer("so we self-host the hum model", 0.0, 1.0),  # held
               rep("Mm-hm.", 1.1, 1.3), rep("Okay.", 1.4, 1.6),  # backchannels
               customer("does it support diarization?", 1.8, 2.5)], ft)
    assert core.earlier() == []
    merged = "so we self-host the hum model does it support diarization?"
    conversation, utterance = pipe.calls[-1]
    assert utterance == merged
    assert conversation.count("self-host the hum model") == 1
    assert conversation.splitlines()[-1] == f"[Customer] {merged}"
    assert "[Deepgram - Rep] Okay." in conversation  # no wrong line was deleted


# ---------- cache layout: earlier context stays out of the cached prefix ----------

def test_cached_system_prefix_unchanged_by_earlier_context():
    allowlist = Allowlist(load_sources(REPO / "sources.csv"))
    index = DocsIndex([Chunk(url=DIAR, title="Speaker Diarization",
                             text="Set diarize=true to label each word with a speaker.")])
    question = "Does it support diarization?"
    card = (f"QUESTION: {question}\nSAY THIS: Yes, set diarize=true.\nLINKS:\n"
            f"- Speaker Diarization — {DIAR}\nCONFIDENCE: High — none")

    def calls(conversation: str) -> list[LlmCall]:
        llm = FakeLlm(responses=[card, critic_json()])
        pipeline = CardPipeline(llm, knowledge_text="TOC",
                                prompts=Prompts(writer="WRITER", critic="CRITIC"),
                                retriever=CallSearch(index),
                                checker=lambda say, links: check_card(say, links, allowlist))
        asyncio.run(pipeline.run(conversation, question))
        return llm.calls

    plain = calls(f"[Customer] {question}")
    with_earlier = calls(f"{EARLIER_HEADER}\n- {SETTING}\n\n[Customer] {question}")
    assert len(plain) == len(with_earlier) == 2
    for a, b in zip(plain, with_earlier):
        assert a.system == b.system  # cached TOC + instructions, and the retrieved block
        assert SETTING not in json.dumps(b.system)
    assert SETTING in with_earlier[0].user and SETTING in with_earlier[1].user  # writer, critic


# ---------- (5) fold-in: a failed close keeps the held fragment ----------

def test_close_turn_failure_keeps_held_fragment(caplog, monkeypatch):
    pipe = RecordingPipe(card_if=lambda u: True)
    ft = FakeTime()
    core = make_core(pipe, ft)
    original = core._submit
    failures = {"left": 1}

    def flaky(turn, keep=False):
        if keep and failures["left"]:
            failures["left"] -= 1
            raise RuntimeError("secret text must not be logged")
        return original(turn, keep)

    monkeypatch.setattr(core, "_submit", flaky)
    steps = [customer("so for the streaming side", 0.0, 1.0),  # held (no punctuation)
             rep("Let me check on that.", 1.2, 1.8),  # closes the turn: send fails
             customer("does it do diarization?", 2.0, 3.0)]
    with caplog.at_level(logging.WARNING, logger="live_answer_assist.core"):
        run(core, steps, ft)
    assert pipe.utterances == ["so for the streaming side does it do diarization?"]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == ["closing turn: could not send the held fragment: RuntimeError"]


def test_close_turn_failure_new_turn_joins_the_held_fragment(monkeypatch):
    pipe = RecordingPipe(card_if=lambda u: True)
    ft = FakeTime()
    core = make_core(pipe, ft)
    original = core._submit
    failures = {"left": 1}

    def flaky(turn, keep=False):
        if keep and failures["left"]:
            failures["left"] -= 1
            raise RuntimeError("boom")
        return original(turn, keep)

    monkeypatch.setattr(core, "_submit", flaky)
    # a gap too long to merge closes the held turn; the send fails, so the next utterance
    # joins it instead of replacing it (nothing lost)
    run(core, [customer("so for the streaming side", 0.0, 1.0),
               customer("does it do diarization?", 10.0, 11.0)], ft)
    assert pipe.utterances == ["so for the streaming side does it do diarization?"]


def test_close_turn_failure_at_end_of_input_is_logged_not_raised(caplog, monkeypatch):
    pipe = RecordingPipe(card_if=lambda u: True)
    ft = FakeTime()
    core = make_core(pipe, ft)

    def always_fails(turn, keep=False):
        raise RuntimeError("boom")

    monkeypatch.setattr(core, "_submit", always_fails)
    with caplog.at_level(logging.WARNING, logger="live_answer_assist.core"):
        events = run(core, [customer("so for the streaming side", 0.0, 1.0)], ft)
    assert events == [] and pipe.calls == []
    assert any("could not send the held fragment: RuntimeError" in r.getMessage()
               for r in caplog.records)


def test_close_turn_success_still_clears_the_turn():
    pipe = RecordingPipe(card_if=lambda u: True)
    ft = FakeTime()
    core = make_core(pipe, ft)
    run(core, [customer("so for the streaming side", 0.0, 1.0), Advance(0.1),
               rep("Let me check.", 1.2, 1.8)], ft)
    assert core._turn is None
    assert pipe.utterances == ["so for the streaming side"]


# ---------- (4) committed multiturn set ----------

def _multiturn() -> list[dict]:
    allowlist = Allowlist(load_sources(REPO / "sources.csv"))
    return es.validate_multiturn(es.load_jsonl(COMMITTED / "multiturn.jsonl"), allowlist)


def test_committed_multiturn_is_valid_and_large_enough():
    records = _multiturn()
    assert len(records) >= 15
    for record in records:
        assert any(t["speaker"] == "customer" for t in record["context"])
        assert all(url.startswith("https://" + es.DOCS_HOST) for url in record["expected_pages"])
    assert len({url for r in records for url in r["expected_pages"]}) >= 10


def test_committed_multiturn_has_no_internal_links_or_fields():
    text = (COMMITTED / "multiturn.jsonl").read_text(encoding="utf-8")
    for marker in INTERNAL_MARKERS:
        assert marker not in text.lower()
    for line in text.splitlines():
        record = json.loads(line)
        assert set(record) == {"id", "context", "question", "expected_pages", "expected_fact"}
        assert all(set(turn) == {"speaker", "text"} for turn in record["context"])


def test_multiturn_ids_unique_across_committed_files():
    ids = [r["id"] for name in ("outside.jsonl", "garbled.jsonl", "not_covered.jsonl",
                                "multiturn.jsonl")
           for r in es.load_jsonl(COMMITTED / name)]
    assert len(ids) == len(set(ids))


FROZEN = REPO / "packages" / "appeng" / "data" / "eval"


@pytest.mark.skipif(not (FROZEN / "manifest.json").is_file(),
                    reason="private frozen FAQ sets not present")
def test_committed_multiturn_questions_are_not_faq_questions():
    faq = {es.question_hash(r["question"])
           for name in es.FROZEN_SETS for r in es.load_jsonl(FROZEN / f"{name}.jsonl")}
    allowlist = Allowlist(load_sources(REPO / "sources.csv"))
    es.validate_multiturn(es.load_jsonl(COMMITTED / "multiturn.jsonl"), allowlist, faq)


def _record(**overrides: Any) -> dict[str, Any]:
    record = {"id": "m1", "question": "Can it mask swear words?",
              "expected_pages": [PROFANITY], "expected_fact": "Yes for the hum model.",
              "context": [{"speaker": "customer", "text": SETTING}]}
    return {**record, **overrides}


@pytest.mark.parametrize("context, message", [
    (None, "'context' must be a non-empty list"),
    ([], "'context' must be a non-empty list"),
    (["text"], "expected an object"),
    ([{"speaker": "agent", "text": "x"}], "'speaker' must be one of"),
    ([{"speaker": "customer", "text": " "}], "'text' must be a non-empty string"),
    ([{"speaker": "rep", "text": "Hello."}], "needs at least one customer turn"),
    ([{"speaker": "customer", "text": "can it MASK swear words?"}], "repeats a context turn"),
])
def test_validate_multiturn_rejects_bad_context(context, message):
    with pytest.raises(es.EvalError, match=message):
        es.validate_multiturn([_record(context=context)], ALLOWLIST)


def test_validate_multiturn_applies_outside_rules():
    with pytest.raises(es.EvalError, match="not an approved URL"):
        es.validate_multiturn([_record(expected_pages=["https://example.com/x"])], ALLOWLIST)
    with pytest.raises(es.EvalError, match="FAQ question"):
        es.validate_multiturn([_record()], ALLOWLIST,
                              {es.question_hash("Can it mask swear words?")})
    with pytest.raises(es.EvalError, match="duplicate id"):
        es.validate_multiturn([_record(), _record()], ALLOWLIST)
    (ok,) = es.validate_multiturn([_record()], ALLOWLIST)
    assert ok["expected"] == es.EXPECT_ANSWER
    assert ok["context"] == [{"speaker": "customer", "text": SETTING}]


def test_load_sets_skips_missing_multiturn_with_note(tmp_path: Path, frozen: Path):
    empty = tmp_path / "none"
    empty.mkdir()
    sets, _, notes = es.load_sets(frozen, empty, ALLOWLIST, ["multiturn"])
    assert sets == {} and "multiturn set skipped" in notes[0]


def test_multiturn_is_a_fact_set():
    assert es.MULTITURN in sc.ALL_SETS and es.MULTITURN in sc.FACT_SETS
    assert sc._parse_sets("multiturn") == ["multiturn"]


# ---------- scorecard wiring ----------

def test_conversation_events_are_far_enough_apart_not_to_merge():
    context = [{"speaker": "customer", "text": " We  self-host. "},
               {"speaker": "rep", "text": "Okay."}]
    events = sc.conversation_events("Does it  support X?", context)
    assert [(e.speaker, e.text) for e in events] == [
        ("customer", "We self-host."), ("rep", "Okay."), ("customer", "Does it support X?")]
    assert all(e.is_final and e.utterance_end for e in events)
    gaps = [b.start - a.end for a, b in zip(events, events[1:])]
    assert min(gaps) > cli.core_options()["merge_gap_s"]


def test_judge_question_includes_customer_context_only():
    record = _record(context=[{"speaker": "customer", "text": SETTING},
                              {"speaker": "rep", "text": "Rep words."}])
    text = sc.judge_question(record)
    assert SETTING in text and "Rep words." not in text
    assert text.endswith("Then asked: Can it mask swear words?")
    assert sc.judge_question({"question": "Plain?"}) == "Plain?"


def _harness(pipeline: Any) -> sc.Harness:
    harness = sc.Harness.__new__(sc.Harness)
    harness.args = type("A", (), {"notes_dir": None})()
    harness._index = DocsIndex([Chunk(url=PROFANITY, title="p", text="profanity filter")])
    harness._llm = FakeLlm()
    harness.timeout_s = 5.0
    harness.pipeline = lambda llm, retriever: pipeline
    return harness


@pytest.fixture
def short_hold(monkeypatch):
    """The app's split-question settings with a short hold, so harness tests run fast."""
    options = {**cli.core_options(), "hold_s": 0.05}
    monkeypatch.setattr(cli, "core_options", lambda: dict(options))


def test_harness_feeds_context_and_runs_only_the_question(short_hold):
    pipe = RecordingPipe(card_if=lambda u: True)
    context = [{"speaker": "customer", "text": SETTING},
               {"speaker": "rep", "text": "Okay, got it."},
               {"speaker": "customer", "text": "and we have lots of callers"}]  # unpunctuated
    capture = asyncio.run(_harness(pipe).ask("Can it mask swear words?", context=context))
    assert capture.error == ""
    assert pipe.utterances == ["Can it mask swear words?"]  # context turns: no pipeline run
    conversation = pipe.calls[0][0]
    assert f"[Customer] {SETTING}" in conversation
    assert "[Deepgram - Rep] Okay, got it." in conversation
    assert capture.card is not None and capture.card.question == "Can it mask swear words?"


def test_harness_skips_context_by_position_not_text(short_hold):
    """A context turn with the same text as the question still never reaches the pipeline;
    the question itself does, once."""
    pipe = RecordingPipe(card_if=lambda u: True)
    question = "Can it mask swear words?"
    context = [{"speaker": "customer", "text": question},
               {"speaker": "rep", "text": "Let me check."},
               {"speaker": "customer", "text": SETTING}]
    asyncio.run(_harness(pipe).ask(question, context=context))
    assert pipe.utterances == [question]
    assert SETTING in pipe.calls[0][0]


def test_harness_without_context_is_unchanged():
    pipe = RecordingPipe(card_if=lambda u: True)
    capture = asyncio.run(_harness(pipe).ask("Can it mask swear words?"))
    assert pipe.calls == [("[Customer] Can it mask swear words?", "Can it mask swear words?")]
    assert capture.card is not None


def test_evaluate_passes_context_and_judges_with_it():
    seen: dict[str, Any] = {}
    card = CardEvent(id="c", question="q", say="Yes on hum.", utterance="q",
                     links=[])

    async def ask(question: str, context: Any = ()) -> sc.Capture:
        seen["context"] = context
        return sc.Capture(card=card)

    async def judge(question: str, fact: str, shown: CardEvent) -> sc.Verdict:
        seen["judge_question"] = question
        return sc.parse_verdict(_verdict("correct"))

    record = {**_record(), "expected": es.EXPECT_ANSWER, "expected_pages": []}
    result = asyncio.run(sc.evaluate("multiturn", record, 1, ask, judge, ALLOWLIST))
    assert seen["context"] == record["context"]
    assert SETTING in seen["judge_question"]
    assert result["outcome"] == "correct" and result["set"] == "multiturn"


def _handler(call: LlmCall) -> str:
    if call.system == sc.JUDGE_SYSTEM:
        assert SETTING_FX in call.user  # the judge sees the earlier customer context
        return _verdict("correct")
    if call.user in (WARMUP_WRITER_USER, WARMUP_CRITIC_USER):
        return "NO_CARD" if call.user == WARMUP_WRITER_USER else "{}"
    if "# Card to review" in call.user:
        return critic_json()
    assert SETTING_FX in call.user  # the writer sees the earlier customer context
    return ("QUESTION: How do I mask profanity?\nSAY THIS: Set profanity_filter=true.\n"
            f"LINKS:\n- Profanity filtering — {PROFANITY}\n"
            "CONFIDENCE: High — none\nASK: Product / Engineering")


SETTING_FX = "Fixture context: our widgets all run on the hum model."


def test_end_to_end_multiturn_run_with_prompts_dir(tmp_path: Path, frozen: Path, monkeypatch,
                                                   capsys):
    for name in ("WRITER_MODEL", "CRITIC_MODEL", "WRITER_EFFORT", "CRITIC_EFFORT",
                 "MIN_CRITIC_SCORE", "JUDGE_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-SECRET-43a")
    fake = FakeLlm(handler=_handler)
    monkeypatch.setattr(sc, "AnthropicLlm", lambda key: fake)
    index = DocsIndex([Chunk(url=PROFANITY, title="Profanity filtering",
                             text="profanity_filter=true masks swear words.", topic="STT")])

    async def fake_index(args, sources, status):
        return index

    monkeypatch.setattr(cli, "load_index", fake_index)
    prompts_dir = tmp_path / "old_prompts"
    prompts_dir.mkdir()
    for path in PROMPTS.glob("*.md"):
        text = path.read_text(encoding="utf-8")
        if path.name == "live_addendum.md":
            text += "\n- OLD SETTING: marker for this test.\n"
        (prompts_dir / path.name).write_text(text, encoding="utf-8")
    committed = _committed(tmp_path, "multiturn.jsonl")
    out_dir = tmp_path / "out"
    code = sc.main(["run", "--eval-dir", str(frozen), "--committed-dir", str(committed),
                    "--sets", "multiturn", "--runs", "1", "--out-dir", str(out_dir),
                    "--cache-dir", str(tmp_path / "nocache"), "--no-warmup",
                    "--prompts-dir", str(prompts_dir)])
    assert code == sc.EXIT_OK
    assert "sk-test-SECRET-43a" not in "".join(capsys.readouterr())
    (report_path,) = out_dir.glob("*.json")
    report = json.loads(report_path.read_text())
    assert [(r["id"], r["outcome"]) for r in report["results"]] == [("mt-fx-1", "correct")]
    assert report["sets"]["multiturn"]["pct"]["correct"] == 100.0
    assert report["meta"]["prompts"] == "custom"
    writer_calls = [c for c in fake.calls if "# Latest customer utterance" in c.user
                    and "# Card to review" not in c.user]
    assert len(writer_calls) == 1  # the context turns made no LLM call
    assert "OLD SETTING:" in json.dumps(writer_calls[0].system)  # the given prompts ran
    assert str(prompts_dir) not in report_path.read_text()  # no local path in the report
