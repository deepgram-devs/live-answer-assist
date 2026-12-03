"""T43b: the rep's optional pre-call brief (context only, never a source, never logged)."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pytest

from live_answer_assist import cli
from live_answer_assist.engine.answer import BRIEF_HEADER, CardPipeline, PipelineResult, Prompts
from live_answer_assist.engine.core import (
    BRIEF_MAX_LINE_CHARS,
    BRIEF_MAX_LINES,
    CallContext,
    Core,
    aiter_events,
    clean_brief,
)
from live_answer_assist.events import CardEvent, TranscriptEvent
from tests.fakes import FakeLlm, LlmCall, critic_json, instructions_text
from tests.test_cli import (  # noqa: F401  (pytest fixtures)
    FakeStt,
    _replay_args,
    fakes,
    keys,
)

BRIEF = "Customer: contact-center platform, ~5k hours/month\nEvaluating Nova-3 streaming"
# Each brief line is rendered as a "- " list item under the header (T43d).
FRAMED = BRIEF_HEADER + "\n" + "".join(f"- {line}\n" for line in BRIEF.split("\n")) + "\n"
MARKERS = ("contact-center platform", "5k hours", "Evaluating Nova-3")
DIAR = "https://developers.deepgram.com/docs/diarization"
CONVO = "[Customer] How do I get speaker labels?"
UTTERANCE = "How do I get speaker labels?"
WRITER_SYS, CRITIC_SYS = "WRITER INSTRUCTIONS", "CRITIC INSTRUCTIONS"
CARD_TEXT = f"""QUESTION: How to get speaker labels
SAY THIS: Turn on diarization by setting diarize=true on the request.
DETAILS:
LINKS:
- Diarization — {DIAR}
CONFIDENCE: High — none"""


def _no_brief(text: str) -> bool:
    return not any(marker in text for marker in MARKERS)


# ---------- engine: clean_brief and CallContext ----------

def test_clean_brief_drops_controls_blank_lines_and_bounds_lines():
    raw = "  first\tline \x1b[31m\n\n​second\x00 line\r\n" + "x" * 500
    assert clean_brief(raw) == "first line [31m\nsecond line\n" + "x" * BRIEF_MAX_LINE_CHARS
    many = "\n".join(f"line {i}" for i in range(BRIEF_MAX_LINES + 5))
    assert clean_brief(many).count("\n") + 1 == BRIEF_MAX_LINES
    assert clean_brief(None) == clean_brief("") == clean_brief(" \n \t") == ""


def test_brief_is_not_in_the_call_context_header():
    assert CallContext(brief=BRIEF).header() == ""
    header = CallContext(customer_name="Acme", brief=BRIEF).header()
    assert header == "# Call context\nCustomer: Acme"


@dataclass
class RecordingPipeline:
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def run(self, conversation: str, utterance: str, answered=None, brief=None):
        self.calls.append({"conversation": conversation, "brief": brief})
        card = CardEvent(id="c1", question=utterance, say="ok", utterance=utterance)
        return PipelineResult(card=card, reason="card", timings={})


@dataclass
class TwoArgPipeline:
    """A simple pipeline that takes only (conversation, utterance)."""

    calls: int = 0

    async def run(self, conversation: str, utterance: str):
        self.calls += 1
        return PipelineResult(card=None, reason="no_card")


def _drive(core: Core, text: str = UTTERANCE) -> list:
    event = TranscriptEvent(speaker="customer", text=text, is_final=True, utterance_end=True)

    async def collect():
        return [e async for e in core.run(aiter_events([event]))]

    return asyncio.run(asyncio.wait_for(collect(), timeout=5))


def test_core_passes_cleaned_brief_separately_from_conversation():
    pipeline = RecordingPipeline()
    _drive(Core(pipeline, context=CallContext(brief="  a\x07b \n\n c ")))
    call = pipeline.calls[0]
    assert call["brief"] == "ab\nc"
    assert call["conversation"] == CONVO


def test_core_without_brief_keeps_two_arg_pipelines_working():
    for context in (None, CallContext(), CallContext(brief=" \n ")):
        pipeline = TwoArgPipeline()
        _drive(Core(pipeline, context=context))
        assert pipeline.calls == 1


def test_core_never_logs_the_brief(caplog):
    caplog.set_level(logging.DEBUG, logger="live_answer_assist")
    cards = _drive(Core(RecordingPipeline(), context=CallContext(brief=BRIEF), debug=True))
    assert _no_brief(caplog.text)
    assert all(_no_brief(json.dumps(asdict(card))) for card in cards)


# ---------- engine: writer / critic messages ----------

def _llm(writer: str = CARD_TEXT, critic: str = critic_json()) -> FakeLlm:
    def handler(call: LlmCall) -> str:
        return writer if instructions_text(call.system) == WRITER_SYS else critic

    return FakeLlm(handler=handler)


def _pipeline(llm: FakeLlm, **kw: Any) -> CardPipeline:
    return CardPipeline(
        llm,
        knowledge_text="[S1] Speaker Diarization\nURL: " + DIAR,
        prompts=Prompts(writer=WRITER_SYS, critic=CRITIC_SYS),
        checker=lambda say, links: _Check(links),
        **kw,
    )


@dataclass
class _Check:
    links: list
    ok: bool = True
    reasons: list = field(default_factory=list)


def _run(pipeline: CardPipeline, **kw: Any) -> PipelineResult:
    return asyncio.run(pipeline.run(CONVO, UTTERANCE, **kw))


def test_writer_and_critic_get_the_framed_brief_in_the_user_message():
    plain, briefed = _llm(), _llm()
    _run(_pipeline(plain))
    result = _run(_pipeline(briefed), brief=BRIEF)
    assert result.reason == "card"
    for before, after in zip(plain.calls, briefed.calls):
        assert after.user == FRAMED + before.user  # brief first, rest byte-identical
        assert after.system == before.system  # cached system blocks unchanged
    assert BRIEF_HEADER == (
        "# Rep's pre-call notes (context only, not a source of facts about Deepgram)"
    )


def test_no_brief_gives_byte_identical_messages():
    plain, empty = _llm(), _llm()
    _run(_pipeline(plain))
    _run(_pipeline(empty), brief="")
    assert [(c.user, c.system) for c in plain.calls] == [(c.user, c.system) for c in empty.calls]
    assert plain.calls[0].user.startswith("# Recent conversation\n")


def test_brief_never_reaches_cards_debug_events_or_logs(caplog):
    caplog.set_level(logging.DEBUG, logger="live_answer_assist")
    for critic in (critic_json(), critic_json(score=3, passes=False)):  # card, then redirect
        result = _run(_pipeline(_llm(critic=critic), debug=True), brief=BRIEF)
        assert result.card is not None and result.debug is not None
        assert _no_brief(json.dumps(asdict(result.card)))
        assert _no_brief(json.dumps(asdict(result.debug)))
    assert _no_brief(caplog.text)


# ---------- CLI ----------

def _args(argv: tuple[str, ...] | list[str] = ()):
    return cli.build_parser().parse_args(["--live", *argv])


def test_brief_flags_are_mutually_exclusive(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(["--live", "--brief", "x", "--brief-text", "y"])
    assert exc.value.code == 2


def test_load_brief_from_file_and_text(tmp_path: Path):
    path = tmp_path / "brief.txt"
    path.write_text("﻿" + BRIEF + "\n\n", encoding="utf-8")
    assert cli.load_brief(_args(argv=["--brief", str(path)])) == BRIEF
    assert cli.load_brief(_args(argv=["--brief-text", "a\x1bb\n c "])) == "ab\nc"
    assert cli.load_brief(_args()) == ""


@pytest.mark.parametrize(
    "content, message",
    [
        (None, "brief file not found"),
        (b"x" * (cli.BRIEF_MAX_BYTES + 1), "too large"),
        (b"\xff\xfe\x00binary", "not UTF-8 text"),
        (b"ok\x00ok", "not UTF-8 text"),
        (b" \n\t\n", "is empty"),
        ("\n".join(["l"] * (BRIEF_MAX_LINES + 1)).encode(), "lines (max"),
    ],
)
def test_bad_brief_file_exits_2_with_one_line(
    content, message, tmp_path: Path, capsys, keys
):
    path = tmp_path / "brief.txt"
    if content is not None:
        path.write_bytes(content)
    assert cli.main(["--live", "--brief", str(path)]) == 2
    err = capsys.readouterr().err
    assert message in err and err.count("\n") == 1  # one line, naming the file only


def test_brief_directory_and_oversized_text_exit_2(tmp_path: Path, capsys, keys):
    assert cli.main(["--live", "--brief", str(tmp_path)]) == 2
    assert "brief file not found" in capsys.readouterr().err
    assert cli.main(["--live", "--brief-text", "x" * (cli.BRIEF_MAX_BYTES + 1)]) == 2
    assert "--brief-text is too long" in capsys.readouterr().err


def test_replay_with_brief_reaches_writer_and_critic_but_no_output_or_log(
    fakes, capsys, caplog, tmp_path: Path
):
    caplog.set_level(logging.DEBUG, logger="live_answer_assist")
    path = tmp_path / "brief.txt"
    path.write_text(BRIEF, encoding="utf-8")
    assert cli.main(_replay_args(fakes, "--brief", str(path), "--debug", "-vv")) == 0
    writer, critic = fakes["llm"].calls
    assert writer.user.startswith(FRAMED + "# Recent conversation\n")
    assert critic.user.startswith(FRAMED + "# Recent conversation\n")
    assert "cache_control" not in writer.system[-1]  # the retrieved block stays uncached
    out, err = capsys.readouterr()
    assert "pre-call brief: 2 line(s), context only" in out
    assert _no_brief(out) and _no_brief(err) and _no_brief(caplog.text)
    assert "brief: 2 lines" in caplog.text


def test_replay_brief_not_in_redirect_log(fakes, capsys, monkeypatch, tmp_path: Path):
    folder = tmp_path / "redirects"
    monkeypatch.setattr(cli, "REDIRECTS_DIR", folder)
    llm = fakes["llm"]
    real = llm.handler
    llm.handler = lambda call: (
        critic_json(score=2, passes=False) if "# Card to review" in call.user else real(call)
    )
    assert cli.main(_replay_args(fakes, "--brief-text", BRIEF, "--debug")) == 0
    out = capsys.readouterr().out
    assert "No approved answer" in out and _no_brief(out)
    logged = "".join(p.read_text(encoding="utf-8") for p in folder.glob("*.jsonl"))
    assert logged and _no_brief(logged)


def test_replay_without_brief_sends_no_brief_section(fakes, capsys):
    assert cli.main(_replay_args(fakes)) == 0
    assert all(BRIEF_HEADER not in c.user for c in fakes["llm"].calls)
    assert "pre-call brief" not in capsys.readouterr().out
