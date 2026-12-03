"""T29: debug mode (DebugEvent) and the critic score threshold (--min-score)."""

from __future__ import annotations

import asyncio
import io
import json
import os
from pathlib import Path

import pytest

from live_answer_assist import cli
from live_answer_assist.display.terminal import DEBUG_HEADER, TerminalDisplay, render_debug
from live_answer_assist.engine import answer as answer_mod
from live_answer_assist.engine import core as core_mod
from live_answer_assist.engine.answer import CardPipeline, Prompts, check_min_score
from live_answer_assist.engine.core import Core, aiter_events
from live_answer_assist.engine.llm import LlmResult
from live_answer_assist.events import (
    CardEvent,
    DebugEvent,
    DraftLink,
    EventError,
    TranscriptEvent,
    parse_event,
)
from live_answer_assist.profiles import ProfileError, load_profile
from tests.fakes import critic_json, is_redirect
from tests.test_cli import (  # noqa: F401  (fixtures)
    _replay_args,
    _restore_logging,
    fakes,
    keys,
)
from tests.test_no_answer import (  # noqa: F401  (checker is a fixture)
    DIAR,
    EVIL,
    UTTERANCE,
    _llm,
    _pipeline,
    _roles,
    _run,
    card_text,
    checker,
)
from tests.test_profiles import BASE, _args, _write

REPO = Path(__file__).resolve().parent.parent
GOLDEN = REPO / "tests" / "golden" / "display"
SAY = "Nova-3 handles Japanese filler words."
LINKS = f"- Diarization — {DIAR}"


def _debug(**kw) -> DebugEvent:
    base = dict(
        id="d1",
        question="Why does Nova-3 drop Japanese filler words?",
        utterance="why does nova 3 drop filler words",
        draft_say=SAY,
        draft_links=[DraftLink("Diarization", DIAR, True),
                     DraftLink("Secret pricing", EVIL, False)],
        ask="Research",
        critic_score=6,
        threshold=8,
        critic_passes=False,
        failed_checks=["grounded"],
        guard_reasons=[],
        outcome="no_answer",
        reason="critic_rejected: score=6 < min_score=8",
        timings={"writer_ms": 812.0, "critic_ms": 401.5, "total_ms": 1300.0},
    )
    base.update(kw)
    return DebugEvent(**base)


# ---------- events ----------

def test_debug_event_round_trips_and_dispatches() -> None:
    event = _debug()
    data = json.loads(event.to_json())
    assert data["type"] == "debug" and data["v"] == 1
    assert data["draft_links"][1] == {"title": "Secret pricing", "url": EVIL,
                                      "allowlisted": False}
    assert DebugEvent.from_json(event.to_json()) == event
    assert parse_event(event.to_json()) == event
    assert isinstance(parse_event(event.to_json()), DebugEvent)


def test_debug_event_defaults_and_unknown_keys_ignored() -> None:
    minimal = DebugEvent.from_json(json.dumps({"type": "debug", "v": 1, "id": "x",
                                               "future_field": [1, 2]}))
    assert minimal.outcome == "error" and minimal.threshold == 8
    assert minimal.critic_score is None and minimal.critic_passes is None
    assert minimal.draft_links == [] and minimal.timings == {}


@pytest.mark.parametrize(("patch", "match"), [
    ({"outcome": "maybe"}, "outcome"),
    ({"threshold": 0}, "threshold"),
    ({"threshold": 11}, "threshold"),
    ({"threshold": True}, "threshold"),
    ({"critic_passes": "yes"}, "critic_passes"),
    ({"critic_score": "high"}, "critic_score"),
    ({"critic_score": float("nan")}, "critic_score"),
    ({"failed_checks": "grounded"}, "failed_checks"),
    ({"guard_reasons": [1]}, "guard_reasons"),
    ({"timings": {"writer_ms": "slow"}}, "timings"),
    ({"draft_links": [{"title": "t"}]}, "draft link"),
    ({"draft_links": [{"url": DIAR, "allowlisted": "no"}]}, "allowlisted"),
    ({"id": ""}, "id"),
    ({"type": "card"}, "type"),
    ({"v": 2}, "version"),
])
def test_debug_event_validation(patch, match) -> None:
    data = json.loads(_debug().to_json())
    data.update(patch)
    with pytest.raises(EventError, match=match):
        DebugEvent.from_json(json.dumps(data))


def test_debug_event_integral_score_is_int() -> None:
    assert _debug(critic_score=7.0).critic_score == 7
    assert isinstance(_debug(critic_score=7.0).critic_score, int)
    assert _debug(critic_score=7.5).critic_score == 7.5


# ---------- threshold gate ----------

@pytest.mark.parametrize("value", [0, 11, -1, True, 8.0, "8", None])
def test_min_score_must_be_int_1_to_10(value, checker) -> None:
    with pytest.raises(ValueError, match="min_score"):
        check_min_score(value)
    with pytest.raises(ValueError, match="min_score"):
        _pipeline(_llm("NO_CARD"), checker, min_score=value)


def test_default_min_score_is_8(checker) -> None:
    assert _pipeline(_llm("NO_CARD"), checker).min_score == 8


def test_score_6_threshold_8_gives_no_answer_and_debug_shows_6_of_8(checker) -> None:
    llm = _llm(card_text(SAY, LINKS), critic_json(score=6, passes=False))
    result = _run(_pipeline(llm, checker, debug=True))
    assert is_redirect(result.card) and result.card.ask == "Research"
    debug = result.debug
    assert (debug.critic_score, debug.threshold) == (6, 8)
    assert debug.outcome == "no_answer" and debug.id == result.card.id
    assert debug.critic_passes is False and debug.failed_checks == []
    assert debug.draft_say == SAY
    assert debug.draft_links == [DraftLink("Diarization", DIAR, True)]
    assert debug.reason == "critic_rejected: score=6 < min_score=8"
    out = render_debug(debug)
    assert "score 6 / threshold 8" in out
    assert "No approved answer — ask: Research" in out


def test_score_6_threshold_5_all_checks_true_gives_card(checker) -> None:
    llm = _llm(card_text(SAY, LINKS), critic_json(score=6, passes=False))
    result = _run(_pipeline(llm, checker, min_score=5, debug=True))
    assert result.card.kind == "answer" and result.card.say == SAY
    assert result.debug.outcome == "card" and result.debug.id == result.card.id
    assert (result.debug.critic_score, result.debug.threshold) == (6, 5)


@pytest.mark.parametrize("check", ["no_commitments", "grounded"])
def test_safety_checks_required_even_at_threshold_1(check, checker) -> None:
    llm = _llm(card_text(SAY, LINKS), critic_json(score=10, failed=(check,)))
    result = _run(_pipeline(llm, checker, min_score=1, debug=True))
    assert is_redirect(result.card)
    assert result.debug.outcome == "no_answer"
    assert result.debug.failed_checks == [check]
    assert check in render_debug(result.debug)


def test_passes_false_but_score_and_checks_ok_gives_card(checker) -> None:
    llm = _llm(card_text(SAY, LINKS), critic_json(score=8, passes=False))
    result = _run(_pipeline(llm, checker, debug=True))
    assert result.card.kind == "answer"
    assert result.debug.critic_passes is False
    assert "critic passes: no" in render_debug(result.debug)


def test_passes_true_but_score_below_threshold_is_rejected(checker) -> None:
    llm = _llm(card_text(SAY, LINKS), critic_json(score=8, passes=True))
    assert is_redirect(_run(_pipeline(llm, checker, min_score=9)).card)


def test_guards_run_before_critic_whatever_the_threshold(checker) -> None:
    promise = "We guarantee 99.99% uptime and 30% off."
    llm = _llm(card_text(promise, f"- Secret — {EVIL}\n{LINKS}", ask="Account team"))
    result = _run(_pipeline(llm, checker, min_score=1, debug=True))
    assert is_redirect(result.card) and _roles(llm) == ["writer"]
    debug = result.debug
    assert debug.outcome == "no_answer" and debug.critic_score is None
    assert debug.guard_reasons and any("not allowlisted" in r for r in debug.guard_reasons)
    assert debug.draft_links == [DraftLink("Secret", EVIL, False),
                                 DraftLink("Diarization", DIAR, True)]
    out = render_debug(debug)
    assert "Secret — hxxps://evil[.]example[.]com/secret-pricing  REJECTED" in out
    assert EVIL not in out  # rejected URLs are defanged everywhere in the block
    assert f"Diarization — {DIAR}" in out
    assert f"Diarization — {DIAR}  REJECTED" not in out
    # the real card never carries the draft
    assert promise not in json.dumps(result.card.to_dict())


# ---------- debug outcomes ----------

def test_no_card_with_debug_gives_no_card_outcome_and_no_card_event(checker) -> None:
    result = _run(_pipeline(_llm("NO_CARD"), checker, debug=True), "Thanks, great weekend!")
    assert result.card is None
    assert result.debug.outcome == "no_card" and result.debug.reason == "no_card"
    assert result.debug.draft_say == "" and result.debug.critic_score is None
    assert result.debug.question == "Thanks, great weekend!"


@pytest.mark.parametrize("writer", [
    RuntimeError("network"),
    LlmResult(text="QUESTION: q\nSAY THIS: cut", stop_reason="max_tokens"),
    "garbage with no headings",
])
def test_writer_failure_with_debug_gives_error_outcome(writer, checker) -> None:
    result = _run(_pipeline(_llm(writer), checker, debug=True))
    assert result.card is None
    assert result.debug.outcome == "error" and result.debug.draft_say == ""
    assert "total_ms" in result.debug.timings


def test_writer_timeout_with_debug_gives_error_outcome(checker) -> None:
    async def slow(**kw):
        await asyncio.sleep(1)

    llm = _llm("NO_CARD")
    llm.complete_with_meta = slow
    result = _run(_pipeline(llm, checker, debug=True, deadline_s=0.01))
    assert result.card is None and result.reason == "timeout"
    assert result.debug.outcome == "error" and result.debug.reason == "timeout"


def test_debug_draft_text_is_sanitized_and_question_redacted(checker) -> None:
    text = card_text("Nova-3\x1b[2J handles​ Japanese.",
                     f"- Diar\x07ization — {DIAR}",
                     question=f"Filler words? see {EVIL}")
    result = _run(_pipeline(_llm(text, critic_json(score=3)), checker, debug=True))
    debug = result.debug
    assert "\x1b" not in debug.draft_say and "​" not in debug.draft_say
    assert debug.draft_links[0].title == "Diarization"
    assert debug.question == "Filler words? see [link]"
    assert debug.question == result.card.question


def test_debug_off_never_builds_a_debug_event(checker, monkeypatch) -> None:
    def spy(*a, **kw):
        raise AssertionError("DebugEvent built with debug off")

    monkeypatch.setattr(answer_mod, "DebugEvent", spy)
    monkeypatch.setattr(core_mod, "DebugEvent", spy)
    for writer, critic in [(card_text(SAY, LINKS), critic_json()),
                           (card_text(SAY, LINKS), critic_json(score=2)),
                           ("NO_CARD", critic_json()),
                           (RuntimeError("x"), critic_json())]:
        pipe = _pipeline(_llm(writer, critic), checker)
        assert _run(pipe).debug is None
        events = _core_run(Core(pipe), [_customer(UTTERANCE)])
        assert all(isinstance(e, CardEvent) for e in events)


# ---------- core ----------

def _customer(text: str) -> TranscriptEvent:
    return TranscriptEvent(speaker="customer", text=text, is_final=True, utterance_end=True)


def _core_run(core: Core, events: list[TranscriptEvent]) -> list:
    async def collect():
        return [e async for e in core.run(aiter_events(events))]

    return asyncio.run(collect())


def test_core_debug_yields_card_then_its_debug_event(checker) -> None:
    pipe = _pipeline(_llm(card_text(SAY, LINKS)), checker, debug=True)
    events = _core_run(Core(pipe, debug=True), [_customer(UTTERANCE)])
    assert [type(e) for e in events] == [CardEvent, DebugEvent]
    card, debug = events
    assert debug.id == card.id and debug.outcome == "card"
    assert debug.timings["latency_ms"] == card.latency_ms
    for event in events:  # both survive the JSON boundary
        assert parse_event(event.to_json()) == event


def test_core_debug_no_card_yields_only_debug(checker) -> None:
    pipe = _pipeline(_llm("NO_CARD"), checker, debug=True)
    events = _core_run(Core(pipe, debug=True), [_customer("Cool, thanks.")])
    assert len(events) == 1 and events[0].outcome == "no_card"


def test_core_debug_off_drops_pipeline_debug_events(checker) -> None:
    pipe = _pipeline(_llm(card_text(SAY, LINKS)), checker, debug=True)
    events = _core_run(Core(pipe), [_customer(UTTERANCE)])
    assert [type(e) for e in events] == [CardEvent]


def test_core_debug_with_raising_pipeline_yields_error_event() -> None:
    class Boom:
        async def run(self, conversation, utterance, answered=None):
            raise RuntimeError("bug")

    events = _core_run(Core(Boom(), debug=True), [_customer(UTTERANCE)])
    assert len(events) == 1 and events[0].outcome == "error"
    assert events[0].draft_say == ""


def test_core_debug_with_plain_pipeline_without_debug_attr() -> None:
    class Plain:
        async def run(self, conversation, utterance, answered=None):
            return type("R", (), {"card": None, "reason": "no_card", "timings": {}})()

    assert _core_run(Core(Plain(), debug=True), [_customer(UTTERANCE)]) == []


# ---------- terminal rendering ----------

GOLDEN_DEBUG = {
    "debug_no_answer": _debug(guard_reasons=[f"link not allowlisted: {EVIL}"]),
    "debug_no_card": DebugEvent(id="d2", question="Thanks, have a great weekend!",
                                outcome="no_card", reason="no_card",
                                timings={"writer_ms": 640.0, "total_ms": 641.2}),
}


@pytest.mark.parametrize("name", sorted(GOLDEN_DEBUG))
def test_render_debug_matches_golden(name: str) -> None:
    """Regenerate intentionally with UPDATE_GOLDEN=1 (like test_display_golden)."""
    out = render_debug(GOLDEN_DEBUG[name], color=False, width=80) + "\n"
    path = GOLDEN / f"{name}.txt"
    if os.environ.get("UPDATE_GOLDEN"):
        path.write_text(out, encoding="utf-8")
    assert out == path.read_text(encoding="utf-8")


def test_render_debug_is_marked_and_never_shows_raw_utterance() -> None:
    event = _debug(utterance="RAW-UTTERANCE \x1b[2J", draft_say="Draft\x1b[31m text")
    out = render_debug(event)
    assert out.splitlines()[1] == DEBUG_HEADER
    assert "RAW-UTTERANCE" not in out and "\x1b" not in out
    colored = render_debug(event, color=True)
    assert "\x1b[35m" in colored and "\x1b[31m" not in colored


def test_render_debug_unknown_score_and_answer_outcome() -> None:
    out = render_debug(_debug(critic_score=None, critic_passes=None, outcome="card",
                              reason="card"))
    assert "score — / threshold 8 · critic passes: —" in out
    assert "No approved answer" not in out


def test_terminal_display_shows_debug_events() -> None:
    stream = io.StringIO()
    TerminalDisplay(stream=stream, color=False, width=80).show(_debug())
    assert DEBUG_HEADER in stream.getvalue()


# ---------- cli ----------

def test_flags_parse() -> None:
    args = _args("--debug", "--min-score", "5")
    assert args.debug is True and args.min_score == "5"
    # T64: --debug/--no-debug; unset (None) means the settings file decides, else off
    assert _args().debug is None and _args().min_score is None
    assert _args("--no-debug").debug is False


@pytest.mark.parametrize(("flag", "env", "profile", "expected"), [
    (None, {}, None, 8),
    (None, {}, 6, 6),
    (None, {"MIN_CRITIC_SCORE": "7"}, 6, 7),
    (None, {"MIN_CRITIC_SCORE": "  "}, 6, 6),
    ("9", {"MIN_CRITIC_SCORE": "7"}, 6, 9),
    ("1", {}, None, 1),
    ("10", {}, None, 10),
])
def test_min_score_precedence(flag, env, profile, expected) -> None:
    assert cli.resolve_min_score(flag, env, profile) == expected


@pytest.mark.parametrize(("flag", "env", "source"), [
    ("0", {}, "--min-score"),
    ("11", {}, "--min-score"),
    ("abc", {}, "--min-score"),
    ("7.5", {}, "--min-score"),
    (None, {"MIN_CRITIC_SCORE": "eleven"}, "MIN_CRITIC_SCORE"),
    (None, {"MIN_CRITIC_SCORE": "0"}, "MIN_CRITIC_SCORE"),
])
def test_min_score_invalid_names_source(flag, env, source) -> None:
    with pytest.raises(cli.SettingError, match=source):
        cli.resolve_min_score(flag, env, None)


def test_apply_profile_resolves_min_score(tmp_path) -> None:
    _write(tmp_path, "cs", BASE + "[settings]\nmin_score = 6\n")
    profile = load_profile("cs", tmp_path)
    assert profile.settings["min_score"] == 6
    assert cli.apply_profile(_args(), profile, {}).min_score == 6
    assert cli.apply_profile(_args(), profile, {"MIN_CRITIC_SCORE": "7"}).min_score == 7
    assert cli.apply_profile(_args("--min-score", "9"), profile,
                             {"MIN_CRITIC_SCORE": "7"}).min_score == 9
    shipped = load_profile("appeng", REPO / "profiles")
    assert cli.apply_profile(_args(), shipped, {}).min_score == 8


@pytest.mark.parametrize("value", ["0", "11", "8.5", '"8"', "true"])
def test_profile_invalid_min_score(tmp_path, value) -> None:
    _write(tmp_path, "bad", BASE + f"[settings]\nmin_score = {value}\n")
    with pytest.raises(ProfileError, match="min_score must be an integer from 1 to 10"):
        load_profile("bad", tmp_path)


@pytest.mark.parametrize("argv_extra, env, needle", [
    (["--min-score", "0"], {}, "--min-score must be an integer from 1 to 10 (got '0')"),
    (["--min-score", "x"], {}, "--min-score must be an integer from 1 to 10"),
    ([], {"MIN_CRITIC_SCORE": "99"}, "MIN_CRITIC_SCORE must be an integer from 1 to 10"),
])
def test_cli_invalid_min_score_exits_2_one_line(fakes, monkeypatch, capsys, argv_extra, env,
                                                 needle) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert cli.main(_replay_args(fakes, *argv_extra)) == 2
    err = capsys.readouterr().err
    assert needle in err and len(err.strip().splitlines()) == 1
    assert "99" not in err  # env values are never echoed
    assert fakes["llm"].calls == []


def test_cli_debug_replay_shows_card_and_debug_block(fakes, capsys) -> None:
    assert cli.main(_replay_args(fakes, "--debug", "--min-score", "9")) == 0
    out = capsys.readouterr().out
    assert "debug mode: drafts shown, not approved (min score 9)" in out
    assert out.count("ANSWER:") == 1 and out.count(DEBUG_HEADER) == 1
    assert out.index("ANSWER:") < out.index(DEBUG_HEADER)
    assert "score 9 / threshold 9" in out and "Outcome: card" in out


def test_cli_without_debug_shows_no_debug_block(fakes, capsys) -> None:
    assert cli.main(_replay_args(fakes)) == 0
    out = capsys.readouterr().out
    assert DEBUG_HEADER not in out and "debug mode" not in out
