"""T29 tester gap checks: debug mode privacy, gate edges, sanitizing, pairing, small talk."""

from __future__ import annotations

import json
import logging

import pytest

from live_answer_assist import cli
from live_answer_assist.display.terminal import DEBUG_HEADER, render_debug
from live_answer_assist.events import CardEvent, DebugEvent, parse_event
from tests.fakes import critic_json, is_redirect
from tests.test_cli import (  # noqa: F401  (fixtures)
    QUESTION,
    _replay_args,
    _restore_logging,
    fakes,
    keys,
)
from tests.test_debug import _core_run, _customer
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
from live_answer_assist.engine.core import Core

LINKS = f"- Diarization — {DIAR}"
SECRET = "SECRETDRAFT Nova-3 handles Japanese filler words."
BIDI = "‮⁦⁧⁨⁩‏‎​﻿"


# ---------- (1) debug off: no draft text anywhere ----------

@pytest.mark.parametrize(("writer", "critic"), [
    (card_text(SECRET, f"- Secret — {EVIL}"), critic_json()),           # guard drop
    (card_text(SECRET, LINKS), critic_json(score=2)),                     # under threshold
    (card_text(SECRET, LINKS), "not json at all"),                        # critic error
    (card_text(SECRET, LINKS), critic_json(failed=("grounded",))),        # failed check
])
def test_debug_off_no_draft_text_in_warning_logs_or_card(writer, critic, checker,
                                                         caplog) -> None:
    caplog.set_level(logging.WARNING)
    result = _run(_pipeline(_llm(writer, critic), checker))
    assert result.debug is None
    assert is_redirect(result.card)
    assert "SECRETDRAFT" not in json.dumps(result.card.to_dict())
    assert "evil.example.com" not in json.dumps(result.card.to_dict())
    assert all("SECRETDRAFT" not in r.getMessage() for r in caplog.records)
    assert all("evil.example.com" not in r.getMessage() for r in caplog.records)


def test_cli_without_debug_never_prints_rejected_draft(fakes, capsys) -> None:
    def handler(call):
        if "# Card to review" in call.user:
            return critic_json(score=3, passes=False)
        return card_text(SECRET, f"- Secret — {EVIL}\n{LINKS}", question=QUESTION)

    fakes["llm"].handler = handler
    assert cli.main(_replay_args(fakes)) == 0
    out, err = capsys.readouterr()
    assert "SECRETDRAFT" not in out + err and "evil.example.com" not in out + err
    assert DEBUG_HEADER not in out
    assert "No approved answer" in out


def test_cli_with_debug_shows_rejected_draft_only_in_debug_block(fakes, capsys) -> None:
    def handler(call):
        if "# Card to review" in call.user:
            return critic_json(score=3, passes=False)
        return card_text(SECRET, f"- Secret — {EVIL}\n{LINKS}", question=QUESTION)

    fakes["llm"].handler = handler
    assert cli.main(_replay_args(fakes, "--debug")) == 0
    out = capsys.readouterr().out
    debug_at = out.index(DEBUG_HEADER)
    assert "No approved answer" in out[:debug_at]
    assert "SECRETDRAFT" not in out[:debug_at]
    assert "SECRETDRAFT" in out[debug_at:]
    assert "hxxps://evil[.]example[.]com/secret-pricing  REJECTED" in out[debug_at:]
    assert EVIL not in out  # defanged, so a terminal can't auto-link it
    # draft links are plain text: no OSC 8 hyperlink escape anywhere
    assert "\x1b]8;" not in out


# ---------- (2) gate ----------

@pytest.mark.parametrize("threshold", range(1, 11))
def test_guards_block_at_every_threshold_and_skip_the_critic(threshold, checker) -> None:
    llm = _llm(card_text("We guarantee 30% off.", f"- Secret — {EVIL}"), critic_json(score=10))
    result = _run(_pipeline(llm, checker, min_score=threshold, debug=True))
    assert is_redirect(result.card) and _roles(llm) == ["writer"]
    assert result.debug.outcome == "no_answer" and result.debug.critic_score is None


@pytest.mark.parametrize(("score", "threshold", "shown"), [
    (7.5, 8, False), (7.99, 8, False), (8.0, 8, True), (8.5, 8, True),
    (10, 10, True), (9, 10, False), (1, 1, True),
])
def test_float_and_boundary_scores_against_threshold(score, threshold, shown, checker) -> None:
    llm = _llm(card_text("Diarization labels speakers.", LINKS), critic_json(score=score))
    result = _run(_pipeline(llm, checker, min_score=threshold, debug=True))
    assert (result.card.kind == "answer") is shown
    assert result.debug.outcome == ("card" if shown else "no_answer")
    assert result.debug.critic_score == score
    assert parse_event(result.debug.to_json()) == result.debug


@pytest.mark.parametrize("threshold", [1, 5, 8, 10])
@pytest.mark.parametrize("passes", [True, False, None, "yes"])
def test_passes_field_never_gates(threshold, passes, checker) -> None:
    critic = json.loads(critic_json(score=10))
    critic["passes"] = passes
    llm = _llm(card_text("Diarization labels speakers.", LINKS), json.dumps(critic))
    result = _run(_pipeline(llm, checker, min_score=threshold, debug=True))
    assert result.card.kind == "answer"
    assert result.debug.critic_passes == (passes if isinstance(passes, bool) else None)


# ---------- (3) sanitizing ----------

def test_debug_strips_bidi_and_invisible_chars_from_draft_and_links(checker) -> None:
    text = card_text(f"Nova-3{BIDI} handles it.", f"- Di{BIDI}ar — {EVIL}",
                     question=f"Filler{BIDI} words? {EVIL}")
    result = _run(_pipeline(_llm(text), checker, debug=True))
    debug = result.debug
    for value in [debug.draft_say, debug.question, *(l.title for l in debug.draft_links),
                  *(l.url for l in debug.draft_links), *debug.guard_reasons]:
        assert not any(ch in value for ch in BIDI), repr(value)
    assert "evil" not in debug.question and "[link]" in debug.question
    assert debug.draft_links[0].allowlisted is False
    out = render_debug(debug)
    assert not any(ch in out for ch in BIDI)


# ---------- (4) pairing / ordering ----------

def test_core_no_answer_card_then_debug_with_same_id(checker) -> None:
    pipe = _pipeline(_llm(card_text("Diarization labels speakers.", LINKS),
                          critic_json(score=4)), checker, debug=True)
    events = _core_run(Core(pipe, debug=True), [_customer(UTTERANCE)])
    assert [type(e) for e in events] == [CardEvent, DebugEvent]
    card, debug = events
    assert is_redirect(card) and debug.outcome == "no_answer" and debug.id == card.id
    assert debug.ask == card.ask


def test_core_multiple_utterances_keep_pairs_in_order(checker) -> None:
    pipe = _pipeline(_llm(card_text("Diarization labels speakers.", LINKS)), checker,
                     debug=True)
    events = _core_run(Core(pipe, debug=True),
                       [_customer(UTTERANCE), _customer("And how about Spanish filler words?")])
    kinds = [type(e) for e in events]
    assert kinds.count(DebugEvent) == kinds.count(CardEvent)
    for i in range(0, len(events), 2):
        assert isinstance(events[i], CardEvent) and isinstance(events[i + 1], DebugEvent)
        assert events[i].id == events[i + 1].id


# ---------- (5) cli threshold sources ----------

@pytest.mark.parametrize("value", ["abc", "7.5", "true", "0", "11", "-3"])
def test_env_min_score_invalid_exits_2_without_echo(fakes, monkeypatch, capsys,
                                                    value) -> None:
    monkeypatch.setenv("MIN_CRITIC_SCORE", value)
    assert cli.main(_replay_args(fakes)) == 2
    err = capsys.readouterr().err
    assert "MIN_CRITIC_SCORE" in err and len(err.strip().splitlines()) == 1
    assert f"'{value}'" not in err and f"got {value}" not in err
    assert fakes["llm"].calls == []


def test_profile_min_score_bool_rejected(tmp_path) -> None:
    from live_answer_assist.profiles import ProfileError, load_profile
    from tests.test_profiles import BASE, _write

    _write(tmp_path, "b", BASE + "[settings]\nmin_score = false\n")
    with pytest.raises(ProfileError, match="min_score"):
        load_profile("b", tmp_path)


# ---------- (6) small talk never redirects ----------

@pytest.mark.parametrize("question", ["none", "n/a", "-", "(none)", ""])
@pytest.mark.parametrize(("say", "links", "critic"), [
    ("We guarantee 30% off.", "", critic_json()),                         # commitment guard
    ("Diarization labels speakers.", f"- Secret — {EVIL}", critic_json()),  # allowlist guard
    ("Diarization labels speakers.", LINKS, critic_json(score=2)),        # under threshold
    ("Diarization labels speakers.", LINKS, "garbage"),                   # critic error
    ("The approved docs don't cover this.", "", critic_json()),           # not covered
])
@pytest.mark.parametrize("debug", [False, True])
def test_no_real_question_never_redirects(question, say, links, critic, debug,
                                          checker) -> None:
    text = card_text(say, links, question=question)
    pipe = _pipeline(_llm(text, critic), checker, debug=debug)
    result = _run(pipe, "Thanks, have a great weekend!")
    assert result.card is None
    events = _core_run(Core(_pipeline(_llm(text, critic), checker, debug=debug), debug=debug),
                       [_customer("Thanks, have a great weekend!")])
    assert not any(isinstance(e, CardEvent) for e in events)
    if debug:
        assert result.debug.outcome != "no_answer"


def test_missing_question_line_never_redirects(checker) -> None:
    text = f"SAY THIS: ok\nLINKS:\n{LINKS}\nCONFIDENCE: High — none\nASK: Research"
    result = _run(_pipeline(_llm(text, critic_json(score=2)), checker), "nice weather")
    assert result.card is None


@pytest.mark.parametrize("writer", [
    "QUESTION: q?\nSAY THIS: Diarization labels speakers. ASK: Support\n"
    f"LINKS:\n{LINKS}\nCONFIDENCE: High — none",
    "QUESTION: q?\nSAY THIS: Diarization labels speakers. **ASK:** - Support\n"
    f"LINKS:\n{LINKS}\nCONFIDENCE: High — none",
])
def test_inline_ask_never_in_shown_say_or_debug_draft(writer, checker) -> None:
    result = _run(_pipeline(_llm(writer), checker, debug=True))
    assert result.card.kind == "answer"
    assert result.card.say == "Diarization labels speakers."
    assert "ASK" not in result.debug.draft_say
    assert result.debug.ask == "Support" and result.card.ask in ("", "Support")


# ---------- (7) JSON round-trip ----------

@pytest.mark.parametrize("score", [None, 0, 6, 7.5, 9.25, 10])
def test_debug_event_round_trip_scores(score) -> None:
    event = DebugEvent(id="x", critic_score=score, threshold=7, critic_passes=None,
                       timings={"writer_ms": 12.5, "total_ms": 30})
    back = parse_event(event.to_json())
    assert back == event and back.critic_score == score
    assert json.loads(event.to_json())["critic_score"] == score
    assert back.timings == {"writer_ms": 12.5, "total_ms": 30.0}
