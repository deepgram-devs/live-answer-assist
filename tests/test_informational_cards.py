"""T18: cards are information, not scripts (prompt addendum and display label checks)."""
from __future__ import annotations

import re
from pathlib import Path

from dg_link_helper.display.terminal import render_card
from dg_link_helper.engine.guards import check_commitments
from dg_link_helper.events import CardEvent

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"
REP_ACTIONS = ("on my screen", "here's the doc", "let me show you", "walk you through",
               "I'll send", "send it over")
NEVER_SAY = "SAY THIS never describes what the reader will do:"
DEFLECTION = "For any pricing, discount, roadmap, release-date or SLA question"


def _text(name: str) -> str:
    return " ".join((PROMPTS / name).read_text(encoding="utf-8").split())


def _never_say_sentence(text: str) -> tuple[str, str]:
    before, rest = text.split(NEVER_SAY, 1)
    sentence, after = rest.split("Just the information.", 1)
    return before + after, sentence


def test_rep_action_phrases_only_in_never_say_list() -> None:
    outside, sentence = _never_say_sentence(_text("live_addendum.md"))
    for phrase in REP_ACTIONS:
        assert phrase in sentence, phrase
        assert phrase.lower() not in outside.lower(), phrase


def test_after_the_call_outside_never_list_only_in_deflection_example() -> None:
    outside, _ = _never_say_sentence(_text("live_addendum.md"))
    head, deflection = outside.split(DEFLECTION, 1)
    assert "after the call" not in head


def test_critic_addendum_has_no_stale_35_word_limit() -> None:
    critic = _text("live_critic_addendum.md")
    assert "35 words" not in critic
    assert "25 words" in critic
    assert "35 words" not in _text("live_addendum.md")


def test_deflection_examples_still_pass_commitment_guard() -> None:
    deflection = _text("live_addendum.md").split(DEFLECTION, 1)[1]
    examples = [q for q in re.findall(r'"([^"]+)"', deflection) if len(q.split()) >= 5]
    assert examples
    for example in examples:
        assert check_commitments(example) == [], example


def test_display_never_shows_say_this_label() -> None:
    card = CardEvent(id="c1", question="What is diarization?",
                     say="It labels which speaker said each word.", links=[],
                     confidence=0.9, latency_ms=1200, utterance="What is diarization?")
    out = render_card(card, color=True)
    assert "SAY THIS" not in out
    assert "ANSWER:" in out


def test_writer_replaces_confirm_and_follow_up_example() -> None:
    text = _text("live_addendum.md")
    assert ('This replaces the low-confidence example "Good question, let me confirm and '
            'follow up" in the prompt above: never use it, it is a rep action.') in text
    assert "The approved docs don't cover this." in text


def test_say_this_definition_flags_empty_for_docs_up_front() -> None:
    text = _text("live_addendum.md")
    first_bullet = text.split("- ", 1)[1].split(" - ", 1)[0]
    assert first_bullet.startswith(
        "SAY THIS (empty for docs/link requests, see below) is information for the reader")


def test_critic_allows_account_team_or_ae_hand_off_on_deflection() -> None:
    text = _text("live_critic_addendum.md")
    assert "a hand-off to the account team or AE is fine and passes speakable" in text
    assert '"your account team can follow up"' in text
    assert '"I\'ll have your AE follow up"' in text


def test_critic_fails_empty_say_this_on_non_docs_question() -> None:
    text = _text("live_critic_addendum.md")
    assert ("Fail right_question when SAY THIS is empty but the latest customer utterance "
            "is NOT a docs or link request") in text
    for example in ('"what is X"', '"how does it work"', '"which should we use"'):
        assert example in text
