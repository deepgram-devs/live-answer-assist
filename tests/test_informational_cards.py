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
