"""T28 edge cases (tester): no draft content in redirects, ASK parsing, gate, cache stability."""

from __future__ import annotations

import asyncio
import json

import pytest

from live_answer_assist.display.terminal import render_card
from live_answer_assist.engine.answer import CardPipeline, Prompts, parse_card
from live_answer_assist.engine.routing import DEFAULT_TEAM, Routing
from live_answer_assist.events import EventError, parse_event
from tests.fakes import FakeLlm, LlmCall, critic_json, is_redirect
from tests.test_no_answer import (  # noqa: F401  (checker is a fixture)
    CRITIC_SYS,
    DIAR,
    EVIL,
    WRITER_SYS,
    _llm,
    _pipeline,
    _roles,
    _run,
    card_text,
    checker,
)


def _blob(card) -> str:
    """Everything a display could show (utterance is raw and never rendered as-is)."""
    return json.dumps({k: v for k, v in card.to_dict().items() if k != "utterance"})


# ---------- (1) no draft content can reach a redirect ----------

def test_link_only_draft_with_unapproved_url_gives_redirect_without_url(checker) -> None:
    llm = _llm(card_text("", f"- Secret pricing — {EVIL}", ask="Account team"))
    result = _run(_pipeline(llm, checker), "Can you send me the pricing sheet?")
    assert is_redirect(result.card) and result.card.ask == "Account team"
    assert result.reason.startswith("checks_failed")
    assert _roles(llm) == ["writer"]
    for leaked in ("evil.example.com", "Secret pricing"):
        assert leaked not in _blob(result.card)
        assert leaked not in render_card(result.card)


def test_redirect_question_line_is_display_safe(checker) -> None:
    question = "Why\x1b[2J does it fail\x07? see https://evil.example.com/x or a@b.com"
    llm = _llm(card_text("The approved docs don't cover this.", question=question))
    card = _run(_pipeline(llm, checker)).card
    assert is_redirect(card)
    assert "\x1b" not in card.question and "\x07" not in card.question
    assert "evil.example.com" not in card.question and "a@b.com" not in card.question
    assert "[link]" in card.question


def test_partial_answer_with_gap_still_goes_to_the_critic(checker) -> None:
    say = "Nova-3 supports Japanese, but the docs don't cover filler words."
    llm = _llm(card_text(say, ask="Research"))
    result = _run(_pipeline(llm, checker))
    assert _roles(llm) == ["writer", "critic"]
    assert result.card.kind == "answer" and result.card.say == say


# ---------- threshold gate (critic.passes is not the gate) ----------

@pytest.mark.parametrize(("score", "kind"), [(7, "no_answer"), (8, "answer"), (10, "answer")])
def test_score_threshold_gates_even_when_critic_says_passes(score, kind, checker) -> None:
    llm = _llm(card_text("Nova-3 handles Japanese.", f"- Diarization — {DIAR}"),
               critic_json(score=score, passes=True))
    card = _run(_pipeline(llm, checker)).card
    assert card.kind == kind
    if kind == "no_answer":
        assert is_redirect(card) and "Nova-3 handles" not in _blob(card)


# ---------- (2) not a question / no draft -> nothing ----------

@pytest.mark.parametrize("writer", ["NO_CARD\nASK: Research", "ASK: Research", "", "   \n"])
def test_no_card_or_ask_only_output_gives_nothing(writer, checker) -> None:
    result = _run(_pipeline(_llm(writer), checker), "Cool, thanks.")
    assert result.card is None


# ---------- (4) ASK formatting ----------

@pytest.mark.parametrize(("line", "team"), [
    ("**ASK:** Research", "Research"),
    ("ask: support", "Support"),
    ("ASK:   Security  /  Compliance  ", "Security / Compliance"),
    ("ASK: Research\x1b[2J https://evil.example.com", DEFAULT_TEAM),
    ("ASK: Research or Support", DEFAULT_TEAM),
    ("ASK:\n- Research", None),  # odd formatting: any listed team is fine, never free text
])
def test_ask_formatting_resolves_to_a_listed_team(line, team, checker) -> None:
    text = card_text("The approved docs don't cover this.", ask=None) + "\n" + line
    card = _run(_pipeline(_llm(text), checker)).card
    assert is_redirect(card)
    assert card.ask in Routing().names
    if team is not None:
        assert card.ask == team
    assert "ASK" not in card.question


def test_ask_line_after_confidence_does_not_leak_into_say(checker) -> None:
    text = card_text("Nova-3 handles Japanese.", f"- Diarization — {DIAR}", ask="Research")
    card = _run(_pipeline(_llm(text), checker)).card
    assert card.kind == "answer"
    assert "ASK" not in card.say and "Research" not in card.say


def test_inline_ask_on_say_line_never_reaches_say() -> None:
    draft = parse_card("QUESTION: q\nSAY THIS: Foo works. ASK: Research\nLINKS:\n"
                       "CONFIDENCE: High — none")
    assert "ASK" not in draft.say
    assert draft.say == "Foo works."
    assert Routing().resolve(draft.ask) == "Research"


@pytest.mark.parametrize("writer", [
    "QUESTION: q\nSAY THIS: Foo works. **ASK:** Support\nLINKS:\nCONFIDENCE: High — none",
    "QUESTION: q\nSAY THIS: Foo\nworks. ASK: Support\nLINKS:\nCONFIDENCE: High — none",
    "QUESTION: q\nSAY THIS: Foo works.\nLINKS:\nCONFIDENCE: High — none ASK: Support",
    "QUESTION: q ASK: Support\nSAY THIS: Foo works.\nLINKS:\nCONFIDENCE: High — none",
])
def test_inline_ask_is_cut_from_say_confidence_and_question(writer) -> None:
    draft = parse_card(writer)
    assert "ASK" not in draft.say and "Support" not in draft.say
    assert "ASK" not in draft.question and "ASK" not in draft.confidence_note
    assert draft.say == "Foo works."
    assert Routing().resolve(draft.ask) == "Support"


def test_ask_line_wins_over_inline_ask() -> None:
    draft = parse_card("QUESTION: q\nSAY THIS: Foo works. ASK: Support\nLINKS:\n"
                       "CONFIDENCE: High — none\nASK: Research")
    assert draft.say == "Foo works."
    assert Routing().resolve(draft.ask) == "Research"


def test_lowercase_ask_inside_an_answer_is_kept() -> None:
    draft = parse_card("QUESTION: q\nSAY THIS: Just ask: is diarization on?\nLINKS:\n"
                       "CONFIDENCE: High — none")
    assert draft.say == "Just ask: is diarization on?"


def test_inline_ask_reaches_the_redirect_card(checker) -> None:
    text = card_text("The approved docs don't cover this. ASK: Security / Compliance", ask=None)
    card = _run(_pipeline(_llm(text), checker)).card
    assert is_redirect(card) and card.ask == "Security / Compliance"


@pytest.mark.parametrize(("raw", "team"), [
    ("- Research", "Research"),
    ("* Support", "Support"),
    ("• Product", "Product"),
    ("  -   Security / Compliance", "Security / Compliance"),
    ("-Research", DEFAULT_TEAM),  # not a bullet: no space after the dash
])
def test_resolve_strips_a_leading_bullet(raw, team) -> None:
    assert Routing().resolve(raw) == team


# ---------- (b) "QUESTION: none" is no question: never a redirect ----------

@pytest.mark.parametrize("value", ["none", "None", "n/a", "N/A", "-", "(none)"])
def test_empty_question_value_counts_as_empty(value) -> None:
    draft = parse_card(f"QUESTION: {value}\nSAY THIS: Foo works.\nLINKS:\n"
                       "CONFIDENCE: High — none")
    assert draft.question == ""


@pytest.mark.parametrize("writer", [
    "QUESTION: none\nSAY THIS: none\nLINKS:\nCONFIDENCE: Low — none\nASK: Research",
    "QUESTION: n/a\nSAY THIS:\nLINKS:\n- none\nCONFIDENCE: Low — none",
    "QUESTION: (none)\nSAY THIS: -\nLINKS:\nCONFIDENCE: Low — none\nASK: Support",
])
def test_empty_card_without_a_real_question_gives_nothing(writer, checker) -> None:
    llm = _llm(writer)
    result = _run(_pipeline(llm, checker), "Cool, thanks, that's great.")
    assert result.card is None and result.fallback is None
    assert _roles(llm) == ["writer"]


@pytest.mark.parametrize(("say", "links", "critic"), [
    ("Glad that helped!", "", critic_json(score=3, passes=False, failed=("right_question",))),
    ("We give a 20% discount if you sign today.", "", critic_json()),
    ("Sure.", f"- Secret — {EVIL}", critic_json()),
    ("Glad that helped!", "", RuntimeError("critic down")),
])
def test_small_talk_draft_without_question_never_redirects(say, links, critic,
                                                           checker) -> None:
    text = card_text(say, links, ask="Support", question="none")
    result = _run(_pipeline(_llm(text, critic), checker), "Cool, thanks, that's great.")
    assert result.card is None
    assert result.fallback is None


def test_empty_card_with_a_real_question_still_redirects(checker) -> None:
    text = card_text("none", ask="Research")
    card = _run(_pipeline(_llm(text), checker)).card
    assert is_redirect(card) and card.ask == "Research"


# ---------- (5) events ----------

def test_parse_event_rejects_unknown_kind_and_no_answer_with_content() -> None:
    base = {"type": "card", "v": 1, "id": "x", "question": "q"}
    with pytest.raises(EventError, match="kind"):
        parse_event(json.dumps({**base, "kind": "redirect"}))
    with pytest.raises(EventError, match="no_answer"):
        parse_event(json.dumps({**base, "kind": "no_answer", "ask": "R", "say": "leak"}))
    with pytest.raises(EventError, match="no_answer"):
        parse_event(json.dumps({**base, "kind": "no_answer", "ask": "R",
                                "links": [{"title": "T", "url": DIAR}]}))


# ---------- (7) cached writer block is stable across the run ----------

def test_writer_system_identical_for_warmup_and_every_call(checker) -> None:
    def handler(call: LlmCall) -> str:
        if "# Card to review" in call.user:
            return critic_json()
        return card_text("Nova-3 handles Japanese.", f"- Diarization — {DIAR}")

    llm = FakeLlm(handler=handler)
    pipe = CardPipeline(llm, knowledge_text="(toc)",
                        prompts=Prompts(writer=WRITER_SYS, critic=CRITIC_SYS), checker=checker)
    assert asyncio.run(pipe.warm_up()).ok
    _run(pipe, "Does Nova-3 do Japanese?")
    _run(pipe, "And what about Korean filler words?")
    writer_systems = [json.dumps(c.system, sort_keys=True) for c in llm.calls
                      if any(WRITER_SYS in b.get("text", "") for b in c.system
                             if isinstance(b, dict))]
    assert len(writer_systems) == 3
    cached = [json.loads(s)[:2] for s in writer_systems]  # toc + instructions blocks
    assert all(c == cached[0] for c in cached)
    assert cached[0][1]["text"].endswith(Routing().prompt_text())
