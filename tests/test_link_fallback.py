"""T24c: a real question with no grounded answer but a clearly matching approved page gets a
link-only card (prompt addenda), and code still gates it (allowlist, critic). No network."""

from __future__ import annotations

from pathlib import Path

from live_answer_assist.engine.sources import Allowlist, load_sources
from tests.fakes import critic_json, redirects_only
from tests.test_dod_retriever import FAIL_JSON, _card, _customer, _llm, _run

REPO = Path(__file__).resolve().parent.parent
PROMPTS = REPO / "prompts"
SDK_MATRIX = "https://developers.deepgram.com/sdks/sdk-features"
QUESTION = "Does the Python SDK support async for live streaming?"


def _text(name: str) -> str:
    return " ".join((PROMPTS / name).read_text(encoding="utf-8").split())


def _allowlist() -> Allowlist:
    return Allowlist(load_sources(REPO / "sources.csv"))


def test_writer_addendum_prefers_matching_link_over_no_card() -> None:
    text = _text("live_addendum.md")
    rule = text.split("No grounded answer, but a matching page:", 1)[1].split("- Only if", 1)[0]
    assert "link-only card" in rule and "instead of NO_CARD" in rule
    assert "SDK feature matrix" in rule
    assert "Never state or hint at the answer" in rule
    assert "never a loosely related page" in rule
    assert "pricing, discounts, roadmap, release dates or SLAs (deflection card only)" in rule
    # The pricing/roadmap/SLA rules are intact.
    assert "it ALWAYS gets the deflection card" in text
    assert "LINKS stays empty on that card." in text


def test_critic_addendum_accepts_matching_link_only_card_but_still_gates() -> None:
    text = _text("live_critic_addendum.md")
    assert "a link-only card whose link clearly covers that exact ask" in text
    assert "Fail links_relevant if the link is only loosely related" in text
    assert "fail grounded if any part of the card claims the answer" in text


def test_question_without_grounded_answer_gets_link_only_card() -> None:
    writer = _card("", SDK_MATRIX, "Python SDK async for live streaming?").replace(
        "CONFIDENCE: High — none", "CONFIDENCE: Low — check async support on the matrix")
    cards = _run(_llm(writer, critic_json()), _allowlist(), None, _customer(QUESTION))
    assert len(cards) == 1
    assert cards[0].say == ""
    assert [link.url for link in cards[0].links] == [SDK_MATRIX]


def test_link_only_fallback_still_needs_the_critic_and_allowlist() -> None:
    writer = _card("", SDK_MATRIX, "Python SDK async?")
    assert redirects_only(_run(_llm(writer, FAIL_JSON), _allowlist(), None, _customer(QUESTION)))
    unapproved = _card("", "https://example.com/python-async", "Python SDK async?")
    assert redirects_only(
        _run(_llm(unapproved, critic_json()), _allowlist(), None, _customer(QUESTION))
    )
