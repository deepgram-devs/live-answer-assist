"""T19: writer/critic output limits and prompt-side rules that keep output short."""
from __future__ import annotations

import asyncio
from pathlib import Path

from live_answer_assist.engine.answer import CardPipeline, Prompts
from live_answer_assist.engine.llm import LlmResult
from tests.fakes import FakeLlm, critic_json, is_redirect
from tests.test_answer import CARD_TEXT, CONVO, KNOWLEDGE, UTTERANCE, FakeChecker

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"


def _text(name: str) -> str:
    return " ".join((PROMPTS / name).read_text(encoding="utf-8").split())


def _pipeline(llm: FakeLlm) -> CardPipeline:
    return CardPipeline(llm, knowledge_text=KNOWLEDGE,
                        prompts=Prompts(writer="W", critic="C"), checker=FakeChecker())


def test_default_output_limits_are_400() -> None:
    llm = FakeLlm(responses=[CARD_TEXT, critic_json()])
    pipeline = _pipeline(llm)
    assert (pipeline.writer_max_tokens, pipeline.critic_max_tokens) == (400, 400)
    result = asyncio.run(pipeline.run(CONVO, UTTERANCE))
    assert result.reason == "card"
    assert [c.max_tokens for c in llm.calls] == [400, 400]


def test_critic_max_tokens_at_default_limit_still_gives_redirect() -> None:
    llm = FakeLlm(responses=[CARD_TEXT, LlmResult(text=critic_json(), stop_reason="max_tokens")])
    result = asyncio.run(_pipeline(llm).run(CONVO, UTTERANCE))
    assert is_redirect(result.card)
    assert result.reason == "critic_truncated"
    assert llm.calls[1].max_tokens == 400


def test_writer_format_keeps_card_short() -> None:
    text = _text("live_addendum.md")
    assert "QUESTION: <the customer's question, one short line>" in text
    assert "<what to double-check in a few words, or none>" in text
    assert "well under 150 tokens" in text
    assert "at most 3 links" in text
    assert "stop right after the CONFIDENCE line" in text


def test_writer_list_style_questions_get_one_sentence_not_a_list() -> None:
    text = _text("live_addendum.md")
    assert '"for each model"' in text
    assert "SAY THIS is still one short sentence with the key fact" in text
    assert "Never a per-item list." in text
    # The list-style rule sits before the pricing deflection bullets.
    assert text.index("List-style questions") < text.index("Pricing, discounts, roadmap")


def test_writer_partial_exclusion_names_discounts() -> None:
    assert "never a price, discount, date or SLA from the sources." in _text("live_addendum.md")


def test_critic_reply_is_json_only_with_no_reasoning() -> None:
    text = _text("live_critic_addendum.md")
    assert "compact JSON on ONE line" in text
    assert "Start your reply with the opening brace." in text
    assert "No reasoning, preamble or explanation" in text
    assert "When passes is true, issues must be []." in text
    assert "at most 2 issues, each 12 words or fewer" in text
