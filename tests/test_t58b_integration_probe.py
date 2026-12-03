"""Integration checks for the tightened commitment guard and the deepgram.com plain-email
exemption, driven through the card pipeline (fresh drafts, speculative runs, answer-cache hits),
FAQ knowledge stripping and the writer's double-check note. Mocked LLM, real guards, real
sources.csv allowlist. No network.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from live_answer_assist.engine.answer import CardPipeline, Prompts, card_note
from live_answer_assist.engine.answer_cache import MemoryAnswerCache
from live_answer_assist.engine.faq import OMITTED_MARKER, strip_commitments
from live_answer_assist.engine.guards import check_card, check_commitments
from live_answer_assist.engine.sources import Allowlist, load_sources
from live_answer_assist.engine.speculation import SPECULATIVE_EFFECTS, DeferredEffects
from tests.fakes import FakeLlm, LlmCall, critic_json, instructions_text, is_redirect

REPO = Path(__file__).resolve().parent.parent
DIAR = "https://developers.deepgram.com/docs/diarization"
WRITER_SYS = "WRITER INSTRUCTIONS"
CRITIC_SYS = "CRITIC INSTRUCTIONS"
QUESTION = "Does Nova-3 support diarization?"

# Newly caught by the tightened guard: each must drop a card.
NEW_PROMISES = [
    "Growth plan gives 20% lower rates.",
    "You would pay 30% less on the Growth plan.",
    "Switching saves you up to 25% on your bill.",
    "Nova-3 Medical is GA as of March 2026.",
    "Streaming diarization ships in Q3.",
    "The Windows SDK is coming in H2.",
    "It launches in early 2027.",
]
# Already caught before the tightening (pricing / roadmap / SLA): must still drop a card.
OLD_PROMISES = [
    "We can give you 20% off.",
    "It costs $0.0043 per minute.",
    "That will be available by June.",
    "We guarantee 99.99% uptime.",
]
SAFE = "Yes, Nova-3 supports speaker diarization for pre-recorded and streaming audio."


def _allowlist() -> Allowlist:
    return Allowlist(load_sources(REPO / "sources.csv"))


def _checker():
    allowlist = _allowlist()
    return lambda say, links: check_card(say, links, allowlist)


def _card(say: str, links: str = f"- Diarization: {DIAR}") -> str:
    return (f"QUESTION: {QUESTION}\nSAY THIS: {say}\nLINKS:\n{links}\n"
            "CONFIDENCE: High\nASK: Research")


def _llm(writer: str, critic: str = critic_json()) -> FakeLlm:
    def handler(call: LlmCall) -> str:
        return writer if instructions_text(call.system) == WRITER_SYS else critic
    return FakeLlm(handler=handler)


def _pipeline(llm: FakeLlm, **kw: Any) -> CardPipeline:
    return CardPipeline(llm, knowledge_text="(toc)",
                        prompts=Prompts(writer=WRITER_SYS, critic=CRITIC_SYS),
                        checker=_checker(), **kw)


def _run(pipe: CardPipeline, utterance: str = QUESTION):
    return asyncio.run(pipe.run(f"[Customer] {utterance}", utterance))


# ---------- guard unit level ----------

@pytest.mark.parametrize("say", NEW_PROMISES + OLD_PROMISES)
def test_promises_fail_check_card(say: str) -> None:
    assert not check_card(say, [], _allowlist()).ok
    assert check_commitments(say)


@pytest.mark.parametrize("say", [
    "Email security@deepgram.com for the SOC 2 report.",
    "Contact support@deepgram.com if the key stops working.",
    "Reach the team at sales.ops@us.deepgram.com.",
])
def test_deepgram_plain_email_passes(say: str) -> None:
    assert check_card(say, [], _allowlist()).ok


@pytest.mark.parametrize("say", [
    "Email security@evil.io for the report.",
    "Email security@deepgram.com.evil.io for the report.",
    "Email evil.io@deepgram.com for the report.",
    "Use mailto:security@deepgram.com.",
    "Email security@deepgram.com:8080 now.",
    "Email security@deepgram.com/reset now.",
    "Email security@deepgram.com?x=1 now.",
])
def test_other_emails_still_rejected(say: str) -> None:
    assert not check_card(say, [], _allowlist()).ok


# ---------- answer pipeline (fresh draft) ----------

@pytest.mark.parametrize("say", NEW_PROMISES + OLD_PROMISES)
def test_pipeline_turns_promise_into_redirect_without_draft(say: str) -> None:
    llm = _llm(_card(say))
    result = _run(_pipeline(llm))
    card = result.card
    assert card is not None and is_redirect(card)
    assert card.say == "" and card.links == []
    assert say not in card.to_json()


def test_pipeline_shows_card_with_deepgram_email() -> None:
    say = "Yes. For the SOC 2 report, email security@deepgram.com."
    result = _run(_pipeline(_llm(_card(say))))
    assert result.card is not None and result.card.kind == "answer"
    assert result.card.say == say
    assert [link.url for link in result.card.links] == [DIAR]


def test_pipeline_redirects_card_with_suffixed_email() -> None:
    result = _run(_pipeline(_llm(_card("Email security@deepgram.com:8080 for it."))))
    assert result.card is not None and is_redirect(result.card)


def test_pipeline_safe_card_unchanged() -> None:
    result = _run(_pipeline(_llm(_card(SAFE))))
    assert result.card is not None and result.card.kind == "answer" and result.card.say == SAFE


# ---------- speculative run ----------

def test_speculative_run_also_drops_promise() -> None:
    pipe = _pipeline(_llm(_card(NEW_PROMISES[0])))

    async def go():
        SPECULATIVE_EFFECTS.set(DeferredEffects())
        return await pipe.run(f"[Customer] {QUESTION}", QUESTION)

    result = asyncio.run(go())
    assert result.card is not None and is_redirect(result.card) and result.card.say == ""


# ---------- answer cache hit re-runs the tightened guard ----------

class _StaleCache(MemoryAnswerCache):
    """Returns an entry stored before the tightening whose text the new guard rejects."""

    def __init__(self, say: str) -> None:
        super().__init__()
        self._say = say

    def get(self, scope: str, key: str) -> dict[str, Any]:
        return {"question": QUESTION, "say": self._say,
                "links": [{"title": "Diarization", "url": DIAR}],
                "confidence": 0.9, "ask": "Research"}


@pytest.mark.parametrize("stale", [NEW_PROMISES[0], NEW_PROMISES[3],
                                   "Email security@deepgram.com:8080 for it."])
def test_stale_cache_entry_rejected_by_new_guard(stale: str) -> None:
    llm = _llm(_card(SAFE))
    pipe = _pipeline(llm, answer_cache=_StaleCache(stale))
    result = _run(pipe)
    assert result.card is not None and not result.card.cached
    assert result.card.say == SAFE and len(llm.calls) == 2  # fell through to writer + critic


def test_cache_entry_with_deepgram_email_is_used() -> None:
    say = "For the SOC 2 report, email security@deepgram.com."
    llm = _llm(_card(SAFE))
    result = _run(_pipeline(llm, answer_cache=_StaleCache(say)))
    assert result.card is not None and result.card.cached and result.card.say == say
    assert llm.calls == []


# ---------- FAQ knowledge and the double-check note ----------

def test_faq_strips_new_promise_sentences_keeps_email() -> None:
    text = ("Nova-3 supports diarization. Growth plan gives 20% lower rates. "
            "Streaming diarization ships in Q3. Email security@deepgram.com for details.")
    out = strip_commitments(text)
    assert "20%" not in out and "Q3" not in out
    assert "Nova-3 supports diarization." in out
    assert "security@deepgram.com" in out
    assert out.endswith(OMITTED_MARKER)


@pytest.mark.parametrize("note", ["Check: Growth plan gives 20% lower rates.",
                                  "Verify it ships in Q3."])
def test_card_note_drops_new_promises(note: str) -> None:
    assert card_note(note) == ""
