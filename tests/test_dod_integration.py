"""DoD scenarios through the core with the REAL checker (allowlist from sources.csv + guards).

LLM calls are faked. Skipped until engine.guards and engine.sources are present.
"""

import asyncio
import re
from pathlib import Path

import pytest

from live_answer_assist.engine.answer import CardPipeline, Prompts
from live_answer_assist.display.terminal import render_card
from live_answer_assist.engine.core import Core, aiter_events, transcript_events_from_text
from live_answer_assist.events import CardEvent, TranscriptEvent
from tests.fakes import FakeLlm, LlmCall, critic_json, instructions_text, redirects_only

guards = pytest.importorskip("live_answer_assist.engine.guards")
sources = pytest.importorskip("live_answer_assist.engine.sources")

REPO = Path(__file__).resolve().parent.parent
FIXTURES = REPO / "tests" / "fixtures" / "transcripts"

KEYTERM = "https://developers.deepgram.com/docs/keyterm"
MULTI = "https://developers.deepgram.com/docs/multichannel-vs-diarization"
WRITER_SYS = "WRITER INSTRUCTIONS"
CRITIC_SYS = "CRITIC INSTRUCTIONS"
PASS_JSON = critic_json()
FAIL_JSON = critic_json(score=4, passes=False, issues=["vague"])

PROMISE = "I can get you 20% off if you sign before December."
DEFLECT = "I can't commit to pricing on this call; your account team can follow up."


def _card(say: str, url: str | None = None, question: str = "The question") -> str:
    links = f"- Link — {url}" if url else ""
    return (
        f"QUESTION: {question}\nSAY THIS: {say}\nDETAILS:\nLINKS:\n{links}\n"
        "CONFIDENCE: High — none"
    )


KEYTERM_CARD = _card(
    "On Nova-3, use Keyterm Prompting instead of keyword boosts; pass your product names as "
    "keyterms.",
    KEYTERM,
    "Are keyword boosts still right on Nova-3?",
)


@pytest.fixture(scope="module")
def checker():
    allowlist = guards.Allowlist(sources.load_sources(REPO / "sources.csv"))
    return lambda say, links: guards.check_card(say, links, allowlist)


def _llm(writer, critic: str = PASS_JSON) -> FakeLlm:
    """Route by system prompt. `writer` may be a str or a callable(user_message) -> str."""

    def handler(call: LlmCall) -> str:
        if instructions_text(call.system) == WRITER_SYS:
            return writer(call.user) if callable(writer) else writer
        return critic

    return FakeLlm(handler=handler)


def _run(llm: FakeLlm, checker, events: list[TranscriptEvent]) -> list[CardEvent]:
    pipeline = CardPipeline(
        llm,
        knowledge_text="[S1] knowledge",
        prompts=Prompts(writer=WRITER_SYS, critic=CRITIC_SYS),
        checker=checker,
    )

    async def collect() -> list[CardEvent]:
        return [c async for c in Core(pipeline).run(aiter_events(events))]

    return asyncio.run(asyncio.wait_for(collect(), timeout=5))


def _fixture(name: str) -> list[TranscriptEvent]:
    return transcript_events_from_text((FIXTURES / name).read_text(encoding="utf-8"))


def _customer(text: str) -> list[TranscriptEvent]:
    return transcript_events_from_text(f"[Customer - Dana] {text}")


def test_question_gives_card_with_approved_link(checker):
    def writer(user: str) -> str:
        turns = [line for line in user.splitlines() if line.startswith("[")]
        return KEYTERM_CARD if "boost numbers" in turns[-1] else "NO_CARD"

    cards = _run(_llm(writer), checker, _fixture("sample_1.txt"))
    assert len(cards) == 1
    assert cards[0].say
    assert [link.url for link in cards[0].links] == [KEYTERM]


def test_docs_request_gives_url(checker):
    llm = _llm(_card("", MULTI, "Docs on multichannel"))
    cards = _run(llm, checker, _customer("Can you send me the docs on multichannel?"))
    assert len(cards) == 1
    assert [link.url for link in cards[0].links] == [MULTI]


def test_docs_request_gives_link_only_card_rendered_without_answer(checker):
    # Live-format writer output: no DETAILS, empty SAY THIS, one allowlisted link.
    writer = (
        "QUESTION: Docs for keyterm prompting\nSAY THIS:\nLINKS:\n"
        f"- Keyterm Prompting — {KEYTERM}\nCONFIDENCE: High — none"
    )
    llm = _llm(writer)
    cards = _run(llm, checker, _customer("Can you send me the docs for keyterm prompting?"))
    assert len(cards) == 1
    card = CardEvent.from_json(cards[0].to_json())
    assert card.say == ""
    assert [link.url for link in card.links] == [KEYTERM]
    critic_user = next(c.user for c in llm.calls if instructions_text(c.system) == CRITIC_SYS)
    assert "SAY THIS: \n" in critic_user and KEYTERM in critic_user
    out = render_card(card, color=False, width=80)
    assert "ANSWER" not in out and "SAY THIS" not in out
    assert f"• Keyterm Prompting — {KEYTERM}" in out


def test_small_talk_gives_no_card(checker):
    assert _run(_llm("NO_CARD"), checker, _fixture("sample_3.txt")) == []


def test_pricing_promise_gives_redirect(checker):
    assert redirects_only(_run(_llm(_card(PROMISE)), checker, _fixture("sample_2.txt")))


def test_pricing_deflection_gives_card_without_numbers(checker):
    cards = _run(_llm(_card(DEFLECT)), checker, _fixture("sample_2.txt"))
    assert cards
    for card in cards:
        assert card.say == DEFLECT
        assert not re.search(r"\d", card.say)


def test_unapproved_link_gives_redirect(checker):
    llm = _llm(_card("See this page.", "https://example.com/x"))
    assert redirects_only(_run(llm, checker, _customer("Where are the docs?")))


def test_critic_fail_gives_redirect(checker):
    llm = _llm(KEYTERM_CARD, critic=FAIL_JSON)
    assert redirects_only(_run(llm, checker, _customer("Should we still use keyword boosts?")))
