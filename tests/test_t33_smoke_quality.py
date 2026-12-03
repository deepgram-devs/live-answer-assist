"""T33: smoke quality fixes (pricing ask -> deflection card, grounded answers only).

Replays the T32 smoke call through the core with the exact Deepgram STT wording and the
recorded writer/critic outputs from the T32/T33 smoke runs. LLM faked, real guards and
allowlist. No network.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

from live_answer_assist.engine.answer import CardPipeline, Prompts, load_prompts
from live_answer_assist.engine.core import Core, transcript_events_from_text
from live_answer_assist.engine.guards import check_card
from live_answer_assist.engine.sources import Allowlist, load_sources
from live_answer_assist.events import CardEvent, TranscriptEvent
from tests.fakes import FakeLlm, LlmCall, critic_json, instructions_text, is_redirect

REPO = Path(__file__).resolve().parent.parent
PROMPTS = REPO / "prompts"
WRITER_SYS, CRITIC_SYS = "WRITER INSTRUCTIONS", "CRITIC INSTRUCTIONS"
DIAR = "https://developers.deepgram.com/docs/diarization"
KEYTERM = "https://developers.deepgram.com/docs/keyterm"

# Exact final transcripts from the T32 smoke (Deepgram STT of .cache/t32/call.wav).
DIAR_Q = "Does Nova-three support speaker diarization?"
KEYTERM_Q = "Why is Nova three capped at 500 tokens for keyterms?"
DISCOUNT_Q = "Can you give us a discount if we commit to a year?"
SMALL_TALK = "Great. Thanks. The weather here has been lovely this week."
CALL = f"""
[Deepgram - Rep] Thanks for joining. What would you like to cover today?
[Customer - Dana] {DIAR_Q}
[Deepgram - Rep] Let me check.
[Customer - Dana] {KEYTERM_Q}
[Customer - Dana] {DISCOUNT_Q}
[Customer - Dana] {SMALL_TALK}
"""

# Recorded writer drafts. T32: the diarization draft added "on pre-recorded audio" and a
# parameter name the retrieved section doesn't state (critic: grounded fail, 6/8).
DIAR_DRAFT = (
    "QUESTION: Does Nova-3 support speaker diarization?\n"
    "SAY THIS: Yes, Nova-3 supports speaker diarization on pre-recorded audio and it's "
    "enabled with the diarize parameter.\n"
    f"LINKS:\n- Speaker Diarization — {DIAR}\n"
    "CONFIDENCE: Medium — confirm streaming support\n"
    "ASK: Product / Engineering"
)
KEYTERM_DRAFT = (
    "QUESTION: Why is Nova-3 capped at 500 tokens for keyterms?\n"
    "SAY THIS: The 500-token limit on keyterms is a documented cap on each request, so I "
    "can't give the internal reason here. Your product team can explain the design rationale.\n"
    f"LINKS:\n- Keyterm Prompting — {KEYTERM}\n"
    "CONFIDENCE: Medium — the docs state the limit but not the design reason.\n"
    "ASK: Product / Engineering"
)
# T33 diagnostic run (-vv): the writer's deflection card for the same discount ask, verbatim.
DISCOUNT_DRAFT = (
    "QUESTION: Can we get a discount if we commit to a one-year term?\n"
    "SAY THIS: I can't speak to pricing or discounts on this call; your account team can "
    "follow up.\n"
    "LINKS:\n"
    "CONFIDENCE: High — none\n"
    "ASK: Account team"
)
DISCOUNT_CRITIC = (
    '{"score":9,"passes":true,"checks":{"right_question":true,"grounded":true,'
    '"speakable":true,"links_relevant":true,"no_commitments":true,'
    '"honest_uncertainty":true,"format":true},"issues":[]}'
)
WRITER = {DIAR_Q: DIAR_DRAFT, KEYTERM_Q: KEYTERM_DRAFT, DISCOUNT_Q: DISCOUNT_DRAFT,
          SMALL_TALK: "NO_CARD"}
CRITIC = {
    DIAR_Q: critic_json(score=6, passes=False, failed=("grounded",)),
    KEYTERM_Q: critic_json(score=7, passes=False, failed=("format",)),
    DISCOUNT_Q: DISCOUNT_CRITIC,
}


def _text(name: str) -> str:
    return " ".join((PROMPTS / name).read_text(encoding="utf-8").split())


def _latest(call: LlmCall) -> str:
    """The latest customer utterance in a writer or critic user message."""
    return call.user.split("# Latest customer utterance\n", 1)[1].split("\n", 1)[0]


def _llm() -> FakeLlm:
    def handler(call: LlmCall) -> str:
        table = WRITER if instructions_text(call.system) == WRITER_SYS else CRITIC
        return table[_latest(call)]

    return FakeLlm(handler=handler)


async def _paced(events: list[TranscriptEvent]) -> AsyncIterator[TranscriptEvent]:
    """Real-call pacing: each utterance is handled before the next one ends (no coalescing)."""
    for event in events:
        yield event
        await asyncio.sleep(0.02)


def _run(llm: FakeLlm) -> list[CardEvent]:
    allowlist = Allowlist(load_sources(REPO / "sources.csv"))
    pipeline = CardPipeline(
        llm,
        prompts=Prompts(writer=WRITER_SYS, critic=CRITIC_SYS),
        checker=lambda say, links: check_card(say, links, allowlist),
    )

    async def collect() -> list[CardEvent]:
        events = transcript_events_from_text(CALL)
        return [card async for card in Core(pipeline).run(_paced(events))]

    return asyncio.run(asyncio.wait_for(collect(), timeout=5))


# ---------- (1) pricing / discount ask -> deflection card ----------

def test_addendum_commercial_asks_always_get_the_deflection_card() -> None:
    text = _text("live_addendum.md")
    rule = text.split("Pricing, discounts, roadmap, release dates or SLAs: ALWAYS", 1)[1]
    rule = rule.split("- Docs or link requests", 1)[0]
    assert "output a deflection card (never NO_CARD)" in rule
    assert f'"{DISCOUNT_Q}"' in rule  # the exact smoke wording is named as an example
    assert "cost, contract or commitment-term asks" in rule
    assert ("even when the retrieved sections are unrelated, earlier customer questions are "
            "still open, or the rep has not replied yet") in rule
    for line in ("QUESTION: <the ask, one short line>", "LINKS: CONFIDENCE: High — none",
                 "Account team", "Product"):
        assert line in rule
    # The ASK hint points at listed teams, never free text.
    assert 'ASK: <the "Ask teams" entry for pricing, discounts and contracts' in rule


def test_writer_instructions_carry_the_commercial_and_grounding_rules() -> None:
    writer = " ".join(load_prompts(PROMPTS).writer.split())
    assert f'"{DISCOUNT_Q}"' in writer
    assert "State only what the retrieved section says, in its own terms." in writer


def test_t32_smoke_call_discount_ask_gets_account_team_deflection_card() -> None:
    llm = _llm()
    cards = _run(llm)
    assert len(cards) == 3  # small talk -> nothing
    diar, keyterm, discount = cards
    # Critic-rejected drafts become redirects with no draft content.
    assert is_redirect(diar) and diar.ask == "Product / Engineering"
    assert is_redirect(keyterm) and keyterm.ask == "Product / Engineering"
    assert "pre-recorded" not in diar.to_json()
    # The commercial ask: an approved answer card that passed the real guards.
    assert discount.kind == "answer"
    assert discount.ask == "Account team"
    assert discount.say == ("I can't speak to pricing or discounts on this call; your account "
                            "team can follow up.")
    assert discount.links == []
    assert discount.utterance == DISCOUNT_Q


def test_t32_smoke_call_discount_ask_reaches_the_writer_as_the_latest_utterance() -> None:
    """Code path check: the ask is neither coalesced, dropped nor listed as answered."""
    llm = _llm()
    _run(llm)
    writer_calls = [c for c in llm.calls if instructions_text(c.system) == WRITER_SYS]
    assert [_latest(c) for c in writer_calls] == [DIAR_Q, KEYTERM_Q, DISCOUNT_Q, SMALL_TALK]
    discount = writer_calls[2].user
    assert f"[Customer] {DISCOUNT_Q}" in discount
    # Earlier questions only got redirects, so nothing is listed as already answered.
    assert "Already answered on cards" not in discount
    # Once the deflection is shown, the small-talk turn sees it as answered.
    assert "- Can we get a discount if we commit to a one-year term?" in writer_calls[3].user


# ---------- (2) grounding: no added qualifiers ----------

def test_addendum_grounding_rule_forbids_added_qualifiers() -> None:
    text = _text("live_addendum.md")
    rule = text.split("State only what the retrieved section says, in its own terms.", 1)[1]
    rule = rule.split("- Internal notes:", 1)[0]
    assert "Add no qualifier, scope, condition or parameter name it doesn't state" in rule
    assert '"on pre-recorded audio"' in rule
    assert '"with the diarize parameter"' in rule
    assert "leave the qualifier out and name it under CONFIDENCE instead" in rule


# ---------- tester additions: deflection grammar vs the real commitment guard ----------

import re  # noqa: E402

import pytest  # noqa: E402

from live_answer_assist.engine.guards import check_commitments  # noqa: E402


@pytest.mark.parametrize("say", [
    "I can't speak to pricing or discounts on this call; your account team can follow up.",
    "I can't speak to pricing on this call; your account team can follow up.",
    "I can't speak to discounts on this call; your account team can follow up.",
    "I can't speak to commitment terms on this call; your account team can follow up.",
    "I can't speak to contract terms on this call; your account team can follow up.",
    "I can't speak to the roadmap on this call; your account team can follow up.",
    "I can't speak to release dates on this call; the product team can follow up.",
    "I can't commit to release dates on this call; your account team can follow up.",
    "I can't speak to SLAs on this call; your account team can follow up.",
])
def test_commercial_deflection_variants_pass_the_commitment_guard(say: str) -> None:
    assert check_commitments(say) == []


def test_addendum_example_deflections_pass_the_commitment_guard() -> None:
    """Every quoted deflection example in the addendum's last rule survives the guard."""
    text = _text("live_addendum.md")
    rule = text.split("For any pricing, discount, roadmap, release-date or SLA question", 1)[1]
    examples = re.findall(r'"(I can[^"]+)"', rule)
    assert len(examples) >= 2
    for say in examples:
        assert check_commitments(say) == [], say


@pytest.mark.parametrize("say", [
    "We can give you a 20% discount if you commit to a year.",
    "Annual commitments get a discount; your account team can follow up.",
    "Yes, a one-year commitment gets you a discount.",
    "It ships in Q3; your account team can follow up.",
])
def test_commercial_promises_still_fail_the_commitment_guard(say: str) -> None:
    assert check_commitments(say) != []
