"""T59: not-covered answers route to the "No approved answer — ask: <team>" redirect.

The writer's "the docs don't cover / say / specify this" answers (alone, or followed only by a
hand-off or a request for details) become redirects even with links, never answer cards. A real
fact with a scope caveat, or a fact after the not-covered statement, still goes to the critic,
and pricing / roadmap / SLA deflections keep their deflection card. Generic wording only.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from dg_link_helper.engine.answer import CardPipeline, Prompts, is_not_covered
from dg_link_helper.engine.answer_cache import MemoryAnswerCache
from dg_link_helper.engine.guards import check_card
from dg_link_helper.engine.sources import Allowlist, load_sources
from tests.fakes import FakeLlm, LlmCall, critic_json, instructions_text, is_redirect

REPO = Path(__file__).resolve().parent.parent
DIAR = "https://developers.deepgram.com/docs/diarization"
WRITER_SYS = "WRITER INSTRUCTIONS"
CRITIC_SYS = "CRITIC INSTRUCTIONS"
UTTERANCE = "How does the widget handle very long uploads?"
QUESTION = "How are very long uploads handled?"


def card_text(say: str, links: str = "", ask: str = "Support",
              question: str = QUESTION) -> str:
    return (f"QUESTION: {question}\nSAY THIS: {say}\nLINKS:\n{links}\n"
            f"CONFIDENCE: Low — check with the team\nASK: {ask}")


def _is_writer(call: LlmCall) -> bool:
    return instructions_text(call.system) == WRITER_SYS


def _llm(writer: str, critic: str = critic_json(score=9)) -> FakeLlm:
    return FakeLlm(handler=lambda call: writer if _is_writer(call) else critic)


@pytest.fixture(scope="module")
def checker():
    allowlist = Allowlist(load_sources(REPO / "sources.csv"))
    return lambda say, links: check_card(say, links, allowlist)


def _pipeline(llm: FakeLlm, checker, **kw) -> CardPipeline:
    return CardPipeline(llm, knowledge_text="(toc)",
                        prompts=Prompts(writer=WRITER_SYS, critic=CRITIC_SYS),
                        checker=checker, **kw)


def _run(pipe: CardPipeline, utterance: str = UTTERANCE):
    return asyncio.run(pipe.run(f"[Customer] {utterance}", utterance))


def _roles(llm: FakeLlm) -> list[str]:
    return ["writer" if _is_writer(c) else "critic" for c in llm.calls]


# Each phrasing family: the exact sentence, "docs don't say X" + a hand-off or a request for
# details, and other general "the docs don't ..." main clauses (active and passive).
NOT_COVERED = [
    "The approved docs don't cover this.",
    "The docs don't say how long very long uploads take; send the request ID to support.",
    "The docs don't specify that, but the support team can check it with the request ID.",
    "The docs don't say; can you share the request ID?",
    "The docs don't cover that, so your account team can follow up.",
    "The docs do not mention who your account contact is.",
    "Unfortunately, the docs don't say anything about the other company's product.",
    "The approved sources don't address this.",
    "The streaming docs don't list that.",
    "Nothing in the approved docs covers this.",
    "The docs are silent on this.",
    "That setup isn't documented in the approved docs.",
    "Upload limits for that plan aren't covered by the docs.",
    "The docs don't have details on this; send the request ID to support.",
]

# A real docs fact first, then a scope caveat, or a fact after the not-covered statement:
# goes to the critic as an answer.
REAL_ANSWERS = [
    "The docs don't say; requests up to 2 GB work.",
    "The docs don't specify that, so it falls back to en-US.",
    "The docs don't cover the Go SDK, but the Python one shows the pattern.",
    "The docs don't say how long very long uploads take; most finish quickly.",
    "Uploads are processed in chunks; the docs don't say how long each chunk takes.",
    "Uploads are processed in chunks, but the docs don't specify a size limit.",
    "Uploads are processed in chunks, though the docs don't cover very old formats.",
    "Yes, long uploads work and the docs don't list a maximum.",
    "Long uploads work and older formats aren't covered in the docs.",
    "The docs cover this on the uploads page.",
    "Per the docs, long uploads are supported.",
    "Set the timeout option on the request.",
    "The docs don't have to be followed exactly.",
    "The docs don't give up on long uploads.",
    "The docs don't show up in search for that.",
    "",
]


@pytest.mark.parametrize("say", NOT_COVERED)
def test_not_covered_families_detected(say) -> None:
    assert is_not_covered(say)


@pytest.mark.parametrize("say", REAL_ANSWERS)
def test_real_answer_with_caveat_is_not_not_covered(say) -> None:
    assert not is_not_covered(say)


@pytest.mark.parametrize("say", [
    "I can't speak to pricing on this call; your account team can follow up.",
    "I can't commit to dates on the roadmap; I'll have your AE follow up after the call.",
])
def test_commercial_deflection_is_not_not_covered(say) -> None:
    assert not is_not_covered(say)


@pytest.mark.parametrize("say", NOT_COVERED)
@pytest.mark.parametrize("links", ["", f"- Diarization — {DIAR}"])
def test_not_covered_redirects_with_or_without_links(say, links, checker) -> None:
    llm = _llm(card_text(say, links))
    result = _run(_pipeline(llm, checker))
    card = result.card
    assert is_redirect(card) and result.reason == "not_covered"
    assert card.ask == "Support" and card.question == QUESTION
    assert _roles(llm) == ["writer"]  # no critic call
    blob = json.dumps({k: v for k, v in card.to_dict().items() if k != "utterance"})
    assert DIAR not in blob and "Diarization" not in blob and say not in blob


@pytest.mark.parametrize("say", REAL_ANSWERS[:9])
def test_real_answer_with_caveat_stays_an_answer_card(say, checker) -> None:
    llm = _llm(card_text(say, f"- Diarization — {DIAR}"))
    result = _run(_pipeline(llm, checker))
    assert result.reason == "card" and result.card.kind == "answer"
    assert result.card.say == say and [link.url for link in result.card.links] == [DIAR]
    assert _roles(llm) == ["writer", "critic"]


def test_pricing_deflection_keeps_its_deflection_card(checker) -> None:
    say = "I can't speak to pricing on this call; your account team can follow up."
    llm = _llm(card_text(say, ask="Account team", question="Is there a volume discount?"))
    result = _run(_pipeline(llm, checker), "Is there a volume discount for us?")
    assert result.reason == "card"
    assert result.card.kind == "answer" and result.card.say == say
    assert result.card.ask == "Account team"


MIXED_DEFLECTION = ("The docs don't cover that; I can't speak to pricing, your account team "
                    "can follow up.")
# Names the commercial topic in the not-covered part: the commitment guard drops it, as before.
MIXED_DEFLECTION_TOPIC = ("The docs don't cover discounts; I can't speak to pricing, your "
                          "account team can follow up.")


@pytest.mark.parametrize("say", [MIXED_DEFLECTION, MIXED_DEFLECTION_TOPIC])
def test_not_covered_plus_deflection_is_not_not_covered(say) -> None:
    assert not is_not_covered(say)


def _deflection_run(say: str, checker):
    llm = _llm(card_text(say, ask="Account team",
                         question="Is there a discount for a longer commitment?"))
    return llm, _run(_pipeline(llm, checker), "Is there a discount if we commit longer?")


def test_not_covered_plus_deflection_keeps_the_deflection_card(checker) -> None:
    llm, result = _deflection_run(MIXED_DEFLECTION, checker)
    assert result.reason == "card"
    assert result.card.kind == "answer" and result.card.say == MIXED_DEFLECTION
    assert result.card.ask == "Account team"
    assert _roles(llm) == ["writer", "critic"]


def test_not_covered_naming_a_commercial_topic_keeps_its_guard_path(checker) -> None:
    # Unchanged by T59: the commitment guard (not the not-covered route) handles it.
    llm, result = _deflection_run(MIXED_DEFLECTION_TOPIC, checker)
    assert result.reason.startswith("checks_failed")
    assert is_redirect(result.card) and result.card.ask == "Account team"
    assert _roles(llm) == ["writer"]


def test_cached_not_covered_card_is_not_served(checker) -> None:
    # An entry stored before T59 (a not-covered answer with a link) is a miss, then redirects.
    stale = {"question": QUESTION, "say": "The approved docs don't cover this.",
             "links": [{"title": "Diarization", "url": DIAR}], "confidence": 0.3,
             "ask": "Support"}

    class Stale(MemoryAnswerCache):
        def get(self, scope, key):
            return dict(stale)

    llm = _llm(card_text("The approved docs don't cover this.", f"- Diarization — {DIAR}"))
    pipe = _pipeline(llm, checker, answer_cache=Stale())
    result = _run(pipe)
    assert pipe.answer_cache_stats.misses == 1 and pipe.answer_cache_stats.hits == 0
    assert is_redirect(result.card) and result.reason == "not_covered"


@pytest.mark.parametrize("links", ["", f"- Diarization — {DIAR}"])
def test_debug_event_shows_the_not_covered_route(links, checker) -> None:
    say = "The docs don't say; the support team can check the request ID."  # hand-off tail
    llm = _llm(card_text(say, links))
    result = _run(_pipeline(llm, checker, debug=True))
    debug = result.debug
    assert debug.outcome == "no_answer" and debug.reason == "not_covered"
    assert debug.id == result.card.id
    assert result.card.reason == "not_covered"


def test_addendum_limits_not_covered_to_real_deepgram_questions() -> None:
    raw = (REPO / "prompts" / "live_addendum.md").read_text(encoding="utf-8")
    text = " ".join(raw.split())
    assert ("Use it only for a real question or request about Deepgram, its products, docs, "
            "the customer's account or the deal.") in text
    assert ("Personal questions, scheduling, pleasantries and call logistics stay NO_CARD."
            in text)
    # The scope rule follows the exact not-covered sentence it limits.
    assert text.index('exactly "The approved docs don\'t cover this." with LINKS empty') \
        < text.index("Use it only for a real question")
