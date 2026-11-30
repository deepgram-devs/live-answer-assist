"""T59: not-covered answers route to the "No approved answer — ask: <team>" redirect.

The writer's "the docs don't cover / say / specify this" answers become redirects (even with
links, even after a critic pass), never answer cards. A real fact with a scope caveat stays an
answer, and pricing / roadmap / SLA deflections keep their deflection card. Generic wording only.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from dg_link_helper.engine import answer as answer_mod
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


# Each phrasing family: the exact sentence, "docs don't say X" + side fact or a request for
# details, and other general "the docs don't ..." main clauses (active and passive).
NOT_COVERED = [
    "The approved docs don't cover this.",
    "The docs don't say how long very long uploads take; most finish quickly.",
    "The docs don't specify that, but the support team can check it with the request ID.",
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

# A real docs fact first, then a scope caveat: stays an answer.
REAL_ANSWERS = [
    "Uploads are processed in chunks; the docs don't say how long each chunk takes.",
    "Uploads are processed in chunks, but the docs don't specify a size limit.",
    "Uploads are processed in chunks, though the docs don't cover very old formats.",
    "Yes, long uploads work and the docs don't list a maximum.",
    "Long uploads work and older formats aren't covered in the docs.",
    "The docs cover this on the uploads page.",
    "Per the docs, long uploads are supported.",
    "Set the timeout option on the request.",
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


@pytest.mark.parametrize("say", REAL_ANSWERS[:5])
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


def test_critic_approved_not_covered_card_still_redirects(checker, monkeypatch) -> None:
    # Belt and braces: even if the pre-critic shortcut misses, the post-critic check routes it.
    real = answer_mod.is_not_covered
    calls = []

    def first_misses(say: str) -> bool:
        calls.append(say)
        return False if len(calls) == 1 else real(say)

    monkeypatch.setattr(answer_mod, "is_not_covered", first_misses)
    llm = _llm(card_text("The approved docs don't cover this.", f"- Diarization — {DIAR}"),
               critic_json(score=10))
    result = _run(_pipeline(llm, checker))
    assert _roles(llm) == ["writer", "critic"]
    assert is_redirect(result.card) and result.reason == "not_covered"
    assert len(calls) == 2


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
    say = "The docs don't say; the support team can check the request ID."
    llm = _llm(card_text(say, links))
    result = _run(_pipeline(llm, checker, debug=True))
    debug = result.debug
    assert debug.outcome == "no_answer" and debug.reason == "not_covered"
    assert debug.id == result.card.id
    assert result.card.reason == "not_covered"
