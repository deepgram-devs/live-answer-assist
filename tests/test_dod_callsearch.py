"""DoD scenarios with T22 CallSearch wired exactly as cli.py does it: CallSearch is both the
pipeline retriever and the Core observer, and customer turns arrive with interim events first.
Real DocsIndex over fixture pages, real allowlist + guards; fake LLM; no network.
"""

from __future__ import annotations

import asyncio
import re

import pytest

from live_answer_assist.engine.answer import CardPipeline, Prompts
from live_answer_assist.engine.core import Core, aiter_events
from live_answer_assist.engine.docs_index import DocsIndex
from live_answer_assist.engine.guards import check_card
from live_answer_assist.engine.search import CallSearch
from live_answer_assist.events import CardEvent, TranscriptEvent
from tests.fakes import instructions_text, redirects_only
from tests.test_dod_retriever import (  # noqa: F401  (module fixtures)
    CRITIC_SYS,
    DEFLECT,
    FAIL_JSON,
    KEYTERM,
    MULTI,
    PROMISE,
    WRITER_SYS,
    _card,
    _fixture,
    _llm,
    allowlist,
    approved,
    index,
)


class CountingIndex(DocsIndex):
    def __init__(self, chunks) -> None:
        super().__init__(chunks)
        self.score_calls: list[str] = []

    def score(self, query, **kw):
        self.score_calls.append(query)
        return super().score(query, **kw)


def _with_interims(events: list[TranscriptEvent]) -> list[TranscriptEvent]:
    out: list[TranscriptEvent] = []
    for ev in events:
        if ev.speaker == "customer":
            words = ev.text.split()
            out += [TranscriptEvent(speaker="customer", text=" ".join(words[:n]),
                                    is_final=False, utterance_end=False)
                    for n in range(1, len(words))]
        out.append(ev)
    return out


def _customer(text: str) -> list[TranscriptEvent]:
    return [TranscriptEvent(speaker="customer", text=text, is_final=True, utterance_end=True)]


def _run(llm, allowlist, search: CallSearch, events: list[TranscriptEvent]) -> list[CardEvent]:
    pipeline = CardPipeline(
        llm,
        prompts=Prompts(writer=WRITER_SYS, critic=CRITIC_SYS),
        checker=lambda say, links: check_card(say, links, allowlist),
        retriever=search,
    )

    async def collect() -> list[CardEvent]:
        core = Core(pipeline, observer=search.observe)
        return [c async for c in core.run(aiter_events(_with_interims(events)))]

    return asyncio.run(asyncio.wait_for(collect(), timeout=5))


def _search(index: DocsIndex) -> CallSearch:
    # debounce 0 so every interim narrows (worst case for "no LLM on interims").
    return CallSearch(index, debounce_s=0.0)


def test_question_gives_card_with_callsearch(allowlist, index):
    llm = _llm(_card("On Nova-3, use Keyterm Prompting instead of keyword boosts.", KEYTERM))
    cards = _run(llm, allowlist, _search(index),
                 _customer("Should we still use keyword boosts on Nova-3?"))
    assert len(cards) == 1 and cards[0].say
    assert [l.url for l in cards[0].links] == [KEYTERM]
    assert f"URL: {KEYTERM}" in llm.calls[0].system[-1]["text"]
    assert len(llm.calls) == 2  # exactly one writer + one critic despite many interims


def test_docs_request_gives_url_with_callsearch(allowlist, index):
    llm = _llm(_card("", MULTI, "Docs on multichannel vs diarization"))
    cards = _run(llm, allowlist, _search(index),
                 _customer("Can you send me the docs on multichannel versus diarization?"))
    assert len(cards) == 1 and [l.url for l in cards[0].links] == [MULTI]
    assert f"URL: {MULTI}" in llm.calls[0].system[-1]["text"]


def test_small_talk_gives_no_card_with_callsearch(allowlist, index):
    llm = _llm("NO_CARD")
    assert _run(llm, allowlist, _search(index), _fixture("sample_3.txt")) == []
    assert all(instructions_text(c.system) == WRITER_SYS for c in llm.calls)  # no critic calls


def test_pricing_promise_gives_redirect_with_callsearch(allowlist, index):
    assert redirects_only(
        _run(_llm(_card(PROMISE)), allowlist, _search(index), _fixture("sample_2.txt"))
    )


def test_pricing_deflection_has_no_numbers_with_callsearch(allowlist, index):
    cards = _run(_llm(_card(DEFLECT)), allowlist, _search(index), _fixture("sample_2.txt"))
    assert cards and all(not re.search(r"\d", c.say) for c in cards)


def test_unapproved_link_rejected_with_callsearch(allowlist, index):
    llm = _llm(_card("See this page.", "https://example.com/x"))
    assert redirects_only(
        _run(llm, allowlist, _search(index), _customer("Where are the keyterm docs?"))
    )


def test_critic_fail_gives_redirect_with_callsearch(allowlist, index):
    llm = _llm(_card("Use Keyterm Prompting on Nova-3.", KEYTERM), critic=FAIL_JSON)
    assert redirects_only(_run(llm, allowlist, _search(index),
                _customer("Should we still use keyword boosts?")))


def test_utterance_end_path_does_exactly_one_search_through_core(allowlist, index):
    counting = CountingIndex(index.chunks)
    search = _search(counting)
    llm = _llm(_card("On Nova-3, use Keyterm Prompting.", KEYTERM))
    question = "Should we still use keyword boosts on Nova-3?"
    cards = _run(llm, allowlist, search, _customer(question))
    assert len(cards) == 1
    # All score() calls = interim narrowing + exactly one final search for the utterance.
    assert len(counting.score_calls) == search.interim_searches + 1
    assert counting.score_calls[-1] == question


def test_observer_error_does_not_break_card_with_callsearch(allowlist, index):
    search = _search(index)

    def broken_observe(event: TranscriptEvent) -> None:
        raise RuntimeError("observer broken")

    pipeline = CardPipeline(
        _llm(_card("On Nova-3, use Keyterm Prompting.", KEYTERM)),
        prompts=Prompts(writer=WRITER_SYS, critic=CRITIC_SYS),
        checker=lambda say, links: check_card(say, links, allowlist),
        retriever=search,
    )
    events = _with_interims(_customer("Should we still use keyword boosts on Nova-3?"))

    async def collect() -> list[CardEvent]:
        core = Core(pipeline, observer=broken_observe)
        return [c async for c in core.run(aiter_events(events))]

    cards = asyncio.run(asyncio.wait_for(collect(), timeout=5))
    assert len(cards) == 1 and [l.url for l in cards[0].links] == [KEYTERM]


@pytest.mark.parametrize("bad", [ValueError, KeyError, ZeroDivisionError])
def test_observer_any_exception_type_is_ignored(bad, allowlist, index):
    def observe(event: TranscriptEvent) -> None:
        raise bad("x")

    llm = _llm("NO_CARD")
    pipeline = CardPipeline(llm, prompts=Prompts(writer=WRITER_SYS, critic=CRITIC_SYS),
                            checker=lambda say, links: check_card(say, links, allowlist),
                            retriever=_search(index))

    async def collect() -> list[CardEvent]:
        core = Core(pipeline, observer=observe)
        return [c async for c in core.run(aiter_events(_fixture("sample_3.txt")))]

    assert asyncio.run(asyncio.wait_for(collect(), timeout=5)) == []
    assert llm.calls  # the core kept processing utterances
