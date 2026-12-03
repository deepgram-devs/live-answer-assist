"""T50 tester adversarial cases: quote check on must fail closed (mocked LLM, no network).

Covers: quotes spanning a SEGMENT_BREAK (incl. exactly 8 words straddling the gap and the
marker's own words), quotes matching only `[S#]` / `URL:` / `Topic:` / `## heading` lines
(long enough to pass the 8-word rule if they were body text), 8-word quotes crossing two
different pages' chunks (docs -> docs, docs -> extra source, docs -> FAQ), headless chunks with
unknown seq, and a deflection-looking SAY that states a negative fact.
"""

from __future__ import annotations

from typing import Sequence

import pytest

from live_answer_assist.engine.answer import format_retrieved, format_retrieved_quotable
from live_answer_assist.engine.docs_index import Chunk
from live_answer_assist.engine.guards import is_deflection
from live_answer_assist.engine.quote import MIN_FRAGMENT_WORDS, SEGMENT_BREAK
from tests.fakes import is_redirect
from tests.test_quote_t50 import (  # noqa: F401  (checker is a fixture)
    FakeRetriever,
    _llm,
    _pipeline,
    _run,
    _verify,
    card_text,
    checker,
)

URL_A = "https://developers.deepgram.com/docs/diarization"
URL_B = "https://developers.deepgram.com/docs/summarization"
# Ten-word sentences so a 4+4 straddle is exactly MIN_FRAGMENT_WORDS words.
A0 = "Alpha bravo charlie delta echo foxtrot golf hotel india juliet."
A2 = "Kilo lima mike november oscar papa quebec romeo sierra tango."
B0 = "Uniform victor whiskey xray yankee zulu amber bronze copper dune."
STRADDLE_A0_A2 = "golf hotel india juliet. Kilo lima mike november"
STRADDLE_A_B = "golf hotel india juliet. Uniform victor whiskey xray"
LONG_TITLE = "Speaker labels for every word in the streaming transcript response"
LONG_HEADING = "How speaker labels are attached to every word in results"
LONG_TOPIC = "Speech to text features for streaming and pre recorded audio"


def _quotable(chunks: Sequence[Chunk]) -> str:
    return format_retrieved_quotable(chunks, 3500)[2]


def _ok(quote: str, chunks: Sequence[Chunk]) -> bool:
    return _verify(quote, _quotable(chunks)).ok


def test_straddle_is_exactly_the_minimum_length():
    assert len(STRADDLE_A0_A2.split()) == MIN_FRAGMENT_WORDS
    assert len(STRADDLE_A_B.split()) == MIN_FRAGMENT_WORDS


# ---------- SEGMENT_BREAK ----------

def test_eight_word_quote_across_segment_break_rejected():
    gap = [Chunk(url=URL_A, title="T", text=A0, seq=0), Chunk(url=URL_A, title="T", text=A2, seq=2)]
    assert SEGMENT_BREAK in _quotable(gap)
    assert not _ok(STRADDLE_A0_A2, gap)
    # Control: the same straddle passes when the chunks really are adjacent.
    adjacent = [Chunk(url=URL_A, title="T", text=A0, seq=0),
                Chunk(url=URL_A, title="T", text=A2, seq=1)]
    assert _ok(STRADDLE_A0_A2, adjacent)


@pytest.mark.parametrize("quote", [
    "golf hotel india juliet segment break Kilo lima mike november",  # marker words as glue
    "golf hotel india juliet \x00segment break\x00 Kilo lima mike november",  # raw marker
    "segment break",
    "india juliet. Kilo lima mike november oscar papa",
])
def test_marker_text_cannot_bridge_the_gap(quote):
    gap = [Chunk(url=URL_A, title="T", text=A0, seq=0), Chunk(url=URL_A, title="T", text=A2, seq=2)]
    assert not _ok(quote, gap)


def test_unknown_seq_headless_chunks_are_never_stitched():
    chunks = [Chunk(url=URL_A, title="T", text=A0, seq=-1),
              Chunk(url=URL_A, title="T", text=A2, seq=-1)]
    assert not _ok(STRADDLE_A0_A2, chunks)
    assert _ok(A0, chunks) and _ok(A2, chunks)


def test_duplicate_seq_headless_chunks_are_not_stitched():
    chunks = [Chunk(url=URL_A, title="T", text=A0, seq=3),
              Chunk(url=URL_A, title="T", text=A2, seq=3)]
    assert not _ok(STRADDLE_A0_A2, chunks)


def test_pipeline_rejects_eight_word_straddle_over_gap(checker):
    gap = [Chunk(url=URL_A, title="T", text=A0, seq=0), Chunk(url=URL_A, title="T", text=A2, seq=2)]
    llm = _llm(card_text("Yes, it does that.", quote=STRADDLE_A0_A2))
    result = _run(_pipeline(llm, checker, retriever=FakeRetriever(gap)))
    assert is_redirect(result.card) and result.card.reason == "quote_not_found"
    assert len(llm.calls) == 1  # no critic call
    assert "Yes, it does that." not in result.card.to_json()


# ---------- header-only quotes ----------

HEADER_CHUNKS = [
    Chunk(url=URL_A, title=LONG_TITLE, text=A0, topic=LONG_TOPIC, heading=LONG_HEADING, seq=1),
]


@pytest.mark.parametrize("quote", [
    LONG_TITLE,
    f"[S1] {LONG_TITLE}",
    LONG_HEADING,
    f"## {LONG_HEADING}",
    LONG_TOPIC,
    f"Topic: {LONG_TOPIC}",
    f"URL: {URL_A}",
    f"{LONG_HEADING} {A0}",  # heading glued onto the body
    f"{LONG_TOPIC} ... {LONG_HEADING}",  # two header-only parts joined by an ellipsis
    f"in the streaming transcript response {URL_A} Speech to text features",  # title->topic
])
def test_header_and_heading_lines_are_not_quotable(quote):
    block = format_retrieved(HEADER_CHUNKS, 3500)[0]
    assert LONG_TITLE in block and LONG_HEADING in block and LONG_TOPIC in block
    assert len(LONG_TITLE.split()) >= MIN_FRAGMENT_WORDS
    assert not _ok(quote, HEADER_CHUNKS)


def test_body_under_long_heading_still_quotable():
    assert _ok(A0, HEADER_CHUNKS)


def test_pipeline_rejects_heading_only_quote(checker):
    llm = _llm(card_text("Yes, every word gets a label.", quote=LONG_HEADING))
    result = _run(_pipeline(llm, checker, retriever=FakeRetriever(HEADER_CHUNKS)))
    assert is_redirect(result.card) and result.card.reason == "quote_not_found"
    assert len(llm.calls) == 1


# ---------- 8-word quote across two pages ----------

@pytest.mark.parametrize("second", [
    Chunk(url=URL_B, title="Summaries", text=B0, seq=0),  # docs page, no topic/overview
    Chunk(url=URL_B, title="Summaries", text=B0, topic="Intelligence", seq=0,
          page_summary="Overview."),
    Chunk(url="extra:https://developers.deepgram.com/docs/extra-page", title="Extra",
          text=B0, seq=0),  # extra source
])
def test_eight_word_quote_across_two_pages_rejected(second):
    chunks = [Chunk(url=URL_A, title="T", text=A0, seq=0), second]
    assert _ok(A0, chunks)
    assert _ok(B0, chunks)
    assert not _ok(STRADDLE_A_B, chunks)
    assert not _ok(f"{A0} {B0}", chunks)


def test_pipeline_rejects_cross_page_straddle(checker):
    chunks = [Chunk(url=URL_A, title="T", text=A0, seq=0),
              Chunk(url=URL_B, title="Summaries", text=B0, seq=0)]
    llm = _llm(card_text("Yes, both apply.", quote=STRADDLE_A_B))
    result = _run(_pipeline(llm, checker, retriever=FakeRetriever(chunks)))
    assert is_redirect(result.card) and result.card.reason == "quote_not_found"
    # Control: each page's own sentence, joined by an ellipsis, is accepted.
    ok = _llm(card_text("Yes, both apply.", quote=f"{A0} ... {B0}"))
    assert _run(_pipeline(ok, checker, retriever=FakeRetriever(chunks))).reason == "card"


# ---------- deflection exemption stays closed for negative facts ----------

@pytest.mark.parametrize("say", [
    "We don't offer SLAs.",
    "There is no SLA.",
    "We do not have an uptime SLA.",
    "No release date yet.",
    "We won't release that this year.",
    "I can't speak to pricing, but enterprise plans include HIPAA.",
    "I can't confirm a 99.9 SLA.",
])
def test_negative_fact_is_not_a_deflection(say):
    assert is_deflection(say) is False


def test_negative_fact_without_quote_redirects(checker):
    llm = _llm(card_text("We don't offer SLAs."))
    result = _run(_pipeline(llm, checker), "Is there an SLA?")
    assert is_redirect(result.card) and result.card.reason == "quote_not_found"
