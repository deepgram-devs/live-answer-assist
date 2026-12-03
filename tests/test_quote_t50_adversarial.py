"""T50 adversarial tests (tester): quote-check bypasses, deflection exemption, card JSON, off mode."""

from __future__ import annotations

import json

import pytest

from live_answer_assist.engine.answer import (
    EXTRA_PAGE_LABEL,
    NO_RETRIEVED,
    PAGE_OVERVIEW_LABEL,
    RETRIEVED_HEADER,
    Prompts,
    format_retrieved,
    format_retrieved_quotable,
    load_prompts,
)
from live_answer_assist.engine.docs_index import Chunk
from live_answer_assist.engine.guards import is_deflection
from live_answer_assist.engine.quote import verify_quote
from tests.fakes import critic_json, is_redirect
from tests.test_quote_t50 import (  # noqa: F401  (checker is a fixture)
    PROMPTS,
    FakeRetriever,
    _llm,
    _pipeline,
    _run,
    card_text,
    checker,
)

DIAR = "https://developers.deepgram.com/docs/diarization"
TITLE = "Gizmo speaker labels for every streaming model on all plans"
TOPIC = "Speech to text streaming features and options"
HEADING = "Supported models and streaming options for labeling"
BODY_A = "Labeling is available for all Gizmo batch models today."
BODY_B = "It also works with pre-recorded and streaming audio input."
FAQ_Q = "Does the gizmo model support speaker labels on streaming audio"
FAQ_A = "Yes, the gizmo model supports speaker labels on streaming audio for every plan."
EXTRA_BODY = "The extra page says labels are returned in the words array of the response."

CHUNKS = [
    Chunk(url=DIAR, title=TITLE, text=BODY_A, topic=TOPIC, heading=HEADING, seq=1,
          page_summary="Overview of speaker labels."),
    Chunk(url=DIAR, title=TITLE, text=BODY_B, topic=TOPIC, heading="Streaming", seq=4),
    Chunk(url="faq:row-1", title=FAQ_Q, text=FAQ_A, seq=-1),
    Chunk(url="extra:https://developers.deepgram.com/docs/labels-extra", title="Extra labels page",
          text=EXTRA_BODY, seq=0),
]
HEADERS = ("URL: ", "Topic: ", EXTRA_PAGE_LABEL)


def _block() -> str:
    return format_retrieved(CHUNKS, 3500)[0]


def _ok(quote: str, block: str | None = None) -> bool:
    return verify_quote(quote, _block() if block is None else block,
                        overview_label=PAGE_OVERVIEW_LABEL, header_labels=HEADERS).ok


# ---------- verification bypasses (pure) ----------

def test_block_layout_is_what_the_attacks_assume():
    block = _block()
    assert f"## {HEADING}\n{BODY_A}\n## Streaming\n{BODY_B}" in block
    assert "internal FAQ: " + FAQ_Q in block and FAQ_A in block
    assert EXTRA_PAGE_LABEL in block and EXTRA_BODY in block


@pytest.mark.parametrize("quote", [
    f"{BODY_A} {BODY_B}",  # two sections stitched across a ## heading
    "all Gizmo batch models today. It also works with pre-recorded",  # 8+ words over the seam
    f"{HEADING} {BODY_A}",  # heading glued onto the body
    f"{BODY_B} {FAQ_A}",  # across a page boundary
    f"{FAQ_A} {EXTRA_BODY}",  # across the FAQ / extra-source boundary
    f"{BODY_A} [S2] {FAQ_A}",  # a source tag used as the joint
])
def test_stitching_across_heading_or_page_is_rejected(quote):
    assert not _ok(quote)


def test_separate_passages_joined_with_ellipsis_are_allowed():
    assert _ok(f"{BODY_A} ... {BODY_B}")


@pytest.mark.parametrize("quote", [
    TITLE,  # [S1] title line
    TOPIC,  # Topic: line
    HEADING,  # ## heading line
    f"URL: {DIAR}",
    DIAR,
    FAQ_Q,  # internal FAQ question (title line)
    f"internal FAQ: {FAQ_Q}",
    "developers.deepgram.com docs labels extra",  # extra-source breadcrumb
    "Extra source (not linkable, no URL to cite)",
    "Page overview (applies to the whole page)",  # the label itself
    RETRIEVED_HEADER,  # the block header (not in the quotable text)
])
def test_header_title_url_label_lines_are_not_quotable(quote):
    assert not _ok(quote)


def test_overview_body_and_extra_source_body_are_quotable():
    # Overview has 4 words and is a whole sentence: allowed.
    assert _ok("Overview of speaker labels.")
    assert _ok(EXTRA_BODY)


def test_faq_answer_body_is_quotable_by_design():
    """Decision (reported): a Verified FAQ row is approved knowledge shown in the retrieved
    block, so its answer text may back a SAY. Its question/title line is not quotable."""
    assert _ok(FAQ_A)
    assert not _ok(FAQ_Q)


def test_partial_words_do_not_match():
    # "Gizmo batch models today" inside "Gizmos batch modelstoday" must not match mid-word.
    block = "[S1] T\nURL: u\nLabeling is available for all Gizmos batch modelstoday and more words."
    assert not _ok("Labeling is available for all Gizmo batch models today", block)


def test_no_retrieved_placeholder_is_not_quotable(checker):
    """With nothing retrieved the quotable text is empty (the writer still sees the
    NO_RETRIEVED placeholder), so no quote can pass, the placeholder least of all."""
    text, urls, quotable = format_retrieved_quotable([], 3500)
    assert (text, urls, quotable) == (NO_RETRIEVED, [], "")
    assert not _ok("No approved docs matched this question.", quotable)
    llm = _llm(card_text("Yes, labels work on streaming for the gizmo model.",
                         quote="No approved docs matched this question."))
    result = _run(_pipeline(llm, checker, retriever=FakeRetriever([])), UTTER)
    assert NO_RETRIEVED in llm.calls[0].system[-1]["text"]
    assert is_redirect(result.card) and result.card.reason == "quote_not_found"
    assert len(llm.calls) == 1  # critic never called


# ---------- pipeline: quote source must be the retrieved block ----------

UTTER = "Can the gizmo model label each speaker on streaming audio for us today?"


@pytest.mark.parametrize("quote", [
    UTTER,  # copied from the conversation / user message
    "Can the gizmo model label each speaker on streaming audio",  # 8+ words of it
    RETRIEVED_HEADER,
    f"{BODY_A} {BODY_B}",
    TITLE,
])
def test_pipeline_rejects_quotes_not_in_retrieved_body(checker, quote):
    say = "Yes, labels work on streaming for the gizmo model."
    llm = _llm(card_text(say, quote=quote))
    result = _run(_pipeline(llm, checker, retriever=FakeRetriever(CHUNKS), debug=True), UTTER)
    assert is_redirect(result.card), quote
    assert result.card.reason == "quote_not_found"
    assert len(llm.calls) == 1  # critic never called
    assert say not in result.card.to_json()


def test_pipeline_conversation_text_is_not_quotable_even_if_long(checker):
    """Earlier turns of the conversation are in the writer's user message, not the block."""
    earlier = "Our team reads that labels are returned for every speaker in all streaming calls."
    llm = _llm(card_text("Yes, labels are returned for every speaker.", quote=earlier))
    pipe = _pipeline(llm, checker, retriever=FakeRetriever(CHUNKS))
    import asyncio
    result = asyncio.run(pipe.run(f"[Customer] {earlier}\n[Customer] {UTTER}", UTTER))
    assert is_redirect(result.card) and result.card.reason == "quote_not_found"
    assert earlier in llm.calls[0].user  # it really was in front of the writer


def test_pipeline_accepts_faq_answer_quote(checker):
    llm = _llm(card_text("Yes, on every plan.", quote=FAQ_A))
    result = _run(_pipeline(llm, checker, retriever=FakeRetriever(CHUNKS)), UTTER)
    assert result.reason == "card"


# ---------- is_deflection must not exempt real facts ----------

@pytest.mark.parametrize("say", [
    "I can't speak to pricing; the gizmo model supports speaker labels on streaming.",
    "I can't share pricing details here, and labeling is free on every plan.",
    "We can't share pricing yet, though labeling is included on every plan.",
    "I can't share pricing details. Labeling is included.",
    "I can't commit to an SLA but uptime is 99.99 percent.",
    "We can't share pricing; uptime is 99.9%.",
    "I can't share the roadmap; it ships in Q3.",
    "I can't speak to pricing — it's free.",
    "I can't speak to pricing on streaming labeling.",
    "We can't commit to a release date for streaming labels.",
    "Yes, the gizmo model does. I can't speak to pricing.",
    "Labels are free. Your account team can follow up on pricing.",
])
def test_fact_plus_deflection_phrase_is_not_exempt(say):
    assert is_deflection(say) is False


def test_fact_plus_deflection_without_quote_redirects(checker):
    say = "I can't speak to pricing; the gizmo model supports speaker labels on streaming."
    llm = _llm(card_text(say))  # no QUOTE line
    result = _run(_pipeline(llm, checker, retriever=FakeRetriever(CHUNKS)), UTTER)
    assert is_redirect(result.card) and result.card.reason == "quote_not_found"
    assert len(llm.calls) == 1


# ---------- quote never on a CardEvent ----------

def test_quote_never_in_card_json_any_outcome(checker):
    marker = "available for all Gizmo batch models"
    for critic in (critic_json(), critic_json(score=3, passes=False, failed=("grounded",))):
        llm = _llm(card_text("Yes, batch models have labels.", quote=BODY_A), critic)
        result = _run(_pipeline(llm, checker, retriever=FakeRetriever(CHUNKS), debug=True),
                      UTTER)
        data = json.loads(result.card.to_json())
        assert "quote" not in data
        assert marker.lower() not in result.card.to_json().lower()
        assert result.debug.quote == BODY_A  # only the debug event carries it


# ---------- off: byte-identical prompts ----------

def test_off_ignores_quote_line_and_sends_no_quote_text(checker):
    loaded = load_prompts(PROMPTS)
    llm = _llm(card_text("Yes, labels on streaming.", quote="fabricated quote not in docs"))
    pipe = _pipeline(llm, checker, quote_check=False, prompts=loaded,
                     retriever=FakeRetriever(CHUNKS))
    result = _run(pipe, UTTER)
    assert result.reason == "card"
    writer, critic = llm.calls
    sent = json.dumps(writer.system) + writer.user + json.dumps(critic.system)
    assert "QUOTE" not in sent and "fabricated" not in sent
    # The stray line is not parsed as a quote (pre-T50 parsing): it stays QUESTION text.
    assert "\nQUOTE:" not in critic.user and result.debug is None
    plain = Prompts(writer=loaded.writer, critic=loaded.critic,
                    writer_faq=loaded.writer_faq, critic_faq=loaded.critic_faq)
    llm2 = _llm(card_text("Yes, labels on streaming.", quote="fabricated quote not in docs"))
    _run(_pipeline(llm2, checker, quote_check=False, prompts=plain,
                   retriever=FakeRetriever(CHUNKS)), UTTER)
    assert [(c.system, c.user, c.max_tokens, c.model) for c in llm.calls] == \
        [(c.system, c.user, c.max_tokens, c.model) for c in llm2.calls]
