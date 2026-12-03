"""Tests for the internal FAQ as knowledge (T35): chunks, labels, cap, never linked, and the
engine still answering from the docs when no FAQ row matches.

FAQ rows are invented fixtures; the LLM is faked. No network, no API keys.
"""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path

from live_answer_assist import cli
from live_answer_assist.engine.answer import CardPipeline, Prompts, format_retrieved
from live_answer_assist.engine.docs_index import Chunk, DocsIndex
from live_answer_assist.engine.faq import (
    MAX_ANSWER_CHARS,
    FaqHintRetriever,
    faq_chunk,
    faq_chunks,
    faq_hints,
    verified_marker,
)
from live_answer_assist.engine.guards import check_card
from live_answer_assist.engine.notes import (
    FAQ_URL_PREFIX,
    INTERNAL_LINK,
    NOTE_URL_PREFIX,
    NoteCappedRetriever,
    is_faq_chunk,
    is_internal_chunk,
    is_note_chunk,
    with_notes,
)
from live_answer_assist.engine.search import CallSearch
from live_answer_assist.engine.sources import Allowlist, load_sources
from tests.fakes import FakeLlm, LlmCall, critic_json, is_redirect

REPO = Path(__file__).resolve().parent.parent
DIAR = "https://developers.deepgram.com/docs/diarization"
FAQ_ONLY_URL = "https://widgets.example.com/esperanto-guide"
Q_FAQ = "Can the widget endpoint return results in Esperanto?"
Q_DOCS = "How do I turn on speaker diarization?"

ROW = {"id": "aaaa111111", "question": Q_FAQ,
       "current_answer": "Yes, set lang=eo on the widget endpoint.",
       "answer_status": "Verified", "last_verified": "2026-11-01", "time_sensitive": False}


def _docs() -> list[Chunk]:
    return [
        Chunk(url=DIAR, title="Speaker Diarization",
              text="Set diarize=true to label each word with a speaker.", topic="Speech-to-text"),
        Chunk(url="https://developers.deepgram.com/docs/keyterm", title="Keyterm Prompting",
              text="Keyterm prompting boosts recognition of important terms.",
              topic="Speech-to-text"),
    ]


def _pipeline(llm: FakeLlm, retriever, allowlist: Allowlist) -> CardPipeline:
    return CardPipeline(
        llm,
        prompts=Prompts(writer="WRITER", critic="CRITIC"),
        retriever=retriever,
        checker=lambda say, links: check_card(say, links, allowlist),
    )


# ---------- chunks ----------

def test_faq_chunk_shape_and_markers():
    chunk = faq_chunk(ROW)
    assert chunk.url == FAQ_URL_PREFIX + "aaaa111111" and is_faq_chunk(chunk)
    assert is_internal_chunk(chunk) and not is_note_chunk(chunk)
    assert chunk.title == Q_FAQ
    assert chunk.text == "(verified 2026-11-01)\nYes, set lang=eo on the widget endpoint."
    sensitive = faq_chunk({**ROW, "time_sensitive": True})
    assert sensitive.text.startswith("(time-sensitive, verified 2026-11-01)\n")
    assert verified_marker("", False) == "verified date unknown"
    assert verified_marker(None, True) == "time-sensitive, verified date unknown"


def test_faq_chunk_neutralizes_urls_again():
    row = {**ROW, "current_answer": f"See {FAQ_ONLY_URL} or mail help@widgets.example.com.",
           "question": f"Where is {FAQ_ONLY_URL}?"}
    chunk = faq_chunk(row)
    assert "widgets.example.com" not in chunk.text + chunk.title
    assert INTERNAL_LINK in chunk.text and INTERNAL_LINK in chunk.title


def test_faq_chunks_skip_unusable_rows_and_cap_length():
    rows = [
        ROW,
        {**ROW, "id": "b", "answer_status": "Unanswered"},
        {**ROW, "id": "c", "answer_status": "Needs review"},
        {**ROW, "id": "d", "current_answer": "  "},
        {**ROW, "id": "e", "question": ""},
        "not a row",
        dict(ROW),  # same id: kept once
        {**ROW, "id": "../../etc", "question": "Other widget question?"},
        {**ROW, "id": "long", "question": "Long one?", "current_answer": "word " * 1000},
    ]
    chunks = faq_chunks(rows)
    assert [c.title for c in chunks] == [Q_FAQ, "Other widget question?", "Long one?"]
    assert chunks[1].url.startswith(FAQ_URL_PREFIX) and "/" not in chunks[1].url
    long_answer = chunks[2].text.split("\n", 1)[1]
    assert len(long_answer) <= MAX_ANSWER_CHARS and long_answer.endswith("…")
    no_status = {k: v for k, v in ROW.items() if k != "answer_status"}
    assert faq_chunk(no_status) is None  # only explicitly Verified rows
    assert faq_chunk({**ROW, "answer_status": " verified "}) is not None
    for status in ("", None, "Unverified", "Changed", True):
        assert faq_chunk({**ROW, "answer_status": status}) is None


def test_format_retrieved_labels_faq_without_url():
    chunks = [_docs()[0], faq_chunk(ROW)]
    text, urls = format_retrieved(chunks, 2000)
    assert f"internal FAQ: {Q_FAQ}" in text
    assert "(verified 2026-11-01)" in text
    assert "faq:" not in text
    assert urls == [DIAR]  # the FAQ key is never returned as a page URL


# ---------- retrieval cap ----------

def test_cap_counts_notes_and_faq_together():
    docs = [Chunk(url=f"https://developers.deepgram.com/docs/d{i}", title=f"Doc {i}",
                  text=f"widget esperanto page {i}") for i in range(6)]
    notes = [Chunk(url=f"{NOTE_URL_PREFIX}n{i}.md", title=f"Note {i}",
                   text="widget esperanto widget esperanto") for i in range(3)]
    faq = [Chunk(url=f"{FAQ_URL_PREFIX}f{i}", title="widget esperanto widget esperanto",
                 text="widget esperanto") for i in range(3)]
    index = DocsIndex([*docs, *notes, *faq])
    query = "widget esperanto"
    assert sum(map(is_internal_chunk, index.search(query, 6))) > 2  # internal would win
    capped = NoteCappedRetriever(CallSearch(index)).search(query, 6)
    assert len(capped) == 6 and sum(map(is_internal_chunk, capped)) == 2


def test_has_internal_caps_when_the_index_has_faq_rows():
    args = cli.build_parser().parse_args(["--live"])
    docs_only = DocsIndex(_docs())
    with_faq = with_notes(docs_only, faq_chunks([ROW]))
    assert not cli.has_internal(args, docs_only)
    assert cli.has_internal(args, with_faq)
    assert isinstance(cli.make_retriever(with_faq, True)[1], NoteCappedRetriever)


# ---------- pipeline ----------

def test_card_linking_an_faq_only_url_is_dropped_by_the_allowlist():
    allowlist = Allowlist(load_sources(REPO / "sources.csv"))
    index = with_notes(DocsIndex(_docs()), faq_chunks([ROW]))
    writer = (f"QUESTION: {Q_FAQ}\nSAY THIS: Yes, set lang=eo.\nLINKS:\n"
              f"- Esperanto guide — {FAQ_ONLY_URL}\nCONFIDENCE: High — none")

    def handler(call: LlmCall) -> str:
        return critic_json() if "# Card to review" in call.user else writer

    llm = FakeLlm(handler=handler)
    retriever = NoteCappedRetriever(CallSearch(index))
    result = asyncio.run(_pipeline(llm, retriever, allowlist).run(f"[Customer] {Q_FAQ}", Q_FAQ))
    assert is_redirect(result.card)
    assert result.reason.startswith("checks_failed")
    assert len(llm.calls) == 1  # dropped by code before the critic
    assert f"internal FAQ: {Q_FAQ}" in llm.calls[0].system[-1]["text"]


def test_engine_answers_from_docs_when_no_faq_row_matches():
    allowlist = Allowlist(load_sources(REPO / "sources.csv"))
    index = with_notes(DocsIndex(_docs()), faq_chunks([ROW]))
    writer = (f"QUESTION: {Q_DOCS}\nSAY THIS: Set diarize=true to label speakers.\nLINKS:\n"
              f"- Speaker Diarization — {DIAR}\nCONFIDENCE: High — none")
    llm = FakeLlm(responses=[writer, critic_json()])
    retriever = NoteCappedRetriever(CallSearch(index))
    result = asyncio.run(_pipeline(llm, retriever, allowlist).run(f"[Customer] {Q_DOCS}", Q_DOCS))
    assert result.card is not None and result.card.kind == "answer"
    assert [link.url for link in result.card.links] == [DIAR]
    assert DIAR in result.retrieved_urls
    retrieved = llm.calls[0].system[-1]["text"]
    assert "Speaker Diarization" in retrieved and "internal FAQ" not in retrieved


def test_faq_module_reads_no_files_and_no_env():
    """Package data reaches the engine as constructor args: engine/faq.py never opens files."""
    source = (REPO / "live_answer_assist" / "engine" / "faq.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    names = {node.attr if isinstance(node, ast.Attribute) else node.id
             for node in ast.walk(tree) if isinstance(node, (ast.Attribute, ast.Name))}
    assert not names & {"open", "read_text", "read_bytes", "environ", "getenv", "Path"}


def test_faq_rules_live_in_their_own_files_not_in_the_main_addenda():
    """Questions with no FAQ match see exactly the docs-only prompt (T35 retry: the FAQ rules
    in the main addendum made the writer answer NO_CARD more often on docs questions)."""
    prompts = REPO / "prompts"
    for name in ("live_addendum.md", "live_critic_addendum.md"):
        assert "internal FAQ" not in (prompts / name).read_text(encoding="utf-8")
    writer = " ".join((prompts / "live_faq_addendum.md").read_text(encoding="utf-8").split())
    critic = " ".join(
        (prompts / "live_faq_critic_addendum.md").read_text(encoding="utf-8").split())
    assert 'labeled "internal FAQ: <question>"' in writer
    assert "Use an entry only if it answers the latest customer utterance itself" in writer
    assert "neither support for an answer nor a reason for NO_CARD" in writer
    assert "never linked" in writer and "customer or partner names" in writer
    assert "If an entry and the retrieved docs sections disagree on the point asked, do not " \
           "pick a side" in writer
    assert "never NO_CARD" in writer and "still get only the deflection card" in writer
    assert "only if it answers the latest customer utterance itself" in critic
    assert "Fail grounded if the card relies on internal FAQ content that the retrieved docs " \
           "sections contradict" in critic


def test_load_prompts_reads_optional_faq_files(tmp_path):
    from live_answer_assist.engine.answer import load_prompts
    loaded = load_prompts(REPO / "prompts")
    assert loaded.writer_faq.startswith("# Internal FAQ entries")
    assert loaded.critic_faq.startswith("# Internal FAQ entries")
    assert "internal FAQ" not in loaded.writer and "internal FAQ" not in loaded.critic
    for name in ("answer_writer.md", "live_addendum.md", "answer_critic.md",
                 "live_critic_addendum.md", "audience_appeng.md"):
        (tmp_path / name).write_text((REPO / "prompts" / name).read_text(encoding="utf-8"),
                                     encoding="utf-8")
    bare = load_prompts(tmp_path)
    assert bare.writer_faq == "" and bare.critic_faq == ""


def _faq_prompts() -> Prompts:
    return Prompts(writer="WRITER", critic="CRITIC", writer_faq="FAQ RULES W",
                   critic_faq="FAQ RULES C")


def test_faq_rules_are_sent_only_when_an_faq_entry_is_retrieved():
    allowlist = Allowlist(load_sources(REPO / "sources.csv"))
    index = with_notes(DocsIndex(_docs()), faq_chunks([ROW]))
    writer = (f"QUESTION: {Q_FAQ}\nSAY THIS: Yes, set lang=eo.\nLINKS:\n"
              "CONFIDENCE: High — none")
    llm = FakeLlm(responses=[writer, critic_json()])
    pipeline = CardPipeline(llm, prompts=_faq_prompts(),
                            retriever=NoteCappedRetriever(CallSearch(index)),
                            checker=lambda say, links: check_card(say, links, allowlist))
    asyncio.run(pipeline.run(f"[Customer] {Q_FAQ}", Q_FAQ))
    assert [c.system[-1]["text"] for c in llm.calls] == ["FAQ RULES W", "FAQ RULES C"]
    assert "internal FAQ:" in llm.calls[0].system[-2]["text"]
    assert all("cache_control" not in c.system[-1] for c in llm.calls)

    docs_writer = (f"QUESTION: {Q_DOCS}\nSAY THIS: Set diarize=true.\nLINKS:\n"
                   f"- Speaker Diarization — {DIAR}\nCONFIDENCE: High — none")
    llm = FakeLlm(responses=[docs_writer, critic_json()])
    pipeline = CardPipeline(llm, prompts=_faq_prompts(),
                            retriever=NoteCappedRetriever(CallSearch(index)),
                            checker=lambda say, links: check_card(say, links, allowlist))
    asyncio.run(pipeline.run(f"[Customer] {Q_DOCS}", Q_DOCS))
    for call in llm.calls:  # no FAQ entry retrieved: no FAQ rules
        assert all("FAQ RULES" not in block.get("text", "") for block in call.system)


# ---------- FAQ docs hints ----------

HINTED = "https://developers.deepgram.com/docs/widget-languages"
OTHER = "https://developers.deepgram.com/docs/other-page"


def _hint_index(extra_docs: int = 6) -> DocsIndex:
    docs = [Chunk(url=f"https://developers.deepgram.com/docs/d{i}", title=f"Doc {i}",
                  text="widget esperanto results endpoint") for i in range(extra_docs)]
    hinted = [
        Chunk(url=HINTED, title="Languages", heading="Overview", text="General page intro."),
        Chunk(url=HINTED, title="Languages", heading="Language codes",
              text="Set lang=eo for Esperanto output on the widget endpoint."),
    ]
    return with_notes(DocsIndex([*docs, *hinted]), faq_chunks([ROW]))


def _hints() -> dict:
    return faq_hints([{**ROW, "doc_hints": [HINTED + "#codes", HINTED, OTHER]}])


def test_faq_hints_keyed_by_chunk_and_fragments_dropped():
    assert _hints() == {FAQ_URL_PREFIX + "aaaa111111": (HINTED, OTHER)}
    assert faq_hints([{**ROW, "doc_hints": []}, {**ROW, "answer_status": "Changed",
                                                   "doc_hints": [HINTED]}, "x"]) == {}


def test_retrieved_faq_row_brings_its_hinted_docs_chunk():
    index = _hint_index()
    inner = NoteCappedRetriever(CallSearch(index))
    plain = NoteCappedRetriever(CallSearch(index)).search(Q_FAQ, 6)
    assert any(is_faq_chunk(c) for c in plain) and HINTED not in {c.url for c in plain}
    out = FaqHintRetriever(inner, index, _hints()).search(Q_FAQ, 6)
    assert len(out) == 6  # k respected: the lowest-ranked docs chunk made room
    faq_at = next(i for i, c in enumerate(out) if is_faq_chunk(c))
    assert out[faq_at + 1].url == HINTED
    assert out[faq_at + 1].heading == "Language codes"  # the best-matching chunk of the page
    assert sum(map(is_internal_chunk, out)) == sum(map(is_internal_chunk, plain))
    assert out[-1] != plain[-1] or len(plain) < 6
    text, urls = format_retrieved(out, 3500)
    assert HINTED in urls and "Set lang=eo" in text


def test_hint_not_allowlisted_or_not_indexed_adds_nothing():
    index = _hint_index()
    plain = NoteCappedRetriever(CallSearch(index)).search(Q_FAQ, 6)
    blocked = FaqHintRetriever(NoteCappedRetriever(CallSearch(index)), index, _hints(),
                               allowed=lambda url: url != HINTED).search(Q_FAQ, 6)
    assert blocked == plain  # OTHER is not in the index either
    missing = {FAQ_URL_PREFIX + "aaaa111111": ("https://developers.deepgram.com/docs/nope",
                                               FAQ_URL_PREFIX + "zzz", NOTE_URL_PREFIX + "n.md")}
    assert FaqHintRetriever(NoteCappedRetriever(CallSearch(index)), index,
                            missing).search(Q_FAQ, 6) == plain


def test_hint_page_already_retrieved_or_no_faq_row_changes_nothing():
    index = _hint_index(extra_docs=0)
    plain = NoteCappedRetriever(CallSearch(index)).search(Q_FAQ, 6)
    assert HINTED in {c.url for c in plain}
    assert FaqHintRetriever(NoteCappedRetriever(CallSearch(index)), index,
                            _hints()).search(Q_FAQ, 6) == plain
    docs_only = DocsIndex(_docs())
    retriever = FaqHintRetriever(CallSearch(docs_only), docs_only, _hints())
    assert retriever.search(Q_DOCS, 6) == CallSearch(docs_only).search(Q_DOCS, 6)


def test_hint_budget_caps_added_chunks_and_k():
    index = _hint_index()
    hints = {FAQ_URL_PREFIX + "aaaa111111": tuple(
        f"https://developers.deepgram.com/docs/d{i}" for i in range(6)) + (HINTED,)}
    plain = NoteCappedRetriever(CallSearch(index)).search(Q_FAQ, 3)
    out = FaqHintRetriever(NoteCappedRetriever(CallSearch(index)), index, hints,
                           max_hint_chunks=1).search(Q_FAQ, 3)
    assert len(out) == 3
    assert len({c.url for c in out} - {c.url for c in plain}) <= 1
    none = FaqHintRetriever(NoteCappedRetriever(CallSearch(index)), index, hints,
                            max_hint_chunks=0).search(Q_FAQ, 3)
    assert none == plain


def test_hints_never_push_out_internal_chunks_when_full_of_them():
    faq_only = with_notes(DocsIndex([Chunk(url=HINTED, title="Languages", text="codes")]),
                          faq_chunks([ROW, {**ROW, "id": "b2", "question": Q_FAQ + " now"}]))
    out = FaqHintRetriever(NoteCappedRetriever(CallSearch(faq_only)), faq_only,
                           _hints()).search(Q_FAQ, 2)
    assert len(out) == 2 and all(is_faq_chunk(c) for c in out)  # no room: nothing replaced


def test_faq_answer_sentences_the_commitment_guard_flags_are_left_out():
    row = {**ROW, "current_answer": "Widgets hum today. Esperanto output is on the roadmap for "
                                    "next quarter.\nIt costs $5 per month. Use lang=eo."}
    chunk = faq_chunk(row)
    assert chunk.text == ("(verified 2026-11-01)\nWidgets hum today. Use lang=eo. "
                          "(pricing/roadmap details omitted)")
    only_plans = {**ROW, "current_answer": "Esperanto output is in development."}
    assert faq_chunk(only_plans) is None  # nothing safe left: the row is not knowledge
