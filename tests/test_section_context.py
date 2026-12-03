"""T38 section context: page overview + same-page neighbours in the retrieved block.

Every docs chunk carries its page order (`seq`) and a page overview (`page_summary`, the page's
lead text before its first section). The retrieved block shows the overview in each page header
and adds the previous/next chunk of the top hits within the existing token budget. The critic
sees exactly the block the writer saw. No network, no LLM for the retrieval tests.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

import tests.retrieval_eval as harness
from live_answer_assist.engine.answer import (
    DEFAULT_RETRIEVAL_BUDGET_TOKENS,
    NEIGHBOUR_HITS,
    PAGE_OVERVIEW_LABEL,
    CardPipeline,
    Prompts,
    format_retrieved,
)
from live_answer_assist.engine.docs_index import (
    PAGE_SUMMARY_MAX_CHARS,
    Chunk,
    DocsIndex,
    build_chunks,
    chunk_markdown,
    estimate_tokens,
    page_summary,
)
from live_answer_assist.engine.faq import FaqHintRetriever
from live_answer_assist.engine.guards import check_card
from live_answer_assist.engine.notes import (
    FAQ_URL_PREFIX,
    NOTE_URL_PREFIX,
    NoteCappedRetriever,
    note_chunks,
)
from live_answer_assist.engine.search import CallSearch
from live_answer_assist.engine.sources import Allowlist, Source, load_sources
from tests.fakes import FakeLlm, LlmCall, critic_json, instructions_text

REPO = Path(__file__).resolve().parent.parent
# The live docs page as fetched (incl. the docs host's quoted preamble). The committed retrieval
# snapshot keeps only the sections its tuned questions needed, so this test swaps in the full
# page; everything else is the snapshot unchanged.
DIARIZATION_PAGE = REPO / "tests" / "fixtures" / "section_context" / "diarization.md"
DIARIZATION = "https://developers.deepgram.com/docs/diarization"
NOVA3_QUESTION = "Does Nova-3 support diarization?"
URL = "https://developers.deepgram.com/docs/example"
PAGE = """> For clean Markdown of any page, append .md to the page URL.
> For a complete documentation index, see https://developers.deepgram.com/llms.txt.

# Example Feature

`example` *boolean*

Pre-recorded  Streaming:Nova  All available languages

Example does [something useful](/docs/other) for every request.

## Enable feature

Set `example=true` on the request.

## Limits

Works only with batch models in this section's wording.

## Results

The response contains an `example` field.
"""


def _page_chunks(markdown: str = PAGE, url: str = URL, notes: str = "") -> list[Chunk]:
    source = Source(url=url, title="Example Feature", type="docs",
                    notes=notes, topic="Speech-to-text")
    return build_chunks(source, markdown, 400)


def _section(chunks: list[Chunk], heading: str) -> Chunk:
    return next(c for c in chunks if c.heading == heading)


# ---------- chunking: preamble, page order, page overview ----------


def test_quoted_host_preamble_above_title_is_dropped() -> None:
    chunks = _page_chunks()
    assert not any("llms.txt" in c.text for c in chunks)
    assert chunks[0].heading == "" and chunks[0].text.startswith("`example`")


def test_blockquote_after_title_or_mixed_preamble_is_kept() -> None:
    drop = {"drop_quoted_preamble": True}
    after = chunk_markdown("# T\n\n> Keep this note.\n\n## A\n\nBody.", url=URL, title="T",
                           **drop)
    assert after[0].text == "> Keep this note."
    mixed = chunk_markdown("> quoted\nplain text\n\n# T\n\n## A\n\nBody.", url=URL, title="T",
                           **drop)
    assert "plain text" in mixed[0].text
    no_title = chunk_markdown("> quoted only\n\n## A\n\nBody.", url=URL, title="T", **drop)
    assert no_title[0].text == "> quoted only"  # no level-1 title: nothing is dropped


def test_quoted_preamble_is_kept_by_default_and_in_notes() -> None:
    """Only the docs path drops it: a note that starts with a blockquote keeps it."""
    markdown = "> Important internal caveat.\n\n# T\n\n## A\n\nBody."
    plain = chunk_markdown(markdown, url=URL, title="T")
    assert plain[0].text == "> Important internal caveat."
    note = note_chunks(markdown, key="n.md", title="T")
    assert note[0].text == "> Important internal caveat."


def test_chunks_are_numbered_in_page_order() -> None:
    chunks = _page_chunks()
    assert [c.seq for c in chunks] == list(range(len(chunks)))
    assert [c.heading for c in chunks] == ["", "Enable feature", "Limits", "Results"]


def test_page_summary_is_the_cleaned_lead_on_every_chunk() -> None:
    chunks = _page_chunks()
    summary = chunks[0].page_summary
    assert summary == ("example boolean / Pre-recorded / Streaming:Nova / All available "
                       "languages / Example does something useful for every request.")
    assert all(c.page_summary == summary for c in chunks)
    assert "](" not in summary and "/docs/other" not in summary  # link targets dropped


def test_page_summary_falls_back_to_source_notes_without_a_lead() -> None:
    chunks = _page_chunks("# Example Feature\n\n## Only\n\nBody text.",
                          notes="One-line description from llms.txt.")
    assert chunks[0].page_summary == "One-line description from llms.txt."


def test_page_summary_is_capped_at_a_word_boundary() -> None:
    lead = " ".join(f"word{i}" for i in range(200))
    summary = page_summary([Chunk(url=URL, title="T", text=lead, seq=0)])
    assert len(summary) <= PAGE_SUMMARY_MAX_CHARS and summary.endswith("…")
    assert summary[:-1].split()[-1].startswith("word")


def test_page_summary_unescapes_entities_and_drops_code_fences() -> None:
    lead = "\\\n&#x20;Pre-recorded  Streaming\n\n```bash\ncurl x\n```\n\n**Bold** `code`"
    assert page_summary([Chunk(url=URL, title="T", text=lead)]) == (
        "Pre-recorded / Streaming / Bold code"
    )


def test_page_summary_skips_table_lines() -> None:
    lead = ("Intro sentence.\n\n| Model | Batch  | Streaming |\n| ----- | ------ | --------- |\n"
            "| A     | Yes    | No        |\n\nAfter the table.")
    assert page_summary([Chunk(url=URL, title="T", text=lead)]) == (
        "Intro sentence. / After the table."
    )


def test_fallback_chunk_has_no_order_or_overview() -> None:
    chunk = _page_chunks(markdown="")[0]
    assert chunk.seq == -1 and chunk.page_summary == ""


def test_overview_is_not_indexed_for_search() -> None:
    """Lead words must only match the lead chunk, never every chunk of the page."""
    index = DocsIndex(_page_chunks())
    hits = index.search("useful", k=6)
    assert [c.heading for c in hits] == [""]


def test_new_fields_do_not_change_chunk_equality() -> None:
    a = Chunk(url=URL, title="T", text="x", heading="h")
    assert a == Chunk(url=URL, title="T", text="x", heading="h", seq=3, page_summary="s")


# ---------- DocsIndex.neighbours and the retriever wrappers ----------


def test_neighbours_are_previous_and_next_on_the_same_page() -> None:
    chunks = _page_chunks()
    other = _page_chunks(url=URL + "-2")
    index = DocsIndex([*chunks, *other])
    limits = _section(chunks, "Limits")
    assert [c.heading for c in index.neighbours(limits)] == ["Enable feature", "Results"]
    assert [c.heading for c in index.neighbours(chunks[0])] == ["Enable feature"]
    assert [c.heading for c in index.neighbours(chunks[-1])] == ["Limits"]
    assert all(c.url == URL for c in index.neighbours(limits))


def test_neighbours_of_unknown_or_unordered_chunks_are_empty() -> None:
    index = DocsIndex(_page_chunks())
    stale = Chunk(url=URL, title="Example Feature", text="changed text", heading="Limits",
                  seq=2)
    assert index.neighbours(stale) == []
    assert index.neighbours(Chunk(url=URL, title="T", text="fallback")) == []


def test_wrappers_delegate_neighbours_and_follow_index_swaps() -> None:
    chunks = _page_chunks()
    index = DocsIndex(chunks)
    search = CallSearch(index)
    wrapped = NoteCappedRetriever(FaqHintRetriever(search, index, {}))
    limits = _section(chunks, "Limits")
    assert wrapped.neighbours(limits) == index.neighbours(limits)
    edited = PAGE.replace("Works only with batch models", "Edited limits text")
    search.swap_index(DocsIndex(_page_chunks(edited)))
    assert wrapped.neighbours(limits) == []  # the old chunk is not in the new index


def test_capped_retriever_without_inner_neighbours_returns_none() -> None:
    class Plain:
        def search(self, query, k=6, *, context="", topics=()):
            return []

    assert NoteCappedRetriever(Plain()).neighbours(_page_chunks()[0]) == []


# ---------- format_retrieved: priority, budget, page order, header ----------


def _block(hits: list[Chunk], index: DocsIndex, budget: int = DEFAULT_RETRIEVAL_BUDGET_TOKENS,
           **kw) -> str:
    return format_retrieved(hits, budget, index.neighbours, **kw)[0]


def test_neighbours_are_added_in_page_order() -> None:
    chunks = _page_chunks()
    index = DocsIndex(chunks)
    text = _block([_section(chunks, "Limits")], index)
    assert text.index("## Enable feature") < text.index("## Limits") < text.index("## Results")


def test_page_overview_in_header_unless_lead_is_shown() -> None:
    chunks = _page_chunks()
    index = DocsIndex(chunks)
    text = _block([_section(chunks, "Results")], index)
    header = text.split("\n## ", 1)[0]
    assert f"URL: {URL}" in header
    assert PAGE_OVERVIEW_LABEL + chunks[0].page_summary in header
    assert "Pre-recorded / Streaming:Nova" in header
    with_lead = _block([_section(chunks, "Enable feature")], index)  # lead is its neighbour
    assert PAGE_OVERVIEW_LABEL not in with_lead
    assert with_lead.count("Pre-recorded  Streaming:Nova") == 1


def test_hits_come_before_neighbours_in_the_budget() -> None:
    page_a = _page_chunks()
    page_b = _page_chunks(url=URL + "-b")
    index = DocsIndex([*page_a, *page_b])
    hits = [_section(page_a, "Limits"), _section(page_b, "Results")]
    # The smallest budget that fits both hits: no room left for any neighbour.
    tight = next(b for b in range(1, DEFAULT_RETRIEVAL_BUDGET_TOKENS)
                 if len(format_retrieved(hits, b)[1]) == 2)
    text, urls = format_retrieved(hits, tight, index.neighbours)
    assert urls == [URL, URL + "-b"]
    assert "Works only with batch models" in text and "The response contains" in text
    assert "## Enable feature" not in text


def test_only_top_hits_get_neighbours() -> None:
    pages = [_page_chunks(url=f"{URL}-{i}") for i in range(NEIGHBOUR_HITS + 1)]
    index = DocsIndex([c for page in pages for c in page])
    hits = [_section(page, "Limits") for page in pages]
    text = _block(hits, index)
    blocks = text.split("\n\n[S")
    assert all("## Enable feature" in b for b in blocks[:NEIGHBOUR_HITS])
    assert "## Enable feature" not in blocks[NEIGHBOUR_HITS]
    assert "## Limits" in blocks[NEIGHBOUR_HITS]


@pytest.mark.parametrize("budget", [60, 120, 200, 400, 800, DEFAULT_RETRIEVAL_BUDGET_TOKENS])
def test_block_stays_within_budget(budget: int) -> None:
    pages = [_page_chunks(url=f"{URL}-{i}") for i in range(4)]
    index = DocsIndex([c for page in pages for c in page])
    hits = [_section(page, h) for page in pages for h in ("Limits", "Results")]
    text, _ = format_retrieved(hits, budget, index.neighbours)
    assert estimate_tokens(text) <= budget or text.startswith("(No approved docs")


def test_no_duplicate_chunks() -> None:
    chunks = _page_chunks()
    index = DocsIndex(chunks)
    limits, results = _section(chunks, "Limits"), _section(chunks, "Results")
    text = _block([limits, results, limits], index)  # results is also limits' neighbour
    assert text.count("## Limits") == 1 and text.count("## Results") == 1
    assert text.count("## Enable feature") == 1


def test_internal_chunks_get_no_neighbours() -> None:
    faq = Chunk(url=FAQ_URL_PREFIX + "row1", title="Is X supported?", text="Yes.", seq=-1)
    note = chunk_markdown("# N\n\n## A\n\nNote a.\n\n## B\n\nNote b.", url=NOTE_URL_PREFIX + "n",
                          title="N")
    docs = _page_chunks()
    asked: list[Chunk] = []

    def neighbours(chunk: Chunk) -> list[Chunk]:
        asked.append(chunk)
        return [docs[1], note[1]]  # a docs chunk from another page, and an internal one

    text, urls = format_retrieved([faq, note[0]], DEFAULT_RETRIEVAL_BUDGET_TOKENS, neighbours)
    assert asked == []  # never looked up for internal hits
    assert "Note b." not in text and "Set `example=true`" not in text
    assert PAGE_OVERVIEW_LABEL not in text and urls == []


def test_neighbours_from_another_page_or_internal_are_ignored() -> None:
    docs = _page_chunks()
    note = Chunk(url=NOTE_URL_PREFIX + "n", title="N", text="secret note", seq=0)
    other = _page_chunks(url=URL + "-x")[1]
    text, urls = format_retrieved(
        [docs[2]], DEFAULT_RETRIEVAL_BUDGET_TOKENS, lambda c: [note, other]
    )
    assert "secret note" not in text and urls == [URL]


def test_broken_neighbour_lookup_keeps_the_hits() -> None:
    def broken(chunk: Chunk) -> list[Chunk]:
        raise RuntimeError("boom")

    docs = _page_chunks()
    text, urls = format_retrieved([docs[2]], DEFAULT_RETRIEVAL_BUDGET_TOKENS, broken)
    assert "## Limits" in text and urls == [URL]


def test_without_neighbours_the_hits_are_unchanged() -> None:
    docs = _page_chunks()
    text, _ = format_retrieved([docs[2]], DEFAULT_RETRIEVAL_BUDGET_TOKENS)
    assert "## Limits" in text and "## Results" not in text


# ---------- the motivating case, on the committed retrieval snapshot ----------


def _nova3_index(pages: dict[str, str]) -> DocsIndex:
    return harness.build_index(load_sources(harness.SOURCES_FILE), pages)


@pytest.fixture(scope="module")
def snapshot_with_full_diarization() -> DocsIndex:
    pages = json.loads(harness.SNAPSHOT_FILE.read_text(encoding="utf-8"))["pages"]
    pages = {**pages, DIARIZATION: DIARIZATION_PAGE.read_text(encoding="utf-8")}
    return _nova3_index(pages)


def _assert_nova3_block(index: DocsIndex) -> str:
    search = CallSearch(index)
    hits = search.search(NOVA3_QUESTION, 6)
    text, urls = format_retrieved(hits, DEFAULT_RETRIEVAL_BUDGET_TOKENS, search.neighbours)
    assert DIARIZATION in urls
    page = next(b for b in text.split("\n\n[S") if f"URL: {DIARIZATION}" in b)
    # The section that answers it (which on its own says "batch models") ...
    assert "## Versioning behavior > Model compatibility" in page
    assert "Nova-3" in page
    # ... plus the page-level availability context and the next section (streaming).
    overview = next(line for line in page.splitlines() if line.startswith(PAGE_OVERVIEW_LABEL))
    assert "Pre-recorded" in overview and "Streaming" in overview
    assert "## Versioning behavior > Streaming" in page
    assert estimate_tokens(text) <= DEFAULT_RETRIEVAL_BUDGET_TOKENS
    return text


def test_nova3_diarization_block_has_section_and_page_context(
    snapshot_with_full_diarization,
) -> None:
    _assert_nova3_block(snapshot_with_full_diarization)


def test_nova3_diarization_on_real_docs_cache() -> None:
    """Opt-in: the same check on the real docs cache (DG_RETRIEVAL_REAL=1)."""
    if not os.environ.get("DG_RETRIEVAL_REAL"):
        pytest.skip("real-cache check is opt-in: set DG_RETRIEVAL_REAL=1")
    pages = harness.real_cache_pages()
    if DIARIZATION not in pages:
        pytest.skip("no real docs cache under .cache/sources/")
    _assert_nova3_block(_nova3_index(pages))


# ---------- the critic sees exactly what the writer saw ----------


WRITER_SYS, CRITIC_SYS = "WRITER INSTRUCTIONS", "CRITIC INSTRUCTIONS"


def test_writer_and_critic_get_the_same_retrieved_block(snapshot_with_full_diarization) -> None:
    def handler(call: LlmCall) -> str:
        if instructions_text(call.system) == WRITER_SYS:
            return (f"QUESTION: Nova-3 diarization?\nSAY THIS: Yes.\nLINKS:\n- Diarization — "
                    f"{DIARIZATION}\nCONFIDENCE: High — none")
        return critic_json()

    llm = FakeLlm(handler=handler)
    allowlist = Allowlist(load_sources(harness.SOURCES_FILE))
    pipeline = CardPipeline(
        llm, prompts=Prompts(writer=WRITER_SYS, critic=CRITIC_SYS), knowledge_text="TOC",
        checker=lambda say, links: check_card(say, links, allowlist),
        retriever=NoteCappedRetriever(CallSearch(snapshot_with_full_diarization)),
    )
    result = asyncio.run(pipeline.run(f"[Customer] {NOVA3_QUESTION}", NOVA3_QUESTION))
    assert result.card is not None and len(llm.calls) == 2
    writer_block, critic_block = (call.system[-1] for call in llm.calls)
    assert "cache_control" not in writer_block  # the retrieved block stays uncached
    assert writer_block == critic_block
    assert "## Versioning behavior > Streaming" in writer_block["text"]
    assert PAGE_OVERVIEW_LABEL in writer_block["text"]
    # The cached TOC block is untouched: no overview or neighbour text leaks into it.
    assert llm.calls[0].system[0] == llm.calls[1].system[0]
    assert llm.calls[0].system[0]["text"] == "# Knowledge sources\nTOC"


def test_app_retriever_chain_exposes_neighbours() -> None:
    """The retriever the app builds (CallSearch, note cap, FAQ hints) passes neighbours on."""
    from live_answer_assist import cli

    chunks = _page_chunks()
    index = DocsIndex(chunks)
    limits = _section(chunks, "Limits")
    for notes, hints in ((False, None), (True, None), (True, {FAQ_URL_PREFIX + "r": (URL,)})):
        _, retriever = cli.make_retriever(index, notes, hints)
        assert retriever.neighbours(limits) == index.neighbours(limits)
