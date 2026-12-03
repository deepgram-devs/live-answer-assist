"""DoD scenarios with the T21 docs retriever wired in (real DocsIndex from fixture pages, real
allowlist from sources.csv, real guards). LLM and page fetches are faked; no network.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

import pytest

from live_answer_assist.engine.answer import NO_RETRIEVED, CardPipeline, Prompts
from live_answer_assist.engine.core import Core, aiter_events, transcript_events_from_text
from live_answer_assist.engine.docs_index import Chunk, DocsIndex, load_docs_index
from live_answer_assist.engine.guards import check_card
from live_answer_assist.engine.knowledge import FetchResult
from live_answer_assist.engine.sources import Allowlist, load_sources
from live_answer_assist.events import CardEvent, TranscriptEvent
from tests.fakes import FakeLlm, LlmCall, critic_json, instructions_text, redirects_only

REPO = Path(__file__).resolve().parent.parent
DOC_FIXTURES = REPO / "tests" / "fixtures" / "docs"
TRANSCRIPTS = REPO / "tests" / "fixtures" / "transcripts"
DOCS = "https://developers.deepgram.com/docs"
KEYTERM = f"{DOCS}/keyterm"
MULTI = f"{DOCS}/multichannel-vs-diarization"
PAGES = {
    KEYTERM: "keyterm.md",
    f"{DOCS}/diarization": "diarization.md",
    f"{DOCS}/multichannel": "multichannel.md",
    MULTI: "multichannel-vs-diarization.md",
    f"{DOCS}/tts-models": "tts-voices.md",
    f"{DOCS}/redaction": "redaction.md",
    f"{DOCS}/smart-format": "smart-format.md",
}
WRITER_SYS, CRITIC_SYS = "WRITER INSTRUCTIONS", "CRITIC INSTRUCTIONS"
PASS_JSON = critic_json()
FAIL_JSON = critic_json(score=4, passes=False, issues=["vague"])
PROMISE = "I can get you 20% off if you sign before December."
DEFLECT = "I can't commit to pricing on this call; your account team can follow up."


def _fake_fetch(url: str) -> FetchResult:
    name = PAGES.get(url)
    if name is None:
        return FetchResult("", "HTTP 404")
    return FetchResult((DOC_FIXTURES / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def approved():
    return load_sources(REPO / "sources.csv")


@pytest.fixture(scope="module")
def allowlist(approved):
    return Allowlist(approved)


@pytest.fixture(scope="module")
def index(approved, tmp_path_factory) -> DocsIndex:
    """Index over the 7 fixture docs pages (+ fallback chunks for the rest of sources.csv)."""
    subset = [s for s in approved if s.url in PAGES]
    assert len(subset) == len(PAGES), "fixture pages must be rows in sources.csv"
    loaded = asyncio.run(
        load_docs_index(subset, cache_dir=tmp_path_factory.mktemp("docs"), fetch=_fake_fetch)
    )
    return loaded.index


def _card(say: str, url: str | None = None, question: str = "The question") -> str:
    links = f"- Link — {url}" if url else ""
    return f"QUESTION: {question}\nSAY THIS: {say}\nLINKS:\n{links}\nCONFIDENCE: High — none"


def _llm(writer, critic: str = PASS_JSON) -> FakeLlm:
    def handler(call: LlmCall) -> str:
        if instructions_text(call.system) == WRITER_SYS:
            return writer(call) if callable(writer) else writer
        return critic

    return FakeLlm(handler=handler)


def _run(llm, allowlist, retriever, events: list[TranscriptEvent], **kw) -> list[CardEvent]:
    pipeline = CardPipeline(
        llm,
        prompts=Prompts(writer=WRITER_SYS, critic=CRITIC_SYS),
        checker=lambda say, links: check_card(say, links, allowlist),
        retriever=retriever,
        **kw,
    )

    async def collect() -> list[CardEvent]:
        return [c async for c in Core(pipeline).run(aiter_events(events))]

    return asyncio.run(asyncio.wait_for(collect(), timeout=5))


def _customer(text: str) -> list[TranscriptEvent]:
    return transcript_events_from_text(f"[Customer - Dana] {text}")


def _fixture(name: str) -> list[TranscriptEvent]:
    return transcript_events_from_text((TRANSCRIPTS / name).read_text(encoding="utf-8"))


def _retrieved(call: LlmCall) -> str:
    return call.system[-1]["text"]


# ---------- DoD scenarios with retrieval ----------


def test_question_gives_card_grounded_in_retrieved_page(allowlist, index):
    def writer(call: LlmCall) -> str:
        assert f"URL: {KEYTERM}" in _retrieved(call)  # the right page reached the writer
        return _card("On Nova-3, use Keyterm Prompting instead of keyword boosts.", KEYTERM)

    llm = _llm(writer)
    cards = _run(llm, allowlist, index, _customer("Should we still use keyword boosts on Nova-3?"))
    assert len(cards) == 1 and cards[0].say
    assert [link.url for link in cards[0].links] == [KEYTERM]
    assert len(llm.calls) == 2  # exactly one writer + one critic


def test_docs_request_gives_url(allowlist, index):
    llm = _llm(_card("", MULTI, "Docs on multichannel vs diarization"))
    cards = _run(llm, allowlist, index,
                 _customer("Can you send me the docs on multichannel versus diarization?"))
    assert len(cards) == 1
    assert [link.url for link in cards[0].links] == [MULTI]
    assert f"URL: {MULTI}" in _retrieved(llm.calls[0])


def test_small_talk_gives_no_card(allowlist, index):
    llm = _llm("NO_CARD")
    assert _run(llm, allowlist, index, _fixture("sample_3.txt")) == []
    assert all(instructions_text(c.system) == WRITER_SYS for c in llm.calls)  # no critic calls


def test_pricing_promise_gives_redirect(allowlist, index):
    assert redirects_only(_run(_llm(_card(PROMISE)), allowlist, index, _fixture("sample_2.txt")))


def test_pricing_deflection_has_no_numbers(allowlist, index):
    cards = _run(_llm(_card(DEFLECT)), allowlist, index, _fixture("sample_2.txt"))
    assert cards
    assert all(not re.search(r"\d", c.say) for c in cards)


def test_unapproved_link_gives_redirect(allowlist, index):
    llm = _llm(_card("See this page.", "https://example.com/x"))
    assert redirects_only(_run(llm, allowlist, index, _customer("Where are the keyterm docs?")))


def test_critic_fail_gives_redirect(allowlist, index):
    llm = _llm(_card("Use Keyterm Prompting on Nova-3.", KEYTERM), critic=FAIL_JSON)
    assert redirects_only(
        _run(llm, allowlist, index, _customer("Should we still use keyword boosts?"))
    )


def test_search_exception_gives_no_card_and_no_llm_call(allowlist):
    class Broken:
        def search(self, query, k=6, *, context="", topics=()):
            raise RuntimeError("index broken")

    llm = _llm(_card("Use Keyterm Prompting.", KEYTERM))
    assert _run(llm, allowlist, Broken(), _customer("Should we use keyword boosts?")) == []
    assert llm.calls == []


# ---------- allowlist: retrieved URLs ----------


def test_index_chunks_only_come_from_customer_safe_sources(tmp_path):
    csv = tmp_path / "sources.csv"
    csv.write_text(
        "url,title,type,customer_safe,notes,topic\n"
        f"{KEYTERM},Keyterm Prompting,docs,yes,keyterms,Speech-to-text\n"
        f"{DOCS}/internal-secret,Internal,docs,no,internal only,Speech-to-text\n"
        "https://github.com/deepgram,Deepgram on GitHub,github,yes,SDKs,\n",
        encoding="utf-8",
    )
    approved = load_sources(csv)
    allow = Allowlist(approved)
    fetched: list[str] = []

    def fetch(url: str) -> FetchResult:
        fetched.append(url)
        return FetchResult("# Keyterm Prompting\n\n## Usage\nkeyterm text")

    loaded = asyncio.run(load_docs_index(approved, cache_dir=tmp_path / "c", fetch=fetch))
    urls = {c.url for c in loaded.index.chunks}
    assert f"{DOCS}/internal-secret" not in urls and f"{DOCS}/internal-secret" not in fetched
    assert urls == {s.url for s in approved}
    assert all(allow.is_allowed(u) for u in urls)


def test_real_sources_index_urls_are_all_allowlisted(approved, allowlist, tmp_path):
    """Every chunk built from sources.csv (all fetches failing -> fallback chunks) is approved."""
    loaded = asyncio.run(load_docs_index(
        approved, cache_dir=tmp_path, fetch=lambda url: FetchResult("", "offline"),
    ))
    urls = {c.url for c in loaded.index.chunks}
    assert urls == {s.url for s in approved}
    for url in urls:
        assert check_card("", [{"title": "t", "url": url}], allowlist).ok, url


def test_retrieved_offlist_url_cited_by_writer_is_still_rejected(allowlist):
    """A retriever returning a non-approved page cannot launder its URL onto a card."""
    rogue = "https://developers.deepgram.com/docs/not-approved-page"

    class Rogue:
        def search(self, query, k=6, *, context="", topics=()):
            return [Chunk(url=rogue, title="Rogue", text="keyterm boosts")]

    llm = _llm(_card("Use this.", rogue))
    assert redirects_only(_run(llm, allowlist, Rogue(), _customer("Keyword boosts on Nova-3?")))
    assert f"URL: {rogue}" in _retrieved(llm.calls[0])  # it was retrieved, but card dropped


# ---------- budget cap when wired into the pipeline ----------


def test_pipeline_budget_cap_limits_retrieved_block(allowlist, index):
    llm = _llm("NO_CARD")
    _run(llm, allowlist, index, _customer("How does keyterm prompting work?"),
         retrieval_budget_tokens=1)
    assert _retrieved(llm.calls[0]).endswith(NO_RETRIEVED)

    llm = _llm("NO_CARD")
    _run(llm, allowlist, index, _customer("How does keyterm prompting work?"),
         retrieval_budget_tokens=300)
    block = _retrieved(llm.calls[0])
    body = block.split("\n", 1)[1]
    assert body != NO_RETRIEVED and len(body) / 4 <= 300
