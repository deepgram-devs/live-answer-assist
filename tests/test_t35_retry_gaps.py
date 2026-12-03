"""Tester gap checks for T35 retry 1: conditional FAQ prompts and hints from unusable rows.

Invented fixture rows only; the LLM is faked. No network, no API keys.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from live_answer_assist.engine.answer import CardPipeline, Prompts
from live_answer_assist.engine.docs_index import Chunk
from live_answer_assist.engine.faq import faq_chunks, faq_hints
from live_answer_assist.engine.guards import check_card
from live_answer_assist.engine.sources import Allowlist, load_sources
from tests.fakes import FakeLlm, critic_json

REPO = Path(__file__).resolve().parent.parent
DIAR = "https://developers.deepgram.com/docs/diarization"
Q = "How do I turn on speaker diarization?"
ROW = {"id": "cccc333333", "question": "Can widgets speak Esperanto?",
       "current_answer": "Yes, set lang=eo. " + "Widgets hum quietly. " * 200,
       "answer_status": "Verified", "last_verified": "2026-11-01", "time_sensitive": False}


class _Fixed:
    """A retriever that always returns the same chunks."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks

    def search(self, query, k=6, *, context="", topics=()):
        return list(self.chunks)[:k]


def _run(chunks: list[Chunk], budget: int) -> FakeLlm:
    allowlist = Allowlist(load_sources(REPO / "sources.csv"))
    writer = (f"QUESTION: {Q}\nSAY THIS: Set diarize=true.\nLINKS:\n"
              f"- Speaker Diarization — {DIAR}\nCONFIDENCE: High — none")
    llm = FakeLlm(responses=[writer, critic_json()])
    pipeline = CardPipeline(
        llm,
        prompts=Prompts(writer="WRITER", critic="CRITIC", writer_faq="FAQ RULES W",
                        critic_faq="FAQ RULES C"),
        retriever=_Fixed(chunks),
        retrieval_budget_tokens=budget,
        checker=lambda say, links: check_card(say, links, allowlist),
    )
    asyncio.run(pipeline.run(f"[Customer] {Q}", Q))
    return llm


def _docs_chunk() -> Chunk:
    return Chunk(url=DIAR, title="Speaker Diarization", text="Set diarize=true.")


def test_faq_rules_not_sent_when_the_faq_chunk_is_cut_by_the_token_budget():
    faq = faq_chunks([ROW])
    assert len(faq) == 1
    llm = _run([_docs_chunk(), faq[0]], budget=60)  # room for the docs chunk only
    for call in llm.calls:
        texts = [block.get("text", "") for block in call.system]
        assert all("FAQ RULES" not in t for t in texts)
        assert all("internal FAQ:" not in t for t in texts)


def test_faq_rules_sent_when_the_faq_chunk_fits():
    llm = _run([_docs_chunk(), faq_chunks([ROW])[0]], budget=5000)
    assert [c.system[-1]["text"] for c in llm.calls] == ["FAQ RULES W", "FAQ RULES C"]


def test_rows_with_only_commitment_text_bring_no_hints():
    row = {**ROW, "current_answer": "Esperanto output is on the roadmap for next quarter.",
           "doc_hints": [DIAR]}
    assert faq_chunks([row]) == []
    assert faq_hints([row]) == {}


def test_unverified_rows_bring_no_hints():
    for status in ("Unanswered", "Defer to Sales", "Changed", "Needs review", "", None):
        assert faq_hints([{**ROW, "answer_status": status, "doc_hints": [DIAR]}]) == {}
