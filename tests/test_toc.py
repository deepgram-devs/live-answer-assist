"""T23 table of contents (TOC): built from sources.csv, prompt-cached, links outside the retrieved
pages, Early Access / billing links vs. commitments. Fake LLM and fetches; no network."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from pathlib import Path

import pytest

from live_answer_assist.engine.answer import RETRIEVED_HEADER, CardPipeline, Prompts, load_prompts
from live_answer_assist.engine.docs_index import (
    TOPIC_ALIASES,
    canonical_topic,
    estimate_tokens,
    load_docs_index,
)
from live_answer_assist.engine.guards import check_card
from live_answer_assist.engine.sources import Allowlist, load_sources
from live_answer_assist.engine.toc import (
    DEFAULT_TOC_BUDGET_TOKENS,
    OTHER_TOPIC,
    TOC_HEADER,
    build_toc,
)
from live_answer_assist.events import Link
from tests.fakes import FakeLlm, LlmCall, critic_json, is_redirect
from tests.test_dod_retriever import PAGES, _fake_fetch

REPO = Path(__file__).resolve().parent.parent
D = "https://developers.deepgram.com"
LLM_MODELS = f"{D}/docs/llm/models"
LLM_OVERVIEW = f"{D}/docs/llm"
BILLING = f"{D}/reference/manage/billing/breakdown/get"
USAGE = f"{D}/reference/manage/usage/get"
WRITER_SYS, CRITIC_SYS = "WRITER INSTRUCTIONS", "CRITIC INSTRUCTIONS"
# Haiku's minimum cacheable prefix; instructions alone were below it (T21 review).
HAIKU_MIN_CACHE_TOKENS = 4096
_URL_IN_TOC = re.compile(r"<(https?://[^>\s]+)>")


@dataclass(frozen=True)
class Src:
    url: str
    title: str
    type: str = "docs"
    notes: str = ""
    topic: str = ""


@pytest.fixture(scope="module")
def approved():
    return load_sources(REPO / "sources.csv")


@pytest.fixture(scope="module")
def toc(approved) -> str:
    return build_toc(approved)


@pytest.fixture(scope="module")
def index(approved, tmp_path_factory):
    """Index over the 7 fixture docs pages only (no /docs/llm or billing pages)."""
    subset = [s for s in approved if s.url in PAGES]
    loaded = asyncio.run(
        load_docs_index(subset, cache_dir=tmp_path_factory.mktemp("docs"), fetch=_fake_fetch)
    )
    return loaded.index


def _sections(toc: str) -> dict[str, list[str]]:
    """Topic heading -> TOC URLs under it, in order."""
    out: dict[str, list[str]] = {}
    current = None
    for line in toc.splitlines():
        if line.startswith("### "):
            current = line[4:]
            out[current] = []
        elif line.startswith("- ") and current is not None:
            out[current].extend(_URL_IN_TOC.findall(line))
    return out


# ---------- build_toc ----------

def test_toc_lists_every_allowlisted_url_exactly_once(approved, toc) -> None:
    urls = _URL_IN_TOC.findall(toc)
    assert sorted(urls) == sorted(Allowlist(approved).urls)
    assert len(urls) == len(set(urls)) == len(Allowlist(approved))
    assert len(urls) >= 399


def test_toc_is_deterministic(approved, toc) -> None:
    assert build_toc(approved) == toc
    assert build_toc(list(approved)) == build_toc(tuple(approved))


def test_toc_within_budget_with_full_notes(approved, toc) -> None:
    tokens = estimate_tokens(toc)
    assert tokens <= DEFAULT_TOC_BUDGET_TOKENS
    assert "…" not in toc  # the real sources fit without shortening notes
    assert toc.startswith(TOC_HEADER)


def test_toc_grouped_by_canonical_topic_in_sorted_order(approved, toc) -> None:
    sections = _sections(toc)
    names = list(sections)
    assert names == sorted((n for n in names if n != OTHER_TOPIC), key=str.lower) + (
        [OTHER_TOPIC] if OTHER_TOPIC in names else []
    )
    by_url = {s.url: canonical_topic(s.topic, TOPIC_ALIASES) or OTHER_TOPIC for s in approved}
    for topic, urls in sections.items():
        assert urls, topic
        assert all(by_url[u] == topic for u in urls)
    # reference breadcrumb topics are folded into docs topics
    assert "Speak" not in sections and "Manage" not in sections
    assert BILLING in sections["Platform"]
    assert LLM_MODELS in sections["LLM"]
    # pages keep source order within a topic
    order = [s.url for s in approved]
    for urls in sections.values():
        assert urls == sorted(urls, key=order.index)


def test_toc_line_format_and_duplicate_rows() -> None:
    sources = [
        Src("https://d/b", "Bee", notes="  two\n lines ", topic="speak"),
        Src("https://d/a", "Ay", topic="Speech-to-text"),
        Src("https://d/b", "Bee again", notes="dup"),
        Src("https://d/z", "", notes="no title"),
    ]
    toc = build_toc(sources)
    assert toc == (
        f"{TOC_HEADER}\n\n"
        "### Speech-to-text\n- Ay <https://d/a>\n\n"
        "### Text-to-speech\n- Bee — two lines <https://d/b>\n\n"
        f"### {OTHER_TOPIC}\n- https://d/z — no title <https://d/z>"
    )
    assert build_toc([]) == ""


def test_toc_over_budget_shortens_notes_never_drops_pages() -> None:
    sources = [Src(f"https://d/{i}", f"Page {i}", notes="word " * 100, topic="STT")
               for i in range(20)]
    full = build_toc(sources, budget_tokens=10**6)
    budget = estimate_tokens(full) // 2
    short = build_toc(sources, budget_tokens=budget)
    assert estimate_tokens(short) <= budget
    assert "…" in short
    assert _URL_IN_TOC.findall(short) == [s.url for s in sources]
    # impossible budget: notes dropped, all pages still listed
    tiny = build_toc(sources, budget_tokens=10)
    assert _URL_IN_TOC.findall(tiny) == [s.url for s in sources]
    assert "word" not in tiny


# ---------- prompt caching: system blocks ----------

def _llm(writer: str, critic: str | None = None) -> FakeLlm:
    def handler(call: LlmCall) -> str:
        if "# Card to review" in call.user:
            return critic if critic is not None else critic_json()
        return writer

    return FakeLlm(handler=handler)


def _pipeline(llm, toc, allowlist, index, prompts=None) -> CardPipeline:
    return CardPipeline(
        llm, knowledge_text=toc,
        prompts=prompts or Prompts(writer=WRITER_SYS, critic=CRITIC_SYS),
        checker=lambda say, links: check_card(say, links, allowlist),
        retriever=index,
    )


def _link_card(say: str, url: str, title: str = "Doc") -> str:
    return (f"QUESTION: The ask\nSAY THIS: {say}\nLINKS:\n- {title} — {url}\n"
            "CONFIDENCE: High — none")


def test_toc_is_in_cached_block_before_uncached_retrieved_block(approved, toc, index) -> None:
    keyterm = f"{D}/docs/keyterm"
    llm = _llm(_link_card("Use keyterm prompting on Nova-3.", keyterm))
    pipe = _pipeline(llm, toc, Allowlist(approved), index,
                     prompts=load_prompts(REPO / "prompts"))
    result = asyncio.run(pipe.run("[Customer] Keyterm on Nova-3?", "Keyterm on Nova-3?"))
    assert result.reason == "card"
    assert len(llm.calls) == 2  # writer + critic both get the TOC
    for call in llm.calls:
        static, instructions, retrieved = call.system
        assert static["cache_control"] == {"type": "ephemeral"}
        assert instructions["cache_control"] == {"type": "ephemeral"}
        assert static["text"] == "# Knowledge sources\n" + toc
        assert "cache_control" not in retrieved
        assert retrieved["text"].startswith(
            "# Knowledge sources (retrieved for this question)\n" + RETRIEVED_HEADER)
        # the cached prefix is now long enough for Haiku to cache it
        prefix = estimate_tokens(instructions["text"]) + estimate_tokens(static["text"])
        assert prefix >= HAIKU_MIN_CACHE_TOKENS
    # the cached prefix is byte-identical across utterances
    llm2 = _llm("NO_CARD")
    pipe2 = _pipeline(llm2, toc, Allowlist(approved), index,
                      prompts=load_prompts(REPO / "prompts"))
    asyncio.run(pipe2.run("[Customer] What voices?", "What voices?"))
    assert llm2.calls[0].system[:2] == llm.calls[0].system[:2]


# ---------- links outside the retrieved pages ----------

def test_docs_request_links_toc_page_not_in_retrieved(approved, toc, index) -> None:
    llm = _llm(_link_card("", LLM_MODELS, "Deepgram LLM models"))
    pipe = _pipeline(llm, toc, Allowlist(approved), index)
    ask = "Is there a doc listing your LLM models?"
    result = asyncio.run(pipe.run(f"[Customer] {ask}", ask))
    assert LLM_MODELS not in result.retrieved_urls  # search could not find it
    assert f"<{LLM_MODELS}>" in llm.calls[0].system[0]["text"]  # but the TOC lists it
    assert result.reason == "card", result.reason
    assert [link.url for link in result.card.links] == [LLM_MODELS]
    assert result.card.say == ""


def test_link_not_in_toc_is_still_rejected(approved, toc, index) -> None:
    bad = f"{D}/docs/llm/pricing-preview"
    assert bad not in toc
    llm = _llm(_link_card("", bad))
    result = asyncio.run(_pipeline(llm, toc, Allowlist(approved), index)
                         .run("[Customer] LLM pricing doc?", "LLM pricing doc?"))
    assert is_redirect(result.card) and result.reason.startswith("checks_failed")
    assert len(llm.calls) == 1  # critic never called


# ---------- Early Access / billing pages: neutral vs. promising text ----------

NEUTRAL = [
    ("Deepgram LLMs are in Early Access; the models page lists what is available now.",
     LLM_MODELS),
    ("Deepgram-hosted LLMs for voice agents are served from the think endpoint.", LLM_OVERVIEW),
    ("The billing breakdown endpoint returns usage and cost per project.", BILLING),
    ("The usage endpoint reports your project's usage.", USAGE),
]
PROMISING = [
    ("Think-Fast will be generally available next quarter.", LLM_MODELS),
    ("Deepgram LLMs go GA in Q3.", LLM_OVERVIEW),
    ("Your usage will be free during Early Access.", LLM_MODELS),
    ("We can give you a discount on usage.", BILLING),
    ("We guarantee 99.9% uptime for the billing API.", USAGE),
]


@pytest.mark.parametrize("say,url", NEUTRAL)
def test_early_access_and_billing_links_with_neutral_text_pass(
    approved, toc, index, say, url
) -> None:
    allowlist = Allowlist(approved)
    assert url in allowlist
    check = check_card(say, [Link(title="Doc", url=url)], allowlist)
    assert check.ok, check.reasons
    llm = _llm(_link_card(say, url))
    result = asyncio.run(_pipeline(llm, toc, allowlist, index).run("[Customer] q?", "q?"))
    assert result.reason == "card" and result.card.say == say
    assert len(llm.calls) == 2


@pytest.mark.parametrize("say,url", PROMISING)
def test_early_access_and_billing_links_with_promises_are_dropped(
    approved, toc, index, say, url
) -> None:
    allowlist = Allowlist(approved)
    check = check_card(say, [Link(title="Doc", url=url)], allowlist)
    assert not check.ok
    llm = _llm(_link_card(say, url))
    result = asyncio.run(_pipeline(llm, toc, allowlist, index).run("[Customer] q?", "q?"))
    assert is_redirect(result.card) and result.reason.startswith("checks_failed")
    assert len(llm.calls) == 1  # dropped before the critic


def test_critic_rejection_drops_neutral_early_access_card(approved, toc, index) -> None:
    llm = _llm(_link_card(NEUTRAL[0][0], LLM_MODELS),
               critic=critic_json(score=4, passes=False, failed=("no_commitments",)))
    result = asyncio.run(_pipeline(llm, toc, Allowlist(approved), index).run("[Customer] q?", "q?"))
    assert is_redirect(result.card) and result.reason.startswith("critic_rejected")


def test_live_prompts_explain_toc_and_early_access() -> None:
    writer = " ".join((REPO / "prompts" / "live_addendum.md").read_text().split())
    critic = " ".join((REPO / "prompts" / "live_critic_addendum.md").read_text().split())
    assert "Use the table of contents only to choose links" in writer
    assert "Facts in SAY THIS must come from the retrieved sections" in writer
    assert "At most 3 links" in writer
    assert "Early Access or beta pages" in writer and "/docs/llm" in writer
    assert "approved even if that page is not in the retrieved sections" in critic
    assert "not support for an answer fact" in critic
    assert "Fail no_commitments" in critic and "Early Access" in critic
