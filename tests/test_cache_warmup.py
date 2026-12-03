"""Prompt-cache layout, cache TTL, startup warm-up, cache token logging, TOC page count and
stray temp-file cleanup (T24a). Fake LLM and fetcher only: no network, no keys."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path

import pytest

from live_answer_assist.engine import docs_index as di
from live_answer_assist.engine.answer import (
    WARMUP_CRITIC_USER,
    WARMUP_MAX_TOKENS,
    WARMUP_WRITER_USER,
    CardPipeline,
    Prompts,
    cache_control,
)
from live_answer_assist.engine.core import Core, aiter_events
from live_answer_assist.engine.docs_index import DocsCache, load_docs_index
from live_answer_assist.engine.llm import LlmResult
from live_answer_assist.engine.routing import Routing
from live_answer_assist.engine.toc import build_toc, toc_page_count
from live_answer_assist.events import CardEvent, Link, TranscriptEvent
from tests.fakes import FakeLlm, LlmCall, critic_json, instructions_text

WRITER_SYS = "WRITER INSTRUCTIONS"
CRITIC_SYS = "CRITIC INSTRUCTIONS"
TOC = "## Approved pages (table of contents)\n### Speech-to-text\n- Diarization <https://x/d>"
DIAR = "https://developers.deepgram.com/docs/diarization"
CARD_TEXT = f"""QUESTION: How to get speaker labels
SAY THIS: Turn on diarization by setting diarize=true on the request.
LINKS:
- Diarization — {DIAR}
CONFIDENCE: High — none"""
# Anthropic API limit on cache_control breakpoints per request.
MAX_BREAKPOINTS = 4


@dataclass
class _Check:
    ok: bool
    reasons: list[str]
    links: list[Link]


def _checker(say: str, links: list[Link]) -> _Check:
    """Approves everything (safety checks are tested elsewhere)."""
    return _Check(ok=True, reasons=[], links=list(links))


class _Retriever:
    def search(self, query, k=6, *, context="", topics=()):
        return []


def _llm(writer=CARD_TEXT, critic=None, usage: dict[str, int] | None = None) -> FakeLlm:
    def handler(call: LlmCall):
        is_writer = instructions_text(call.system) == WRITER_SYS
        reply = writer if is_writer else (critic if critic is not None else critic_json())
        if isinstance(reply, BaseException):
            raise reply
        if usage is not None:
            return LlmResult(text=reply, **usage)
        return reply

    return FakeLlm(handler=handler)


def _pipeline(llm, *, knowledge_text: str = TOC, **kw) -> CardPipeline:
    return CardPipeline(
        llm,
        knowledge_text=knowledge_text,
        prompts=Prompts(writer=WRITER_SYS, critic=CRITIC_SYS),
        checker=_checker,
        **kw,
    )


def _breakpoints(system: list[dict]) -> int:
    return sum(1 for block in system if "cache_control" in block)


# ---------- cache layout ----------

def test_toc_first_then_instructions_then_uncached_retrieved() -> None:
    llm = _llm()
    pipe = _pipeline(llm, retriever=_Retriever())
    result = asyncio.run(pipe.run("[Customer] speaker labels?", "speaker labels?"))
    assert result.reason == "card"
    writer, critic = llm.calls
    # The writer's instructions end with the run's team list (same cached block).
    writer_sys = WRITER_SYS + "\n\n" + Routing().prompt_text()
    for call, instructions in ((writer, writer_sys), (critic, CRITIC_SYS)):
        toc, instr, retrieved = call.system
        assert toc == {"type": "text", "text": "# Knowledge sources\n" + TOC,
                       "cache_control": {"type": "ephemeral"}}
        assert instr == {"type": "text", "text": instructions,
                         "cache_control": {"type": "ephemeral"}}
        assert "cache_control" not in retrieved
        assert retrieved["text"].startswith("# Knowledge sources (retrieved for this question)")
        assert _breakpoints(call.system) <= MAX_BREAKPOINTS
    # writer and critic start with the byte-identical TOC block: one shared cached prefix
    assert writer.system[0] == critic.system[0]
    assert writer.system[1] != critic.system[1]


def test_without_knowledge_instructions_alone_are_cached() -> None:
    llm = _llm()
    asyncio.run(_pipeline(llm, knowledge_text="  ").run("[Customer] q?", "q?"))
    for call in llm.calls:
        assert len(call.system) == 1
        assert call.system[0]["cache_control"] == {"type": "ephemeral"}


def test_cache_ttl_1h_on_both_breakpoints_only() -> None:
    llm = _llm()
    pipe = _pipeline(llm, retriever=_Retriever(), cache_ttl="1h")
    assert pipe.cache_ttl == "1h"
    asyncio.run(pipe.run("[Customer] q?", "q?"))
    for call in llm.calls:
        toc, instr, retrieved = call.system
        assert toc["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
        assert instr["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
        assert "cache_control" not in retrieved


def test_cache_control_shapes_and_default_ttl() -> None:
    assert cache_control() == {"type": "ephemeral"}  # 5m is the API default
    assert cache_control("5m") == {"type": "ephemeral"}
    assert cache_control("1h") == {"type": "ephemeral", "ttl": "1h"}
    assert _pipeline(_llm()).cache_ttl == "5m"


@pytest.mark.parametrize("bad", ["2h", "", "1H", "300s"])
def test_unknown_cache_ttl_rejected_at_construction(bad) -> None:
    with pytest.raises(ValueError, match="cache_ttl"):
        _pipeline(_llm(), cache_ttl=bad)


def test_cache_blocks_are_fresh_dicts_per_breakpoint() -> None:
    pipe = _pipeline(_llm())
    toc, instr = pipe._writer_system
    assert toc["cache_control"] is not instr["cache_control"]


# ---------- warm-up ----------

def test_warm_up_one_writer_and_one_critic_call_with_cached_blocks() -> None:
    llm = _llm()
    pipe = _pipeline(llm, retriever=_Retriever(), writer_model="w-model",
                     critic_model="c-model", writer_effort="medium")
    result = asyncio.run(pipe.warm_up())
    assert result.ok and result.reason == "ok"
    writer, critic = llm.calls
    assert (writer.model, critic.model) == ("w-model", "c-model")
    assert (writer.user, critic.user) == (WARMUP_WRITER_USER, WARMUP_CRITIC_USER)
    assert writer.max_tokens == critic.max_tokens == WARMUP_MAX_TOKENS
    assert (writer.effort, critic.effort) == ("medium", "low")
    assert writer.thinking == critic.thinking == {"type": "disabled"}
    # exactly the cached blocks (no retrieved block), same as the real calls start with
    assert writer.system == pipe._writer_system and critic.system == pipe._critic_system
    assert writer.system[0] == critic.system[0]
    assert set(result.timings) == {"writer_ms", "critic_ms", "total_ms"}


def test_warm_up_sends_thinking_disabled_even_when_thinking_enabled() -> None:
    # budget_tokens must be < max_tokens; with WARMUP_MAX_TOKENS=16 an enabled config would 400
    enabled = {"type": "enabled", "budget_tokens": 1024}
    llm = _llm()
    pipe = _pipeline(llm, writer_thinking=enabled, critic_thinking=enabled,
                     writer_effort="xhigh", critic_effort="max")
    result = asyncio.run(pipe.warm_up())
    assert result.ok
    for call in llm.calls:
        assert call.thinking == {"type": "disabled"}
        assert call.max_tokens == WARMUP_MAX_TOKENS
        assert call.effort == "high"  # xhigh/max are rejected with thinking disabled
    # same cached system blocks as the real calls, so they still read the warm-up's cache
    writer, critic = llm.calls
    assert writer.system == pipe._writer_system and critic.system == pipe._critic_system
    # real calls keep the configured thinking
    llm.calls.clear()
    asyncio.run(pipe.run("[Customer] q?", "q?"))
    assert [c.thinking for c in llm.calls] == [enabled, enabled]


def test_warm_up_returns_no_card_even_if_writer_writes_one() -> None:
    llm = _llm(writer=CARD_TEXT)
    result = asyncio.run(_pipeline(llm).warm_up())
    assert result.ok
    assert not hasattr(result, "card")


def test_warm_up_then_core_emits_cards_only_for_the_call() -> None:
    llm = _llm()
    pipe = _pipeline(llm)

    async def scenario() -> list[CardEvent]:
        await pipe.warm_up()
        core = Core(pipe)
        events = [TranscriptEvent(speaker="customer", text="Great, thanks, bye!",
                                  is_final=True, utterance_end=True)]
        return [card async for card in core.run(aiter_events(events))]

    def handler(call: LlmCall) -> str:
        if call.user == WARMUP_WRITER_USER:
            return CARD_TEXT  # a valid card from the warm-up must still never be shown
        if instructions_text(call.system) == WRITER_SYS:
            return "NO_CARD"  # small talk in the call itself
        return critic_json()

    llm.handler = handler
    cards = asyncio.run(scenario())
    assert cards == []  # the warm-up writer "card" never became a CardEvent
    assert [c.user for c in llm.calls][:2] == [WARMUP_WRITER_USER, WARMUP_CRITIC_USER]


def test_warm_up_logs_cache_tokens_and_timing(caplog) -> None:
    usage = {"cache_creation_input_tokens": 5000, "cache_read_input_tokens": 0}
    llm = _llm(usage=usage)
    with caplog.at_level(logging.INFO, logger="live_answer_assist.engine.answer"):
        result = asyncio.run(_pipeline(llm).warm_up())
    assert result.cache_tokens == {
        "writer": {"cache_creation": 5000, "cache_read": 0},
        "critic": {"cache_creation": 5000, "cache_read": 0},
    }
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("warm-up:"))
    assert "reason=ok" in line and "total_ms" in line and "'cache_creation': 5000" in line
    assert next(r for r in caplog.records if r.getMessage().startswith("warm-up:")).levelname \
        == "INFO"


def test_warm_up_unknown_usage_is_none() -> None:
    result = asyncio.run(_pipeline(_llm()).warm_up())
    assert result.cache_tokens["writer"] == {"cache_creation": None, "cache_read": None}


def test_warm_up_error_is_logged_not_raised(caplog) -> None:
    llm = _llm(writer=RuntimeError("overloaded sk-secret"))
    with caplog.at_level(logging.INFO, logger="live_answer_assist.engine.answer"):
        result = asyncio.run(_pipeline(llm).warm_up())
    assert not result.ok and result.reason == "error"
    assert len(llm.calls) == 1  # critic skipped after the writer failed
    messages = [r.getMessage() for r in caplog.records]
    assert "warm-up error: RuntimeError" in messages
    assert all("sk-secret" not in m for m in messages)


def test_warm_up_critic_error_is_logged_not_raised() -> None:
    llm = _llm(critic=ValueError("bad"))
    result = asyncio.run(_pipeline(llm).warm_up())
    assert not result.ok and result.reason == "error"
    assert "writer" in result.cache_tokens and "critic" not in result.cache_tokens


def test_warm_up_deadline() -> None:
    class Slow:
        async def complete(self, **kwargs) -> str:
            await asyncio.sleep(5)
            return "x"

    result = asyncio.run(_pipeline(Slow(), deadline_s=0.05).warm_up())
    assert not result.ok and result.reason == "timeout"


def test_warm_up_works_with_complete_only_client() -> None:
    class Plain:
        def __init__(self) -> None:
            self.users: list[str] = []

        async def complete(self, *, user, **kwargs) -> str:
            self.users.append(user)
            return "NO_CARD"

    client = Plain()
    result = asyncio.run(_pipeline(client).warm_up())
    assert result.ok and client.users == [WARMUP_WRITER_USER, WARMUP_CRITIC_USER]


# ---------- per-call cache token logging ----------

def test_card_calls_log_cache_tokens(caplog) -> None:
    usage = {"cache_creation_input_tokens": 0, "cache_read_input_tokens": 4321}
    llm = _llm(usage=usage)
    with caplog.at_level(logging.INFO, logger="live_answer_assist.engine.answer"):
        result = asyncio.run(_pipeline(llm).run("[Customer] q?", "q?"))
    assert result.reason == "card"
    messages = [r.getMessage() for r in caplog.records]
    assert "writer cache tokens: creation=0 read=4321" in messages
    assert "critic cache tokens: creation=0 read=4321" in messages


def test_cache_tokens_logged_once_per_real_call(caplog) -> None:
    from types import SimpleNamespace

    from live_answer_assist.engine.llm import AnthropicLlm

    usage = SimpleNamespace(input_tokens=11, output_tokens=3,
                            cache_creation_input_tokens=0, cache_read_input_tokens=4321)

    class _Messages:
        def __init__(self) -> None:
            self.replies = [CARD_TEXT, critic_json()]

        async def create(self, **kwargs):
            text = self.replies.pop(0)
            return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)],
                                   usage=usage, stop_reason="end_turn")

    llm = AnthropicLlm("not-a-key", client=SimpleNamespace(messages=_Messages()))
    with caplog.at_level(logging.INFO):
        result = asyncio.run(_pipeline(llm).run("[Customer] q?", "q?"))
    assert result.reason == "card"
    cache_lines = [r.getMessage() for r in caplog.records if "4321" in r.getMessage()]
    assert cache_lines == ["writer cache tokens: creation=0 read=4321",
                           "critic cache tokens: creation=0 read=4321"]


# ---------- TOC page count ----------

@dataclass
class _Src:
    url: str
    title: str
    notes: str = ""
    topic: str = ""


def test_toc_page_count_counts_entries_in_the_toc() -> None:
    sources = [
        _Src("https://d/a", "A", "has <angle> brackets", "Speak"),
        _Src("https://d/b", "B", "", "Listen"),
        _Src("https://d/b", "B dup"),  # duplicate URL: one entry
        _Src("https://d/c", "C — dash", "notes"),
    ]
    toc = build_toc(sources)
    assert toc_page_count(toc) == 3
    assert toc_page_count("") == 0
    # notes shortened to fit a tiny budget: still every page counted
    assert toc_page_count(build_toc(sources, budget_tokens=1)) == 3


def test_toc_page_count_matches_repo_sources() -> None:
    from live_answer_assist.engine.sources import load_sources

    sources = load_sources(Path(__file__).resolve().parent.parent / "sources.csv")
    toc = build_toc(sources)
    assert toc_page_count(toc) == len({s.url for s in sources})


# ---------- stray temp files ----------

KEY = "0123456789abcdef"


def _seed(cache_dir: Path) -> Path:
    docs = cache_dir / f"docs-{di.DOCS_CACHE_VERSION}"
    docs.mkdir(parents=True)
    for name in (f"{KEY}.md.tmp", f"{KEY}.failed.tmp", f"{KEY}.md", "notes.tmp",
                 f"{KEY}.txt.tmp", "ABCDEF0123456789.md.tmp"):
        (docs / name).write_text("x", encoding="utf-8")
    (docs / f"{'f' * 16}.md.tmp").mkdir()  # a directory is never removed
    (cache_dir / f"{KEY}.md.tmp").write_text("x", encoding="utf-8")  # outside the docs dir
    return docs


def test_remove_stray_temp_files_only_removes_own_temp_names(tmp_path) -> None:
    docs = _seed(tmp_path)
    removed = DocsCache(tmp_path).remove_stray_temp_files()
    assert removed == 2
    assert sorted(p.name for p in docs.iterdir()) == sorted([
        f"{KEY}.md", "notes.tmp", f"{KEY}.txt.tmp", "ABCDEF0123456789.md.tmp", "f" * 16 + ".md.tmp",
    ])
    assert (tmp_path / f"{KEY}.md.tmp").exists()


def test_remove_stray_temp_files_missing_dir_is_fine(tmp_path) -> None:
    assert DocsCache(tmp_path / "nope").remove_stray_temp_files() == 0


def test_temp_name_pattern_matches_what_atomic_write_creates(tmp_path) -> None:
    cache = DocsCache(tmp_path)
    url = "https://developers.deepgram.com/docs/x"
    for path in (cache.page_path(url), cache.failure_path(url)):
        tmp = path.with_suffix(path.suffix + ".tmp")
        assert di._TEMP_NAME_RE.fullmatch(tmp.name), tmp.name


def test_load_docs_index_cleans_temp_files_at_startup(tmp_path, caplog) -> None:
    docs = _seed(tmp_path)
    source = _Src("https://developers.deepgram.com/docs/x", "X", "notes")
    with caplog.at_level(logging.INFO, logger="live_answer_assist.engine.docs_index"):
        loaded = asyncio.run(load_docs_index(
            [source], cache_dir=tmp_path, fetch=lambda url: "# X\nbody text", deadline_s=None,
        ))
    assert loaded.statuses[source.url] == di.DOC_FETCHED
    assert not (docs / f"{KEY}.md.tmp").exists() and not (docs / f"{KEY}.failed.tmp").exists()
    assert (docs / "notes.tmp").exists() and (docs / f"{KEY}.md").exists()
    assert any("removed 2 stray temp file(s)" in r.getMessage() for r in caplog.records)
