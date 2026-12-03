"""Extra coverage: LLM errors not cached, per-URL cache keys, no secret leakage in logs."""

import asyncio
import logging
from pathlib import Path

from live_answer_assist.engine.knowledge import (
    STATUS_ERROR,
    STATUS_SUMMARIZED,
    SUMMARY_FAILED,
    SourceSummarizer,
)
from tests.test_knowledge import FakeFetch, FakeLlm, Src

A = "https://example.com/a"
B = "https://example.com/b"


def test_llm_exception_not_cached_and_retried(tmp_path: Path) -> None:
    llm = FakeLlm(responses=[RuntimeError("boom"), "ok"])
    summ = SourceSummarizer(llm, cache_dir=tmp_path, fetch=FakeFetch({A: "t"}))
    [r] = asyncio.run(summ.summarize_all([Src(A)]))
    assert r.status == STATUS_ERROR
    assert not summ.cache_path(A).exists()
    [r2] = asyncio.run(summ.summarize_all([Src(A)]))
    assert r2.status == STATUS_SUMMARIZED and r2.summary == "ok"


def test_cache_keyed_per_url(tmp_path: Path) -> None:
    llm = FakeLlm(responses=["sa", "sb"])
    summ = SourceSummarizer(llm, cache_dir=tmp_path, fetch=FakeFetch({A: "t", B: "t"}))
    assert summ.cache_path(A) != summ.cache_path(B)
    assert asyncio.run(summ.summarize(Src(A))) == "sa"
    assert asyncio.run(summ.summarize(Src(B))) == "sb"
    assert asyncio.run(summ.summarize(Src(A))) == "sa"


def test_error_log_does_not_include_exception_message(tmp_path: Path, caplog) -> None:
    secret = "sk-ant-SECRET-should-not-leak"
    llm = FakeLlm(responses=[RuntimeError(f"auth failed for {secret}")])
    summ = SourceSummarizer(llm, cache_dir=tmp_path, fetch=FakeFetch({A: "t"}))
    with caplog.at_level(logging.DEBUG):
        asyncio.run(summ.summarize_all([Src(A)]))
    assert secret not in caplog.text
    assert not any(secret in p.read_text() for p in tmp_path.iterdir())


# ---------- thinking / effort (hidden thinking must not eat the summary budget) ----------


def test_summarizer_disables_thinking_with_low_effort_by_default(tmp_path: Path) -> None:
    llm = FakeLlm(responses=["s"])
    summ = SourceSummarizer(llm, cache_dir=tmp_path, fetch=FakeFetch({A: "t"}))
    asyncio.run(summ.summarize(Src(A)))
    assert llm.options == [{"thinking": {"type": "disabled"}, "effort": "low"}]


def test_summarizer_thinking_and_effort_are_configurable(tmp_path: Path) -> None:
    llm = FakeLlm(responses=["s", "s"])
    custom = {"type": "enabled", "budget_tokens": 1024}
    summ = SourceSummarizer(
        llm, cache_dir=tmp_path / "a", fetch=FakeFetch({A: "t"}), thinking=custom, effort="high"
    )
    asyncio.run(summ.summarize(Src(A)))
    omitted = SourceSummarizer(
        llm, cache_dir=tmp_path / "b", fetch=FakeFetch({A: "t"}), thinking=None, effort=None
    )
    asyncio.run(omitted.summarize(Src(A)))
    assert llm.options == [
        {"thinking": custom, "effort": "high"},
        {"thinking": None, "effort": None},
    ]


def test_default_thinking_dict_is_not_shared(tmp_path: Path) -> None:
    llm = FakeLlm(responses=["s"])
    summ = SourceSummarizer(llm, cache_dir=tmp_path, fetch=FakeFetch({A: "t"}))
    asyncio.run(summ.summarize(Src(A)))
    llm.options[0]["thinking"]["type"] = "enabled"  # a client mutating what it was given
    fresh = FakeLlm(responses=["s"])
    other = SourceSummarizer(fresh, cache_dir=tmp_path / "x", fetch=FakeFetch({A: "t"}))
    asyncio.run(other.summarize(Src(A)))
    assert fresh.options[0]["thinking"] == {"type": "disabled"}


def test_empty_summary_is_failure_not_cached_and_retried(tmp_path: Path) -> None:
    """A thinking-only reply (joined text "") must not be cached as a summary."""
    llm = FakeLlm(responses=["", "real summary"])
    fetch = FakeFetch({A: "t"})
    summ = SourceSummarizer(llm, cache_dir=tmp_path, fetch=fetch)
    [r] = asyncio.run(summ.summarize_all([Src(A)]))
    assert r.status == STATUS_ERROR and r.summary == SUMMARY_FAILED
    assert not summ.cache_path(A).exists()
    [r2] = asyncio.run(summ.summarize_all([Src(A)]))
    assert r2.status == STATUS_SUMMARIZED and r2.summary == "real summary"
    assert fetch.calls == [A, A]
