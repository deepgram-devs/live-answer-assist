"""Extra coverage: LLM errors not cached, per-URL cache keys, no secret leakage in logs."""

import asyncio
import logging
from pathlib import Path

from dg_link_helper.engine.knowledge import STATUS_ERROR, STATUS_SUMMARIZED, SourceSummarizer
from tests.fakes import FakeLlm
from tests.test_knowledge import FakeFetch, Src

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
