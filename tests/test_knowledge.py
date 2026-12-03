"""Tests for startup knowledge loading: fetch, cached summaries, knowledge block format."""

import asyncio
import threading
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from live_answer_assist.engine.knowledge import (
    FETCH_FAILED,
    STATUS_CACHED,
    STATUS_ERROR,
    STATUS_FETCH_FAILED,
    STATUS_SUMMARIZED,
    SUMMARY_FAILED,
    SourceSummarizer,
    build_knowledge,
    fetch_text,
    load_knowledge,
)
from live_answer_assist.engine.llm import LlmResult
from tests.fakes import FakeLlm as _BaseFakeLlm
from tests.fakes import LlmCall

DOCS_URL = "https://developers.deepgram.com/docs/diarization"
BLOG_URL = "https://deepgram.com/learn/some-post"


@dataclass
class FakeLlm(_BaseFakeLlm):
    """`FakeLlm` that also accepts (and records) `thinking`/`effort`, whatever the base supports."""

    options: list[dict] = field(default_factory=list)

    async def complete_with_meta(self, *, thinking=None, effort=None, **kwargs) -> LlmResult:
        self.options.append({"thinking": thinking, "effort": effort})
        return await super().complete_with_meta(**kwargs)


@dataclass
class Src:
    url: str
    title: str = ""
    type: str = "docs"


@dataclass
class Resp:
    """Minimal stand-in for a streamed `requests.Response`."""

    text: str
    ok: bool = True
    content_type: str = "text/html; charset=utf-8"
    status_code: int = 0
    encoding: str | None = "utf-8"
    chunks_read: int = 0
    closed: bool = False

    def __post_init__(self) -> None:
        if not self.status_code:
            self.status_code = 200 if self.ok else 404
        self.headers = {"content-type": self.content_type} if self.content_type else {}

    def iter_content(self, chunk_size: int = 1):
        body = self.text.encode("utf-8")
        for i in range(0, len(body), chunk_size):
            self.chunks_read += 1
            yield body[i : i + chunk_size]

    def close(self) -> None:
        self.closed = True


class FakeSession:
    """Records requested URLs and kwargs; returns scripted responses or raises."""

    def __init__(self, responses: dict) -> None:
        self.responses = responses
        self.requested: list[str] = []
        self.kwargs: list[dict] = []

    def get(self, url: str, **kwargs):
        self.requested.append(url)
        self.kwargs.append(kwargs)
        item = self.responses.get(url, Resp("", ok=False))
        if isinstance(item, Exception):
            raise item
        return item


class FakeFetch:
    """Thread-safe fake page fetcher."""

    def __init__(self, pages: dict[str, str]) -> None:
        self.pages = pages
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def __call__(self, url: str) -> str:
        with self._lock:
            self.calls.append(url)
        return self.pages.get(url, "")


# ---------- fetch_text ----------


def test_fetch_tries_md_first_for_deepgram_docs() -> None:
    session = FakeSession({DOCS_URL + ".md": Resp("# Diarization\nUse `diarize=true`.")})
    text = fetch_text(DOCS_URL + "/", session=session)
    assert session.requested == [DOCS_URL + ".md"]
    assert "diarize=true" in text


def test_fetch_falls_back_to_page_url() -> None:
    session = FakeSession(
        {DOCS_URL + ".md": Resp("not found", ok=False), DOCS_URL: Resp("<p>Page</p>")}
    )
    assert fetch_text(DOCS_URL, session=session) == "Page"
    assert session.requested == [DOCS_URL + ".md", DOCS_URL]


def test_fetch_non_docs_url_fetches_only_url_and_strips_html() -> None:
    html = "<html><body><h1>Title</h1><script></script><p>Body <b>text</b></p></body></html>"
    session = FakeSession({BLOG_URL: Resp(html)})
    text = fetch_text(BLOG_URL, session=session)
    assert session.requested == [BLOG_URL]
    assert "<" not in text
    assert "Title" in text and "Body text" in text


def test_fetch_caps_length() -> None:
    session = FakeSession({BLOG_URL: Resp("x" * 50000)})
    assert len(fetch_text(BLOG_URL, session=session)) == 20000


def test_fetch_failure_returns_empty() -> None:
    session = FakeSession({DOCS_URL + ".md": OSError("boom"), DOCS_URL: OSError("boom")})
    assert fetch_text(DOCS_URL, session=session) == ""
    assert fetch_text(BLOG_URL, session=FakeSession({BLOG_URL: Resp("   ")})) == ""


# ---------- SourceSummarizer ----------


def _summarizer(tmp_path: Path, llm: FakeLlm, fetch: FakeFetch, **kw) -> SourceSummarizer:
    return SourceSummarizer(llm, cache_dir=tmp_path / "cache", fetch=fetch, **kw)


def test_summarize_calls_llm_then_caches(tmp_path: Path) -> None:
    llm = FakeLlm(responses=["Summary A"])
    fetch = FakeFetch({DOCS_URL: "page text"})
    summ = _summarizer(tmp_path, llm, fetch, model="sum-model")
    src = Src(DOCS_URL, "Diarization")

    assert asyncio.run(summ.summarize(src)) == "Summary A"
    call = llm.calls[0]
    assert call.model == "sum-model"
    assert call.user.startswith(f"URL: {DOCS_URL}") and "page text" in call.user
    assert "support engineer" in call.system
    assert summ.cache_path(DOCS_URL).read_text() == "Summary A"

    # Second call (even from a fresh summarizer) hits neither the LLM nor the fetcher.
    summ2 = _summarizer(tmp_path, llm, fetch, model="sum-model")
    result = asyncio.run(summ2.summarize_with_status(src))
    assert result.summary == "Summary A"
    assert result.status == STATUS_CACHED
    assert len(llm.calls) == 1
    assert fetch.calls == [DOCS_URL]


def test_fetch_failure_is_not_cached_as_summary(tmp_path: Path) -> None:
    llm = FakeLlm(responses=["Recovered summary"])
    fetch = FakeFetch({})
    summ = _summarizer(tmp_path, llm, fetch, fetch_failure_ttl_s=0)
    src = Src(DOCS_URL)

    result = asyncio.run(summ.summarize_with_status(src))
    assert result.summary == FETCH_FAILED
    assert result.status == STATUS_FETCH_FAILED
    assert llm.calls == []
    assert not summ.cache_path(DOCS_URL).exists()

    fetch.pages[DOCS_URL] = "now available"
    assert asyncio.run(summ.summarize(src)) == "Recovered summary"
    assert fetch.calls == [DOCS_URL, DOCS_URL]


def test_empty_summary_is_not_cached(tmp_path: Path) -> None:
    summ = _summarizer(tmp_path, FakeLlm(responses=["  "]), FakeFetch({DOCS_URL: "t"}))
    result = asyncio.run(summ.summarize_with_status(Src(DOCS_URL)))
    assert result.status == STATUS_ERROR
    assert not summ.cache_path(DOCS_URL).exists()


def test_cache_version_invalidates(tmp_path: Path) -> None:
    llm = FakeLlm(responses=["old", "new"])
    fetch = FakeFetch({DOCS_URL: "text"})
    src = Src(DOCS_URL)
    old = _summarizer(tmp_path, llm, fetch, cache_version="v1")
    new = _summarizer(tmp_path, llm, fetch, cache_version="v2")

    assert asyncio.run(old.summarize(src)) == "old"
    assert old.cache_path(DOCS_URL) != new.cache_path(DOCS_URL)
    assert asyncio.run(new.summarize(src)) == "new"
    assert len(llm.calls) == 2


def test_summarize_all_concurrent_with_error_isolation(tmp_path: Path) -> None:
    urls = [f"https://example.com/p{i}" for i in range(4)]
    started = 0
    gate = asyncio.Event()

    async def run() -> list:
        nonlocal started

        class GatedLlm(FakeLlm):
            async def complete_with_meta(self, **kw) -> LlmResult:
                nonlocal started
                started += 1
                if started == 3:  # all three fetchable sources are in flight together
                    gate.set()
                await asyncio.wait_for(gate.wait(), timeout=2)
                if "p1" in kw["user"]:
                    raise RuntimeError("LLM down")
                return LlmResult(text=f"sum of {kw['user'].split()[1]}")

        fetch = FakeFetch({u: "text" for u in urls if not u.endswith("p2")})
        summ = _summarizer(tmp_path, GatedLlm(), fetch)
        return await summ.summarize_all([Src(u) for u in urls])

    results = asyncio.run(run())
    assert [r.status for r in results] == [
        STATUS_SUMMARIZED,
        STATUS_ERROR,
        STATUS_FETCH_FAILED,
        STATUS_SUMMARIZED,
    ]
    assert results[0].summary == f"sum of {urls[0]}"
    assert results[1].summary == SUMMARY_FAILED
    assert results[3].summary == f"sum of {urls[3]}"


# ---------- build_knowledge / load_knowledge ----------


def test_build_knowledge_format() -> None:
    sources = [Src(DOCS_URL, "Diarization", "docs"), Src(BLOG_URL, "", "blog")]
    text = build_knowledge(sources, ["Sum 1", "Sum 2"])
    assert text == (
        f"[S1] Diarization\nURL: {DOCS_URL}\nType: docs\nSum 1\n\n"
        f"[S2] {BLOG_URL}\nURL: {BLOG_URL}\nType: blog\nSum 2"
    )


def test_build_knowledge_with_faq() -> None:
    text = build_knowledge([Src(DOCS_URL, "D")], ["S"], faq_text="Q: a?\nA: b.")
    assert text.endswith(
        "[FAQ] Approved customer-safe FAQ answers (no links unless listed above)\nQ: a?\nA: b."
    )
    assert build_knowledge([Src(DOCS_URL, "D")], ["S"], faq_text="  ").count("[FAQ]") == 0


def test_build_knowledge_length_mismatch() -> None:
    with pytest.raises(ValueError):
        build_knowledge([Src(DOCS_URL)], [])


def test_load_knowledge(tmp_path: Path) -> None:
    def handler(call: LlmCall) -> str:
        return "summary for " + call.user.split()[1]

    sources = [Src(DOCS_URL, "Diarization"), Src(BLOG_URL, "Blog", "blog")]
    fetch = FakeFetch({DOCS_URL: "a"})
    summ = _summarizer(tmp_path, FakeLlm(handler=handler), fetch)
    kb = asyncio.run(load_knowledge(sources, summ))

    assert kb.source_count == 2
    assert kb.statuses == {DOCS_URL: STATUS_SUMMARIZED, BLOG_URL: STATUS_FETCH_FAILED}
    assert kb.elapsed_s >= 0
    assert f"[S1] Diarization\nURL: {DOCS_URL}\nType: docs\nsummary for {DOCS_URL}" in kb.text
    assert f"[S2] Blog\nURL: {BLOG_URL}\nType: blog\n{FETCH_FAILED}" in kb.text


# ---------- stop reasons and cache version ----------

@pytest.mark.parametrize("stop", ["max_tokens", "refusal"])
def test_unfinished_summary_not_cached_and_logged(tmp_path: Path, caplog, stop) -> None:
    llm = FakeLlm(responses=[LlmResult(text="cut off mid", stop_reason=stop), "Full summary"])
    fetch = FakeFetch({DOCS_URL: "page text"})
    summ = _summarizer(tmp_path, llm, fetch)
    with caplog.at_level("WARNING", logger="live_answer_assist.engine.knowledge"):
        first = asyncio.run(summ.summarize_with_status(Src(DOCS_URL)))
    assert first.status == STATUS_ERROR and first.summary == SUMMARY_FAILED
    assert not summ.cache_path(DOCS_URL).exists()
    assert any(f"stop_reason={stop}" in r.getMessage() for r in caplog.records)
    second = asyncio.run(summ.summarize_with_status(Src(DOCS_URL)))  # retried next startup
    assert (second.status, second.summary) == (STATUS_SUMMARIZED, "Full summary")


def test_summary_max_tokens_raised_and_cache_version_bumped(tmp_path: Path) -> None:
    from live_answer_assist.engine import knowledge

    assert knowledge.SUMMARY_MAX_TOKENS >= 900
    assert knowledge.CACHE_VERSION != "v1"
    llm = FakeLlm(responses=["S"])
    summ = _summarizer(tmp_path, llm, FakeFetch({DOCS_URL: "t"}))
    asyncio.run(summ.summarize(Src(DOCS_URL)))
    assert llm.calls[0].max_tokens == knowledge.SUMMARY_MAX_TOKENS
    v1 = _summarizer(tmp_path, llm, FakeFetch({}), cache_version="v1")
    assert v1.cache_path(DOCS_URL) != summ.cache_path(DOCS_URL)  # old v1 files are ignored
