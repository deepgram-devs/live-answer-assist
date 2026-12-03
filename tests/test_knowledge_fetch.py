"""Fetch robustness (reasons, caps, redirects) and the fetch-failure negative cache."""

import asyncio
import json
import logging
from pathlib import Path

import requests

from live_answer_assist.engine.knowledge import (
    FETCH_FAILED,
    STATUS_CACHED,
    STATUS_ERROR,
    STATUS_FETCH_FAILED,
    STATUS_FETCH_FAILED_CACHED,
    STATUS_SUMMARIZED,
    FetchResult,
    SourceSummarizer,
    fetch_page,
    load_knowledge,
)
from tests.test_knowledge import FakeLlm, FakeSession, Resp, Src

KEYTERM = "https://developers.deepgram.com/docs/keyterm"
BLOG = "https://deepgram.com/learn/post"
SECRET_BODY = "PAGE-BODY-MUST-NOT-BE-LOGGED"


# ---------- fetch_page ----------


def test_md_404_falls_back_to_html_page() -> None:
    session = FakeSession(
        {
            KEYTERM + ".md": Resp("Not Found", ok=False, status_code=404),
            KEYTERM: Resp("<html><body><h1>Keyterm</h1><p>Use keyterm=</p></body></html>"),
        }
    )
    result = fetch_page(KEYTERM, session=session)
    assert result.ok and result.reason == ""
    assert "Keyterm" in result.text and "keyterm=" in result.text
    assert session.requested == [KEYTERM + ".md", KEYTERM]


def test_request_options_follow_redirects_stream_and_timeout() -> None:
    session = FakeSession({BLOG: Resp("<p>ok</p>")})
    fetch_page(BLOG, session=session)
    [kw] = session.kwargs
    assert kw["allow_redirects"] is True
    assert kw["stream"] is True
    assert kw["timeout"] == 10.0


def test_redirected_response_is_used() -> None:
    final = Resp("<p>Moved page body</p>")
    final.url = BLOG + "-new"  # what requests reports after following a redirect
    final.history = [Resp("", ok=True, status_code=301)]
    result = fetch_page(BLOG, session=FakeSession({BLOG: final}))
    assert result.text == "Moved page body"


def test_markdown_kept_as_is_and_script_style_dropped_from_html() -> None:
    md = "# Title\n\n| a | b |\n|---|---|\n| 1 | 2 |"
    session = FakeSession({KEYTERM + ".md": Resp(md, content_type="text/markdown")})
    assert fetch_page(KEYTERM, session=session).text == md

    html = "<html><head><style>.x{}</style><script>var a=1;</script></head><p>Hi</p></html>"
    assert fetch_page(BLOG, session=FakeSession({BLOG: Resp(html)})).text == "Hi"


def test_oversized_response_download_is_capped() -> None:
    resp = Resp("y" * 1_000_000, content_type="text/plain")
    result = fetch_page(BLOG, session=FakeSession({BLOG: resp}), max_bytes=100_000)
    assert len(result.text) == 20000  # text cap still applies
    # Stopped after ~100 KB of 64 KB chunks instead of reading the whole 1 MB body.
    assert resp.chunks_read == 2
    assert resp.closed


def test_byte_cap_applies_before_text_cap() -> None:
    resp = Resp("z" * 5000, content_type="text/plain")
    assert len(fetch_page(BLOG, session=FakeSession({BLOG: resp}), max_bytes=1000).text) == 1000


def test_empty_after_parsing_is_failure() -> None:
    resp = Resp("<html><script>only()</script></html>")
    result = fetch_page(BLOG, session=FakeSession({BLOG: resp}))
    assert not result.ok and result.reason == "empty"


def test_unsupported_content_type_is_failure() -> None:
    resp = Resp("%PDF-1.7", content_type="application/pdf")
    result = fetch_page(BLOG, session=FakeSession({BLOG: resp}))
    assert result.reason == "unsupported content-type application/pdf"


def test_missing_content_type_is_accepted() -> None:
    resp = Resp("<p>fine</p>", content_type="")
    assert fetch_page(BLOG, session=FakeSession({BLOG: resp})).text == "fine"


def test_exception_reason_is_type_name_only() -> None:
    session = FakeSession(
        {
            KEYTERM + ".md": requests.exceptions.ConnectTimeout("secret detail"),
            KEYTERM: Resp("", ok=False, status_code=503),
        }
    )
    result = fetch_page(KEYTERM, session=session)
    assert result == FetchResult("", "md: ConnectTimeout; page: HTTP 503")
    assert "secret detail" not in result.reason


def test_single_candidate_reason_has_no_label() -> None:
    result = fetch_page(BLOG, session=FakeSession({BLOG: OSError("x")}))
    assert result.reason == "OSError"


# ---------- SourceSummarizer: warnings + negative cache ----------


class Clock:
    def __init__(self, now: float = 1_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class ScriptedFetch:
    """Fetcher returning FetchResults from a mutable map; counts calls."""

    def __init__(self, results: dict[str, FetchResult]) -> None:
        self.results = results
        self.calls: list[str] = []

    def __call__(self, url: str) -> FetchResult:
        self.calls.append(url)
        return self.results.get(url, FetchResult("", "HTTP 404"))


def _summ(tmp_path: Path, fetch, clock: Clock, llm: FakeLlm | None = None, **kw):
    return SourceSummarizer(
        llm or FakeLlm(responses=["S"] * 5),
        cache_dir=tmp_path / "cache",
        fetch=fetch,
        clock=clock,
        **kw,
    )


def test_fetch_failure_logs_one_warning_with_url_and_reason(tmp_path: Path, caplog) -> None:
    session = FakeSession(
        {
            KEYTERM + ".md": Resp(SECRET_BODY, ok=False, status_code=404),
            KEYTERM: Resp(f"<script>{SECRET_BODY}</script>"),
        }
    )
    summ = _summ(tmp_path, lambda u: fetch_page(u, session=session), Clock())
    with caplog.at_level(logging.WARNING, logger="live_answer_assist.engine.knowledge"):
        result = asyncio.run(summ.summarize_with_status(Src(KEYTERM)))
    assert result.status == STATUS_FETCH_FAILED
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    line = warnings[0].getMessage()
    assert KEYTERM in line and "md: HTTP 404; page: empty" in line
    assert "\n" not in line
    assert SECRET_BODY not in caplog.text
    assert SECRET_BODY not in summ.failure_path(KEYTERM).read_text()


def test_negative_cache_skips_refetch_within_ttl_then_retries(tmp_path: Path) -> None:
    clock = Clock()
    fetch = ScriptedFetch({})
    summ = _summ(tmp_path, fetch, clock, fetch_failure_ttl_s=3600)
    src = Src(KEYTERM)

    assert asyncio.run(summ.summarize_with_status(src)).status == STATUS_FETCH_FAILED
    entry = json.loads(summ.failure_path(KEYTERM).read_text())
    assert entry == {"url": KEYTERM, "failed_at": clock.now, "reason": "HTTP 404"}

    clock.now += 3599
    # A fresh summarizer (warm startup) honours the on-disk entry.
    summ2 = _summ(tmp_path, fetch, clock, fetch_failure_ttl_s=3600)
    result = asyncio.run(summ2.summarize_with_status(src))
    assert result == type(result)(FETCH_FAILED, STATUS_FETCH_FAILED_CACHED)
    assert fetch.calls == [KEYTERM]

    clock.now += 1  # TTL reached: retry
    assert asyncio.run(summ2.summarize_with_status(src)).status == STATUS_FETCH_FAILED
    assert fetch.calls == [KEYTERM, KEYTERM]


def test_cached_failure_logs_warning(tmp_path: Path, caplog) -> None:
    clock = Clock()
    summ = _summ(tmp_path, ScriptedFetch({}), clock)
    asyncio.run(summ.summarize_with_status(Src(KEYTERM)))
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="live_answer_assist.engine.knowledge"):
        asyncio.run(summ.summarize_with_status(Src(KEYTERM)))
    assert len(caplog.records) == 1
    assert KEYTERM in caplog.text and "cached" in caplog.text and "HTTP 404" in caplog.text


def test_success_after_ttl_replaces_negative_entry(tmp_path: Path) -> None:
    clock = Clock()
    fetch = ScriptedFetch({})
    llm = FakeLlm(responses=["Keyterm summary"])
    summ = _summ(tmp_path, fetch, clock, llm=llm, fetch_failure_ttl_s=60)
    src = Src(KEYTERM)

    asyncio.run(summ.summarize_with_status(src))
    assert summ.failure_path(KEYTERM).exists()

    clock.now += 61
    fetch.results[KEYTERM] = FetchResult("page text")
    result = asyncio.run(summ.summarize_with_status(src))
    assert result.status == STATUS_SUMMARIZED
    assert not summ.failure_path(KEYTERM).exists()
    assert summ.cache_path(KEYTERM).read_text() == "Keyterm summary"
    assert asyncio.run(summ.summarize_with_status(src)).status == STATUS_CACHED


def test_successful_fetch_clears_entry_even_if_llm_fails(tmp_path: Path) -> None:
    clock = Clock()
    fetch = ScriptedFetch({})
    summ = _summ(tmp_path, fetch, clock, llm=FakeLlm(responses=["  "]), fetch_failure_ttl_s=0)
    asyncio.run(summ.summarize_with_status(Src(KEYTERM)))
    fetch.results[KEYTERM] = FetchResult("page text")
    assert asyncio.run(summ.summarize_with_status(Src(KEYTERM))).status == STATUS_ERROR
    assert not summ.failure_path(KEYTERM).exists()


def test_empty_summary_logs_warning(tmp_path: Path, caplog) -> None:
    fetch = ScriptedFetch({KEYTERM: FetchResult("page text")})
    summ = _summ(tmp_path, fetch, Clock(), llm=FakeLlm(responses=[""]))
    with caplog.at_level(logging.WARNING, logger="live_answer_assist.engine.knowledge"):
        asyncio.run(summ.summarize_with_status(Src(KEYTERM)))
    assert KEYTERM in caplog.text and "empty summary" in caplog.text


def test_corrupt_or_future_negative_entry_is_ignored(tmp_path: Path) -> None:
    clock = Clock()
    fetch = ScriptedFetch({KEYTERM: FetchResult("t")})
    summ = _summ(tmp_path, fetch, clock)
    path = summ.failure_path(KEYTERM)
    path.parent.mkdir(parents=True)

    path.write_text("not json")
    assert asyncio.run(summ.summarize_with_status(Src(KEYTERM))).status == STATUS_SUMMARIZED

    summ.cache_path(KEYTERM).unlink()
    path.write_text(json.dumps({"url": KEYTERM, "failed_at": clock.now + 999, "reason": "x"}))
    assert asyncio.run(summ.summarize_with_status(Src(KEYTERM))).status == STATUS_SUMMARIZED
    assert len(fetch.calls) == 2


def test_negative_entry_is_versioned_with_cache(tmp_path: Path) -> None:
    clock = Clock()
    fetch = ScriptedFetch({})
    v1 = _summ(tmp_path, fetch, clock, cache_version="v1")
    v2 = _summ(tmp_path, fetch, clock, cache_version="v2")
    assert v1.failure_path(KEYTERM) != v2.failure_path(KEYTERM)
    assert v1.failure_path(KEYTERM).suffix == ".failed"
    asyncio.run(v1.summarize_with_status(Src(KEYTERM)))
    assert asyncio.run(v2.summarize_with_status(Src(KEYTERM))).status == STATUS_FETCH_FAILED


def test_load_knowledge_reports_cached_failure_status(tmp_path: Path) -> None:
    clock = Clock()
    fetch = ScriptedFetch({BLOG: FetchResult("blog text")})
    summ = _summ(tmp_path, fetch, clock)
    sources = [Src(KEYTERM, "Keyterm"), Src(BLOG, "Blog", "blog")]
    asyncio.run(load_knowledge(sources, summ))
    kb = asyncio.run(load_knowledge(sources, summ))
    assert kb.statuses == {KEYTERM: STATUS_FETCH_FAILED_CACHED, BLOG: STATUS_CACHED}
    assert f"[S1] Keyterm\nURL: {KEYTERM}\nType: docs\n{FETCH_FAILED}" in kb.text


def test_legacy_string_fetcher_still_supported(tmp_path: Path) -> None:
    summ = _summ(tmp_path, lambda u: "", Clock())
    assert asyncio.run(summ.summarize_with_status(Src(BLOG))).status == STATUS_FETCH_FAILED
    assert json.loads(summ.failure_path(BLOG).read_text())["reason"] == "empty"
