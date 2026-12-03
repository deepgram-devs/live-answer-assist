"""T65b tester probes: page_key dot segments, encoded dots, %2F, scheme-less text.

page_key is for matching only; leaning to match more may only block overlay rows, never take
an approved sources.csv row off the allowlist.
"""
from __future__ import annotations

import asyncio

import pytest

from live_answer_assist import cli, knowledge_overlay as ko
from live_answer_assist.engine.sources import Allowlist, Source
from live_answer_assist.knowledge_overlay import KnowledgeService, OverlayError, merge_sources
from tests.test_knowledge_t65_probe import REPO, SECRET

D = "https://developers.deepgram.com"


@pytest.mark.parametrize("climbing", [
    D + "/../../docs/secret-page",
    D + "/docs/../../../docs/secret-page",
    D + "/a/b/../../../../docs/secret-page",
    D + "/../docs/./secret-page/.",
])
def test_dot_segments_above_root_stop_at_root(climbing: str) -> None:
    assert ko.page_key(climbing) == ko.page_key(SECRET)
    assert merge_sources([], [Source(url=SECRET, title="s", type="docs")], [climbing]) == []


def test_climbing_never_yields_a_relative_or_empty_path() -> None:
    assert ko.page_key(D + "/../../x") == "//developers.deepgram.com/x"
    assert ko.page_key(D + "/..") == "//developers.deepgram.com"
    assert ko.page_key(D + "/docs/..") == "//developers.deepgram.com"


@pytest.mark.parametrize("encoded", [
    D + "/docs/x/%2e%2e/secret-page",
    D + "/docs/x/%2E%2e/secret-page",
    D + "/docs/x/.%2e/secret-page",
    D + "/docs/%2e/secret-page",
])
def test_encoded_dots_are_decoded_then_resolved(encoded: str) -> None:
    assert ko.page_key(encoded) == ko.page_key(SECRET)


@pytest.mark.parametrize("slashy", [
    D + "/docs/x%2F..%2Fsecret-page",
    D + "/docs/x%2f../secret-page",
    D + "/docs/x/..%2Fsecret-page",
    D + "/docs%2F%2e%2e%2Fdocs/secret-page",
])
def test_encoded_slash_is_never_decoded_into_a_segment_separator(slashy: str) -> None:
    assert ko.page_key(slashy) != ko.page_key(SECRET)
    assert "%2f" in ko.page_key(slashy)


@pytest.mark.parametrize("not_dots", ["/docs/.../x", "/docs/..x", "/docs/x..", "/docs/.x"])
def test_dot_lookalike_segments_are_kept(not_dots: str) -> None:
    assert ko.page_key(D + not_dots) == "//developers.deepgram.com" + not_dots


def test_dot_segment_spellings_of_approved_rows_never_drop_them(tmp_path) -> None:
    approved = cli.load_sources(REPO / "sources.csv")
    approved_urls = [s.url for s in approved]
    unsafe, overlay = [], []
    for url in approved_urls:
        unsafe += [url + "/./", url + "/x/..", url.replace("://", "://www.", 1) + "/%2e"]
        unsafe.append(url.split("://", 1)[1])  # scheme-less spelling
        overlay.append(Source(url=url + "/./", title="dup", type="page"))
    merged = merge_sources(approved, overlay, unsafe)
    assert [s.url for s in merged] == approved_urls
    assert [s.title for s in merged] == [s.title for s in approved]
    allowlist = Allowlist(merged)
    assert all(allowlist.is_allowed(u) for u in approved_urls)


def test_add_url_of_dot_spelled_approved_page_is_already_approved(tmp_path) -> None:
    service = KnowledgeService(
        tmp_path, package=lambda: "appeng", pdf_loader=lambda: None,
        fetch=lambda url: pytest.fail("must not fetch"),  # type: ignore[arg-type]
        known_urls=lambda: ({D + "/docs/x/../secret-page"}, set()),
    )
    assert asyncio.run(service.add_url(SECRET)) == "already approved (in sources.csv)"


def test_dot_spelled_unsafe_row_blocks_add_url(tmp_path) -> None:
    service = KnowledgeService(
        tmp_path, package=lambda: "appeng", pdf_loader=lambda: None,
        fetch=lambda url: pytest.fail("must not fetch"),  # type: ignore[arg-type]
        known_urls=lambda: (set(), {"developers.deepgram.com/docs/./x/../secret-page"}),
    )
    with pytest.raises(OverlayError, match="not customer-safe"):
        asyncio.run(service.add_url(SECRET))


@pytest.mark.parametrize("bad", [
    D + "/docs/%2e%2e/x", D + "/docs/../x", D + "/docs/./x",
])
def test_validate_approved_url_still_rejects_dot_and_encoded_paths(bad: str) -> None:
    with pytest.raises(OverlayError):
        ko.validate_approved_url(bad)


@pytest.mark.xfail(strict=True, reason="residual: scheme-less text containing '://' later "
                   "(query/fragment) is not read as '//'+text, so it falls back to raw text")
def test_scheme_less_unsafe_row_with_url_in_query_still_blocks() -> None:
    assert ko.page_key("developers.deepgram.com/docs/secret-page?ref=https://x") == \
        ko.page_key(SECRET)
