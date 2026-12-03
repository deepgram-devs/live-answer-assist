"""T48: extra public Markdown sources per package (fake fetcher, no network)."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest

from live_answer_assist import cli
from live_answer_assist.engine import extra_sources as es
from live_answer_assist.engine.answer import EXTRA_PAGE_LABEL, format_retrieved
from live_answer_assist.engine.docs_index import (
    DOC_FETCHED,
    DOC_STALE,
    Chunk,
    DocsCache,
    DocsIndex,
    load_docs_index,
)
from live_answer_assist.engine.docs_refresh import DAY_S, refresh_docs
from live_answer_assist.engine.extra_sources import (
    EXTRA_URL_PREFIX,
    ExtraSource,
    extra_page_url,
    extras_status,
    fetch_markdown,
    infer_kind,
    is_extra_chunk,
    load_extra_sources,
    page_key,
    parse_llms_index,
    split_llms_full,
    split_sections,
)
from live_answer_assist.engine.guards import check_card
from live_answer_assist.engine.knowledge import FetchResult
from live_answer_assist.engine.sources import Allowlist, Source
from live_answer_assist.packages import PackageError, load_package
from tests.fakes import critic_json
from tests.test_cli import FakeStt, _customer, _replay_args, fakes, keys  # noqa: F401
from tests.test_packages import PROFILES, write_package

HOST = "https://docs.example.com"
INDEX = f"{HOST}/llms.txt"
FULL = f"{HOST}/llms-full.txt"
APPROVED = f"{HOST}/docs/approved"
SOURCES = [Source(url=APPROVED, title="Approved", type="docs")]
FILLER = " ".join(["Widgets stream results with low latency over a websocket."] * 6)


class FakeFetch:
    """Serves `pages` (url -> text, or missing = failure) and records calls."""

    def __init__(self, pages: dict[str, str]) -> None:
        self.pages = pages
        self.calls: list[str] = []

    def __call__(self, url: str) -> FetchResult:
        self.calls.append(url)
        text = self.pages.get(url)
        return FetchResult(text) if text else FetchResult("", "HTTP 503")


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Any default (real) fetch in these tests is a bug."""

    def refuse(url: str, **kw: Any) -> FetchResult:
        raise AssertionError(f"network fetch attempted: {url}")

    monkeypatch.setattr(es, "fetch_markdown", refuse)


def _load(sources, cache_dir: Path, fetch, **kw) -> es.LoadedExtras:
    return asyncio.run(load_extra_sources(sources, cache_dir=cache_dir, fetch=fetch, **kw))


# ---------- the section splitter ----------

def test_split_keeps_heading_path_and_skips_headings_in_code_fences():
    md = (f"# Widgets\n\nIntro. {FILLER}\n\n## Streaming\n\n{FILLER}\n\n"
          f"### Options\n\n```bash\n# not a heading\ncurl x\n```\n{FILLER}\n\n"
          f"## Batch\n\n{FILLER}\n")
    chunks = split_sections(md, url=f"{HOST}/docs/widgets", title="Widgets")
    assert [c.heading for c in chunks] == ["", "Streaming", "Streaming > Options", "Batch"]
    assert "# not a heading" in chunks[2].text
    assert [c.seq for c in chunks] == [0, 1, 2, 3]
    assert all(c.url == f"{EXTRA_URL_PREFIX}{HOST}/docs/widgets" for c in chunks)
    assert all(c.page_summary.startswith("Intro.") for c in chunks)


def test_split_merges_tiny_sections_into_the_one_before_and_splits_long_ones():
    md = (f"# Widgets\n\n## Setup\n\n{FILLER}\n\n## Note\n\nShort tip about keys.\n\n"
          f"## Huge\n\n" + "\n\n".join([FILLER] * 12))
    chunks = split_sections(md, url=f"{HOST}/w", title="Widgets", max_tokens=200)
    setup = chunks[0]
    assert setup.heading == "Setup"
    assert "**Note**\nShort tip about keys." in setup.text  # merged, own heading kept
    assert not any(c.heading == "Note" for c in chunks)
    huge = [c for c in chunks if c.heading == "Huge"]
    assert len(huge) > 1 and all(len(c.text) <= 800 for c in huge)
    assert [c.seq for c in chunks] == list(range(len(chunks)))


def test_tiny_section_that_would_overflow_is_not_merged():
    big = "\n\n".join([FILLER] * 2)
    md = f"## A\n\n{big}\n\n## B\n\nTiny.\n"
    chunks = split_sections(md, url=f"{HOST}/w", title="W", max_tokens=len(big) // 4 + 2)
    assert [c.heading for c in chunks] == ["A", "B"]


def test_split_llms_full_uses_source_lines_and_ignores_fenced_and_inner_headings():
    text = (
        "Preamble that is not a page.\n\n"
        f"# Widgets\nSource: {HOST}/docs/widgets\n\n{FILLER}\n\n"
        "```md\n# Fenced heading\nSource: https://evil.example/x\n```\n\n"
        "# Inner heading without a source line\n\nStill the widgets page.\n\n"
        f"# Gadgets\n\n> One-line description.\n\nSource: {HOST}/docs/gadgets\n\n{FILLER}\n"
    )
    pages = split_llms_full(text, FULL)
    assert [(p.title, p.url) for p in pages] == [
        ("Widgets", f"{HOST}/docs/widgets"), ("Gadgets", f"{HOST}/docs/gadgets")]
    assert "Source:" not in pages[0].markdown.split("```")[0]
    assert "# Fenced heading" in pages[0].markdown
    assert "Still the widgets page." in pages[0].markdown
    assert "Preamble" not in "".join(p.markdown for p in pages)


def test_split_llms_full_without_source_lines_splits_every_h1():
    text = f"# Alpha Page\n\n{FILLER}\n\n## Sub\n\n{FILLER}\n\n# Beta\n\n{FILLER}\n"
    pages = split_llms_full(text, FULL)
    assert [(p.title, p.url) for p in pages] == [
        ("Alpha Page", f"{FULL}#alpha-page"), ("Beta", f"{FULL}#beta")]
    assert "## Sub" in pages[0].markdown


def test_split_llms_full_ignores_non_http_source_urls():
    pages = split_llms_full(f"# A\nSource: javascript:alert(1)\n\n{FILLER}\n", FULL)
    assert pages[0].url == f"{FULL}#a"


# ---------- llms.txt ----------

def test_parse_llms_index():
    text = (
        "# Docs\n\nIntro with a [link](https://docs.example.com/not-a-list-item.md).\n\n"
        "## Docs\n\n"
        "- [Widgets](https://docs.example.com/docs/widgets.md): How widgets work.\n"
        "- Guides > Start [Getting started](/docs/start): First steps\n"
        "* [Again](https://docs.example.com/docs/widgets.md)\n"
        "- [Other host](https://other.example.com/docs/x.md)\n"
        "- [Spec](https://docs.example.com/openapi.yaml)\n"
        "- [Plain http, skipped](http://docs.example.com/docs/plain.md)\n"
        "```\n- [Fenced](https://docs.example.com/docs/fenced.md)\n```\n"
        "1. [Numbered](https://docs.example.com/docs/numbered/)\n"
    )
    entries = parse_llms_index(text, INDEX)
    assert [(e.title, e.url, e.md_url) for e in entries] == [
        ("Widgets", f"{HOST}/docs/widgets", f"{HOST}/docs/widgets.md"),
        ("Getting started", f"{HOST}/docs/start", f"{HOST}/docs/start.md"),
        ("Numbered", f"{HOST}/docs/numbered", f"{HOST}/docs/numbered.md"),
    ]
    assert entries[0].description == "How widgets work."
    assert entries[1].description == "First steps"
    assert len(parse_llms_index(text, INDEX, max_pages=2)) == 2


@pytest.mark.parametrize(("url", "kind"), [
    (INDEX, "llms_txt"), (FULL, "llms_full"), (f"{HOST}/docs/x.md", "markdown"),
    (f"{HOST}/docs/x", None), (f"{HOST}/sitemap.xml", None),
])
def test_infer_kind(url, kind):
    assert infer_kind(url) == kind


def test_page_hint_is_a_breadcrumb_not_a_url():
    chunk = Chunk(url=f"{EXTRA_URL_PREFIX}{FULL}#alpha-page", title="Alpha", text="x")
    assert es.page_hint(chunk) == "docs.example.com › llms-full.txt › alpha-page"
    assert "://" not in es.page_hint(_extra_chunk())


def test_page_key_normalizes_for_dedupe():
    assert page_key(f"{HOST}/docs/a.md") == page_key(f"{HOST}/docs/a/") == f"{HOST}/docs/a"
    assert page_key("HTTPS://Docs.Example.com/docs/a#x?y") == f"{HOST}/docs/a"


# ---------- loading ----------

def _site() -> dict[str, str]:
    return {
        INDEX: (f"- [Approved]({APPROVED}.md): already in sources.csv\n"
                f"- [Widgets]({HOST}/docs/widgets.md): How widgets work.\n"
                f"- [Gadgets]({HOST}/docs/gadgets.md)\n"),
        f"{HOST}/docs/widgets.md": f"# Widgets\n\n## Streaming\n\n{FILLER}\n",
        f"{HOST}/docs/gadgets.md": f"# Gadgets\n\nGadgets are batch only. {FILLER}\n",
        f"{APPROVED}.md": "# Approved\n\nnever fetched\n",
    }


def test_llms_txt_pages_are_fetched_deduplicated_and_never_linkable(tmp_path):
    fetch = FakeFetch(_site())
    loaded = _load([ExtraSource(url=INDEX, kind="llms_txt")], tmp_path, fetch,
                   known_urls=[s.url for s in SOURCES])
    assert f"{APPROVED}.md" not in fetch.calls  # already approved: indexed from sources.csv
    assert loaded.skipped == 1 and loaded.pages == 2 and loaded.failed == 0
    assert {extra_page_url(c) for c in loaded.chunks} == {f"{HOST}/docs/widgets",
                                                          f"{HOST}/docs/gadgets"}
    assert all(is_extra_chunk(c) and c.url.startswith(EXTRA_URL_PREFIX) for c in loaded.chunks)
    allowlist = Allowlist(SOURCES)
    assert not any(allowlist.is_allowed(c.url) for c in loaded.chunks)
    line = extras_status(loaded)
    assert line.startswith("extra sources: 1 source(s), 2 pages, 2 sections")
    assert "1 already approved, skipped" in line and "never linked" in line


def test_markdown_and_llms_full_sources(tmp_path):
    page = f"{HOST}/notes/readme.md"
    fetch = FakeFetch({
        page: f"# Readme\n\n{FILLER}\n",
        FULL: f"# Widgets\nSource: {HOST}/docs/widgets\n\n{FILLER}\n\n"
              f"# Approved\nSource: {APPROVED}\n\n{FILLER}\n",
    })
    loaded = _load([ExtraSource(url=page, kind="markdown", title="Readme", topic="Platform"),
                    ExtraSource(url=FULL, kind="llms_full")], tmp_path, fetch,
                   known_urls=[APPROVED])
    urls = {extra_page_url(c) for c in loaded.chunks}
    assert urls == {page, f"{HOST}/docs/widgets"}
    assert loaded.skipped == 1
    readme = [c for c in loaded.chunks if extra_page_url(c) == page]
    assert readme[0].title == "Readme" and readme[0].topic == "Platform"


def test_cached_copies_are_used_and_failed_refetch_keeps_last_good_copy(tmp_path):
    source = [ExtraSource(url=INDEX, kind="llms_txt")]
    first = _load(source, tmp_path, FakeFetch(_site()))
    offline = FakeFetch({})
    again = _load(source, tmp_path, offline)  # normal start: cache only, no fetch
    assert offline.calls == [] and again.chunks == first.chunks
    refreshed = _load(source, tmp_path, offline, refresh=True)
    assert refreshed.chunks == first.chunks  # every refetch failed: last good copy
    assert refreshed.stale == len(refreshed.statuses) and refreshed.failed == 0
    assert "stale (last good copy)" in extras_status(refreshed)


def test_fetch_failure_without_cache_is_counted_never_raised(tmp_path):
    def broken(url: str) -> FetchResult:
        raise ConnectionError("boom")

    loaded = _load([ExtraSource(url=INDEX, kind="llms_txt"),
                    ExtraSource(url=f"{HOST}/x.md", kind="markdown")], tmp_path, broken)
    assert loaded.chunks == [] and loaded.failed == 2
    assert "2 failed" in extras_status(loaded)
    # An index that loads but whose pages fail: the pages count as failed.
    partial = _load([ExtraSource(url=INDEX, kind="llms_txt")], tmp_path / "p",
                    FakeFetch({INDEX: _site()[INDEX]}))
    assert partial.chunks == [] and partial.failed == 3


def test_page_fetches_respect_the_deadline(tmp_path):
    def slow(url: str) -> FetchResult:
        if url == INDEX:
            return FetchResult(_site()[INDEX])
        time.sleep(1.0)
        return FetchResult("# late\n\nlate")

    started = time.monotonic()
    loaded = _load([ExtraSource(url=INDEX, kind="llms_txt")], tmp_path, slow, deadline_s=0.2)
    assert time.monotonic() - started < 0.9
    assert loaded.chunks == [] and loaded.failed == 3


def test_max_pages_caps_llms_txt_pages(tmp_path):
    fetch = FakeFetch(_site())
    loaded = _load([ExtraSource(url=INDEX, kind="llms_txt", max_pages=1)], tmp_path, fetch)
    assert loaded.pages == 1 and fetch.calls == [INDEX, f"{APPROVED}.md"]


def test_no_sources_loads_nothing(tmp_path):
    assert _load([], tmp_path, FakeFetch({})) == es.LoadedExtras()


# ---------- never linkable ----------

def _extra_chunk() -> Chunk:
    return split_sections(f"# Gadgets\n\n## Batch\n\n{FILLER}\n", url=f"{HOST}/docs/gadgets",
                          title="Gadgets")[0]


def test_retrieved_block_shows_extra_url_as_hint_only():
    docs = Chunk(url=APPROVED, title="Approved", text="Approved fact.", heading="Intro", seq=0)
    text, urls = format_retrieved([docs, _extra_chunk()], 3000)
    assert f"URL: {APPROVED}" in text
    assert f"{EXTRA_PAGE_LABEL}docs.example.com › docs › gadgets" in text
    assert f"{HOST}/docs/gadgets" not in text and EXTRA_URL_PREFIX not in text
    assert urls == [APPROVED]  # extra pages are not approved pages


@pytest.mark.parametrize("url", [f"{HOST}/docs/gadgets", f"{EXTRA_URL_PREFIX}{HOST}/docs/gadgets",
                                 f"{HOST}/docs/gadgets.md"])
def test_guard_drops_a_card_linking_an_extra_page(url):
    check = check_card("Gadgets are batch only.", [{"title": "Gadgets", "url": url}],
                       Allowlist(SOURCES))
    assert not check.ok and check.links == []


# ---------- package.toml ----------

def test_package_extra_sources_parse_and_default_to_none(tmp_path):
    write_package(tmp_path, "plain", faq=None)
    assert load_package("plain", tmp_path, PROFILES).extra_sources == ()
    write_package(tmp_path, "more", faq=None, extra=(
        f'[[extra_sources]]\nurl = "{INDEX}"\n\n'
        f'[[extra_sources]]\nurl = "{HOST}/feed"\nkind = "markdown"\ntitle = "Feed"\n'
        'topic = "Platform"\nmax_pages = 5\n'))
    package = load_package("more", tmp_path, PROFILES)
    assert package.extra_sources == (
        ExtraSource(url=INDEX, kind="llms_txt"),
        ExtraSource(url=f"{HOST}/feed", kind="markdown", title="Feed", topic="Platform",
                    max_pages=5),
    )


@pytest.mark.parametrize(("extra", "match"), [
    ('extra_sources = "x"\n', "array of tables"),
    ('[[extra_sources]]\nurl = "http://docs.example.com/llms.txt"\n', "https"),
    ('[[extra_sources]]\nurl = "file:///etc/passwd.md"\n', "https"),
    ('[[extra_sources]]\nurl = ""\n', "non-empty"),
    (f'[[extra_sources]]\nurl = "{HOST}/sitemap.xml"\n', "kind must be one of"),
    (f'[[extra_sources]]\nurl = "{INDEX}"\nkind = "html"\n', "kind must be one of"),
    (f'[[extra_sources]]\nurl = "{INDEX}"\nmax_pages = 0\n', "max_pages"),
    (f'[[extra_sources]]\nurl = "{INDEX}"\nmax_pages = true\n', "max_pages"),
    (f'[[extra_sources]]\nurl = "{INDEX}"\nlinkable = true\n', "unknown key"),
    (f'[[extra_sources]]\nurl = "{INDEX}"\n[[extra_sources]]\nurl = "{INDEX}"\n', "twice"),
])
def test_invalid_extra_sources(tmp_path, extra, match):
    write_package(tmp_path, "p", faq=None, extra=extra)
    with pytest.raises(PackageError, match=match):
        load_package("p", tmp_path, PROFILES)


def test_shipped_packages_have_no_extra_sources(committed_packages_dir):
    for name in ("appeng", "sales"):
        assert load_package(name, committed_packages_dir, PROFILES).extra_sources == ()


# ---------- cli wiring ----------

def _args(tmp_path: Path, extra: tuple[ExtraSource, ...] = ()) -> Any:
    import argparse

    return argparse.Namespace(cache_dir=tmp_path, refresh_sources=False, fetch_deadline=5.0,
                              notes_dir=None, knowledge_package=None, extra_sources=extra)


def _docs_only(monkeypatch) -> None:
    async def fake_docs(sources, **kw):
        chunk = Chunk(url=APPROVED, title="Approved", text="Approved fact.")
        from live_answer_assist.engine.docs_index import LoadedDocs

        return LoadedDocs(index=DocsIndex([chunk]), statuses={APPROVED: "cached"})

    monkeypatch.setattr(cli, "load_docs_index", fake_docs)


def test_cli_without_extra_sources_is_unchanged(monkeypatch, tmp_path):
    _docs_only(monkeypatch)

    async def unexpected(*a, **kw):
        raise AssertionError("extra sources loaded without being configured")

    monkeypatch.setattr(cli, "load_extra_sources", unexpected)
    lines: list[str] = []
    index = asyncio.run(cli.load_index(_args(tmp_path), SOURCES, lines.append))
    assert [c.url for c in index.chunks] == [APPROVED]
    assert not any("extra sources" in line for line in lines)
    assert cli.extra_sources_loader(_args(tmp_path), SOURCES, refresh=True) is None


def test_cli_loads_extra_sources_into_the_index(monkeypatch, tmp_path):
    _docs_only(monkeypatch)
    site = _site()
    monkeypatch.setattr(es, "fetch_markdown", lambda url, **kw: FakeFetch(site)(url))
    lines: list[str] = []
    args = _args(tmp_path, (ExtraSource(url=INDEX, kind="llms_txt"),))
    index = asyncio.run(cli.load_index(args, SOURCES, lines.append))
    assert index.chunks[0].url == APPROVED
    assert {extra_page_url(c) for c in index.chunks[1:]} == {f"{HOST}/docs/widgets",
                                                             f"{HOST}/docs/gadgets"}
    assert any(line.startswith("extra sources: 1 source(s), 2 pages") for line in lines)
    hits = index.search("are gadgets batch only", 3)
    assert hits and is_extra_chunk(hits[0])


def test_cli_extra_sources_error_never_stops_startup(monkeypatch, tmp_path):
    _docs_only(monkeypatch)

    async def broken(*a, **kw):
        raise RuntimeError("bug")

    monkeypatch.setattr(cli, "load_extra_sources", broken)
    lines: list[str] = []
    args = _args(tmp_path, (ExtraSource(url=INDEX, kind="llms_txt"),))
    index = asyncio.run(cli.load_index(args, SOURCES, lines.append))
    assert [c.url for c in index.chunks] == [APPROVED]
    assert "extra sources unavailable (RuntimeError); docs only" in lines


# ---------- background refresh ----------

DOC_URL = "https://developers.deepgram.com/docs/diarization"
DOC_SOURCES = [Source(url=DOC_URL, title="Diarization", type="docs")]


def _seed_docs(cache_dir: Path, extra: list[Chunk]) -> DocsIndex:
    pages = {DOC_URL: "# Diarization\n\nSet diarize=true.\n"}
    loaded = asyncio.run(load_docs_index(DOC_SOURCES, cache_dir=cache_dir,
                                         fetch=FakeFetch(pages)))
    return DocsIndex([*loaded.index.chunks, *extra])


def _refresh_with(cache_dir: Path, current: DocsIndex, docs_pages: dict[str, str], load_extra):
    swapped: list[DocsIndex] = []
    lines: list[str] = []
    later = time.time() + 8 * DAY_S
    outcome = asyncio.run(refresh_docs(
        DOC_SOURCES, cache_dir=cache_dir, current=current, swap=swapped.append,
        status=lines.append, fetch=FakeFetch(docs_pages), clock=lambda: later,
        load_extra=load_extra,
    ))
    return outcome, swapped, lines


def test_refresh_swaps_in_changed_extra_sections(tmp_path):
    old = _extra_chunk()
    current = _seed_docs(tmp_path, [old])
    new = split_sections(f"# Gadgets\n\n## Batch\n\nNow streaming too. {FILLER}\n",
                         url=f"{HOST}/docs/gadgets", title="Gadgets")

    async def load_extra():
        return es.LoadedExtras(chunks=new, sources=1, pages=1)

    same_docs = {DOC_URL: "# Diarization\n\nSet diarize=true.\n"}
    outcome, swapped, lines = _refresh_with(tmp_path, current, same_docs, load_extra)
    assert outcome is not None and outcome.swapped and outcome.changed == 0
    assert [c for c in swapped[0].chunks if is_extra_chunk(c)] == new
    assert any(c.url == DOC_URL for c in swapped[0].chunks)
    assert "extra sources: 1 sections changed" in lines[-1]


def test_refresh_keeps_last_extra_sections_when_they_fail_or_are_not_reloaded(tmp_path):
    old = _extra_chunk()
    current = _seed_docs(tmp_path, [old])

    async def nothing():
        return es.LoadedExtras(sources=1, failed=1)

    changed_docs = {DOC_URL: "# Diarization\n\nSet diarize=true. Now with speaker ids.\n"}
    outcome, swapped, lines = _refresh_with(tmp_path, current, changed_docs, nothing)
    assert outcome.swapped and [c for c in swapped[0].chunks if is_extra_chunk(c)] == [old]
    assert "extra sources: 1 sections, no changes" in lines[-1]
    # Without a loader (no extra sources configured), extra chunks are carried over too and
    # the status line is the docs-only one.
    current = _seed_docs(tmp_path / "b", [old])
    outcome, swapped, lines = _refresh_with(tmp_path / "b", current, changed_docs, None)
    assert [c for c in swapped[0].chunks if is_extra_chunk(c)] == [old]
    assert "extra sources" not in lines[-1]


def test_refresh_with_only_extra_changes_keeps_current_docs(tmp_path):
    current = _seed_docs(tmp_path, [_extra_chunk()])
    new = split_sections(f"# Gadgets\n\nChanged. {FILLER}\n", url=f"{HOST}/docs/gadgets",
                         title="Gadgets")

    async def load_extra():
        return es.LoadedExtras(chunks=new, sources=1, pages=1)

    outcome, swapped, _ = _refresh_with(tmp_path, current, {}, load_extra)  # docs fetch fails
    assert outcome.swapped and outcome.pages == 0
    docs = [c for c in swapped[0].chunks if not is_extra_chunk(c)]
    assert docs == [c for c in current.chunks if not is_extra_chunk(c)]


# ---------- the real fetcher (fake HTTP session) ----------

class FakeResponse:
    def __init__(self, body: bytes, *, url: str, content_type: str = "text/markdown",
                 ok: bool = True, status: int = 200) -> None:
        self.body, self.url, self.ok, self.status_code = body, url, ok, status
        self.headers = {"content-type": content_type}
        self.encoding = "utf-8"
        self.read = 0

    def iter_content(self, chunk_size: int):
        for i in range(0, len(self.body), chunk_size):
            self.read += chunk_size
            yield self.body[i:i + chunk_size]

    def close(self) -> None:
        pass


class FakeSession:
    def __init__(self, response: FakeResponse) -> None:
        self.response = response
        self.urls: list[str] = []

    def get(self, url: str, **kw: Any) -> FakeResponse:
        self.urls.append(url)
        assert kw["timeout"] > 0 and kw["stream"] is True
        return self.response


def test_fetch_markdown_rules():
    url = f"{HOST}/docs/a.md"
    session = FakeSession(FakeResponse(b"# A\n\nText", url=url))
    assert fetch_markdown(url, session=session).text == "# A\n\nText"
    assert session.urls == [url]  # exactly the URL: no .md rewriting
    off = FakeSession(FakeResponse(b"# A", url="https://evil.example/a.md"))
    assert fetch_markdown(url, session=off).reason == "redirected off-host"
    html = FakeSession(FakeResponse(b"<html>x</html>", url=url, content_type="text/html"))
    assert "content-type" in fetch_markdown(url, session=html).reason
    sneaky = FakeSession(FakeResponse(b"<!DOCTYPE html><p>x", url=url, content_type="text/plain"))
    assert fetch_markdown(url, session=sneaky).reason == "not markdown"
    failed = FakeSession(FakeResponse(b"", url=url, ok=False, status=404))
    assert fetch_markdown(url, session=failed).reason == "HTTP 404"
    big = FakeResponse(b"x" * 1_000_000, url=url)
    capped = fetch_markdown(url, session=FakeSession(big), max_bytes=100_000, max_chars=500)
    assert len(capped.text) == 500 and big.read < 200_000


def test_extra_cache_shares_the_docs_page_cache(tmp_path):
    fetch = FakeFetch(_site())
    _load([ExtraSource(url=INDEX, kind="llms_txt")], tmp_path, fetch)
    cache = DocsCache(tmp_path)
    assert cache.read(INDEX) is not None and cache.read(f"{HOST}/docs/widgets.md") is not None
    statuses = _load([ExtraSource(url=INDEX, kind="llms_txt")], tmp_path, fetch,
                     refresh=True).statuses
    assert set(statuses.values()) == {DOC_FETCHED}
    assert DOC_STALE not in statuses.values()


# ---------- end to end (replay, fake STT/LLM) ----------

GADGETS_Q = "Are gadgets batch only?"


def test_replay_extra_section_informs_the_writer_but_its_link_is_dropped(
        fakes, monkeypatch, capsys, tmp_path):
    root = tmp_path / "pk"
    write_package(root, "kb", faq=None, extra=f'[[extra_sources]]\nurl = "{INDEX}"\n')
    monkeypatch.setattr(cli, "default_packages_dir", lambda: root)
    site = _site()
    monkeypatch.setattr(es, "fetch_markdown", lambda url, **kw: FakeFetch(site)(url))
    FakeStt.events = [_customer(GADGETS_Q)]
    writer = (f"QUESTION: {GADGETS_Q}\nSAY THIS: Yes, gadgets are batch only.\nDETAILS:\n"
              f"LINKS:\n- Gadgets — {HOST}/docs/gadgets\nCONFIDENCE: High — none")
    fakes["llm"].handler = lambda call: (
        critic_json() if "# Card to review" in call.user else writer)
    assert cli.main(_replay_args(fakes, "--package", "kb")) == 0
    out = capsys.readouterr().out
    assert "extra sources: 1 source(s), 3 pages, 3 sections (~" in out
    calls = [c for c in fakes["llm"].calls if "# Card to review" not in c.user]
    retrieved = "\n".join(block["text"] for block in calls[0].system)
    assert f"{EXTRA_PAGE_LABEL}docs.example.com › docs › gadgets" in retrieved
    assert f"{HOST}/docs/gadgets" not in retrieved  # a breadcrumb hint, never a URL
    assert "Gadgets are batch only." in retrieved
    assert f"{HOST}/docs/gadgets" not in out  # never linked
    assert "Yes, gadgets are batch only." not in out  # the card failed the allowlist guard
    assert "No approved answer" in out  # a redirect with no draft text, as for any dropped card
