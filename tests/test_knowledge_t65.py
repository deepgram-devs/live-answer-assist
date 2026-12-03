"""T65: Knowledge page. Approved-URL validation (adversarial), the sources overlay merged into
the allowlist (add only), uploaded files as internal notes (URLs neutralized, never linked),
PDF via an injected extractor (disabled without Quartz), upload validation, the docs Refresh
button (background, non-blocking, status), knowledge reload at the next Start, and the
WebSocket messages (token-gated, chunked uploads, server-side validation).

No network (fake fetch), no pywebview, no real PDFKit (except one opt-in check that skips when
Quartz isn't importable)."""

from __future__ import annotations

import asyncio
import base64
import csv
import json
from pathlib import Path
from typing import Any

import pytest
from websockets.exceptions import InvalidStatus

from live_answer_assist import cli, knowledge_overlay as ko
from live_answer_assist.call_control import FINISHED
from live_answer_assist.display.web.server import (
    MAX_UPLOAD_BYTES,
    UPLOAD_CHUNK_BYTES,
    EventServer,
)
from live_answer_assist.engine.answer import format_retrieved
from live_answer_assist.engine.guards import check_card
from live_answer_assist.engine.knowledge import FetchResult
from live_answer_assist.engine.notes import INTERNAL_LINK, is_internal_chunk, load_notes
from live_answer_assist.engine.sources import Allowlist, Source, load_sources
from live_answer_assist.knowledge_overlay import (
    APPROVED_HOSTS,
    KnowledgeService,
    OverlayError,
    PdfText,
    UploadStore,
    UrlOverlay,
    extract_upload,
    merge_sources,
    stored_name,
    validate_approved_url,
)
from tests.test_cli import (  # noqa: F401  (fixtures)
    DIAR,
    _replay_args,
    _restore_logging,
    fakes,
    keys,
)
from tests.test_start_screen_t64 import _count_docs_loads, _one_call, _ui_calls
from tests.test_web_display import _connect, _recv, _wait_for

REPO = Path(__file__).resolve().parent.parent
NEW_DOCS = "https://developers.deepgram.com/docs/brand-new-page"
NEW_SITE = "https://www.deepgram.com/learn/some-article"


# ---------- 1. URL validator ----------

@pytest.mark.parametrize("raw, expected", [
    ("https://developers.deepgram.com/docs/diarization",
     "https://developers.deepgram.com/docs/diarization"),
    ("HTTPS://Developers.Deepgram.COM/docs/Diarization/",
     "https://developers.deepgram.com/docs/Diarization"),
    ("  https://deepgram.com/pricing  ", "https://deepgram.com/pricing"),
    ("https://www.deepgram.com/learn/x#section", "https://www.deepgram.com/learn/x"),
    ("https://deepgram.com", "https://deepgram.com"),
])
def test_valid_urls_are_normalized(raw: str, expected: str) -> None:
    assert validate_approved_url(raw) == expected


@pytest.mark.parametrize("raw", [
    "http://developers.deepgram.com/docs/x",  # not https
    "ftp://deepgram.com/x",
    "javascript:alert(1)",
    "//developers.deepgram.com/docs/x",  # no scheme
    "developers.deepgram.com/docs/x",
    "https://api.deepgram.com/v1/listen",  # other Deepgram host
    "https://console.deepgram.com/",
    "https://evil.com/",
    "https://deepgram.com.evil.com/x",  # suffix trick
    "https://evildeepgram.com/x",
    "https://evil.com/deepgram.com",  # host in the path
    "https://evil.com/?u=https://deepgram.com",
    "https://deepgram.com@evil.com/",  # userinfo
    "https://user:pw@developers.deepgram.com/docs/x",
    "https://developers.deepgram.com:443/docs/x",  # ports
    "https://developers.deepgram.com:8443/docs/x",
    "https://developers.deepgram.com:/docs/x",
    "https://xn--deepgram-9ya.com/",  # punycode look-alike
    "https://xn--dpgram-6ve.com/",
    "https://dеepgram.com/",  # Cyrillic e (IDN look-alike)
    "https://deepgram。com/",  # ideographic full stop
    "https://deepgram%2ecom/",  # percent-encoding
    "https://developers.deepgram.com/docs/%2e%2e/x",
    "https://developers.deepgram.com/docs%2F..%2Fx",
    "https://developers.deepgram.com./docs/x",  # trailing dot
    "https://deepgram.com..",
    "https://127.0.0.1/",  # IP addresses
    "https://[::1]/",
    "https://developers.deepgram.com/docs/../admin",  # dot segments
    "https://developers.deepgram.com/docs/./x",
    "https://developers.deepgram.com//evil.com/x",  # "//" in the path
    "https://developers.deepgram.com/docs/x?q=1",  # query
    "https://evil.com\\@developers.deepgram.com/",  # backslash
    "https://developers.deepgram.com/docs/\nx",
    "https://developers.deepgram.com/do cs/x",  # whitespace inside
    "https://developers.deepgram.com/docs/​x",  # zero-width
    "https:developers.deepgram.com/docs/x",
    "https:///developers.deepgram.com/docs/x",
    "https://",
    "",
    "   ",
    "https://developers.deepgram.com/" + "a" * 600,  # too long
    None,
    42,
    ["https://deepgram.com"],
])
def test_adversarial_urls_are_refused(raw: Any) -> None:
    with pytest.raises(OverlayError):
        validate_approved_url(raw)


def test_only_the_three_hosts_are_approved() -> None:
    assert APPROVED_HOSTS == {"deepgram.com", "www.deepgram.com", "developers.deepgram.com"}


# ---------- 2. overlay merge into the allowlist ----------


def _overlay(tmp_path: Path, rows: list[list[str]]) -> Path:
    path = tmp_path / "approved_urls.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["url", "title", "type", "customer_safe", "notes", "topic"])
        writer.writerows(rows)
    return path


def test_overlay_adds_urls_to_the_allowlist_and_cards_can_link_them(tmp_path: Path) -> None:
    approved = load_sources(REPO / "sources.csv")
    path = _overlay(tmp_path, [[NEW_DOCS, "Brand new page", "docs", "yes", "", ""]])
    merged = merge_sources(approved, UrlOverlay(path).rows())
    allowlist = Allowlist(merged)
    assert len(merged) == len(approved) + 1
    ok = check_card("See the page.", [{"title": "x", "url": NEW_DOCS}], allowlist)
    assert ok.ok and [link.url for link in ok.links] == [NEW_DOCS]
    assert ok.links[0].title == "Brand new page"
    bad = check_card("", [{"title": "x", "url": "https://developers.deepgram.com/docs/other"}],
                     allowlist)
    assert not bad.ok
    assert all(Allowlist(approved).is_allowed(s.url) for s in approved)  # nothing removed


def test_hand_edited_overlay_cannot_add_other_hosts_or_reapprove_unsafe(tmp_path: Path) -> None:
    unsafe = "https://developers.deepgram.com/docs/internal-only"
    path = _overlay(tmp_path, [
        ["https://evil.com/x", "Evil", "page", "yes", "", ""],
        ["http://developers.deepgram.com/docs/a", "Plain http", "docs", "yes", "", ""],
        ["https://developers.deepgram.com/docs/b/", "Not normalized", "docs", "yes", "", ""],
        ["https://developers.deepgram.com/docs/c", "Not safe in overlay", "docs", "no", "", ""],
        [unsafe, "Unsafe in sources.csv", "docs", "yes", "", ""],
        [NEW_SITE, "Fine", "page", "yes", "", ""],
    ])
    approved = [Source(url=DIAR, title="Diarization", type="docs")]
    merged = merge_sources(approved, UrlOverlay(path).rows(), unsafe=[unsafe])
    assert [s.url for s in merged] == [DIAR, NEW_SITE]
    # merge_sources re-checks rows that did not come from UrlOverlay too
    sneaky = Source(url="https://deepgram.com.evil.com/x", title="x", type="page")
    assert merge_sources(approved, [sneaky]) == approved


def test_cli_approved_sources_includes_the_overlay(tmp_path: Path) -> None:
    root = tmp_path / "knowledge"
    root.mkdir()
    _overlay(root, [[NEW_DOCS, "Brand new page", "docs", "yes", "", ""]])
    args = cli.build_parser().parse_args(["--replay", "x.wav", "--sources",
                                          str(REPO / "sources.csv")])
    plain = cli.approved_sources(args)
    args.user_knowledge_dir = root
    with_overlay = cli.approved_sources(args)
    assert [s.url for s in with_overlay] == [*(s.url for s in plain), NEW_DOCS]


# ---------- 3. uploaded files are internal notes ----------


def _store_text(tmp_path: Path, name: str, text: str) -> Path:
    folder = tmp_path / "uploads"
    UploadStore(folder).add(name, text.encode("utf-8"), None)
    return folder


def test_uploaded_file_becomes_note_chunks_with_urls_neutralized_never_linked(tmp_path) -> None:
    text = ("# Runbook\nSee https://internal.example.com/secret and "
            "[docs](https://developers.deepgram.com/docs/x) or mail ops@example.com.\n")
    folder = _store_text(tmp_path, "runbook.txt", text)
    assert sorted(p.name for p in folder.iterdir()) == ["runbook.txt.md"]
    loaded = load_notes(folder, key_prefix=ko.UPLOAD_KEY_PREFIX)
    assert loaded.files == 1 and loaded.chunks
    for chunk in loaded.chunks:
        assert is_internal_chunk(chunk)
        assert chunk.url == "note:.uploads/runbook.txt.md"
        assert "https://" not in chunk.text and "example.com" not in chunk.text
        assert INTERNAL_LINK in chunk.text
        assert chunk.title == "runbook.txt"
    block, _ = format_retrieved(loaded.chunks, budget_tokens=2000)
    assert "internal note: runbook.txt" in block and "note:.uploads" not in block
    allowlist = Allowlist(load_sources(REPO / "sources.csv"))
    assert not check_card("", [{"title": "x", "url": loaded.chunks[0].url}], allowlist).ok


def test_uploads_load_into_the_index_capped_like_notes(fakes, tmp_path) -> None:
    root = tmp_path / "knowledge"
    folder = root / "appeng"
    UploadStore(folder).add("guide.md", b"# Guide\nSet the widget to 3.", None)
    args = cli.build_parser().parse_args(_replay_args(fakes))
    cli.apply_package(args, cli.resolve_package("appeng", cli.default_packages_dir(),
                                                cli.default_profiles_dir()), {})
    args.user_knowledge_dir = root
    lines: list[str] = []
    index = asyncio.run(cli.load_index(args, cli.approved_sources(args), lines.append))
    internal = [c for c in index.chunks if is_internal_chunk(c)]
    assert [c.url for c in internal] == ["note:.uploads/guide.md"]
    assert any(line.startswith("your files: 1 loaded") for line in lines)
    assert cli.has_internal(args, index)  # NoteCappedRetriever: at most 2 internal chunks


# ---------- 4. PDF ----------


def _fake_pdf(pages: list[str], count: int | None = None):
    seen: list[int] = []

    def extract(data: bytes, max_pages: int) -> PdfText:
        seen.append(max_pages)
        return PdfText(pages=pages[:max_pages], page_count=len(pages) if count is None else count)

    return extract, seen


def test_pdf_upload_uses_the_extractor_and_neutralizes_urls(tmp_path) -> None:
    extract, seen = _fake_pdf(["Page one https://evil.example/x", "Page two"])
    folder = tmp_path / "uploads"
    name, info = UploadStore(folder).add("Spec Sheet.pdf", b"%PDF-1.4 fake", extract)
    assert name == "Spec Sheet.pdf.md" and seen == [ko.MAX_PDF_PAGES]
    assert info.pages_cut == 0 and not info.truncated
    loaded = load_notes(folder, key_prefix=ko.UPLOAD_KEY_PREFIX)
    assert loaded.chunks[0].title == "Spec Sheet.pdf"
    joined = " ".join(c.text for c in loaded.chunks)
    assert "Page one" in joined and "Page two" in joined and "evil.example" not in joined


def test_pdf_page_cap_is_reported(tmp_path) -> None:
    extract, _ = _fake_pdf(["p"] * 3, count=ko.MAX_PDF_PAGES + 5)
    info = extract_upload("a.pdf", b"%PDF-1.7", extract)
    assert info.pages_cut == 5


def test_pdf_without_quartz_is_disabled_but_text_still_works(tmp_path) -> None:
    service = KnowledgeService(tmp_path, package=lambda: "appeng", pdf_loader=lambda: None)
    snap = service.snapshot()
    assert snap["pdf_available"] is False and "pip install" in snap["pdf_message"]
    with pytest.raises(OverlayError, match="PDF upload needs"):
        service.check_upload("a.pdf", 100)
    with pytest.raises(OverlayError, match="PDF upload needs"):
        service.add_file("a.pdf", b"%PDF-1.4 x")
    service.check_upload("a.md", 100)
    assert "added a.md" in service.add_file("a.md", b"# A\ntext")
    assert [f["shown"] for f in service.snapshot()["files"]] == ["a.md"]


def test_pdf_magic_bytes_are_checked_before_the_extractor() -> None:
    extract, seen = _fake_pdf(["x"])
    with pytest.raises(OverlayError, match="not a PDF"):
        extract_upload("a.pdf", b"PK\x03\x04 a zip renamed", extract)
    assert seen == []


def test_extractor_errors_become_a_clear_refusal() -> None:
    def broken(data: bytes, max_pages: int) -> PdfText:
        raise RuntimeError("boom")

    with pytest.raises(OverlayError, match="can't be read"):
        extract_upload("a.pdf", b"%PDF-1.4", broken)
    with pytest.raises(OverlayError, match="no text"):
        extract_upload("a.pdf", b"%PDF-1.4", _fake_pdf(["", "  "])[0])


def _minimal_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return bytes(out)


def test_real_pdfkit_extracts_text_when_available() -> None:
    extract = ko.quartz_pdf_extractor()
    if extract is None:
        pytest.skip("Quartz (pyobjc, the ui extra) is not installed")
    result = extract(_minimal_pdf("Hello diarization"), 10)
    assert result.page_count == 1 and "Hello diarization" in result.pages[0]


# ---------- 5. upload validation ----------


@pytest.mark.parametrize("name", [
    "../../etc/passwd.md", "..\\secret.md", "a/b.md", "/abs.md", "C:evil.md", ".hidden.md",
    "..", ".", "", "   ", "note\x00.md", "note\n.md", "x" * 300 + ".md", None, 7,
    "photo.png", "script.sh", "archive.zip", "noext", "doc.pdf.exe", "___.md",
])
def test_bad_file_names_are_refused(name: Any) -> None:
    with pytest.raises(OverlayError):
        stored_name(name)


def test_file_names_are_sanitized() -> None:
    assert stored_name("My Notes (v2).MD") == "My Notes (v2).md"
    assert stored_name("résumé*?.txt") == "r_sum.txt.md"
    assert stored_name("guide.markdown") == "guide.md"
    assert len(stored_name("a" * 200 + ".pdf")) <= ko.MAX_NAME_CHARS + len(".pdf.md")


@pytest.mark.parametrize("name, data, match", [
    ("a.md", b"", "empty"),
    ("a.md", b"\x89PNG\r\n\x1a\nxxxx", "not text"),
    ("a.txt", b"%PDF-1.4 renamed", "not text"),
    ("a.md", b"PK\x03\x04zip", "not text"),
    ("a.txt", b"hello\x00world", "not text"),
    ("a.md", b"\xff\xfe\xfa broken utf8", "UTF-8"),
    ("a.md", b"   \n\t  ", "no text"),
])
def test_bad_file_contents_are_refused(name: str, data: bytes, match: str) -> None:
    with pytest.raises(OverlayError, match=match):
        extract_upload(name, data, None)


def test_size_caps(tmp_path) -> None:
    with pytest.raises(OverlayError, match="over 10 MB"):
        extract_upload("a.md", b"a" * (ko.MAX_UPLOAD_BYTES + 1), None)
    big = ("word " * 100_000).encode()  # 500 KB of text: kept, cut to what notes load
    info = extract_upload("a.txt", big, None)
    assert info.truncated and len(info.text.encode()) <= ko.MAX_TEXT_BYTES
    service = KnowledgeService(tmp_path, package=lambda: "appeng", pdf_loader=lambda: None)
    with pytest.raises(OverlayError, match="over 10 MB"):
        service.check_upload("a.md", ko.MAX_UPLOAD_BYTES + 1)
    for size in (0, -1, True, "10", None):
        with pytest.raises(OverlayError):
            service.check_upload("a.md", size)
    assert "text cut" in service.add_file("big.txt", big)


def test_bom_and_crlf_are_cleaned(tmp_path) -> None:
    info = extract_upload("a.md", b"\xef\xbb\xbf# T\r\nline\x07two\r\n", None)
    assert info.text == "# T\nlinetwo\n"


def test_file_count_cap_and_replace(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ko, "MAX_FILES", 2)
    store = UploadStore(tmp_path / "u")
    store.add("a.md", b"a", None)
    store.add("b.md", b"b", None)
    store.add("a.md", b"a2", None)  # same name: replaced, not counted twice
    with pytest.raises(OverlayError, match="at most 2"):
        store.add("c.md", b"c", None)
    assert (tmp_path / "u" / "a.md").read_text() == "a2"


def test_remove_only_listed_files(tmp_path) -> None:
    outside = tmp_path / "outside.md"
    outside.write_text("keep")
    service = KnowledgeService(tmp_path / "k", package=lambda: "appeng", pdf_loader=lambda: None)
    service.add_file("a.md", b"# A")
    for name in ("../outside.md", "../../outside.md", "b.md", None, 3, ".", ""):
        with pytest.raises(OverlayError):
            service.remove_file(name)
    assert outside.read_text() == "keep"
    service.remove_file("a.md")
    assert service.snapshot()["files"] == []


def test_files_are_private(tmp_path) -> None:
    folder = tmp_path / "u"
    UploadStore(folder).add("a.md", b"# A", None)
    assert (folder / "a.md").stat().st_mode & 0o777 == 0o600
    assert folder.stat().st_mode & 0o777 == 0o700


def test_bad_package_name_never_becomes_a_path(tmp_path) -> None:
    service = KnowledgeService(tmp_path, package=lambda: "../evil", pdf_loader=lambda: None)
    with pytest.raises(OverlayError):
        service.add_file("a.md", b"x")
    assert service.snapshot()["package_error"]
    assert not (tmp_path.parent / "evil").exists()


# ---------- 6. add URL (fetch, deadline, unsafe, duplicates) ----------


def _service(tmp_path: Path, fetch=None, **kw: Any) -> tuple[KnowledgeService, list[str]]:
    fetched: list[str] = []

    def fake_fetch(url: str) -> FetchResult:
        fetched.append(url)
        return FetchResult("# Brand New Page\nText.")

    written: list[tuple[str, str]] = []
    service = KnowledgeService(
        tmp_path, package=lambda: "appeng", pdf_loader=lambda: None,
        fetch=fetch or fake_fetch,
        known_urls=lambda: ({DIAR}, {"https://developers.deepgram.com/docs/not-safe"}),
        write_page=lambda url, text: written.append((url, text)), **kw,
    )
    service.written = written  # type: ignore[attr-defined]
    return service, fetched


def test_add_url_fetches_titles_and_stores_safe_rows(tmp_path) -> None:
    service, fetched = _service(tmp_path)
    notice = asyncio.run(service.add_url("HTTPS://developers.deepgram.com/docs/brand-new-page/"))
    assert "Brand New Page" in notice and fetched == [NEW_DOCS]
    rows = UrlOverlay(tmp_path / "approved_urls.csv").rows()
    assert [(r.url, r.title, r.type) for r in rows] == [(NEW_DOCS, "Brand New Page", "docs")]
    assert service.written == [(NEW_DOCS, "# Brand New Page\nText.")]  # type: ignore[attr-defined]
    with (tmp_path / "approved_urls.csv").open(encoding="utf-8") as handle:
        assert [row["customer_safe"] for row in csv.DictReader(handle)] == ["yes"]
    assert asyncio.run(service.add_url(NEW_DOCS)) == "already added"
    asyncio.run(service.add_url(NEW_SITE, "  My\ttitle\x07 "))
    assert [r.title for r in UrlOverlay(tmp_path / "approved_urls.csv").rows()] == [
        "Brand New Page", "My title"]
    assert service.remove_url(NEW_DOCS)
    with pytest.raises(OverlayError):
        service.remove_url(NEW_DOCS)


def test_add_url_refusals_write_nothing(tmp_path) -> None:
    service, fetched = _service(tmp_path, fetch=lambda url: FetchResult("", "HTTP 404"))
    with pytest.raises(OverlayError, match="HTTP 404"):
        asyncio.run(service.add_url(NEW_DOCS))
    with pytest.raises(OverlayError, match="not customer-safe"):
        asyncio.run(service.add_url("https://developers.deepgram.com/docs/not-safe"))
    assert asyncio.run(service.add_url(DIAR)) == "already approved (in sources.csv)"
    with pytest.raises(OverlayError):
        asyncio.run(service.add_url("https://deepgram.com.evil.com/x"))
    assert not (tmp_path / "approved_urls.csv").exists()


def test_add_url_respects_the_fetch_deadline(tmp_path) -> None:
    import threading
    release = threading.Event()

    def slow(url: str) -> FetchResult:
        release.wait(5)
        return FetchResult("late")

    service, _ = _service(tmp_path, fetch=slow, fetch_deadline_s=0.05)
    try:
        with pytest.raises(OverlayError, match="in time"):
            asyncio.run(service.add_url(NEW_DOCS))
    finally:
        release.set()
    assert not (tmp_path / "approved_urls.csv").exists()


# ---------- 7. Refresh docs button + check at Start ----------


def _gated_refresh(monkeypatch) -> dict[str, Any]:
    state: dict[str, Any] = {"calls": [], "gate": None}

    async def fake_refresh(sources, **kw):
        state["calls"].append(kw)
        kw["status"]("checking the docs for changed pages in background…")
        await state["gate"].wait()
        kw["status"]("docs refreshed: 3 pages (no changes, 0 failed)")
        return None

    monkeypatch.setattr(cli, "refresh_docs", fake_refresh)
    return state


def test_refresh_button_runs_in_background_with_status(fakes, monkeypatch) -> None:
    state = _gated_refresh(monkeypatch)
    calls, _ = _ui_calls(fakes)
    pushes: list[int] = []
    calls.knowledge_service.on_change = lambda: pushes.append(1)

    async def main() -> None:
        state["gate"] = asyncio.Event()
        assert calls.refresh_docs() == ""  # returns at once
        docs = calls.knowledge.docs
        assert docs.running == "manual"
        assert calls.refresh_docs() == "a docs check is already running"
        await _wait_for(lambda: bool(state["calls"]))
        assert state["calls"][0]["stale_after_s"] == 0.0  # always refetches
        # Start proceeds with the current index while the refresh runs
        await _one_call(calls)
        assert calls.controller.last == FINISHED, calls.controller.error
        assert ("docs refresh still running; this call uses the current docs", "info") in \
            calls.display.statuses
        state["gate"].set()
        await _wait_for(lambda: docs.running == "")
        view = await asyncio.to_thread(calls.docs_status)
        assert view["last"] == "docs refreshed: 3 pages (no changes, 0 failed)"
        assert view["running"] == "" and view["last_at"]
        assert view["pages"] > 0 and view["version"]
        await calls.close()

    asyncio.run(main())
    assert len(pushes) >= 3  # started, status lines, ended


def test_close_cancels_a_running_refresh(fakes, monkeypatch) -> None:
    state = _gated_refresh(monkeypatch)
    calls, _ = _ui_calls(fakes)

    async def main() -> None:
        state["gate"] = asyncio.Event()
        calls.refresh_docs()
        await _wait_for(lambda: bool(state["calls"]))
        await asyncio.wait_for(calls.close(), 2)
        assert calls.knowledge.docs.running == ""

    asyncio.run(main())


def test_start_checks_the_docs_in_background_every_start(fakes, monkeypatch,
                                                         allow_auto_refresh) -> None:
    seen: list[dict[str, Any]] = []

    async def fake_refresh(sources, **kw):
        seen.append(kw)
        kw["status"]("docs refreshed: 1 pages (no changes, 0 failed)")

    monkeypatch.setattr(cli, "refresh_docs", fake_refresh)
    calls, _ = _ui_calls(fakes)

    async def main() -> None:
        await _one_call(calls)
        await calls.close()

    asyncio.run(main())
    assert seen and seen[0]["stale_after_s"] == cli.START_CHECK_AFTER_S


# ---------- 8. knowledge reload at the next Start ----------


def test_added_url_and_uploaded_file_reload_knowledge_at_next_start(fakes, monkeypatch) -> None:
    loads = _count_docs_loads(monkeypatch)
    calls, _ = _ui_calls(fakes)
    service = calls.knowledge_service
    monkeypatch.setattr(service, "_fetch", lambda url: FetchResult("# New\ntext"))

    async def main() -> None:
        await _one_call(calls)
        first = calls.knowledge.current
        assert not first.allowlist.is_allowed(NEW_DOCS)
        await _one_call(calls)
        assert calls.knowledge.current is first and len(loads) == 1
        await service.add_url(NEW_DOCS)
        await _one_call(calls)
        second = calls.knowledge.current
        assert second is not first and second.allowlist.is_allowed(NEW_DOCS)
        await asyncio.to_thread(service.add_file, "guide.md", b"# Guide\nUse 3 widgets.")
        await _one_call(calls)
        third = calls.knowledge.current
        assert third is not second
        assert any(c.url == "note:.uploads/guide.md" for c in third.index.chunks)
        await asyncio.to_thread(service.remove_file, "guide.md")
        await asyncio.to_thread(service.remove_url, NEW_DOCS)
        await _one_call(calls)
        fourth = calls.knowledge.current
        assert not fourth.allowlist.is_allowed(NEW_DOCS)
        assert not any(c.url.startswith("note:.uploads/") for c in fourth.index.chunks)
        assert calls.controller.last == FINISHED, calls.controller.error
        await calls.close()

    asyncio.run(main())
    assert len(loads) == 4


# ---------- 9. WebSocket messages ----------




def _ws_service(tmp_path: Path) -> KnowledgeService:
    service, _ = _service(tmp_path / "k")
    service._pdf_loader = lambda: _fake_pdf(["pdf text"])[0]  # type: ignore[assignment]
    return service


def _serve_knowledge(service: KnowledgeService, test):
    async def main() -> Any:
        server = EventServer(knowledge=service)
        await server.start()
        try:
            return await test(server)
        finally:
            await server.close()

    return asyncio.run(main())


async def _knowledge_msg(ws, timeout: float = 3.0) -> dict[str, Any]:
    while True:
        data = json.loads(await _recv(ws, timeout))
        if data.get("type") == "knowledge":
            return data


async def _upload(ws, name: str, data: bytes, upload_id: str = "u1",
                  chunk: int = UPLOAD_CHUNK_BYTES) -> None:
    parts = [data[i:i + chunk] for i in range(0, len(data), chunk)] or [b""]
    for seq, part in enumerate(parts):
        msg = {"type": "upload_chunk", "upload": upload_id, "seq": seq,
               "data": base64.b64encode(part).decode(), "last": seq == len(parts) - 1}
        if seq == 0:
            msg.update(name=name, size=len(data))
        await ws.send(json.dumps(msg))


def test_ws_needs_the_token(tmp_path) -> None:
    service = _ws_service(tmp_path)

    async def test(server: EventServer) -> None:
        for token, origin in (("wrong", "same"), ("", "same"), (None, "http://evil.example")):
            with pytest.raises(InvalidStatus):
                async with _connect(server, token=token, origin=origin):
                    pass
        assert service.snapshot()["files"] == []

    _serve_knowledge(service, test)


def test_ws_chunked_upload_list_and_remove(tmp_path) -> None:
    service = _ws_service(tmp_path)
    body = ("# Big\n" + "line of text\n" * 40_000).encode()  # > 1 chunk

    async def test(server: EventServer) -> None:
        async with _connect(server) as ws, _connect(server) as other:
            await _wait_for(lambda: len(server._clients) == 2)
            await ws.send(json.dumps({"type": "knowledge_get"}))
            first = await _knowledge_msg(ws)
            assert first["files"] == [] and first["chunk_bytes"] == UPLOAD_CHUNK_BYTES
            assert len(body) > UPLOAD_CHUNK_BYTES
            await _upload(ws, "big.md", body)
            done = await _knowledge_msg(ws)
            assert "added big.md" in done["notice"], done
            assert [f["name"] for f in done["files"]] == ["big.md"]
            seen = await _knowledge_msg(other)  # everyone gets the new list, no notice
            assert [f["name"] for f in seen["files"]] == ["big.md"] and "notice" not in seen
            await _upload(ws, "spec.pdf", b"%PDF-1.4 x", upload_id="u2")
            pdf = await _knowledge_msg(ws)
            assert {f["shown"] for f in pdf["files"]} == {"big.md", "spec.pdf"}
            await ws.send(json.dumps({"type": "file_remove", "name": "../big.md"}))
            assert "not in the list" in (await _knowledge_msg(ws))["error"]
            await ws.send(json.dumps({"type": "file_remove", "name": "big.md"}))
            gone = await _knowledge_msg(ws)
            assert [f["shown"] for f in gone["files"]] == ["spec.pdf"]

    _serve_knowledge(service, test)


@pytest.mark.parametrize("messages, match", [
    ([{"seq": 0, "name": "../x.md", "size": 3, "data": "YWJj", "last": True}], "path"),
    ([{"seq": 0, "name": "x.exe", "size": 3, "data": "YWJj", "last": True}], "only PDF"),
    ([{"seq": 0, "name": "x.md", "size": MAX_UPLOAD_BYTES + 1, "data": "", "last": False}],
     "over 10 MB"),
    ([{"seq": 0, "name": "x.md", "size": 0, "data": "", "last": True}], "empty"),
    ([{"seq": 0, "name": "x.md", "size": 3, "data": "!!!!", "last": True}], "bad data"),
    ([{"seq": 0, "name": "x.md", "size": 2, "data": "YWJj", "last": True}], "more data"),
    ([{"seq": 0, "name": "x.md", "size": 6, "data": "YWJj", "last": True}], "incomplete"),
    ([{"seq": 0, "name": "x.md", "size": 6, "data": "YWJj", "last": False},
      {"seq": 2, "data": "YWJj", "last": True}], "interrupted"),
    ([{"seq": 1, "name": "x.md", "size": 3, "data": "YWJj", "last": True}], "interrupted"),
    ([{"seq": "0", "name": "x.md", "size": 3, "data": "YWJj", "last": True}], "malformed"),
    ([{"seq": 0, "name": "x.md", "size": 4, "data": "AAAAAA==", "last": True}], "not text"),
    ([{"seq": 0, "name": "x.pdf", "size": 3, "data": "YWJj", "last": True}], "not a PDF"),
])
def test_ws_bad_uploads_are_refused_and_nothing_is_stored(tmp_path, messages, match) -> None:
    service = _ws_service(tmp_path)

    async def test(server: EventServer) -> dict[str, Any]:
        async with _connect(server) as ws:
            for msg in messages:
                await ws.send(json.dumps({"type": "upload_chunk", "upload": "u1", **msg}))
            return await _knowledge_msg(ws)

    reply = _serve_knowledge(service, test)
    assert match in reply.get("error", ""), reply
    assert service.snapshot()["files"] == []
    assert not list((tmp_path / "k").rglob("*.md"))


def test_ws_bad_upload_id_is_refused(tmp_path) -> None:
    service = _ws_service(tmp_path)

    async def test(server: EventServer) -> dict[str, Any]:
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "upload_chunk", "upload": "../../x", "seq": 0,
                                      "name": "x.md", "size": 3, "data": "YWJj",
                                      "last": True}))
            return await _knowledge_msg(ws)

    assert "malformed" in _serve_knowledge(service, test)["error"]


def test_ws_url_add_validates_in_python(tmp_path) -> None:
    service = _ws_service(tmp_path)

    async def test(server: EventServer) -> None:
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "url_add", "url": "https://evil.com/deepgram.com"}))
            assert "only pages on" in (await _knowledge_msg(ws))["error"]
            await ws.send(json.dumps({"type": "url_add", "url": NEW_DOCS, "title": None}))
            added = await _knowledge_msg(ws)
            assert added["urls"] == [{"url": NEW_DOCS, "title": "Brand New Page"}], added
            await ws.send(json.dumps({"type": "url_remove", "url": NEW_DOCS}))
            assert (await _knowledge_msg(ws))["urls"] == []

    _serve_knowledge(service, test)


def test_ws_docs_refresh_goes_to_the_backend(tmp_path) -> None:
    pressed: list[int] = []
    service, _ = _service(tmp_path / "k", refresh=lambda: pressed.append(1) or "")
    busy, _ = _service(tmp_path / "b", refresh=lambda: "a docs check is already running")

    async def test(server: EventServer) -> None:
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "docs_refresh"}))
            await _wait_for(lambda: pressed == [1])

    _serve_knowledge(service, test)

    async def refused(server: EventServer) -> str:
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "docs_refresh"}))
            return (await _knowledge_msg(ws))["error"]

    assert _serve_knowledge(busy, refused) == "a docs check is already running"


def test_broadcast_knowledge_reaches_every_page(tmp_path) -> None:
    service = _ws_service(tmp_path)

    async def test(server: EventServer) -> None:
        async with _connect(server) as a, _connect(server) as b:
            await _wait_for(lambda: len(server._clients) == 2)
            server.broadcast_knowledge()
            server.broadcast_knowledge()  # folded
            assert (await _knowledge_msg(a))["type"] == "knowledge"
            assert (await _knowledge_msg(b))["type"] == "knowledge"

    _serve_knowledge(service, test)


def test_display_imports_only_events() -> None:
    source = (REPO / "live_answer_assist/display/web/server.py").read_text()
    imports = [line for line in source.splitlines() if line.startswith(("import", "from"))]
    assert not [line for line in imports if "live_answer_assist" in line
                and "live_answer_assist.events" not in line]


# ---------- retry 1: normalized unsafe match, redirects, 0700 root, extraction ----------


@pytest.mark.parametrize("form", [
    "https://developers.deepgram.com/docs/secret/",
    "https://DEVELOPERS.deepgram.com/docs/secret",
    "https://developers.deepgram.com/docs/secret#top",
    " https://developers.deepgram.com/docs/secret ",
])
def test_unsafe_and_approved_urls_match_in_any_form(tmp_path, form: str) -> None:
    secret = "https://developers.deepgram.com/docs/secret"
    overlay = [Source(url=secret, title="s", type="docs")]
    assert merge_sources([], overlay, unsafe=[form]) == []
    approved = [Source(url=form.strip(), title="a", type="docs")]
    assert merge_sources(approved, overlay) == approved  # already approved: not added twice
    service, _ = _service(tmp_path, fetch=lambda url: pytest.fail("must not fetch"))
    service._known_urls = lambda: (set(), {form})  # type: ignore[assignment]
    with pytest.raises(OverlayError, match="not customer-safe"):
        asyncio.run(service.add_url(secret))
    service._known_urls = lambda: ({form}, set())  # type: ignore[assignment]
    assert asyncio.run(service.add_url(secret)) == "already approved (in sources.csv)"


class FakeResponse:
    def __init__(self, status: int, location: str = "", body: bytes = b"",
                 content_type: str = "text/markdown") -> None:
        self.status_code = status
        self.ok = 200 <= status < 300
        self.headers = {"content-type": content_type}
        if location:
            self.headers["location"] = location
        self.body = body
        self.encoding = "utf-8"

    def iter_content(self, chunk_size: int):
        yield self.body

    def close(self) -> None:
        pass


class FakeSession:
    """url -> FakeResponse; records each request and its allow_redirects flag."""

    def __init__(self, routes: dict[str, FakeResponse]) -> None:
        self.routes = routes
        self.requests: list[tuple[str, Any]] = []

    def get(self, url: str, **kw: Any) -> FakeResponse:
        self.requests.append((url, kw.get("allow_redirects")))
        return self.routes.get(url, FakeResponse(404))


def test_fetch_follows_redirects_only_on_approved_https_hosts() -> None:
    page = "https://www.deepgram.com/learn/a"
    ok = FakeSession({
        page: FakeResponse(301, "/learn/b"),
        "https://www.deepgram.com/learn/b": FakeResponse(302, "https://deepgram.com/learn/c"),
        "https://deepgram.com/learn/c": FakeResponse(200, body=b"# C\ntext"),
    })
    result = ko.fetch_approved_page(page, session=ok)
    assert result.ok and result.text.startswith("# C")
    assert all(flag is False for _, flag in ok.requests)  # never let requests follow

    off_host = FakeSession({
        page: FakeResponse(302, "https://evil.example/hop"),
        "https://evil.example/hop": FakeResponse(302, "https://deepgram.com/learn/c"),
        "https://deepgram.com/learn/c": FakeResponse(200, body=b"text"),
    })
    result = ko.fetch_approved_page(page, session=off_host)
    assert not result.ok and "off the approved" in result.reason
    assert [url for url, _ in off_host.requests] == [page]  # the off-host hop is never fetched

    downgrade = FakeSession({
        page: FakeResponse(301, "http://www.deepgram.com/learn/a"),
        "http://www.deepgram.com/learn/a": FakeResponse(200, body=b"text"),
    })
    assert not ko.fetch_approved_page(page, session=downgrade).ok
    assert [url for url, _ in downgrade.requests] == [page]

    for target in ("https://www.deepgram.com:8443/x", "https://user@www.deepgram.com/x",
                   "https://www.deepgram.com.evil.com/x", "//evil.example/x"):
        session = FakeSession({page: FakeResponse(302, target)})
        assert not ko.fetch_approved_page(page, session=session).ok, target
        assert len(session.requests) == 1


def test_fetch_redirect_loop_is_capped() -> None:
    page = "https://deepgram.com/a"
    loop = FakeSession({page: FakeResponse(302, page)})
    result = ko.fetch_approved_page(page, session=loop, max_hops=3)
    assert result.reason == "too many redirects" and len(loop.requests) == 4


def test_docs_page_tries_md_first_with_checked_redirects() -> None:
    session = FakeSession({NEW_DOCS + ".md": FakeResponse(200, body=b"# New\nx")})
    assert ko.fetch_approved_page(NEW_DOCS, session=session).ok
    assert session.requests[0] == (NEW_DOCS + ".md", False)


def test_service_uses_the_redirect_checked_fetch_by_default(tmp_path) -> None:
    service = KnowledgeService(tmp_path, package=lambda: "appeng", pdf_loader=lambda: None)
    assert service._fetch is ko.fetch_approved_page


def test_knowledge_root_and_package_folder_are_0700(tmp_path) -> None:
    root = tmp_path / "a" / "knowledge"  # neither exists yet
    service, _ = _service(root)
    service.add_file("a.md", b"# A")
    asyncio.run(service.add_url(NEW_DOCS))
    for folder in (root, root / "appeng"):
        assert folder.stat().st_mode & 0o777 == 0o700, folder
    assert (root / "approved_urls.csv").stat().st_mode & 0o777 == 0o600


def test_slow_extraction_fails_the_upload_without_holding_the_lock(tmp_path) -> None:
    import threading
    release = threading.Event()
    started = threading.Event()

    def stuck(data: bytes, max_pages: int) -> PdfText:
        started.set()
        release.wait(5)
        return PdfText(pages=["late"], page_count=1)

    service = KnowledgeService(tmp_path, package=lambda: "appeng", pdf_loader=lambda: stuck,
                               extract_deadline_s=0.2)
    outcome: dict[str, Any] = {}

    def upload() -> None:
        try:
            service.add_file("slow.pdf", b"%PDF-1.4 x")
        except OverlayError as exc:
            outcome["error"] = str(exc)

    worker = threading.Thread(target=upload)
    worker.start()
    try:
        assert started.wait(2)
        service.add_file("other.md", b"# Other")  # not blocked by the running extraction
        worker.join(3)
    finally:
        release.set()
    assert "took too long" in outcome["error"]
    assert [f["name"] for f in service.snapshot()["files"]] == ["other.md"]


def test_check_upload_never_loads_the_extractor(tmp_path) -> None:
    import threading
    loads: list[str] = []

    def loader():
        loads.append(threading.current_thread().name)
        return None

    service = KnowledgeService(tmp_path, package=lambda: "appeng", pdf_loader=loader)
    service.check_upload("a.pdf", 10)  # not loaded yet: accepted for transfer
    assert loads == []
    service.preload()
    for _ in range(200):
        if service._pdf_loaded:
            break
        threading.Event().wait(0.01)
    assert loads == ["pdf-preload"]
    with pytest.raises(OverlayError, match="PDF upload needs"):
        service.check_upload("a.pdf", 10)


def test_upload_keys_never_collide_with_notes_dir_paths(tmp_path) -> None:
    notes = tmp_path / "notes"
    (notes / "uploads").mkdir(parents=True)
    (notes / "uploads" / "guide.md").write_text("# Notes guide\nfrom notes")
    (notes / ".uploads").mkdir()
    (notes / ".uploads" / "guide.md").write_text("# Hidden\nskipped")
    uploads = _store_text(tmp_path, "guide.md", "# Upload guide\nfrom upload")
    note_keys = {c.url for c in load_notes(notes).chunks}
    upload_keys = {c.url for c in load_notes(uploads, key_prefix=ko.UPLOAD_KEY_PREFIX).chunks}
    assert note_keys == {"note:uploads/guide.md"}
    assert upload_keys == {"note:.uploads/guide.md"}


# ---------- retry 2: page key (matching only), stuck extractions ----------

SECRET_PAGE = "https://developers.deepgram.com/docs/secret-page"


@pytest.mark.parametrize("form", [
    SECRET_PAGE,
    SECRET_PAGE + "/",
    SECRET_PAGE + "//",
    "http://developers.deepgram.com/docs/secret-page",
    "https://developers.deepgram.com:443/docs/secret-page",
    "http://developers.deepgram.com:80/docs/secret-page",
    "https://www.developers.deepgram.com/docs/secret-page",
    "https://DEVELOPERS.deepgram.com./docs/secret-page",
    SECRET_PAGE + "?utm=1",
    SECRET_PAGE + "#intro",
    "https://developers.deepgram.com/Docs/Secret-Page",
    "https://developers.deepgram.com//docs///secret-page",
    "https://developers.deepgram.com/docs/secret%2Dpage",
    "https://developers.deepgram.com/docs/%73ecret-page",
    SECRET_PAGE + ".md",
    SECRET_PAGE + ".md/",
    "https://user@developers.deepgram.com/docs/secret-page",
    "  " + SECRET_PAGE + "  ",
])
def test_page_key_matches_every_spelling_of_a_page(form: str) -> None:
    expected = "//developers.deepgram.com/docs/secret-page"
    assert ko.page_key(form) == ko.page_key(SECRET_PAGE) == expected


@pytest.mark.parametrize("other", [
    "https://developers.deepgram.com/docs/secret-page-2",
    "https://developers.deepgram.com:8443/docs/secret-page",  # another port: another server
    "https://evil.com/docs/secret-page",
    "https://developers.deepgram.com/docs/secret%2Fpage",  # encoded "/" is not decoded
    "https://deepgram.com/docs/secret-page.md",  # .md is stripped on the docs host only
])
def test_page_key_keeps_different_pages_apart(other: str) -> None:
    assert ko.page_key(other) != ko.page_key(SECRET_PAGE)


def test_page_key_of_unparseable_urls_is_the_raw_text() -> None:
    for raw in ("https://[broken/x", "//[broken/x", "[broken/x", "mailto:x@y:z", ""):
        assert ko.page_key(raw) == raw.strip()
    assert ko.page_key(None) == "None"
    # T65b: text without a scheme is read as "//" + text before falling back to raw
    assert ko.page_key("developers.deepgram.com/docs/x") == "//developers.deepgram.com/docs/x"


def test_page_key_does_not_change_what_is_stored(tmp_path) -> None:
    service, _ = _service(tmp_path)
    asyncio.run(service.add_url("https://developers.deepgram.com/docs/Brand-New-Page"))
    rows = UrlOverlay(tmp_path / "approved_urls.csv").rows()
    assert [r.url for r in rows] == ["https://developers.deepgram.com/docs/Brand-New-Page"]
    assert asyncio.run(service.add_url(
        "https://developers.deepgram.com/docs/brand-new-page")) == "already added"


@pytest.mark.parametrize("unsafe", [
    "http://developers.deepgram.com/docs/not-safe",
    "https://developers.deepgram.com:443/docs/not-safe?utm=1",
    "https://www.developers.deepgram.com/docs/Not-Safe",
    "https://developers.deepgram.com/docs/not-safe.md",
])
def test_add_url_refuses_unsafe_pages_by_page_key(tmp_path, unsafe: str) -> None:
    service, _ = _service(tmp_path, fetch=lambda url: pytest.fail("must not fetch"))
    service._known_urls = lambda: (set(), {unsafe})  # type: ignore[assignment]
    with pytest.raises(OverlayError, match="not customer-safe"):
        asyncio.run(service.add_url("https://developers.deepgram.com/docs/not-safe"))
    service._known_urls = lambda: ({unsafe}, set())  # type: ignore[assignment]
    assert asyncio.run(service.add_url(
        "https://developers.deepgram.com/docs/not-safe")) == "already approved (in sources.csv)"
    assert not (tmp_path / "approved_urls.csv").exists()


def test_stuck_extraction_blocks_new_pdfs_until_it_ends(tmp_path) -> None:
    import threading
    release = threading.Event()

    def stuck(data: bytes, max_pages: int) -> PdfText:
        release.wait(5)
        return PdfText(pages=["late"], page_count=1)

    service = KnowledgeService(tmp_path, package=lambda: "appeng", pdf_loader=lambda: stuck,
                               extract_deadline_s=0.05)
    try:
        with pytest.raises(OverlayError, match="took too long"):
            service.add_file("a.pdf", b"%PDF-1.4 x")
        assert service.overruns.busy
        for call in (lambda: service.add_file("b.pdf", b"%PDF-1.4 y"),
                     lambda: service.check_upload("b.pdf", 10)):
            with pytest.raises(OverlayError, match="still being read"):
                call()
        assert "added c.md" in service.add_file("c.md", b"# C")  # text files still work
    finally:
        release.set()
    for _ in range(200):
        if not service.overruns.busy:
            break
        threading.Event().wait(0.01)
    assert not service.overruns.busy
    service.check_upload("b.pdf", 10)
    assert [f["name"] for f in service.snapshot()["files"]] == ["c.md"]  # late result dropped


def test_extraction_finishing_in_time_is_not_an_overrun(tmp_path) -> None:
    extract, _ = _fake_pdf(["quick"])
    service = KnowledgeService(tmp_path, package=lambda: "appeng", pdf_loader=lambda: extract)
    service.add_file("a.pdf", b"%PDF-1.4 x")
    assert not service.overruns.busy
