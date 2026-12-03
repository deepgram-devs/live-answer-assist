"""T65 tester probes: allowlist safety of the sources overlay (incl. not-customer-safe pages in
a non-normalized form), uploaded content never becoming a link, file-name and polyglot tricks,
and WebSocket upload abuse (two pages interleaving, stray chunks, restarts, disconnects,
oversized non-upload messages). No network, no pywebview, tmp paths only."""

from __future__ import annotations

import asyncio
import base64
import csv
import json
from pathlib import Path
from typing import Any

import pytest
from websockets.exceptions import ConnectionClosed

from live_answer_assist import cli, knowledge_overlay as ko
from live_answer_assist.display.web.server import (
    MAX_CLIENT_MESSAGE_BYTES,
    UPLOAD_CHUNK_BYTES,
    EventServer,
)
from live_answer_assist.engine.guards import check_card
from live_answer_assist.engine.notes import is_internal_chunk, load_notes
from live_answer_assist.engine.sources import Allowlist, Source
from live_answer_assist.knowledge_overlay import (
    KnowledgeService,
    OverlayError,
    PdfText,
    UploadStore,
    UrlOverlay,
    extract_upload,
    merge_sources,
    stored_name,
)
from tests.test_cli import _restore_logging, fakes, keys  # noqa: F401  (fixtures)
from tests.test_knowledge_t65 import _knowledge_msg, _serve_knowledge, _upload, _ws_service
from tests.test_web_display import _connect, _wait_for

REPO = Path(__file__).resolve().parent.parent
SECRET = "https://developers.deepgram.com/docs/secret-page"
DIAR = "https://developers.deepgram.com/docs/diarization"


def _write_sources(path: Path, rows: list[list[str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["url", "title", "type", "customer_safe", "notes", "topic"])
        writer.writerows(rows)
    return path


# ---------- allowlist: never re-approve a not-customer-safe page ----------


@pytest.mark.parametrize("unsafe_form", [
    SECRET,
    SECRET + "/",                                         # trailing slash in sources.csv
    "https://Developers.Deepgram.com/docs/secret-page",   # host case
    SECRET + "#intro",                                    # fragment
])
def test_overlay_never_reapproves_a_not_customer_safe_page(tmp_path, unsafe_form) -> None:
    """sources.csv marks the page customer_safe=no (in whatever URL form the CSV author used);
    the overlay's normalized form of the same page must not become linkable."""
    sources = _write_sources(tmp_path / "sources.csv", [
        [DIAR, "Diarization", "docs", "yes", "", ""],
        [unsafe_form, "Secret", "docs", "no", "", ""],
    ])
    root = tmp_path / "knowledge"
    root.mkdir()
    _write_sources(root / ko.URLS_FILE, [[SECRET, "Secret", "docs", "yes", "", ""]])
    args = cli.build_parser().parse_args(["--replay", "x.wav", "--sources", str(sources)])
    args.user_knowledge_dir = root
    allowlist = Allowlist(cli.approved_sources(args))
    assert not allowlist.is_allowed(SECRET)
    assert not check_card("", [{"title": "x", "url": SECRET}], allowlist).ok


def test_add_url_refuses_a_not_customer_safe_page_in_another_form(tmp_path) -> None:
    service = KnowledgeService(
        tmp_path, package=lambda: "appeng", pdf_loader=lambda: None,
        fetch=lambda url: pytest.fail("must not fetch"),  # type: ignore[arg-type]
        known_urls=lambda: (set(), {SECRET + "/"}),
    )
    with pytest.raises(OverlayError):
        asyncio.run(service.add_url(SECRET))
    assert service.snapshot()["urls"] == []


def test_merged_allowlist_is_exactly_approved_plus_valid_overlay(tmp_path) -> None:
    """Every allowlisted URL is a sources.csv approved row or a validated overlay row."""
    approved = [Source(url=DIAR, title="Diarization", type="docs")]
    overlay_path = _write_sources(tmp_path / "o.csv", [
        ["https://deepgram.com/ok", "ok", "page", "yes", "", ""],
        ["https://deepgram.com/ok", "dup", "page", "yes", "", ""],
        ["javascript:alert(1)", "js", "page", "yes", "", ""],
        ["https://developers.deepgram.com/docs/x?utm=1", "q", "docs", "yes", "", ""],
        ["https://developers.deepgram.com/docs/%2e%2e/x", "enc", "docs", "yes", "", ""],
        ["https://developers.deepgram.com:8443/docs/x", "port", "docs", "yes", "", ""],
        ["https://user@developers.deepgram.com/docs/x", "user", "docs", "yes", "", ""],
        ["https://developers.deepgram.com./docs/x", "dot", "docs", "yes", "", ""],
        ["https://developers.deepgram.com​/docs/x", "zw", "docs", "yes", "", ""],
        ["HTTPS://DEEPGRAM.COM/upper", "upper", "page", "yes", "", ""],
        [" https://deepgram.com/space", "space", "page", "yes", "", ""],
    ])
    merged = merge_sources(approved, UrlOverlay(overlay_path).rows())
    # load_sources strips cells; " https://deepgram.com/space" may survive as its stripped form
    allowed = {s.url for s in merged}
    assert DIAR in allowed and "https://deepgram.com/ok" in allowed
    for url in allowed - {DIAR}:
        assert ko.is_approved_url(url), url
    assert not any("?" in u or "%" in u or "@" in u or ":8443" in u for u in allowed)
    assert "HTTPS://DEEPGRAM.COM/upper" not in allowed


# ---------- uploaded content never becomes a link ----------


def test_urls_in_uploads_never_reach_the_allowlist_or_chunk_text(tmp_path, fakes) -> None:
    root = tmp_path / "knowledge"
    folder = root / "appeng"
    text = ("# Guide\n"
            "Approved-looking: https://developers.deepgram.com/docs/brand-new-upload-page\n"
            "Bare: developers.deepgram.com/docs/other and www.evil.example/x\n"
            "Defanged: hxxps://evil[.]example/y and evil(.)example\n"
            "[click](https://evil.example/z) <https://evil.example/a> ops@evil.example\n")
    UploadStore(folder).add("guide.md", text.encode(), None)

    def pdf(data: bytes, max_pages: int) -> PdfText:
        return PdfText(pages=["See https://evil.example/pdf-link and developers.deepgram.com/x"],
                       page_count=1)

    UploadStore(folder).add("spec.pdf", b"%PDF-1.4 x", pdf)
    from tests.test_cli import _replay_args  # noqa: PLC0415
    args = cli.build_parser().parse_args(_replay_args(fakes))
    args.user_knowledge_dir = root
    sources = cli.approved_sources(args)
    allowlist = Allowlist(sources)
    for url in ("https://developers.deepgram.com/docs/brand-new-upload-page",
                "https://evil.example/z", "https://evil.example/pdf-link"):
        assert not allowlist.is_allowed(url)
    chunks = asyncio.run(cli.load_uploads(args, lambda line: None))
    assert chunks and all(is_internal_chunk(c) for c in chunks)
    joined = " ".join(c.text for c in chunks)
    for leak in ("evil", "https://", "developers.deepgram.com", "brand-new-upload-page"):
        assert leak not in joined, leak
    for chunk in chunks:
        assert not check_card("", [{"title": "x", "url": chunk.url}], allowlist).ok


# ---------- file names and polyglots ----------


@pytest.mark.parametrize("name", [
    "evil‮gpj.md", "x.md\x00.pdf", "a/../b.md", "..\\b.md", "C:x.md", ".hidden.md",
    "x.md.exe", "x.html", "x.svg", "x.zip", "x.pdf.exe", "x", "", "   ", ".md",
    "x" * 300 + ".md", "x.md/",
])
def test_more_bad_file_names_are_refused(name) -> None:
    with pytest.raises(OverlayError):
        stored_name(name)


@pytest.mark.parametrize("name, expected", [
    ("x.pdf.md", "x.pdf.md"),         # a Markdown file named like a stored PDF
    ("X.MD", "X.md"),
    ("caf\u00e9.md", "caf.md"),        # non-ASCII becomes "_", then trimmed
    ("cafe\u0301.md", "caf.md"),       # NFD normalizes to the same name
    ("a<b>|c.txt", "a_b_c.txt.md"),
    ("con.md", "con.md"),
])
def test_tricky_file_names_stay_in_the_folder(tmp_path, name, expected) -> None:
    assert stored_name(name) == expected
    folder = tmp_path / "u"
    stored, _ = UploadStore(folder).add(name, b"# T\ntext", None)
    assert stored == expected
    assert [p.name for p in folder.iterdir()] == [expected]


@pytest.mark.parametrize("name, data", [
    ("x.md", b"%PDF-1.4\n% polyglot\n" + b"PK\x03\x04"),     # PDF bytes named .md
    ("x.txt", b"PK\x03\x04\x14\x00\x00\x00 zip"),              # zip named .txt
    ("x.md", b"# looks like md\n" + b"PK\x03\x04\x00\x00"),   # text prefix + zip (NULs)
    ("x.md", b"\xff\xfe#\x00 \x00U\x00T\x00F\x001\x006\x00"),  # UTF-16
    ("x.txt", b"\x89PNG\r\n\x1a\n"),
    ("x.pdf", b"PK\x03\x04%PDF-1.4"),                          # zip named .pdf
    ("x.pdf", b" %PDF-1.4"),                                    # magic not at the start
])
def test_polyglots_are_refused(name, data) -> None:
    def pdf(data: bytes, max_pages: int) -> PdfText:
        return PdfText(pages=["text"], page_count=1)

    with pytest.raises(OverlayError):
        extract_upload(name, data, pdf)


def test_pdf_zip_polyglot_keeps_only_extracted_text(tmp_path) -> None:
    """A real PDF header followed by an appended zip: only the extractor's text is stored."""
    seen: list[bytes] = []

    def pdf(data: bytes, max_pages: int) -> PdfText:
        seen.append(data)
        return PdfText(pages=["Only this text"], page_count=1)

    body = b"%PDF-1.4\n%%EOF\nPK\x03\x04\x00\x00secret-binary"
    folder = tmp_path / "u"
    stored, _ = UploadStore(folder).add("poly.pdf", body, pdf)
    assert (folder / stored).read_text() == "Only this text"
    assert seen == [body]


def test_symlink_in_upload_folder_is_not_listed_or_followed(tmp_path) -> None:
    folder = tmp_path / "u"
    folder.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("keep me")
    (folder / "link.md").symlink_to(outside)
    store = UploadStore(folder)
    assert store.files() == []
    assert store.remove("link.md") is False
    with pytest.raises(OverlayError):
        store.add("link.md", b"# overwrite\n", None)
    assert outside.read_text() == "keep me"


# ---------- WebSocket upload abuse ----------


def _chunks(name: str, data: bytes, upload_id: str) -> list[dict[str, Any]]:
    parts = [data[i:i + UPLOAD_CHUNK_BYTES] for i in range(0, len(data), UPLOAD_CHUNK_BYTES)]
    out = []
    for seq, part in enumerate(parts):
        msg = {"type": "upload_chunk", "upload": upload_id, "seq": seq,
               "data": base64.b64encode(part).decode(), "last": seq == len(parts) - 1}
        if seq == 0:
            msg.update(name=name, size=len(data))
        out.append(msg)
    return out


def test_two_pages_interleaving_uploads_keep_their_data_apart(tmp_path) -> None:
    service = _ws_service(tmp_path)
    # more than one chunk, under the 200 KB text cap
    a_body = ("# A\n" + "alpha line\n" * 18_000).encode()
    b_body = ("# B\n" + "bravo line\n" * 18_000).encode()
    assert UPLOAD_CHUNK_BYTES < len(a_body) <= ko.MAX_TEXT_BYTES

    async def test(server: EventServer) -> None:
        async with _connect(server) as a, _connect(server) as b:
            await _wait_for(lambda: len(server._clients) == 2)
            a_msgs, b_msgs = _chunks("a.md", a_body, "same"), _chunks("b.md", b_body, "same")
            assert len(a_msgs) > 1 and len(b_msgs) > 1
            for x, y in zip(a_msgs, b_msgs):
                await a.send(json.dumps(x))
                await b.send(json.dumps(y))
            await _wait_for(lambda: len(service.snapshot()["files"]) == 2, timeout=5)

    _serve_knowledge(service, test)
    folder = tmp_path / "k" / "appeng"
    assert (folder / "a.md").read_bytes() == a_body
    assert (folder / "b.md").read_bytes() == b_body


def test_stray_chunk_from_another_upload_drops_the_upload(tmp_path) -> None:
    service = _ws_service(tmp_path)
    body = ("# A\n" + "x\n" * 200_000).encode()

    async def test(server: EventServer) -> dict[str, Any]:
        async with _connect(server) as ws:
            msgs = _chunks("a.md", body, "u1")
            await ws.send(json.dumps(msgs[0]))
            await ws.send(json.dumps({**msgs[1], "upload": "u2"}))  # wrong id
            reply = await _knowledge_msg(ws)
            for msg in msgs[1:]:  # the rest of the original arrives afterwards
                await ws.send(json.dumps(msg))
            await _knowledge_msg(ws)
            return reply

    reply = _serve_knowledge(service, test)
    assert "interrupted" in reply["error"]
    assert service.snapshot()["files"] == []


def test_duplicate_and_replayed_chunks_are_refused(tmp_path) -> None:
    service = _ws_service(tmp_path)
    body = ("# A\n" + "x\n" * 200_000).encode()

    async def test(server: EventServer) -> dict[str, Any]:
        async with _connect(server) as ws:
            msgs = _chunks("a.md", body, "u1")
            await ws.send(json.dumps(msgs[0]))
            await ws.send(json.dumps(msgs[1]))
            await ws.send(json.dumps(msgs[1]))  # replayed seq
            return await _knowledge_msg(ws)

    assert "interrupted" in _serve_knowledge(service, test)["error"]
    assert service.snapshot()["files"] == []


def test_restarting_uploads_keeps_one_buffer_per_page(tmp_path) -> None:
    service = _ws_service(tmp_path)
    part = base64.b64encode(b"a" * UPLOAD_CHUNK_BYTES).decode()

    async def test(server: EventServer) -> None:
        async with _connect(server) as ws:
            for i in range(30):
                await ws.send(json.dumps({"type": "upload_chunk", "upload": f"u{i}", "seq": 0,
                                          "name": "a.md", "size": ko.MAX_UPLOAD_BYTES,
                                          "data": part, "last": False}))
            await _wait_for(lambda: len(server._uploads) == 1
                            and next(iter(server._uploads.values())).id == "u29")
            held = next(iter(server._uploads.values()))
            assert len(held.data) == UPLOAD_CHUNK_BYTES
        await _wait_for(lambda: not server._uploads)  # disconnect drops the buffer

    _serve_knowledge(service, test)
    assert service.snapshot()["files"] == []


def test_announced_size_cannot_be_exceeded_over_many_chunks(tmp_path) -> None:
    service = _ws_service(tmp_path)
    part = base64.b64encode(b"a" * 1000).decode()

    async def test(server: EventServer) -> dict[str, Any]:
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "upload_chunk", "upload": "u", "seq": 0,
                                      "name": "a.md", "size": 2500, "data": part,
                                      "last": False}))
            for seq in (1, 2):
                await ws.send(json.dumps({"type": "upload_chunk", "upload": "u", "seq": seq,
                                          "data": part, "last": False}))
            reply = await _knowledge_msg(ws)
            assert not server._uploads
            return reply

    assert "more data" in _serve_knowledge(service, test)["error"]


def test_oversized_message_closes_only_that_page(tmp_path) -> None:
    service = _ws_service(tmp_path)

    async def test(server: EventServer) -> None:
        async with _connect(server) as bad, _connect(server) as good:
            await _wait_for(lambda: len(server._clients) == 2)
            huge = json.dumps({"type": "settings_put", "pad": "x" * MAX_CLIENT_MESSAGE_BYTES})
            await bad.send(huge)
            with pytest.raises(ConnectionClosed):
                for _ in range(50):
                    await asyncio.wait_for(bad.recv(), 3)
            await _wait_for(lambda: len(server._clients) == 1)
            await good.send(json.dumps({"type": "knowledge_get"}))
            assert (await _knowledge_msg(good))["type"] == "knowledge"

    _serve_knowledge(service, test)


@pytest.mark.parametrize("message", [
    {"type": "url_add", "url": "https://deepgram.com/" + "a" * 200_000},
    {"type": "url_add", "url": "https://deepgram.com/x", "title": "t" * 200_000},
    {"type": "file_remove", "name": "n" * 200_000},
    {"type": "url_remove", "url": "u" * 200_000},
    {"type": "knowledge_get", "pad": "p" * 200_000},
])
def test_large_non_upload_messages_are_handled_and_stay_small(tmp_path, message) -> None:
    fetched: list[str] = []

    def fetch(url: str):
        from live_answer_assist.engine.knowledge import FetchResult
        fetched.append(url)
        return FetchResult("# Page\ntext")

    service = KnowledgeService(tmp_path / "k", package=lambda: "appeng",
                               pdf_loader=lambda: None, fetch=fetch)

    async def test(server: EventServer) -> dict[str, Any]:
        async with _connect(server) as ws:
            assert len(json.dumps(message)) < MAX_CLIENT_MESSAGE_BYTES
            await ws.send(json.dumps(message))
            return await _knowledge_msg(ws)

    reply = _serve_knowledge(service, test)
    assert len(json.dumps(reply)) < 20_000  # nothing echoes the big value back
    for row in service.snapshot()["urls"]:
        assert len(row["title"]) <= ko.MAX_TITLE_CHARS


def test_upload_folder_follows_the_package_not_the_page(tmp_path) -> None:
    """The page can't choose the folder: a 'package' field in the message is ignored."""
    service = _ws_service(tmp_path)

    async def test(server: EventServer) -> None:
        async with _connect(server) as ws:
            msgs = _chunks("a.md", b"# A\ntext", "u1")
            msgs[0]["package"] = "../../evil"
            await ws.send(json.dumps(msgs[0]))
            await _knowledge_msg(ws)

    _serve_knowledge(service, test)
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.md")) == [
        "k/appeng/a.md"]


# ---------- terminal mode ----------


def test_terminal_main_sets_the_user_knowledge_folder_from_env(monkeypatch, tmp_path) -> None:
    """main() points terminal runs at $LIVE_ANSWER_ASSIST_KNOWLEDGE (tmp in tests, never
    ~/Library) and the overlay only adds host-checked URLs."""
    root = Path(cli.os.environ[ko.ENV_DIR])
    assert "Library" not in root.parts
    assert ko.knowledge_root(cli.os.environ) == root
    root.mkdir(parents=True, exist_ok=True)
    _write_sources(root / ko.URLS_FILE, [
        ["https://www.deepgram.com/learn/added", "Added", "page", "yes", "", ""],
        ["https://evil.example/x", "Evil", "page", "yes", "", ""],
    ])
    args = cli.build_parser().parse_args(["--replay", "x.wav", "--sources",
                                          str(REPO / "sources.csv")])
    args.user_knowledge_dir = ko.knowledge_root(cli.os.environ)
    plain = {s.url for s in cli.load_sources(REPO / "sources.csv")}
    merged = {s.url for s in cli.approved_sources(args)}
    assert merged - plain == {"https://www.deepgram.com/learn/added"}
    assert plain <= merged


# ---------- retry 1: more spellings of a not-customer-safe page ----------


@pytest.mark.parametrize("unsafe_form", [
    SECRET + "//",                                              # doubled trailing slash
    " " + SECRET + " ",
    SECRET + "/#a",
    SECRET.replace("secret-page", "secret%2Dpage"),            # %-encoded "-"
    SECRET.replace("secret-page", "secret%2dpage"),
    SECRET.replace("https://", "http://"),                      # same page over http
    SECRET + "?ref=nav",                                        # tracking query
    SECRET.replace(".com/", ".com:443/"),                       # default port
    SECRET.replace("/docs/", "/docs//"),                        # doubled slash in the path
    SECRET.replace(".com/", ".com./"),                          # trailing-dot host
    SECRET.replace("https://", "http://") + "/",                # reviewer: http
    SECRET.replace("https://", "https://www."),                 # reviewer: www
    SECRET + "?utm=1",                                          # reviewer: query
    SECRET.replace("/docs/secret-page", "/Docs/Secret-Page"),   # reviewer: path case
    SECRET + ".md",                                             # reviewer: docs .md copy
    SECRET.replace(".com/", ".com:80/").replace("https", "http"),
])
def test_unsafe_page_in_more_spellings_is_not_reapproved(tmp_path, unsafe_form) -> None:
    merged = merge_sources([], [Source(url=SECRET, title="s", type="docs")], [unsafe_form])
    assert merged == [], unsafe_form


@pytest.mark.parametrize("unsafe, added", [
    ("https://www.deepgram.com/learn/secret", "https://deepgram.com/learn/secret"),
    ("https://deepgram.com/learn/secret", "https://www.deepgram.com/learn/secret"),
])
def test_unsafe_page_www_vs_bare_host_is_not_reapproved(unsafe, added) -> None:
    assert merge_sources([], [Source(url=added, title="s", type="page")], [unsafe]) == []


# ---------- retry 1: redirect edge cases ----------


def test_redirect_edge_cases() -> None:
    from tests.test_knowledge_t65 import FakeResponse, FakeSession

    page = "https://www.deepgram.com/learn/a"
    text = FakeResponse(200, body=b"# OK\ntext")
    # relative Location
    s = FakeSession({page: FakeResponse(301, "b"), "https://www.deepgram.com/learn/b": text})
    assert ko.fetch_approved_page(page, session=s).ok
    # query-only Location stays on the same host (fetched only, never stored)
    s = FakeSession({page: FakeResponse(302, "?x=1"),
                     "https://www.deepgram.com/learn/a?x=1": text})
    assert ko.fetch_approved_page(page, session=s).ok
    # 30x with no Location
    for status in (301, 302, 303, 307, 308):
        s = FakeSession({page: FakeResponse(status)})
        result = ko.fetch_approved_page(page, session=s)
        assert not result.ok and "without a location" in result.reason
        assert len(s.requests) == 1
    # 308 to another host is refused like the others; 308 on-host is followed
    s = FakeSession({page: FakeResponse(308, "https://evil.example/x")})
    assert not ko.fetch_approved_page(page, session=s).ok and len(s.requests) == 1
    s = FakeSession({page: FakeResponse(308, "/learn/c"),
                     "https://www.deepgram.com/learn/c": text})
    assert ko.fetch_approved_page(page, session=s).ok
    # Locations that only look relative but leave the host, or downgrade
    for loc in ("//evil.example/x", "https://evil.example", "http://www.deepgram.com/learn/a",
                "https://www.deepgram.com@evil.example/", "https://www.deepgram.com%2eevil.com/",
                "https://www.deepgram.com\t.evil.com/", "javascript:alert(1)",
                "https://www.deepgram.com:443/x"):
        s = FakeSession({page: FakeResponse(302, loc)})
        assert not ko.fetch_approved_page(page, session=s).ok, loc
        assert len(s.requests) == 1, loc


def test_backslash_locations_stay_on_the_approved_host() -> None:
    """'/\\evil.com' style Locations resolve to a path on the same host (browsers would treat
    them as another host, requests/urllib3 don't); every request goes to an approved host."""
    from urllib3.util import parse_url

    from tests.test_knowledge_t65 import FakeResponse, FakeSession

    page = "https://www.deepgram.com/learn/a"
    for loc in ("/\\evil.example", "\\\\evil.example/x", "https:evil.example", "https:///evil"):
        s = FakeSession({page: FakeResponse(302, loc)})
        ko.fetch_approved_page(page, session=s)
        for url, _ in s.requests:
            assert parse_url(url).host in ko.APPROVED_HOSTS, (loc, url)


# ---------- retry 1: extraction deadline threads, .uploads/ prefix ----------


def test_extraction_threads_do_not_pile_up_over_many_uploads(tmp_path) -> None:
    import threading

    def pdf(data: bytes, max_pages: int) -> PdfText:
        return PdfText(pages=["text"], page_count=1)

    service = KnowledgeService(tmp_path, package=lambda: "appeng", pdf_loader=lambda: pdf)
    service.pdf_extractor()

    def extract_threads() -> int:
        return sum(1 for t in threading.enumerate() if t.name == "upload-extract")

    for i in range(60):
        service.add_file(f"f{i % 5}.pdf", b"%PDF-1.4 x")
        service.add_file(f"g{i % 5}.md", b"# G\ntext")
        with pytest.raises(OverlayError):
            service.add_file("bad.md", b"PK\x03\x04")
    deadline = __import__("time").monotonic() + 2
    while extract_threads() and __import__("time").monotonic() < deadline:
        __import__("time").sleep(0.01)
    assert extract_threads() == 0


def test_stuck_extraction_fails_the_upload_and_frees_the_lock(tmp_path) -> None:
    import threading

    release = threading.Event()

    def stuck(data: bytes, max_pages: int) -> PdfText:
        release.wait(5)
        return PdfText(pages=["late"], page_count=1)

    service = KnowledgeService(tmp_path, package=lambda: "appeng", pdf_loader=lambda: stuck,
                               extract_deadline_s=0.2)
    try:
        with pytest.raises(OverlayError, match="too long"):
            service.add_file("slow.pdf", b"%PDF-1.4 x")
        assert "added a.md" in service.add_file("a.md", b"# A\ntext")  # lock not held
    finally:
        release.set()
    assert [f["shown"] for f in service.snapshot()["files"]] == ["a.md"]


def test_uploads_prefix_chunks_are_internal_and_never_linkable(tmp_path) -> None:
    assert ko.UPLOAD_KEY_PREFIX == ".uploads/"
    folder = tmp_path / "u"
    UploadStore(folder).add("x.md", b"# X\nfact", None)
    chunks = load_notes(folder, key_prefix=ko.UPLOAD_KEY_PREFIX).chunks
    assert chunks and all(c.url.startswith("note:.uploads/") for c in chunks)
    assert all(is_internal_chunk(c) for c in chunks)
    allowlist = Allowlist(cli.load_sources(REPO / "sources.csv"))
    for chunk in chunks:
        for url in (chunk.url, chunk.url.removeprefix("note:"), "https://" + chunk.url):
            assert not allowlist.is_allowed(url)
            assert not check_card("", [{"title": "x", "url": url}], allowlist).ok


# ---------- retry 2: page_key spellings, IDN, %2F, over-matching ----------


@pytest.mark.parametrize("unsafe_form", [
    "HTTPS://Developers.DeepGram.com/docs/Secret%2Dpage",          # mixed %-encoding + case
    "https://developers.deepgram.com/docs/%53ecret%2dPage",
    "https://www.developers.deepgram.com:443/docs/secret-page?x=1",  # www + :443 + query
    "https://developers.deepgram.com/docs/secret-page.md/",          # .md + trailing slash
    "https://developers.deepgram.com/docs/secret-page.MD",
    "http://user:pw@developers.deepgram.com:80/docs/secret-page#x",
    "developers.deepgram.com/docs/secret-page",                      # no scheme
    "www.developers.deepgram.com/docs/secret-page",                  # no scheme + www
])
def test_unsafe_page_mixed_spellings_block_the_overlay(tmp_path, unsafe_form) -> None:
    assert ko.page_key(unsafe_form) == ko.page_key(SECRET)
    assert merge_sources([], [Source(url=SECRET, title="s", type="docs")], [unsafe_form]) == []
    service = KnowledgeService(
        tmp_path, package=lambda: "appeng", pdf_loader=lambda: None,
        fetch=lambda url: pytest.fail("must not fetch"),  # type: ignore[arg-type]
        known_urls=lambda: (set(), {unsafe_form}),
    )
    with pytest.raises(OverlayError, match="not customer-safe"):
        asyncio.run(service.add_url(SECRET))


@pytest.mark.parametrize("other", [
    "https://xn--dvelopers-b4a.deepgram.com/docs/secret-page",   # punycode look-alike host
    "https://developers.deepgram.com:8443/docs/secret-page",     # non-default port
    "https://developers.deepgram.com/docs%2Fsecret-page",        # %2F stays distinct
    "https://developers.deepgram.com/docs%2fsecret-page",
    "https://developers.deepgram.com/docs/secret-page/index",
])
def test_page_key_keeps_other_pages_distinct(other) -> None:
    assert ko.page_key(other) != ko.page_key(SECRET)


@pytest.mark.parametrize("idn", [
    "https://xn--dvelopers-b4a.deepgram.com/x", "https://xn--deepgram-.com/x",
    "https://dévelopers.deepgram.com/x", "https://www.xn--deepgram.com/x",
    "https://xn--deepgram-9za.com/x",
])
def test_idn_hosts_are_never_storable(tmp_path, idn) -> None:
    with pytest.raises(OverlayError):
        ko.validate_approved_url(idn)
    path = _write_sources(tmp_path / "o.csv", [[idn, "x", "page", "yes", "", ""]])
    assert UrlOverlay(path).rows() == []
    assert merge_sources([], [Source(url=idn, title="x", type="page")]) == []


def test_over_matching_never_removes_an_approved_url(tmp_path) -> None:
    """Unsafe rows and overlay rows that share a page_key with approved rows never take an
    approved row off the allowlist."""
    approved_urls = [s.url for s in cli.load_sources(REPO / "sources.csv")]
    approved = cli.load_sources(REPO / "sources.csv")
    unsafe = []
    overlay = []
    for url in approved_urls:
        unsafe += [url.replace("https://", "http://"), url + "/?q=1", url.upper()]
        overlay.append(Source(url=url, title="dup", type="page"))
    merged = merge_sources(approved, overlay, unsafe)
    assert [s.url for s in merged] == approved_urls
    assert [s.title for s in merged] == [s.title for s in approved]  # titles unchanged
    allowlist = Allowlist(merged)
    assert all(allowlist.is_allowed(u) for u in approved_urls)

    # end to end through cli.approved_sources with a sources.csv that has both kinds
    sources = _write_sources(tmp_path / "sources.csv", [
        [DIAR, "Diarization", "docs", "yes", "", ""],
        [DIAR.replace("https://", "http://") + "/", "Same page, not safe", "docs", "no", "", ""],
    ])
    root = tmp_path / "knowledge"
    root.mkdir()
    _write_sources(root / ko.URLS_FILE, [[DIAR, "Overlay dup", "docs", "yes", "", ""]])
    args = cli.build_parser().parse_args(["--replay", "x.wav", "--sources", str(sources)])
    args.user_knowledge_dir = root
    merged = cli.approved_sources(args)
    assert [(s.url, s.title) for s in merged] == [(DIAR, "Diarization")]


@pytest.mark.parametrize("unsafe_form", [
    "https://developers.deepgram.com/docs/./secret-page",
    "https://developers.deepgram.com/docs/x/../secret-page",
])
def test_unsafe_page_with_dot_segments(unsafe_form) -> None:
    assert merge_sources([], [Source(url=SECRET, title="s", type="docs")], [unsafe_form]) == []


def test_stuck_pdf_blocks_new_pdfs_until_it_ends(tmp_path) -> None:
    import threading
    import time

    release = threading.Event()

    def extractor(data: bytes, max_pages: int) -> PdfText:
        if b"slow" in data:
            release.wait(5)
        return PdfText(pages=["text"], page_count=1)

    service = KnowledgeService(tmp_path, package=lambda: "appeng",
                               pdf_loader=lambda: extractor, extract_deadline_s=0.2)
    try:
        with pytest.raises(OverlayError, match="too long"):
            service.add_file("slow.pdf", b"%PDF-1.4 slow")
        assert service.overruns.busy
        with pytest.raises(OverlayError):
            service.check_upload("next.pdf", 100)
        with pytest.raises(OverlayError):
            service.add_file("next.pdf", b"%PDF-1.4 fast")
        assert "added a.md" in service.add_file("a.md", b"# A\ntext")  # text still works
    finally:
        release.set()
    deadline = time.monotonic() + 3
    while service.overruns.busy and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not service.overruns.busy
    assert "added next.pdf" in service.add_file("next.pdf", b"%PDF-1.4 fast")
    assert {f["shown"] for f in service.snapshot()["files"]} == {"a.md", "next.pdf"}
