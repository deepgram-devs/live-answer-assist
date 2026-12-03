"""T66: "Sync FAQ now" in the app. Notion REST client (pagination, 429 retry, auth errors, the
data-source → database fallback), allowed columns only (Accounts never reaches faq.json, logs,
WebSocket messages or errors), Verified filter, atomic 0600 write, the token never leaked, a
missing token, one sync at a time, the WebSocket message, the package's [faq_sync] table and
the shared faq_build module (the script's behaviour is covered by test_build_package.py).

No network: a fake requests-like session. All rows are invented fixtures.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import stat
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
import requests
from websockets.exceptions import InvalidStatus

from live_answer_assist import cli, faq_build, notion_faq
from live_answer_assist.display.web.server import EventServer
from live_answer_assist.knowledge_overlay import KnowledgeService
from live_answer_assist.notion_faq import (
    NO_TOKEN,
    NOTION_VERSION,
    FaqSyncService,
    NotionClient,
    NotionError,
    SyncTarget,
    fetch_rows,
)
from live_answer_assist.packages import (
    PackageError,
    default_packages_dir,
    faq_sync_source,
    load_package,
    parse_package,
    read_faq,
)
from live_answer_assist.profiles import default_profiles_dir
from tests.fakes import FakeKeychain
from tests.test_build_package import bp
from tests.test_cli import _restore_logging, fakes, keys  # noqa: F401  (fixtures)
from tests.test_start_screen_t64 import _ui_calls
from tests.test_web_display import _connect, _recv, _wait_for

SOURCE = "00000000-0000-4000-8000-000000000000"  # fake id
TOKEN = "ntn_FAKE_t0ken_value_1234567890"
CUSTOMER = "Globex Secretcorp"  # stands in for customer names in Accounts / rollups
DOC = "https://developers.deepgram.com/docs/widgets"
NOW = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)

SCHEMA = {
    "object": "data_source",
    "properties": {
        "Question": {"id": "title", "type": "title"},
        "Current answer": {"id": "ca%3A1", "type": "rich_text"},
        "Sources": {"id": "src", "type": "rich_text"},
        "Answer status": {"id": "st", "type": "status"},
        "Topic": {"id": "tp", "type": "select"},
        "Segment": {"id": "sg", "type": "multi_select"},
        "Last verified": {"id": "lv", "type": "date"},
        "Time-sensitive": {"id": "ts", "type": "checkbox"},
        "Accounts": {"id": "acc", "type": "relation"},
        "Account names": {"id": "rol", "type": "rollup"},
    },
}
ALLOWED_IDS = ["title", "ca:1", "src", "st", "tp", "sg", "lv", "ts"]


def _rt(text: str, href: str | None = None) -> list[dict[str, Any]]:
    return [{"type": "text", "plain_text": text, "href": href}]


def _page(n: int, status: str = "Verified", answer: str | None = None) -> dict[str, Any]:
    return {
        "object": "page",
        "id": f"page-{n}",
        "url": f"https://www.notion.so/page-{n}",
        "properties": {
            "Question": {"id": "title", "type": "title", "title": _rt(f"Do widgets do {n}?")},
            "Current answer": {"id": "ca%3A1", "type": "rich_text",
                               "rich_text": _rt(answer or f"Widgets do {n}.")},
            "Sources": {"id": "src", "type": "rich_text",
                        "rich_text": _rt("Widgets docs", DOC)
                        + _rt(" and https://acme.slack.com/archives/C1")},
            "Answer status": {"id": "st", "type": "status", "status": {"name": status}},
            "Topic": {"id": "tp", "type": "select", "select": {"name": "Widgets"}},
            "Segment": {"id": "sg", "type": "multi_select",
                        "multi_select": [{"name": "Enterprise"}, {"name": "Startup"}]},
            "Last verified": {"id": "lv", "type": "date", "date": {"start": "2026-11-20"}},
            "Time-sensitive": {"id": "ts", "type": "checkbox", "checkbox": n % 2 == 0},
            "Accounts": {"id": "acc", "type": "relation", "relation": [{"id": "acct-1"}]},
            "Account names": {"id": "rol", "type": "rollup", "rollup": {
                "type": "array", "array": [{"type": "title", "title": _rt(CUSTOMER)}]}},
        },
    }


class FakeResponse:
    def __init__(self, status: int, body: Any = None, headers: dict[str, str] | None = None):
        self.status_code = status
        self._body = body
        self.headers = headers or {}

    def json(self) -> Any:
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


def _error(status: int, code: str) -> FakeResponse:
    # Notion's message would echo request details: it must never reach the user.
    return FakeResponse(status, {"object": "error", "status": status, "code": code,
                                 "message": f"API token {TOKEN} for {CUSTOMER} is invalid."})


class FakeNotion:
    """A requests.Session stand-in serving one data source; `script` replaces responses."""

    def __init__(self, pages: list[dict[str, Any]], page_size: int = 2,
                 script: dict[tuple[str, str], list[Any]] | None = None) -> None:
        self.pages = pages
        self.page_size = page_size
        self.script = {k: list(v) for k, v in (script or {}).items()}
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def request(self, method: str, url: str, **kw: Any) -> Any:
        assert url.startswith(notion_faq.NOTION_API)
        path = url[len(notion_faq.NOTION_API):]
        self.calls.append({"method": method, "path": path, **kw})
        queued = self.script.get((method, path))
        if queued:
            item = queued.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        if method == "GET" and path == f"/data_sources/{SOURCE}":
            return FakeResponse(200, json.loads(json.dumps(SCHEMA)))
        if method == "POST" and path == f"/data_sources/{SOURCE}/query":
            start = int((kw.get("json") or {}).get("start_cursor") or 0)
            chunk = self.pages[start:start + self.page_size]
            more = start + self.page_size < len(self.pages)
            return FakeResponse(200, {"object": "list",
                                      "results": json.loads(json.dumps(chunk)),
                                      "has_more": more,
                                      "next_cursor": str(start + self.page_size) if more
                                      else None})
        return _error(404, "object_not_found")

    def close(self) -> None:
        self.closed = True


def _client(session: FakeNotion, sleeps: list[float] | None = None) -> NotionClient:
    return NotionClient(TOKEN, session, sleep=(sleeps.append if sleeps is not None
                                               else lambda s: None))


def _service(tmp_path: Path, session: FakeNotion | None = None, *, token: str = TOKEN,
             source: str = SOURCE, sleeps: list[float] | None = None) -> FaqSyncService:
    path = tmp_path / "pkg" / "data" / "faq.json"
    holder = {"session": session or FakeNotion([_page(1), _page(2)])}
    return FaqSyncService(
        target=lambda: SyncTarget("kb", source, path),
        token=lambda: token, token_set=lambda: bool(token),
        session_factory=lambda: holder["session"],
        sleep=sleeps.append if sleeps is not None else (lambda s: None),
        now=lambda: NOW)


def _faq_path(service: FaqSyncService) -> Path:
    path = service._target().faq_path
    assert path is not None
    return path


async def _run(service: FaqSyncService) -> None:
    assert service.sync() == ""
    assert service.task is not None
    await service.task


# ---------- Notion client ----------

def test_paginates_with_headers_and_only_allowed_property_ids() -> None:
    session = FakeNotion([_page(n) for n in range(5)], page_size=2)
    rows = fetch_rows(_client(session), SOURCE)
    assert [r["question"] for r in rows] == [f"Do widgets do {n}?" for n in range(5)]
    queries = [c for c in session.calls if c["method"] == "POST"]
    assert len(queries) == 3
    assert [q["json"].get("start_cursor") for q in queries] == [None, "2", "4"]
    for call in session.calls:
        assert call["headers"]["Notion-Version"] == NOTION_VERSION == "2025-09-03"
        assert call["headers"]["Authorization"] == f"Bearer {TOKEN}"
        assert call["timeout"] == notion_faq.REQUEST_TIMEOUT
    for query in queries:
        assert query["params"] == {"filter_properties": ALLOWED_IDS}
        assert query["json"]["page_size"] == notion_faq.PAGE_SIZE


def test_rows_hold_only_allowed_columns_with_plain_values() -> None:
    rows = fetch_rows(_client(FakeNotion([_page(2)])), SOURCE)
    assert rows == [{
        "question": "Do widgets do 2?", "current_answer": "Widgets do 2.",
        "sources": f"Widgets docs and https://acme.slack.com/archives/C1 {DOC}",
        "answer_status": "Verified", "topic": "Widgets", "segment": "Enterprise, Startup",
        "last_verified": "2026-11-20", "time_sensitive": True,
    }]
    assert CUSTOMER not in json.dumps(rows)


def test_429_is_retried_after_retry_after() -> None:
    path = ("POST", f"/data_sources/{SOURCE}/query")
    session = FakeNotion([_page(1)], script={path: [
        FakeResponse(429, {"code": "rate_limited"}, {"Retry-After": "2"})]})
    sleeps: list[float] = []
    assert len(fetch_rows(_client(session, sleeps), SOURCE)) == 1
    assert sleeps == [2.0]


def test_retries_are_bounded_and_waits_capped() -> None:
    path = ("POST", f"/data_sources/{SOURCE}/query")
    session = FakeNotion([_page(1)], script={path: [
        FakeResponse(429, {"code": "rate_limited"}, {"Retry-After": "999"})] * 10})
    sleeps: list[float] = []
    with pytest.raises(NotionError, match="rate limiting") as caught:
        fetch_rows(_client(session, sleeps), SOURCE)
    assert sleeps == [notion_faq.MAX_RETRY_WAIT_S] * notion_faq.MAX_RETRIES
    assert len([c for c in session.calls if c["method"] == "POST"]) == notion_faq.MAX_RETRIES + 1
    assert TOKEN not in str(caught.value) and CUSTOMER not in str(caught.value)


def test_5xx_retried_then_succeeds() -> None:
    path = ("GET", f"/data_sources/{SOURCE}")
    session = FakeNotion([_page(1)], script={path: [_error(503, "service_unavailable")]})
    sleeps: list[float] = []
    assert len(fetch_rows(_client(session, sleeps), SOURCE)) == 1
    assert sleeps == [1.0]


@pytest.mark.parametrize("status, code, match", [
    (401, "unauthorized", "Settings → Keys"),
    (403, "restricted_resource", "share the database"),
    (400, "bad request with spaces", "HTTP 400\\)"),  # odd codes are never echoed
])
def test_http_errors_are_short_and_safe(status: int, code: str, match: str) -> None:
    session = FakeNotion([], script={("GET", f"/data_sources/{SOURCE}"): [_error(status, code)]})
    with pytest.raises(NotionError, match=match) as caught:
        fetch_rows(_client(session), SOURCE)
    message = str(caught.value)
    assert TOKEN not in message and CUSTOMER not in message and "invalid" not in message
    error = caught.value
    assert error.__cause__ is None and (error.__context__ is None or error.__suppress_context__)


def test_database_id_falls_back_to_its_data_source() -> None:
    other = "11111111-2222-3333-4444-555555555555"
    session = FakeNotion([_page(1)], script={
        ("GET", f"/data_sources/{other}"): [_error(404, "object_not_found")],
        ("GET", f"/databases/{other}"): [FakeResponse(200, {
            "object": "database", "data_sources": [{"id": SOURCE, "name": "Questions"}]})],
    })
    assert len(fetch_rows(_client(session), other)) == 1


def test_data_source_api_rejected_gives_a_clear_error() -> None:
    session = FakeNotion([], script={
        ("GET", f"/data_sources/{SOURCE}"): [_error(400, "invalid_request_url")],
        ("GET", f"/databases/{SOURCE}"): [_error(400, "invalid_request_url")],
    })
    with pytest.raises(NotionError, match="Notion-Version 2025-09-03"):
        fetch_rows(_client(session), SOURCE)


def test_filter_properties_rejected_falls_back_to_local_drop() -> None:
    path = ("POST", f"/data_sources/{SOURCE}/query")
    session = FakeNotion([_page(1)], script={path: [_error(400, "validation_error")]})
    rows = fetch_rows(_client(session), SOURCE)
    assert CUSTOMER not in json.dumps(rows) and set(rows[0]) <= set(faq_build.ALLOWED_COLUMNS)
    assert [c["params"] for c in session.calls if c["method"] == "POST"] == [
        {"filter_properties": ALLOWED_IDS}, None]


def test_missing_required_column_is_an_error() -> None:
    schema = json.loads(json.dumps(SCHEMA))
    del schema["properties"]["Answer status"]
    session = FakeNotion([], script={
        ("GET", f"/data_sources/{SOURCE}"): [FakeResponse(200, schema)]})
    with pytest.raises(NotionError, match="answer status"):
        fetch_rows(_client(session), SOURCE)


def test_row_cap(monkeypatch) -> None:
    monkeypatch.setattr(notion_faq, "MAX_ROWS", 3)
    with pytest.raises(NotionError, match="over 3 rows"):
        fetch_rows(_client(FakeNotion([_page(n) for n in range(6)])), SOURCE)


def test_long_rich_text_is_fetched_in_full() -> None:
    page = _page(1)
    page["properties"]["Current answer"]["rich_text"] = _rt("x") * notion_faq.MAX_TEXT_ITEMS
    full = [{"object": "property_item", "type": "rich_text",
             "rich_text": {"type": "text", "plain_text": f"part{i} "}} for i in range(30)]
    session = FakeNotion([page], script={("GET", "/pages/page-1/properties/ca%3A1"): [
        FakeResponse(200, {"results": full[:20], "has_more": True, "next_cursor": "c2"}),
        FakeResponse(200, {"results": full[20:], "has_more": False, "next_cursor": None}),
    ]})
    rows = fetch_rows(_client(session), SOURCE)
    assert rows[0]["current_answer"] == "".join(f"part{i} " for i in range(30))


def test_connection_errors_never_carry_the_exception_text() -> None:
    session = FakeNotion([], script={("GET", f"/data_sources/{SOURCE}"): [
        requests.ConnectionError(f"Bearer {TOKEN} refused")]})
    with pytest.raises(NotionError) as caught:
        fetch_rows(_client(session), SOURCE)
    assert str(caught.value) == "could not reach Notion (ConnectionError)"


# ---------- the service: build, write, status ----------

def test_sync_writes_only_verified_rows_atomically(tmp_path, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    pages = [_page(1), _page(2, "Unanswered"), _page(3, "Defer to Sales"), _page(4, "Changed"),
             _page(5, answer=f"Ask {CUSTOMER} via https://acme.slack.com/x")]
    service = _service(tmp_path, FakeNotion(pages))
    asyncio.run(_run(service))
    path = _faq_path(service)
    assert service.last_ok, service.last
    assert "synced 2 Verified rows" in service.last and "used from the next Start" in service.last
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    text = path.read_text()
    data = json.loads(text)
    assert data["row_count"] == 2 and data["synced_at"] == "2026-11-30T12:00:00Z"
    assert [r["question"] for r in data["rows"]] == ["Do widgets do 1?", "Do widgets do 5?"]
    assert data["rows"][0]["doc_hints"] == [DOC]
    assert "slack" not in text.lower() and "notion.so" not in text
    assert not [p for p in path.parent.iterdir() if p.name != "faq.json"]  # no raw/temp files
    assert read_faq(path).ok
    # redact_terms.txt applies like the script
    (path.parent / "redact_terms.txt").write_text(CUSTOMER + "\n")
    asyncio.run(_run(service))
    assert CUSTOMER not in path.read_text()


def test_same_rules_as_the_script(tmp_path) -> None:
    """The script and the app share one implementation."""
    for name in ("build_rows", "make_faq", "validate_faq", "write_atomic", "clean_text",
                 "doc_hints", "redact", "load_redact_terms", "ALLOWED_COLUMNS", "BuildError"):
        assert getattr(bp, name) is getattr(faq_build, name)
    assert faq_build.ALLOWED_COLUMNS == (
        "question", "current_answer", "sources", "answer_status", "topic", "segment",
        "last_verified", "time_sensitive")


def test_accounts_never_reach_files_logs_messages_or_errors(tmp_path, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    service = _service(tmp_path, FakeNotion([_page(1), _page(2)]))
    knowledge = KnowledgeService(tmp_path / "k", package=lambda: "kb", faq=service,
                                 pdf_loader=lambda: None)
    service.on_change = knowledge.changed

    async def test(server: EventServer) -> list[str]:
        seen: list[str] = []
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "faq_sync"}))
            while True:
                seen.append(await _recv(ws, 5))
                data = json.loads(seen[-1])
                if data.get("type") == "knowledge" and data["faq"].get("last"):
                    break
        # a failing sync: Notion's error message names the customer and the token
        service._session_factory = lambda: FakeNotion([], script={  # type: ignore[assignment]
            ("GET", f"/data_sources/{SOURCE}"): [_error(401, "unauthorized")]})
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "faq_sync"}))
            while True:
                seen.append(await _recv(ws, 5))
                data = json.loads(seen[-1])
                if data.get("type") == "knowledge" and not data["faq"]["last_ok"] \
                        and data["faq"].get("last"):
                    break
        return seen

    messages = _serve(knowledge, test)
    assert "Settings → Keys" in json.loads(messages[-1])["faq"]["last"]
    everything = "\n".join([*messages, caplog.text, _faq_path(service).read_text(),
                            json.dumps(service.snapshot()), service.last])
    assert CUSTOMER not in everything
    assert TOKEN not in everything
    assert "acct-1" not in everything


def _serve(knowledge: KnowledgeService, test):
    async def main() -> Any:
        server = EventServer(knowledge=knowledge)
        knowledge.on_change = server.broadcast_knowledge
        await server.start()
        try:
            return await test(server)
        finally:
            await server.close()

    return asyncio.run(main())


def test_failed_sync_keeps_the_last_good_file(tmp_path, monkeypatch) -> None:
    service = _service(tmp_path)
    asyncio.run(_run(service))
    path = _faq_path(service)
    before = path.read_text()
    # Notion error
    service._session_factory = lambda: FakeNotion([], script={  # type: ignore[assignment]
        ("GET", f"/data_sources/{SOURCE}"): [_error(403, "restricted_resource")]})
    asyncio.run(_run(service))
    assert not service.last_ok and "share the database" in service.last
    assert path.read_text() == before
    # nothing Verified: refused
    service._session_factory = lambda: FakeNotion([_page(1, "Unanswered")])  # type: ignore
    asyncio.run(_run(service))
    assert not service.last_ok and "no usable Verified rows" in service.last
    assert path.read_text() == before
    # the rename fails: no temp file left, old file kept
    service._session_factory = lambda: FakeNotion([_page(7)])  # type: ignore[assignment]

    def broken_replace(*a: Any, **k: Any) -> None:
        raise PermissionError("nope")

    monkeypatch.setattr(os, "replace", broken_replace)
    asyncio.run(_run(service))
    assert not service.last_ok and "PermissionError" in service.last
    assert path.read_text() == before
    assert sorted(p.name for p in path.parent.iterdir()) == ["faq.json"]


def test_token_is_scrubbed_even_from_our_own_errors(tmp_path, monkeypatch) -> None:
    service = _service(tmp_path)

    def leaky(*a: Any, **k: Any) -> Any:
        raise NotionError(f"bad {TOKEN}")

    monkeypatch.setattr(notion_faq, "fetch_rows", leaky)
    with pytest.raises(NotionError) as caught:
        service.run_sync()
    assert TOKEN not in str(caught.value) and "[redacted]" in str(caught.value)

    def crash(*a: Any, **k: Any) -> Any:
        raise KeyError(TOKEN)

    monkeypatch.setattr(notion_faq, "fetch_rows", crash)
    with pytest.raises(notion_faq.SyncError) as caught2:
        service.run_sync()
    assert str(caught2.value) == "FAQ sync failed (KeyError); kept the existing FAQ"
    assert caught2.value.__cause__ is None


def test_missing_token_disables_and_refuses_without_requests(tmp_path) -> None:
    session = FakeNotion([_page(1)])
    service = _service(tmp_path, session, token="")
    view = service.snapshot()
    assert view["available"] and view["token_set"] is False and view["disabled"] == NO_TOKEN

    async def main() -> None:
        assert service.sync() == NO_TOKEN  # refused on the loop, no task started
        assert service.task is None and service.running is False

    asyncio.run(main())
    with pytest.raises(notion_faq.SyncError, match="add a Notion token"):
        service.run_sync()  # the worker re-checks too
    assert session.calls == []
    assert not _faq_path(service).exists()


def test_package_without_notion_faq_has_no_button(tmp_path) -> None:
    service = _service(tmp_path, source="")
    view = service.snapshot()
    assert view["available"] is False and view["disabled"] == notion_faq.NO_NOTION_FAQ


def test_snapshot_shows_version_age_rows_and_stale_warning(tmp_path) -> None:
    service = _service(tmp_path)
    asyncio.run(_run(service))
    view = service.snapshot()
    assert view["version"].startswith("2026-11-30-") and view["row_count"] == 2
    assert view["synced_at"] == "2026-11-30 12:00 UTC" and view["age"] == "just now"
    assert view["stale"] is False and view["last_ok"] and view["last_at"]
    service._now = lambda: datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)
    view = service.snapshot()
    assert view["stale"] is True and "9 days old" in view["warning"]
    assert TOKEN not in json.dumps(view)


def test_one_sync_at_a_time(tmp_path) -> None:
    service = _service(tmp_path)

    async def main() -> None:
        assert service.sync() == ""
        assert service.sync() == "a FAQ sync is already running"
        assert service.snapshot()["running"] is True
        await service.task  # type: ignore[misc]
        assert service.running is False

    asyncio.run(main())
    # a thread still finishing (past its deadline) blocks a new one too
    service._thread_lock.acquire()
    try:
        with pytest.raises(notion_faq.SyncError, match="still finishing"):
            service.run_sync()
    finally:
        service._thread_lock.release()


def test_close_cancels_a_running_sync(tmp_path) -> None:
    service = _service(tmp_path)

    async def main() -> None:
        service.sync()
        await service.close()
        assert service.running is False

    asyncio.run(main())


# ---------- WebSocket ----------

def test_ws_faq_sync_needs_the_token_and_refusals_go_to_the_sender(tmp_path) -> None:
    started: list[int] = []

    class Busy:
        def snapshot(self) -> dict[str, Any]:
            return {"available": True}

        def sync(self) -> str:
            started.append(1)
            return "a FAQ sync is already running"

    knowledge = KnowledgeService(tmp_path / "k", package=lambda: "kb", faq=Busy(),
                                 pdf_loader=lambda: None)

    async def test(server: EventServer) -> str:
        for token, origin in (("wrong", "same"), (None, "http://evil.example")):
            with pytest.raises(InvalidStatus):
                async with _connect(server, token=token, origin=origin):
                    pass
        assert started == []
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "faq_sync"}))
            await _wait_for(lambda: started == [1])
            while True:
                data = json.loads(await _recv(ws, 3))
                if data.get("type") == "knowledge" and data.get("error"):
                    return data["error"]

    assert _serve(knowledge, test) == "a FAQ sync is already running"


def test_knowledge_service_without_faq_sync_refuses() -> None:
    service = KnowledgeService(Path("/nonexistent-k"), package=lambda: "kb")
    assert service.sync_faq() == "FAQ sync is not available here"


# ---------- package.toml [faq_sync] ----------

def test_committed_appeng_package_names_no_notion_id() -> None:
    """The internal Notion id is supplied locally, never committed."""
    text = (Path(__file__).resolve().parent.parent / "packages" / "appeng"
            / "package.toml").read_text(encoding="utf-8")
    assert not re.search(r"[0-9a-f]{8}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{12}",
                         text, re.IGNORECASE)
    package = load_package("appeng", default_packages_dir(), default_profiles_dir())
    assert package.notion_data_source == "" and package.faq_sync_file is not None
    sales = load_package("sales", default_packages_dir(), default_profiles_dir())
    assert sales.notion_data_source == "" and sales.faq_sync_file is None
    assert faq_sync_source(sales) == ("", "")


def _kb(tmp_path: Path, table: str = "[faq_sync]\nnotion_data_source = \"\"\n") -> Path:
    """A package folder `kb` with a [faq_sync] table (default: no committed id)."""
    folder = tmp_path / "packages" / "kb"
    (folder / "data").mkdir(parents=True)
    (folder / "package.toml").write_text(
        'name = "kb"\nversion = "1"\ndescription = "d"\naudience = "a"\nprofile = "appeng"\n'
        f'faq = "data/faq.json"\n\n{table}', encoding="utf-8")
    return folder


def _kb_package(folder: Path) -> Any:
    return load_package("kb", folder.parent, default_profiles_dir())


def _target(package: Any) -> SyncTarget:
    """What cli.UiCalls.faq_target builds for `package`."""
    source, missing = faq_sync_source(package)
    return SyncTarget(package.name, source, package.faq_path, missing)


def test_missing_id_gives_a_clear_hint_and_no_crash(tmp_path) -> None:
    folder = _kb(tmp_path)
    package = _kb_package(folder)
    source, missing = faq_sync_source(package)
    assert source == "" and "\n" not in missing
    assert missing.startswith("set the Notion FAQ id")
    assert "packages/kb/data/faq_sync.toml" in missing
    # the table without the key works the same
    assert faq_sync_source(_kb_package(_kb(tmp_path / "b", "[faq_sync]\n")))[1] == missing


def test_missing_id_disables_the_button_and_keeps_the_last_good_faq(tmp_path) -> None:
    folder = _kb(tmp_path)
    faq = folder / "data" / "faq.json"
    good = _service(tmp_path)
    asyncio.run(_run(good))
    faq.write_bytes(_faq_path(good).read_bytes())
    before = faq.read_text()
    session = FakeNotion([_page(9)])
    package = _kb_package(folder)
    service = FaqSyncService(
        target=lambda: _target(package),
        token=lambda: TOKEN, token_set=lambda: True,
        session_factory=lambda: session, now=lambda: NOW)
    view = service.snapshot()
    assert view["available"] is True and view["disabled"].startswith("set the Notion FAQ id")
    assert view["row_count"] == 2  # the last good file is still shown
    asyncio.run(_run(service))  # a press anyway: refused in the worker, no crash
    assert not service.last_ok and service.last.startswith("set the Notion FAQ id")
    assert session.calls == []
    assert faq.read_text() == before


def test_local_id_file_is_used_by_the_sync(tmp_path) -> None:
    folder = _kb(tmp_path)
    (folder / "data" / "faq_sync.toml").write_text(
        f'notion_data_source = "{SOURCE.replace("-", "").upper()}"\n', encoding="utf-8")
    package = _kb_package(folder)
    assert faq_sync_source(package) == (SOURCE.replace("-", ""), "")
    # the local file wins over a committed id
    other = "11111111-1111-4111-8111-111111111111"
    folder2 = _kb(tmp_path / "b", f'[faq_sync]\nnotion_data_source = "{other}"\n')
    assert faq_sync_source(_kb_package(folder2)) == (other, "")
    (folder2 / "data" / "faq_sync.toml").write_text(f'notion_data_source = "{SOURCE}"\n')
    assert faq_sync_source(_kb_package(folder2)) == (SOURCE, "")
    # an end-to-end sync reads that id
    (folder / "data" / "faq_sync.toml").write_text(f'notion_data_source = "{SOURCE}"\n')
    session = FakeNotion([_page(1), _page(2)])
    service = FaqSyncService(
        target=lambda: _target(package),
        token=lambda: TOKEN, token_set=lambda: True,
        session_factory=lambda: session, now=lambda: NOW)
    asyncio.run(_run(service))
    assert service.last_ok, service.last
    assert {c["path"] for c in session.calls} == {f"/data_sources/{SOURCE}",
                                                  f"/data_sources/{SOURCE}/query"}
    assert read_faq(folder / "data" / "faq.json").row_count == 2


def test_local_id_file_may_use_the_faq_sync_table_copied_from_package_toml(tmp_path) -> None:
    folder = _kb(tmp_path)
    local = folder / "data" / "faq_sync.toml"
    local.write_text(f'[faq_sync]\nnotion_data_source = "{SOURCE}"\n', encoding="utf-8")
    assert faq_sync_source(_kb_package(folder)) == (SOURCE, "")
    local.write_text('[faq_sync]\nnotion_data_source = "not-an-id"\n', encoding="utf-8")
    assert "must be a Notion id" in faq_sync_source(_kb_package(folder))[1]
    # a table plus a top-level key, or another key in the table: unknown, names not echoed
    for content in (f'notion_data_source = "{SOURCE}"\n[faq_sync]\nnotion_data_source = ""\n',
                    f'[faq_sync]\nnotion_data_source = "{SOURCE}"\nsecretkey = 1\n',
                    '[other]\nnotion_data_source = ""\n'):
        local.write_text(content, encoding="utf-8")
        source, missing = faq_sync_source(_kb_package(folder))
        assert source == "" and "unknown key" in missing
        assert "secretkey" not in missing and "other" not in missing.split("(")[0]


def test_malformed_local_file_blocks_sync_even_with_a_committed_id(tmp_path) -> None:
    """Fail closed (deliberate): a broken local file never silently falls back to the id in
    package.toml, so the user learns their local id isn't being used."""
    other = "11111111-1111-4111-8111-111111111111"
    folder = _kb(tmp_path, f'[faq_sync]\nnotion_data_source = "{other}"\n')
    (folder / "data" / "faq_sync.toml").write_text("notion_data_source = [", encoding="utf-8")
    package = _kb_package(folder)
    assert package.notion_data_source == other
    session = FakeNotion([_page(1)])
    service = FaqSyncService(target=lambda: _target(package), token=lambda: TOKEN,
                             token_set=lambda: True, session_factory=lambda: session,
                             now=lambda: NOW)
    assert "not valid TOML" in service.snapshot()["disabled"]
    asyncio.run(_run(service))
    assert not service.last_ok and "not valid TOML" in service.last
    assert session.calls == [] and not (folder / "data" / "faq.json").exists()


@pytest.mark.parametrize("content, match", [
    ('notion_data_source = "not-an-id"\n', "must be a Notion id"),
    ('notion_data_source = 5\n', "must be a Notion id"),
    ('other = "x"\n', "unknown key"),
    ("notion_data_source = [", "not valid TOML"),
])
def test_bad_local_id_file_is_a_one_line_message_without_its_content(
        tmp_path, content, match) -> None:
    folder = _kb(tmp_path)
    (folder / "data" / "faq_sync.toml").write_text(content, encoding="utf-8")
    source, missing = faq_sync_source(_kb_package(folder))
    assert source == "" and match in missing and "\n" not in missing
    assert "packages/kb/data/faq_sync.toml" in missing and "not-an-id" not in missing


def test_cli_faq_target_uses_the_local_id(fakes, tmp_path, monkeypatch) -> None:  # noqa: F811
    folder = _kb(tmp_path)
    monkeypatch.setattr(cli, "default_packages_dir", lambda: folder.parent)
    calls, _ = _ui_calls(fakes, keystore=FakeKeychain())
    calls.base.package = "kb"
    target = calls.faq_target()
    assert target.data_source == "" and target.missing.startswith("set the Notion FAQ id")
    (folder / "data" / "faq_sync.toml").write_text(f'notion_data_source = "{SOURCE}"\n')
    target = calls.faq_target()
    assert target == SyncTarget("kb", SOURCE, folder.resolve() / "data" / "faq.json")


@pytest.mark.parametrize("faq_sync, faq, match", [
    ({"notion_data_source": "not-an-id"}, "data/faq.json", "Notion id"),
    ({"notion_data_source": 5}, "data/faq.json", "Notion id"),
    ({"notion_data_source": SOURCE, "extra": 1}, "data/faq.json", "unknown key"),
    ("x", "data/faq.json", "must be a table"),
    ({"notion_data_source": SOURCE}, None, "needs a `faq` file"),
])
def test_bad_faq_sync_tables_are_refused(tmp_path, faq_sync, faq, match) -> None:
    data: dict[str, Any] = {"name": "kb", "version": "1", "description": "d", "audience": "a",
                            "profile": "appeng", "faq_sync": faq_sync}
    if faq is not None:
        data["faq"] = faq
    with pytest.raises(PackageError, match=match):
        parse_package("kb", tmp_path / "kb", data, default_profiles_dir())


def test_dashless_ids_are_accepted(tmp_path) -> None:
    data = {"name": "kb", "version": "1", "description": "d", "audience": "a",
            "profile": "appeng", "faq": "data/faq.json",
            "faq_sync": {"notion_data_source": SOURCE.replace("-", "").upper()}}
    package = parse_package("kb", tmp_path / "kb", data, default_profiles_dir())
    assert package.notion_data_source == SOURCE.replace("-", "")


# ---------- cli wiring ----------

def test_cli_reads_the_token_env_first_then_keychain(fakes, monkeypatch) -> None:  # noqa: F811
    monkeypatch.delenv("NOTION_TOKEN", raising=False)
    calls, _ = _ui_calls(fakes, keystore=FakeKeychain({"NOTION_TOKEN": "kc-token"}))
    assert calls.notion_token() == "kc-token"
    assert calls.notion_token_set() is True
    monkeypatch.setenv("NOTION_TOKEN", "env-token")
    assert calls.notion_token() == "env-token"
    empty, _ = _ui_calls(fakes, keystore=FakeKeychain())
    monkeypatch.delenv("NOTION_TOKEN")
    empty.keys_service = type(empty.keys_service)(empty.keystore, {})
    assert empty.notion_token() == "" and empty.notion_token_set() is False
    target = calls.faq_target()
    assert isinstance(target, SyncTarget)
    assert calls.knowledge_service._faq is calls.faq_sync
