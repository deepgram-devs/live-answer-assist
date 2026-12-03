"""T66b: FAQ sync hardening.

Cancel flag (an abandoned sync never writes faq.json after "kept"), type-strict columns and
mentions (privacy), the property-item path, token whitespace / header errors, the early no-token
refusal and faq.error rendering. No network; every row is an invented fixture.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import requests

from live_answer_assist import notion_faq
from live_answer_assist.notion_faq import (
    BAD_TOKEN,
    NO_TOKEN,
    FaqSyncService,
    NotionError,
    SyncCancel,
    fetch_rows,
)
from tests.test_faq_sync_t66 import (
    CUSTOMER,
    SCHEMA,
    SOURCE,
    TOKEN,
    FakeNotion,
    FakeResponse,
    _client,
    _faq_path,
    _page,
    _rt,
    _run,
    _service,
)
from tests.test_web_display import _wait_for

PERSON = "Wanda Personname"
APP_JS = (Path(__file__).resolve().parent.parent / "live_answer_assist" / "display" / "web"
          / "static" / "app.js")


def _everything(service: FaqSyncService, *extra: str) -> str:
    path = _faq_path(service)
    text = path.read_text() if path.exists() else ""
    return "\n".join([text, json.dumps(service.snapshot()), service.last, *extra])


def _schema(**types: tuple[str, str]) -> dict[str, Any]:
    """SCHEMA with some properties replaced: name -> (id, type)."""
    schema = json.loads(json.dumps(SCHEMA))
    for name, (prop_id, kind) in types.items():
        schema["properties"][name.replace("_", " ")] = {"id": prop_id, "type": kind}
    return schema


def _formula(text: str) -> dict[str, Any]:
    return {"type": "formula", "formula": {"type": "string", "string": text}}


# ---------- 1. cancel flag ----------

def _blocking_fetch(monkeypatch, entered: threading.Event, release: threading.Event) -> None:
    real = notion_faq.fetch_rows

    def fetch(client: Any, source: str) -> list[dict[str, Any]]:
        rows = real(client, source)
        entered.set()
        release.wait(10)
        return rows

    monkeypatch.setattr(notion_faq, "fetch_rows", fetch)


def _wait_unlocked(service: FaqSyncService) -> None:
    deadline = time.monotonic() + 5
    while service._thread_lock.locked() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not service._thread_lock.locked()


def test_close_mid_sync_then_the_abandoned_thread_never_writes(tmp_path, monkeypatch) -> None:
    service = _service(tmp_path, FakeNotion([_page(1)]))
    asyncio.run(_run(service))
    path = _faq_path(service)
    before = path.read_bytes()
    service._session_factory = lambda: FakeNotion([_page(7), _page(8)])  # type: ignore
    entered, release = threading.Event(), threading.Event()
    _blocking_fetch(monkeypatch, entered, release)

    async def main() -> None:
        assert service.sync() == ""
        await _wait_for(entered.is_set, 3)
        await service.close()
        assert service.last == notion_faq.STOPPED and not service.last_ok

    asyncio.run(main())
    release.set()  # the abandoned worker finishes its fetch now
    _wait_unlocked(service)
    assert path.read_bytes() == before  # still the OLD file, not just a loadable one
    assert sorted(p.name for p in path.parent.iterdir()) == ["faq.json"]


def test_deadline_then_the_abandoned_thread_never_writes(tmp_path, monkeypatch) -> None:
    service = _service(tmp_path, FakeNotion([_page(1)]))
    asyncio.run(_run(service))
    path = _faq_path(service)
    before = path.read_bytes()
    service._session_factory = lambda: FakeNotion([_page(7)])  # type: ignore
    service.deadline_s = -29.9  # the loop waits deadline_s + 30 = 0.1 s
    entered, release = threading.Event(), threading.Event()
    real = notion_faq.fetch_rows

    def fetch(client: Any, source: str) -> list[dict[str, Any]]:
        entered.set()
        release.wait(10)
        client._deadline = float("inf")  # the client's own deadline isn't under test here
        return real(client, source)

    monkeypatch.setattr(notion_faq, "fetch_rows", fetch)
    asyncio.run(_run(service))
    assert entered.is_set() and not service.last_ok
    assert service.last == "the Notion sync took too long; kept the existing FAQ"
    release.set()
    _wait_unlocked(service)
    assert path.read_bytes() == before


def test_status_is_truthful_when_the_write_had_begun(tmp_path, monkeypatch) -> None:
    service = _service(tmp_path)
    entered, release = threading.Event(), threading.Event()
    real = notion_faq.build_and_write

    def slow_write(*args: Any) -> str:
        entered.set()
        release.wait(10)
        return real(*args)

    monkeypatch.setattr(notion_faq, "build_and_write", slow_write)

    async def main() -> None:
        assert service.sync() == ""
        await _wait_for(entered.is_set, 3)
        await service.close()
        assert "may hold the new FAQ" in service.last and "kept" not in service.last

    asyncio.run(main())
    release.set()
    _wait_unlocked(service)
    assert notion_faq.read_faq(_faq_path(service)).ok


def test_sync_cancel_states() -> None:
    cancel = SyncCancel()
    assert cancel.cancel() and cancel.cancelled and not cancel.begin_write()
    writing = SyncCancel()
    assert writing.begin_write() and not writing.cancel() and not writing.cancelled
    assert writing.begin_write()


def test_run_sync_with_a_cancelled_flag_makes_no_request(tmp_path) -> None:
    session = FakeNotion([_page(1)])
    service = _service(tmp_path, session)
    cancel = SyncCancel()
    cancel.cancel()
    with pytest.raises(notion_faq.SyncError, match="stopped"):
        service.run_sync(cancel)
    assert session.calls == [] and not _faq_path(service).exists()


# ---------- 2. type-strict columns and mentions ----------

def test_schema_columns_of_another_type_are_not_requested_or_read(tmp_path, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    schema = _schema(Topic=("tp", "formula"), Segment=("sg", "rollup"),
                     Last_verified=("lv", "formula"), Sources=("src", "people"))
    schema["properties"]["Time-sensitive"] = {"id": "ts", "type": "relation"}
    pages = []
    for n in (1, 2):
        page = _page(n)
        props = page["properties"]
        props["Topic"] = {"id": "tp", **_formula(CUSTOMER)}
        props["Segment"] = {"id": "sg", "type": "rollup", "rollup": {
            "type": "array", "array": [{"type": "title", "title": _rt(CUSTOMER)}]}}
        props["Last verified"] = {"id": "lv", "type": "formula", "formula": {
            "type": "date", "date": {"start": "2026-11-01"}}}
        props["Sources"] = {"id": "src", "type": "people", "people": [{"name": PERSON}]}
        props["Time-sensitive"] = {"id": "ts", "type": "relation", "relation": [{"id": "a"}]}
        pages.append(page)
    session = FakeNotion(pages, script={
        ("GET", f"/data_sources/{SOURCE}"): [FakeResponse(200, schema)]})
    service = _service(tmp_path, session)
    asyncio.run(_run(service))
    assert service.last_ok, service.last
    query = [c for c in session.calls if c["method"] == "POST"][0]
    assert query["params"] == {"filter_properties": ["title", "ca:1", "st"]}
    row = json.loads(_faq_path(service).read_text())["rows"][0]
    assert row["topic"] == "" and row["segment"] == "" and row["last_verified"] == ""
    assert row["time_sensitive"] is False and row["doc_hints"] == []
    assert "type formula; treated as missing" in caplog.text
    for secret in (CUSTOMER, PERSON):
        assert secret not in _everything(service, caplog.text)


def test_page_property_of_another_type_than_the_schema_is_missing(tmp_path, caplog) -> None:
    """The schema says rich_text, but a page sends a formula: that column is missing."""
    caplog.set_level(logging.DEBUG)
    good = _page(1)
    good["properties"]["Topic"] = {"id": "tp", **_formula(CUSTOMER)}
    good["properties"]["Sources"] = {"id": "src", **_formula(CUSTOMER)}
    bad_answer = _page(2)
    bad_answer["properties"]["Current answer"] = {"id": "ca%3A1", **_formula(CUSTOMER)}
    bad_question = _page(3)
    bad_question["properties"]["Question"] = {"id": "title", **_formula(CUSTOMER)}
    session = FakeNotion([good, bad_answer, bad_question])
    rows = fetch_rows(_client(session), SOURCE)
    assert "topic" not in rows[0] and "sources" not in rows[0]
    assert "current_answer" not in rows[1] and "question" not in rows[2]
    service = _service(tmp_path, FakeNotion([good, bad_answer, bad_question]))
    asyncio.run(_run(service))
    assert service.last_ok, service.last
    data = json.loads(_faq_path(service).read_text())
    assert data["row_count"] == 1  # rows without Question / Current answer are skipped
    assert CUSTOMER not in _everything(service, caplog.text)


def test_required_column_of_another_type_reads_no_rows(tmp_path) -> None:
    schema = _schema(Question=("title", "formula"))
    session = FakeNotion([_page(1)], script={
        ("GET", f"/data_sources/{SOURCE}"): [FakeResponse(200, schema)]})
    service = _service(tmp_path, session)
    asyncio.run(_run(service))
    assert not service.last_ok and "no usable Verified rows" in service.last
    assert not [c for c in session.calls if c["method"] == "POST"]  # never queried


def test_accepted_alternative_types() -> None:
    schema = _schema(Sources=("src", "url"), Answer_status=("st", "select"),
                     Topic=("tp", "multi_select"), Segment=("sg", "select"))
    schema["properties"]["Time-sensitive"] = {"id": "ts", "type": "select"}
    page = _page(1)
    props = page["properties"]
    props["Sources"] = {"id": "src", "type": "url", "url": "https://developers.deepgram.com/x"}
    props["Answer status"] = {"id": "st", "type": "select", "select": {"name": "Verified"}}
    props["Topic"] = {"id": "tp", "type": "multi_select", "multi_select": [{"name": "A"}]}
    props["Segment"] = {"id": "sg", "type": "select", "select": {"name": "Ent"}}
    props["Time-sensitive"] = {"id": "ts", "type": "select", "select": {"name": "Yes"}}
    session = FakeNotion([page], script={
        ("GET", f"/data_sources/{SOURCE}"): [FakeResponse(200, schema)]})
    row = fetch_rows(_client(session), SOURCE)[0]
    assert row["sources"] == "https://developers.deepgram.com/x"
    assert row["answer_status"] == "Verified" and row["topic"] == "A"
    assert row["segment"] == "Ent" and row["time_sensitive"] == "Yes"


def _mention(kind: str, plain: str, href: str | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {"type": kind}
    if kind == "date":
        body["date"] = {"start": plain}
    else:
        body[kind] = {"id": "x"}
    return {"type": "mention", "mention": body, "plain_text": plain, "href": href}


def test_only_date_mentions_contribute_text(tmp_path, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    page = _page(1)
    page["properties"]["Current answer"]["rich_text"] = [
        *_rt("Asked by "), _mention("user", f"@{PERSON}"), *_rt(" for "),
        _mention("page", CUSTOMER, f"https://www.notion.so/{CUSTOMER.replace(' ', '-')}"),
        _mention("database", f"{CUSTOMER} accounts"),
        _mention("link_mention", CUSTOMER, "https://globex.example.com"),
        *_rt(" since "), _mention("date", "2026-11-20"),
        {"type": "unknown_future_kind", "plain_text": CUSTOMER},
    ]
    page["properties"]["Sources"]["rich_text"] = (
        _rt("see ") + [_mention("page", CUSTOMER, "https://www.notion.so/globex-secret")])
    rows = fetch_rows(_client(FakeNotion([page])), SOURCE)
    assert rows[0]["current_answer"] == (
        "Asked by [mention] for [mention][mention][mention] since 2026-11-20")
    assert rows[0]["sources"] == "see [mention]"  # no href from a mention
    service = _service(tmp_path, FakeNotion([page]))
    asyncio.run(_run(service))
    assert service.last_ok, service.last
    everything = _everything(service, caplog.text)
    for secret in (CUSTOMER, PERSON, "globex"):
        assert secret not in everything


def test_mentions_in_long_text_fetched_in_full_are_masked() -> None:
    page = _page(1)
    page["properties"]["Current answer"]["rich_text"] = _rt("x") * notion_faq.MAX_TEXT_ITEMS
    items = [{"object": "property_item", "type": "rich_text", "rich_text": item}
             for item in [*_rt("hi "), _mention("user", PERSON), _mention("date", "2026-01-02")]]
    session = FakeNotion([page], script={("GET", "/pages/page-1/properties/ca%3A1"): [
        FakeResponse(200, {"results": items, "has_more": False, "next_cursor": None})]})
    assert fetch_rows(_client(session), SOURCE)[0]["current_answer"] == "hi [mention]2026-01-02"


# ---------- 3. property-item path ----------

@pytest.mark.parametrize("prop_id, path_id", [
    ("a%3Fb", "a%3Fb"), ("a%2Fb", "a%2Fb"), ("a%23b", "a%23b"), ("a?b", "a%3Fb"),
    ("a/b", "a%2Fb"), ("a#b", "a%23b"), ("%3D%3B", "%3D%3B"), ("plain", "plain"),
])
def test_property_item_path_re_encodes_the_id(prop_id: str, path_id: str) -> None:
    schema = json.loads(json.dumps(SCHEMA))
    schema["properties"]["Current answer"]["id"] = prop_id
    page = _page(1)
    page["properties"]["Current answer"]["id"] = prop_id
    page["properties"]["Current answer"]["rich_text"] = _rt("x") * notion_faq.MAX_TEXT_ITEMS
    full = [{"object": "property_item", "type": "rich_text", "rich_text": _rt("whole")[0]}]
    session = FakeNotion([page], script={
        ("GET", f"/data_sources/{SOURCE}"): [FakeResponse(200, schema)],
        ("GET", f"/pages/page-1/properties/{path_id}"): [
            FakeResponse(200, {"results": full, "has_more": False})]})
    assert fetch_rows(_client(session), SOURCE)[0]["current_answer"] == "whole"


# ---------- 4. token ----------

def test_token_with_surrounding_whitespace_is_stripped(tmp_path) -> None:
    session = FakeNotion([_page(1)])
    service = _service(tmp_path, session, token=f"  {TOKEN}\n")
    asyncio.run(_run(service))
    assert service.last_ok, service.last
    assert {c["headers"]["Authorization"] for c in session.calls} == {f"Bearer {TOKEN}"}


@pytest.mark.parametrize("token", [f"{TOKEN[:8]}\n{TOKEN[8:]}", f"{TOKEN[:8]} {TOKEN[8:]}",
                                   f"{TOKEN}é"])
def test_token_that_cannot_be_a_header_is_refused_before_any_request(tmp_path,
                                                                     token: str) -> None:
    session = FakeNotion([_page(1)])
    service = _service(tmp_path, session, token=token)
    asyncio.run(_run(service))
    assert not service.last_ok and service.last == BAD_TOKEN
    assert "check the Notion token in Settings → Keys" in service.last
    assert session.calls == []
    assert TOKEN[8:] not in _everything(service)


@pytest.mark.parametrize("error", [
    requests.exceptions.InvalidHeader(f"Invalid leading whitespace in header value {TOKEN}"),
    UnicodeEncodeError("latin-1", TOKEN, 0, 1, "ordinal not in range"),
])
def test_header_errors_map_to_check_the_token(error: Exception) -> None:
    session = FakeNotion([], script={("GET", f"/data_sources/{SOURCE}"): [error]})
    with pytest.raises(NotionError) as caught:
        fetch_rows(_client(session), SOURCE)
    assert str(caught.value) == BAD_TOKEN
    assert TOKEN not in str(caught.value) and caught.value.__cause__ is None


# ---------- 5. early refusal on the loop ----------

def test_sync_refuses_on_the_loop_without_a_token_and_rechecks(tmp_path) -> None:
    has = {"token": False}
    session = FakeNotion([_page(1)])
    service = _service(tmp_path, session)
    service._token_set = lambda: has["token"]  # type: ignore[method-assign]
    changes: list[int] = []
    service.on_change = lambda: changes.append(1)
    service.snapshot()

    async def main() -> None:
        assert service.sync() == NO_TOKEN
        assert service.task is None and not service.running and changes == [1]
        has["token"] = True  # a key added in Settings; the page's refresh re-checks
        service.snapshot()
        assert service.sync() == ""
        await service.task  # type: ignore[misc]

    asyncio.run(main())
    assert service.last_ok, service.last


# ---------- 6. app.js ----------

def test_page_renders_faq_error_through_defang() -> None:
    js = APP_JS.read_text(encoding="utf-8")
    assert 'el("p", "home-error", defangText(faq.error))' in js
    assert 'el("p", "home-error", faq.error)' not in js


# ---------- 7. fallback log line ----------

def test_filter_properties_fallback_log_names_any_validation_error(caplog) -> None:
    caplog.set_level(logging.WARNING)
    session = FakeNotion([_page(1)], script={("POST", f"/data_sources/{SOURCE}/query"): [
        FakeResponse(400, {"object": "error", "code": "validation_error"})]})
    assert len(fetch_rows(_client(session), SOURCE)) == 1
    assert "validation_error" in caplog.text and "dropped locally" in caplog.text
