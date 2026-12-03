"""T66b tester probes: customer names under allowed column names of other types (filter and
fallback paths), every non-date mention kind, equations, internal hrefs, people results in the
property-item endpoint, cancel at each point of the sync, and token edge cases.

No network; every row is an invented fixture.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from typing import Any

import pytest

from live_answer_assist import notion_faq
from live_answer_assist.knowledge_overlay import KnowledgeService
from live_answer_assist.notion_faq import (
    BAD_TOKEN,
    NO_TOKEN,
    FaqSyncService,
    SyncCancel,
    fetch_rows,
)
from live_answer_assist.display.web.server import EventServer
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
    _serve,
    _service,
)
from tests.test_faq_sync_t66b import _mention, _wait_unlocked
from tests.test_web_display import _connect, _recv, _wait_for

PERSON = "Wanda Personname"
FILE_NAME = "globex_contract.pdf"
SECRETS = (CUSTOMER, PERSON, FILE_NAME, "globex", "notion.so", "slack.com", "acct-1")


def _everything(service: FaqSyncService, *extra: str) -> str:
    path = _faq_path(service)
    text = path.read_text() if path.exists() else ""
    return "\n".join([text, json.dumps(service.snapshot()), service.last, *extra])


def _hostile_schema() -> dict[str, Any]:
    schema = json.loads(json.dumps(SCHEMA))
    props = schema["properties"]
    props["Topic"] = {"id": "tp", "type": "formula"}
    props["Segment"] = {"id": "sg", "type": "rollup"}
    props["Sources"] = {"id": "src", "type": "files"}
    props["Last verified"] = {"id": "lv", "type": "people"}
    props["Time-sensitive"] = {"id": "ts", "type": "relation"}
    return schema


def _hostile_page(n: int) -> dict[str, Any]:
    page = _page(n)
    props = page["properties"]
    props["Topic"] = {"id": "tp", "type": "formula",
                      "formula": {"type": "string", "string": CUSTOMER}}
    props["Segment"] = {"id": "sg", "type": "rollup", "rollup": {
        "type": "array", "array": [{"type": "title", "title": _rt(CUSTOMER)}]}}
    props["Sources"] = {"id": "src", "type": "files", "files": [
        {"name": FILE_NAME, "type": "external", "external": {"url": "https://globex.example/x"}}]}
    props["Last verified"] = {"id": "lv", "type": "people", "people": [
        {"object": "user", "type": "person", "name": PERSON,
         "person": {"email": "wanda@globex.example"}}]}
    props["Time-sensitive"] = {"id": "ts", "type": "relation", "relation": [{"id": "acct-1"}]}
    rt = page["properties"]["Current answer"]["rich_text"]
    rt.extend([_mention("user", f"@{PERSON}"),
               _mention("page", CUSTOMER, "https://www.notion.so/globex-1"),
               _mention("database", CUSTOMER, "https://www.notion.so/db"),
               _mention("link_preview", CUSTOMER, "https://acme.slack.com/archives/C1/p1"),
               _mention("link_mention", CUSTOMER, "https://globex.example.com"),
               _mention("template_mention", CUSTOMER),
               _mention("custom_emoji", CUSTOMER),
               {"type": "text", "plain_text": " ok", "href": "https://www.notion.so/hidden"}])
    page["properties"]["Question"]["title"].append(
        {"type": "text", "plain_text": "", "href": "https://acme.slack.com/x"})
    return page


@pytest.mark.parametrize("fallback", [False, True])
def test_hostile_types_and_mentions_never_reach_any_output(tmp_path, caplog,
                                                           fallback: bool) -> None:
    """Customer names behind formula/rollup/files/people/relation under allowed names and in
    every non-date mention kind: not in faq.json, logs, snapshot, status or WS messages, on
    both the filter_properties path and the validation_error fallback (all properties)."""
    caplog.set_level(logging.DEBUG)
    script: dict[tuple[str, str], list[Any]] = {
        ("GET", f"/data_sources/{SOURCE}"): [FakeResponse(200, _hostile_schema())]}
    if fallback:
        script[("POST", f"/data_sources/{SOURCE}/query")] = [
            FakeResponse(400, {"object": "error", "code": "validation_error",
                               "message": f"{CUSTOMER} bad"})]
    session = FakeNotion([_hostile_page(1), _hostile_page(2)], script=script)
    service = _service(tmp_path, session)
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
        return seen

    messages = _serve(knowledge, test)
    assert service.last_ok, service.last
    queries = [c for c in session.calls if c["method"] == "POST"]
    if fallback:
        assert queries[-1]["params"] is None
    else:
        assert queries[0]["params"] == {"filter_properties": ["title", "ca:1", "st"]}
    data = json.loads(_faq_path(service).read_text())
    assert data["row_count"] == 2
    assert data["rows"][0]["current_answer"].count("[mention]") == 7
    everything = _everything(service, caplog.text, *messages)
    for secret in SECRETS:
        assert secret.lower() not in everything.lower(), secret


def test_equation_items_keep_their_expression_and_no_href() -> None:
    page = _page(1)
    page["properties"]["Current answer"]["rich_text"] = [
        *_rt("WER is "),
        {"type": "equation", "equation": {"expression": "E/N"}, "plain_text": "E/N",
         "href": "https://www.notion.so/eq"}]
    page["properties"]["Sources"]["rich_text"] = [
        {"type": "equation", "equation": {"expression": "x"}, "plain_text": "x",
         "href": "https://www.notion.so/eq"}]
    row = fetch_rows(_client(FakeNotion([page])), SOURCE)[0]
    assert row["current_answer"] == "WER is E/N"
    assert row["sources"] == "x"  # equation hrefs are never appended


def test_internal_hrefs_in_sources_text_are_neutralized_in_faq_json(tmp_path) -> None:
    page = _page(1)
    page["properties"]["Sources"]["rich_text"] = (
        _rt("thread", "https://acme.slack.com/archives/C9/p9")
        + _rt(" page", "https://www.notion.so/Globex-abc123")
        + _rt(" call", "https://app.avoma.com/meetings/1"))
    service = _service(tmp_path, FakeNotion([page]))
    asyncio.run(_run(service))
    assert service.last_ok, service.last
    text = _faq_path(service).read_text().lower()
    for host in ("slack.com", "notion.so", "avoma.com", "globex"):
        assert host not in text, host


def test_full_text_ignores_people_and_relation_property_items() -> None:
    """The property-item endpoint returning another type (column changed mid-sync)."""
    page = _page(1)
    page["properties"]["Current answer"]["rich_text"] = _rt("x") * notion_faq.MAX_TEXT_ITEMS
    items = [
        {"object": "property_item", "type": "rich_text", "rich_text": _rt("kept ")[0]},
        {"object": "property_item", "type": "people",
         "people": {"object": "user", "type": "person", "name": PERSON}},
        {"object": "property_item", "type": "relation", "relation": {"id": "acct-1"}},
        {"object": "property_item", "type": "title", "title": _mention("page", CUSTOMER)},
    ]
    session = FakeNotion([page], script={("GET", "/pages/page-1/properties/ca%3A1"): [
        FakeResponse(200, {"results": items, "has_more": False})]})
    answer = fetch_rows(_client(session), SOURCE)[0]["current_answer"]
    assert answer == "kept [mention]"
    assert PERSON not in answer and CUSTOMER not in answer


# ---------- cancel at every point ----------

class _GatedNotion(FakeNotion):
    """Blocks the Nth query POST until released."""

    def __init__(self, pages: list[dict[str, Any]], block_on: int) -> None:
        super().__init__(pages, page_size=1)
        self.block_on = block_on
        self.entered = threading.Event()
        self.release = threading.Event()
        self.posts = 0

    def request(self, method: str, url: str, **kw: Any) -> Any:
        if method == "POST":
            self.posts += 1
            if self.posts == self.block_on:
                self.entered.set()
                self.release.wait(10)
        return super().request(method, url, **kw)


def _seed(tmp_path) -> tuple[FaqSyncService, bytes]:
    service = _service(tmp_path, FakeNotion([_page(1)]))
    asyncio.run(_run(service))
    return service, _faq_path(service).read_bytes()


def test_cancel_mid_pagination_never_writes(tmp_path) -> None:
    service, before = _seed(tmp_path)
    gated = _GatedNotion([_page(5), _page(6), _page(7)], block_on=2)
    service._session_factory = lambda: gated  # type: ignore[assignment]

    async def main() -> None:
        assert service.sync() == ""
        await _wait_for(gated.entered.is_set, 3)
        await service.close()
        assert service.last == notion_faq.STOPPED and not service.last_ok

    asyncio.run(main())
    gated.release.set()
    _wait_unlocked(service)
    assert gated.posts == 3  # the worker finished paging (abandoned, not killed) ...
    path = _faq_path(service)
    assert path.read_bytes() == before  # ... but never wrote
    assert sorted(p.name for p in path.parent.iterdir()) == ["faq.json"]


def test_cancel_before_the_session_is_created(tmp_path, monkeypatch) -> None:
    service, before = _seed(tmp_path)
    made: list[int] = []
    entered, release = threading.Event(), threading.Event()

    def slow_target() -> Any:
        entered.set()
        release.wait(10)
        return notion_faq.SyncTarget("kb", SOURCE, _faq_path(service))

    original_target = service._target
    service._target = slow_target  # type: ignore[assignment]
    service._session_factory = lambda: made.append(1) or FakeNotion([_page(9)])  # type: ignore

    async def main() -> None:
        assert service.sync() == ""
        await _wait_for(entered.is_set, 3)
        await service.close()
        assert service.last == notion_faq.STOPPED

    asyncio.run(main())
    release.set()
    _wait_unlocked(service)
    service._target = original_target  # type: ignore[assignment]
    assert made == []  # no session, no request after the cancel
    assert _faq_path(service).read_bytes() == before


def test_cancel_right_before_write_never_writes(tmp_path, monkeypatch) -> None:
    """Cancelled between the fetch finishing and begin_write()."""
    service, before = _seed(tmp_path)
    service._session_factory = lambda: FakeNotion([_page(4)])  # type: ignore[assignment]
    entered, release = threading.Event(), threading.Event()
    real_begin = SyncCancel.begin_write

    def gated_begin(self: SyncCancel) -> bool:
        entered.set()
        release.wait(10)
        return real_begin(self)

    monkeypatch.setattr(SyncCancel, "begin_write", gated_begin)

    async def main() -> None:
        assert service.sync() == ""
        await _wait_for(entered.is_set, 3)
        await service.close()
        assert service.last == notion_faq.STOPPED

    asyncio.run(main())
    release.set()
    _wait_unlocked(service)
    assert _faq_path(service).read_bytes() == before


def test_sync_cancel_is_race_free_under_threads() -> None:
    for _ in range(200):
        cancel = SyncCancel()
        results: dict[str, bool] = {}
        barrier = threading.Barrier(2)

        def a() -> None:
            barrier.wait()
            results["cancel"] = cancel.cancel()

        def b() -> None:
            barrier.wait()
            results["write"] = cancel.begin_write()

        threads = [threading.Thread(target=a), threading.Thread(target=b)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert results["cancel"] != results["write"]  # exactly one side wins


# ---------- token edge cases ----------

@pytest.mark.parametrize("token, expected", [
    ("   \n\t", NO_TOKEN), ("", NO_TOKEN), (None, NO_TOKEN),
    (f"{TOKEN}\t\t", None), (f"\r\n{TOKEN}", None),
    (f"{TOKEN[:6]}\t{TOKEN[6:]}", BAD_TOKEN), (f"{TOKEN[:6]}\x00{TOKEN[6:]}", BAD_TOKEN),
    (f"{TOKEN[:6]}\u200b{TOKEN[6:]}", BAD_TOKEN),
    (f"{TOKEN}\u00a0", None),  # unicode whitespace: stripped like ASCII whitespace
])
def test_token_edge_cases(tmp_path, token: Any, expected: str | None) -> None:
    session = FakeNotion([_page(1)])
    service = _service(tmp_path, session)
    service._token = lambda: token  # type: ignore[assignment]
    service._token_set = lambda: True  # type: ignore[assignment]
    asyncio.run(_run(service))
    if expected is None:
        assert service.last_ok, service.last
        assert {c["headers"]["Authorization"] for c in session.calls} == {f"Bearer {TOKEN}"}
    else:
        assert not service.last_ok and service.last == expected
        assert session.calls == []
        assert TOKEN[6:] not in _everything(service)


def test_token_reader_crash_is_safe(tmp_path, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    service = _service(tmp_path)

    def boom() -> str:
        raise RuntimeError(f"keychain said {TOKEN}")

    service._token = boom  # type: ignore[assignment]
    asyncio.run(_run(service))
    assert not service.last_ok and "RuntimeError" in service.last
    assert TOKEN not in _everything(service, caplog.text)


def test_early_refusal_without_snapshot_falls_through_to_worker(tmp_path) -> None:
    """No snapshot yet (unknown token state): the worker still refuses, no request."""
    session = FakeNotion([_page(1)])
    service = _service(tmp_path, session, token="")
    asyncio.run(_run(service))
    assert not service.last_ok and service.last == NO_TOKEN and session.calls == []
