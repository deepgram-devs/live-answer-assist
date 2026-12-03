"""T66 tester probes: "Sync FAQ now" privacy, token safety, a stuck Notion, close mid-sync and a
sync during a call.

No network and never a real Notion token: a fake session, or real `requests` / `urllib3`
against a local 127.0.0.1 server standing in for Notion (NOTION_API patched). All rows are
invented fixtures.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
import requests
from requests.adapters import HTTPAdapter

from live_answer_assist import cli, faq_build, notion_faq
from live_answer_assist.display.web.server import EventServer
from live_answer_assist.knowledge_overlay import KnowledgeService
from live_answer_assist.notion_faq import FaqSyncService, NotionClient, NotionError, SyncTarget
from tests.test_cli import _restore_logging, fakes, keys  # noqa: F401  (fixtures)
from tests.test_faq_sync_t66 import (
    CUSTOMER,
    NOW,
    SCHEMA,
    SOURCE,
    TOKEN,
    FakeNotion,
    FakeResponse,
    _page,
    _rt,
    _run,
    _service,
)
from tests.test_start_screen_t64 import _ui_calls
from tests.test_web_display import _connect, _recv, _wait_for

PERSON = "Wanda Personname"  # stands in for people / user names


def _everything(service: FaqSyncService, *extra: str) -> str:
    path = service._target().faq_path
    text = path.read_text() if path is not None and path.exists() else ""
    return "\n".join([text, json.dumps(service.snapshot()), service.last, *extra])


# ---------- allowed names with unexpected types ----------

def _odd_schema() -> dict[str, Any]:
    schema = json.loads(json.dumps(SCHEMA))
    props = schema["properties"]
    props["Topic"] = {"id": "tp", "type": "rollup"}
    props["Segment"] = {"id": "sg", "type": "people"}
    props["Last verified"] = {"id": "lv", "type": "relation"}
    props["Time-sensitive"] = {"id": "ts", "type": "files"}
    props["Sources"] = {"id": "src", "type": "relation"}
    return schema


def _odd_page(n: int) -> dict[str, Any]:
    page = _page(n)
    props = page["properties"]
    props["Topic"] = {"id": "tp", "type": "rollup", "rollup": {
        "type": "array", "array": [{"type": "title", "title": _rt(CUSTOMER)}]}}
    props["Segment"] = {"id": "sg", "type": "people", "people": [
        {"object": "user", "id": "u1", "name": PERSON,
         "person": {"email": "wanda@example.com"}}]}
    props["Last verified"] = {"id": "lv", "type": "relation", "relation": [{"id": "acct-9"}]}
    props["Time-sensitive"] = {"id": "ts", "type": "files", "files": [
        {"name": f"{CUSTOMER}.pdf", "type": "external",
         "external": {"url": "https://example.com/globex.pdf"}}]}
    props["Sources"] = {"id": "src", "type": "relation", "relation": [{"id": "acct-9"}]}
    return page


def test_allowed_names_with_unexpected_types_never_leak(tmp_path, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    session = FakeNotion([_odd_page(1), _odd_page(2)], script={
        ("GET", f"/data_sources/{SOURCE}"): [FakeResponse(200, _odd_schema())]})
    service = _service(tmp_path, session)
    asyncio.run(_run(service))
    assert service.last_ok, service.last
    data = json.loads(service._target().faq_path.read_text())  # type: ignore[union-attr]
    assert data["row_count"] == 2
    row = data["rows"][0]
    assert row["topic"] == "" and row["segment"] == "" and row["last_verified"] == ""
    assert row["time_sensitive"] is False and row["doc_hints"] == []
    everything = _everything(service, caplog.text)
    for secret in (CUSTOMER, PERSON, "wanda@example.com", "acct-9", "globex.pdf", TOKEN):
        assert secret not in everything


def test_required_column_of_a_relation_type_gives_no_rows(tmp_path) -> None:
    """A "Question" that is a relation (e.g. to Accounts) yields no text, so nothing is kept."""
    schema = json.loads(json.dumps(SCHEMA))
    schema["properties"]["Question"] = {"id": "title", "type": "relation"}
    page = _page(1)
    page["properties"]["Question"] = {"id": "title", "type": "relation",
                                      "relation": [{"id": "acct-9"}]}
    session = FakeNotion([page], script={
        ("GET", f"/data_sources/{SOURCE}"): [FakeResponse(200, schema)]})
    service = _service(tmp_path, session)
    asyncio.run(_run(service))
    assert not service.last_ok and "no usable Verified rows" in service.last
    assert not service._target().faq_path.exists()  # type: ignore[union-attr]


def test_page_properties_named_like_accounts_but_absent_from_the_schema_are_ignored(
        tmp_path) -> None:
    """Notion ignores filter_properties and sends every property, incl. extra ones."""
    page = _page(1)
    page["properties"]["Accounts (text)"] = {"id": "zz", "type": "rich_text",
                                             "rich_text": _rt(CUSTOMER)}
    page["properties"]["Owner"] = {"id": "ow", "type": "people",
                                   "people": [{"object": "user", "name": PERSON}]}
    service = _service(tmp_path, FakeNotion([page]))
    asyncio.run(_run(service))
    assert service.last_ok
    assert CUSTOMER not in _everything(service) and PERSON not in _everything(service)


def test_rows_and_raw_responses_are_not_kept_on_the_service(tmp_path) -> None:
    service = _service(tmp_path, FakeNotion([_page(1)]))
    asyncio.run(_run(service))
    held = json.dumps({k: str(v) for k, v in vars(service).items()})
    assert CUSTOMER not in held and "Widgets do 1" not in held


# ---------- real requests + urllib3 at DEBUG against a local fake Notion ----------

class _LocalNotion:
    """A 127.0.0.1 HTTP server answering like Notion via FakeNotion; records request headers."""

    def __init__(self, fake: FakeNotion) -> None:
        self.fake = fake
        self.headers: list[dict[str, str]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _serve(self) -> None:
                outer.headers.append(dict(self.headers))
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length)) if length else None
                parts = urlsplit(self.path)
                path = parts.path[len("/v1"):]
                response = outer.fake.request(self.command, notion_faq.NOTION_API + path,
                                              json=body,
                                              params=parse_qs(parts.query))
                payload = json.dumps(response._body).encode()
                self.send_response(response.status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = do_POST = _serve

            def log_message(self, *args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _local_session() -> requests.Session:
    session = requests.Session()
    session.trust_env = False  # never a proxy
    return session


@pytest.mark.parametrize("fail", [False, True])
def test_real_requests_and_urllib3_debug_logs_carry_no_token_or_accounts(
        tmp_path, caplog, monkeypatch, fail) -> None:
    caplog.set_level(logging.DEBUG)
    for name in ("urllib3", "urllib3.connectionpool", "requests", "live_answer_assist"):
        logging.getLogger(name).setLevel(logging.DEBUG)
    script = ({("POST", f"/data_sources/{SOURCE}/query"): [
        FakeResponse(401, {"object": "error", "status": 401, "code": "unauthorized",
                           "message": f"token {TOKEN} invalid for {CUSTOMER}"})]}
              if fail else None)
    fake = FakeNotion([_page(n) for n in range(3)], script=script)
    local = _LocalNotion(fake)
    monkeypatch.setattr(notion_faq, "NOTION_API", local.url)
    try:
        service = _service(tmp_path)
        service._session_factory = _local_session  # type: ignore[assignment]
        asyncio.run(_run(service))
    finally:
        local.close()
    assert local.headers, "the local Notion was not called"
    assert all(h.get("Authorization") == f"Bearer {TOKEN}" for h in local.headers)
    assert all(h.get("Notion-Version") == "2025-09-03" for h in local.headers)
    assert service.last_ok is (not fail), service.last
    assert "urllib3" in caplog.text or "HTTP/1.1" in caplog.text  # the loggers did run
    everything = _everything(service, caplog.text)
    assert TOKEN not in everything and CUSTOMER not in everything and "acct-1" not in everything


def test_trailing_newline_token_with_real_requests_is_safe(tmp_path) -> None:
    """A token pasted with a newline makes requests refuse the header before sending; the
    error must not echo it (requests' InvalidHeader message contains the header value)."""
    sent: list[int] = []

    class NoSend(HTTPAdapter):
        def send(self, *a: Any, **k: Any) -> Any:  # never reach the network
            sent.append(1)
            raise requests.ConnectionError("blocked in test")

    def factory() -> requests.Session:
        session = _local_session()
        session.mount("https://", NoSend())
        session.mount("http://", NoSend())
        return session

    service = _service(tmp_path, token=TOKEN + "\n")
    service._session_factory = factory  # type: ignore[assignment]
    asyncio.run(_run(service))
    assert not service.last_ok
    assert TOKEN not in service.last and TOKEN not in json.dumps(service.snapshot())


def test_token_echoed_as_a_notion_error_code_is_scrubbed(tmp_path, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    token = "secret_lowercase_token"  # matches Notion's error-code pattern
    session = FakeNotion([], script={("GET", f"/data_sources/{SOURCE}"): [
        FakeResponse(401, {"object": "error", "code": token, "message": token})]})
    service = _service(tmp_path, session, token=token)
    asyncio.run(_run(service))
    assert not service.last_ok and "Settings → Keys" in service.last
    assert token not in _everything(service, caplog.text)


def test_token_echoed_in_a_400_code_on_the_query_is_scrubbed(tmp_path, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    token = "secret_abcdefghij"
    session = FakeNotion([_page(1)], script={("POST", f"/data_sources/{SOURCE}/query"): [
        FakeResponse(400, {"object": "error", "code": token, "message": "x"})]})
    service = _service(tmp_path, session, token=token)
    asyncio.run(_run(service))
    assert not service.last_ok
    assert token not in _everything(service, caplog.text)


def test_unexpected_errors_carry_no_row_text_or_traceback(tmp_path, caplog,
                                                          monkeypatch) -> None:
    caplog.set_level(logging.DEBUG)

    def boom(*a: Any, **k: Any) -> Any:
        raise ValueError(f"bad row for {CUSTOMER} with {TOKEN}")

    monkeypatch.setattr(notion_faq, "build_rows", boom)
    service = _service(tmp_path, FakeNotion([_page(1)]))
    asyncio.run(_run(service))
    assert not service.last_ok and "ValueError" in service.last
    assert "Traceback" not in caplog.text
    assert CUSTOMER not in _everything(service, caplog.text)
    assert TOKEN not in _everything(service, caplog.text)


# ---------- a stuck Notion ----------

class _Stuck(FakeNotion):
    """Blocks every request until `release` is set."""

    def __init__(self, pages: list[dict[str, Any]]) -> None:
        super().__init__(pages)
        self.release = threading.Event()
        self.entered = threading.Event()

    def request(self, method: str, url: str, **kw: Any) -> Any:
        self.entered.set()
        self.release.wait(10)
        return super().request(method, url, **kw)


def test_stuck_notion_does_not_block_the_loop_or_other_messages(tmp_path) -> None:
    stuck = _Stuck([_page(1)])
    service = _service(tmp_path, stuck)
    knowledge = KnowledgeService(tmp_path / "k", package=lambda: "kb", faq=service,
                                 pdf_loader=lambda: None)
    service.on_change = knowledge.changed

    async def main() -> None:
        server = EventServer(knowledge=knowledge)
        knowledge.on_change = server.broadcast_knowledge
        await server.start()
        try:
            async with _connect(server) as ws, _connect(server) as other:
                await ws.send(json.dumps({"type": "faq_sync"}))
                await _wait_for(stuck.entered.is_set, 3)
                # the loop runs: a timer ticks and another page gets its reply promptly
                started = time.monotonic()
                await asyncio.sleep(0.05)
                await other.send(json.dumps({"type": "knowledge_get"}))
                while True:
                    data = json.loads(await _recv(other, 2))
                    if data.get("type") == "knowledge" and data["faq"].get("running"):
                        break
                assert time.monotonic() - started < 1.5
                # a second sync is refused to the sender while the first is stuck
                await other.send(json.dumps({"type": "faq_sync"}))
                while True:
                    data = json.loads(await _recv(other, 2))
                    if data.get("type") == "knowledge" and data.get("error"):
                        assert "already running" in data["error"]
                        break
                stuck.release.set()
                await asyncio.wait_for(service.task, 5)  # type: ignore[arg-type]
                assert service.last_ok, service.last
        finally:
            stuck.release.set()
            await server.close()

    asyncio.run(main())


def test_close_mid_sync_returns_fast_and_keeps_the_last_good_file(tmp_path) -> None:
    service = _service(tmp_path, FakeNotion([_page(1)]))
    asyncio.run(_run(service))
    path = service._target().faq_path
    assert path is not None
    before = path.read_text()
    stuck = _Stuck([_page(1), _page(8)])
    service._session_factory = lambda: stuck  # type: ignore[assignment]

    async def main() -> None:
        assert service.sync() == ""
        await _wait_for(stuck.entered.is_set, 3)
        started = time.monotonic()
        await service.close()
        assert time.monotonic() - started < 1.0
        assert service.running is False
        assert "stopped" in service.last and not service.last_ok
        assert path.read_text() == before

    asyncio.run(main())
    assert path.read_text() == before
    # The abandoned worker thread may still finish after close (the loop is gone): its cancel
    # flag (T66b) keeps it from writing, so faq.json stays the old file, with no temp file.
    stuck.release.set()
    deadline = time.monotonic() + 5
    while service._thread_lock.locked() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not service._thread_lock.locked()
    assert notion_faq.read_faq(path).ok and path.read_text() == before
    assert sorted(p.name for p in path.parent.iterdir()) == ["faq.json"]


def test_close_before_the_task_runs(tmp_path) -> None:
    service = _service(tmp_path)

    async def main() -> None:
        service.sync()
        await service.close()  # cancelled before its first step
        assert service.running is False
        assert service.sync() == ""  # usable again
        await service.task  # type: ignore[misc]
        assert service.last_ok

    asyncio.run(main())


# ---------- a sync during a call ----------

def _make_package(root: Path) -> Path:
    pkg = root / "kb"
    (pkg / "data").mkdir(parents=True)
    (pkg / "package.toml").write_text(
        'name = "kb"\nversion = "1"\ndescription = "d"\naudience = "a"\nprofile = "appeng"\n'
        f'faq = "data/faq.json"\n\n[faq_sync]\nnotion_data_source = "{SOURCE}"\n')
    rows, _, _ = faq_build.build_rows([{
        "question": "Do gadgets hum quietly?", "current_answer": "Gadgets hum quietly.",
        "answer_status": "Verified"}])
    faq_build.write_atomic(pkg / "data" / "faq.json", faq_build.make_faq(rows, NOW))
    return pkg / "data" / "faq.json"


def test_sync_during_a_call_does_not_change_that_call(fakes, monkeypatch,  # noqa: F811
                                                      tmp_path) -> None:
    packages = tmp_path / "packages"
    faq_path = _make_package(packages)
    monkeypatch.setattr(cli, "default_packages_dir", lambda: packages)
    calls, _ = _ui_calls(fakes, "--package", "kb")
    target = calls.faq_target()
    assert target == SyncTarget("kb", SOURCE, faq_path)
    calls.faq_sync._token = lambda: TOKEN  # type: ignore[method-assign]
    calls.faq_sync._session_factory = lambda: FakeNotion([_page(42)])  # type: ignore
    old_version = notion_faq.read_faq(faq_path).version
    real_load_faq = cli.load_faq
    synced: list[str] = []

    async def load_then_sync(args: Any, status: Any) -> Any:
        chunks = await real_load_faq(args, status)
        # the user presses "Sync FAQ now" while this call is starting / running
        assert calls.faq_sync.sync() == ""
        await calls.faq_sync.task  # type: ignore[misc]
        synced.append(calls.faq_sync.last)
        return chunks

    monkeypatch.setattr(cli, "load_faq", load_then_sync)

    def texts() -> str:
        current = calls.knowledge.current
        assert current is not None
        return "\n".join(c.text for c in current.index.chunks)

    async def main() -> None:
        assert calls.controller.start() == ""
        await calls.controller.wait()
        assert calls.faq_sync.last_ok, synced
        new_version = notion_faq.read_faq(faq_path).version
        assert new_version != old_version
        # the call that was running kept the FAQ it started with
        assert calls.knowledge.current.faq_version == old_version  # type: ignore[union-attr]
        assert "Gadgets hum quietly" in texts() and "Widgets do 42" not in texts()
        # the next Start picks up the synced FAQ
        monkeypatch.setattr(cli, "load_faq", real_load_faq)
        assert calls.controller.start() == ""
        await calls.controller.wait()
        assert calls.knowledge.current.faq_version == new_version  # type: ignore[union-attr]
        assert "Widgets do 42" in texts() and "Gadgets hum quietly" not in texts()
        await calls.close()

    asyncio.run(main())
    assert TOKEN not in "\n".join(str(x) for x in calls.display.__dict__.values())
