"""T67: Recent sessions viewer. The shared timeline module (session_view.py) behind both
scripts/session_report.py (output byte-identical) and the Home view: list + summaries,
structured timeline JSON, drafts hidden by default and defanged, links clickable only if on the
current allowlist, file-name validation (no traversal, no symlinks), size caps, "Open folder"
argv, delete, and the token+origin-gated WebSocket messages. No network, no keys.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import shutil
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from websockets.exceptions import InvalidStatus

from live_answer_assist import cli, session_view
from live_answer_assist.display.web.server import EventServer
from live_answer_assist.session_view import (
    OPEN_ARGV,
    SessionsService,
    SessionViewError,
    read_capped,
    summarize,
    timeline_json,
    valid_name,
)
from tests.test_cli import _restore_logging, fakes, keys  # noqa: F401  (fixtures)
from tests.test_session_log_t60 import FIXTURE, report
from tests.test_start_screen_t64 import _ui_calls
from tests.test_web_display import _connect, _recv, _wait_for

REPO = Path(__file__).resolve().parent.parent
GOLDEN = REPO / "tests" / "golden" / "session_report"
STATIC = REPO / "live_answer_assist" / "display" / "web" / "static"
NAME = FIXTURE.name
DIAR = "https://developers.deepgram.com/docs/diarization"
DRAFT_SAY = "Japanese uses a smaller model."
EVIL = "https://evil.example.com"


def _records() -> list[dict[str, Any]]:
    return session_view.read_records(FIXTURE)[0]


def _folder(tmp_path: Path, *names: str) -> Path:
    folder = tmp_path / "sessions"
    folder.mkdir(exist_ok=True)
    for name in names or (NAME,):
        shutil.copyfile(FIXTURE, folder / name)
    return folder


def _allow(*urls: str):
    return lambda: (lambda url: url in urls)


# ---------- the script: one implementation, output unchanged ----------

@pytest.mark.parametrize("argv, golden", [([], "fixture.txt"), (["-a"], "fixture_all.txt")])
def test_report_output_is_byte_identical(argv: list[str], golden: str) -> None:
    out = io.StringIO()
    assert report.main([*argv, str(FIXTURE)], out=out) == 0
    assert out.getvalue() == (GOLDEN / golden).read_text(encoding="utf-8")


def test_script_uses_the_shared_module() -> None:
    for name in ("timeline", "card_lines", "draft_lines", "header_lines", "clean",
                 "read_records", "latest", "FILE_RE"):
        assert getattr(report, name) is getattr(session_view, name), name


# ---------- list + summary ----------

def test_summary_of_fixture() -> None:
    summary = summarize(NAME, _records())
    start = datetime(2026, 11, 29, 10, 30, tzinfo=timezone.utc)
    assert summary == {
        "name": NAME, "started": start.isoformat(),
        "started_local": start.astimezone().strftime("%Y-%m-%d %H:%M"),
        "duration_s": 31, "duration": "31 s", "cards": 1, "redirects": 1,
        "customer_turns": 3, "package": "appeng",
    }


def test_summary_without_header_uses_file_name() -> None:
    summary = summarize("20261129T103000Z-2.jsonl", [])
    assert summary["started"].startswith("2026-11-29T10:30:00")
    assert summary["duration"] == "" and summary["cards"] == 0 and summary["package"] == ""


def test_list_newest_first_ignores_other_files_and_caps(tmp_path: Path) -> None:
    folder = _folder(tmp_path, "20261101T000000Z.jsonl", NAME, "20261129T103000Z-2.jsonl")
    (folder / "notes.txt").write_text("x")
    (folder / "20261130T000000Z.jsonl.bak").write_text("x")
    (folder / "20261130T000000Z.jsonl").mkdir()  # a directory, not a file
    service = SessionsService(folder, platform="darwin")
    snap = service.snapshot()
    assert [s["name"] for s in snap["sessions"]] == [
        "20261129T103000Z.jsonl", "20261129T103000Z-2.jsonl", "20261101T000000Z.jsonl"]
    assert snap["more"] == 0 and snap["open_folder"] is True
    assert snap["folder"] == str(folder.resolve())
    assert snap["sessions"][0]["cards"] == 1 and snap["sessions"][0]["truncated"] is False
    capped = SessionsService(folder, max_list=1).snapshot()
    assert len(capped["sessions"]) == 1 and capped["more"] == 2


def test_list_reuses_unchanged_summaries(tmp_path: Path, monkeypatch) -> None:
    folder = _folder(tmp_path)
    service = SessionsService(folder)
    service.snapshot()
    reads: list[str] = []
    real = service._records
    monkeypatch.setattr(service, "_records", lambda name: reads.append(name) or real(name))
    service.snapshot()
    assert reads == []
    with (folder / NAME).open("a", encoding="utf-8") as f:
        f.write('{"ts": "2026-11-29T10:31:00.000Z", "type": "transcript", '
                '"speaker": "customer", "text": "one more"}\n')
    assert service.snapshot()["sessions"][0]["customer_turns"] == 4
    assert reads == [NAME]


def test_missing_folder_lists_nothing(tmp_path: Path) -> None:
    snap = SessionsService(tmp_path / "none", platform="linux").snapshot()
    assert snap["sessions"] == [] and snap["open_folder"] is False


# ---------- timeline JSON ----------

def test_timeline_json_hides_drafts_by_default() -> None:
    data = timeline_json(_records(), is_allowed=lambda url: url == DIAR)
    text = json.dumps(data)
    assert data["drafts"] is False and data["truncated"] is False
    assert data["header"][0].startswith("Session started 2026-11-29T10:30:00.000Z")
    kinds = [(e["kind"], e.get("card")) for e in data["entries"]]
    assert kinds == [("status", None), ("transcript", None), ("transcript", None),
                     ("card", "answer"), ("transcript", None), ("card", "no_answer"),
                     ("transcript", None), ("card", ""), ("status", None), ("status", None)]
    assert all("draft" not in e for e in data["entries"])
    for secret in (DRAFT_SAY, "evil", "check with the team", "link not allowlisted"):
        assert secret not in text
    turn = data["entries"][2]
    assert turn == {"kind": "transcript", "at": "00:05", "speaker": "customer",
                    "text": "Does Nova-3 support diarization?"}
    answer = data["entries"][3]
    assert answer["say"] == "Yes, set diarize=true for pre-recorded and streaming."
    assert answer["links"] == [{"title": "Speaker Diarization", "url": DIAR, "approved": True}]
    assert answer["score"] == "9" and answer["threshold"] == "8"
    assert answer["critic_passes"] == "yes" and answer["outcome"] == "card"
    assert answer["confidence"] == "Medium · check PCI scope" and answer["latency"] == "1.8s"
    redirect = data["entries"][5]
    assert redirect["ask"] == "Research" and redirect["reason"] == "critic_rejected"
    assert redirect["failed_checks"] == ["grounded"] and redirect["score"] == "5"
    assert "say" not in redirect and "links" not in redirect
    nocard = data["entries"][7]
    assert nocard["outcome"] == "no_card" and nocard["score"] == "—"
    assert data["entries"][8] == {"kind": "status", "at": "00:30", "state": "error",
                                  "message": "error: RuntimeError"}


def test_timeline_json_drafts_are_plain_and_defanged() -> None:
    data = timeline_json(_records(), drafts=True, is_allowed=lambda url: url == DIAR)
    text = json.dumps(data)
    assert data["drafts"] is True
    assert EVIL not in text
    draft = data["entries"][5]["draft"]
    assert draft["say"] == DRAFT_SAY
    assert draft["links"] == [{"title": "Evil", "url": "hxxps://evil[.]example[.]com/x",
                               "rejected": True}]
    assert draft["guard_reasons"] == ["link not allowlisted: hxxps://evil[.]example[.]com/x"]
    assert draft["confidence"] == "Low · check with the team"
    # an approved draft link stays readable text (never a button: no "approved" key)
    approved_draft = data["entries"][3]["draft"]["links"][0]
    assert approved_draft == {"title": "Speaker Diarization", "url": DIAR, "rejected": False}
    assert "confidence" not in data["entries"][3]["draft"]  # the card shows its own


def test_card_link_not_on_current_allowlist_is_defanged_text() -> None:
    for check in (None, lambda url: False):
        link = timeline_json(_records(), is_allowed=check)["entries"][3]["links"][0]
        assert link == {"title": "Speaker Diarization",
                        "url": "hxxps://developers[.]deepgram[.]com/docs/diarization",
                        "approved": False}


def test_card_link_with_odd_scheme_or_whitespace_is_never_approved() -> None:
    records = [{"type": "card", "id": "c", "kind": "answer", "links": [
        {"title": "a", "url": "javascript:alert(1)"}, {"title": "b", "url": f" {DIAR}"}]}]
    links = timeline_json(records, is_allowed=lambda url: True)["entries"][0]["links"]
    assert [link["approved"] for link in links] == [False, False]


def test_timeline_json_cleans_control_chars_and_caps_text() -> None:
    records = [{"type": "transcript", "speaker": "rep", "text": "hi\x1b[31m‮" + "x" * 5000}]
    entry = timeline_json(records)["entries"][0]
    assert "\x1b" not in entry["text"] and "‮" not in entry["text"]
    assert len(entry["text"]) == session_view.MAX_TEXT


# ---------- file names, symlinks, caps ----------

@pytest.mark.parametrize("bad", [
    None, 3, "", "../20261129T103000Z.jsonl", "x/20261129T103000Z.jsonl",
    "/tmp/20261129T103000Z.jsonl", "20261129T103000Z.json", "20261129T103000Z.jsonl/",
    "20261129T103000Z.jsonl\n", "..", "20261129T103000Z.jsonl\x00", "20261129t103000z.jsonl",
    "20261129T103000Z-" + "1" * 80 + ".jsonl",
])
def test_bad_names_are_refused(bad: Any, tmp_path: Path) -> None:
    with pytest.raises(SessionViewError):
        valid_name(bad)
    service = SessionsService(_folder(tmp_path))
    with pytest.raises(SessionViewError):
        service.view(bad)
    with pytest.raises(SessionViewError):
        service.delete(bad)


def test_good_names() -> None:
    assert valid_name(NAME) == NAME
    assert valid_name("20261129T103000Z-12.jsonl") == "20261129T103000Z-12.jsonl"


def test_symlinks_are_not_listed_read_or_deleted(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    outside = tmp_path / "outside.jsonl"
    shutil.copyfile(FIXTURE, outside)
    link = folder / "20261130T000000Z.jsonl"
    link.symlink_to(outside)
    service = SessionsService(folder)
    assert [s["name"] for s in service.snapshot()["sessions"]] == [NAME]
    with pytest.raises(SessionViewError):
        service.view(link.name)
    with pytest.raises(SessionViewError):
        read_capped(link)
    with pytest.raises(SessionViewError):
        service.delete(link.name)
    assert outside.exists() and link.is_symlink()


def test_view_only_files_in_the_list(tmp_path: Path) -> None:
    service = SessionsService(_folder(tmp_path))
    with pytest.raises(SessionViewError, match="not found"):
        service.view("20261130T000000Z.jsonl")


def test_file_size_cap_keeps_whole_lines(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    size = (folder / NAME).stat().st_size
    data, cut = read_capped(folder / NAME, size)
    assert not cut and data == FIXTURE.read_bytes()
    data, cut = read_capped(folder / NAME, 1500)
    assert cut and data.endswith(b"\n") and len(data) <= 1500
    service = SessionsService(folder, max_file_bytes=1500)
    view = service.view(NAME)
    assert view["truncated"] is True and view["skipped"] == 0
    assert service.snapshot()["sessions"][0]["truncated"] is True


def test_entry_and_reply_caps(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    view = SessionsService(folder, max_entries=3).view(NAME)
    assert len(view["entries"]) == 3 and view["truncated"] is True
    small = SessionsService(folder, max_reply_chars=1500).view(NAME)
    assert len(json.dumps(small, ensure_ascii=False)) <= 1500 and small["truncated"] is True
    full = SessionsService(folder).view(NAME)
    assert len(full["entries"]) == 10 and full["truncated"] is False


def test_view_allowlist_is_read_per_view_and_errors_mean_no_links(tmp_path: Path) -> None:
    calls: list[int] = []

    def allowlist():
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("sources.csv unreadable")
        return lambda url: url == DIAR

    service = SessionsService(_folder(tmp_path), allowlist=allowlist)
    assert service.view(NAME)["entries"][3]["links"][0]["approved"] is True
    assert service.view(NAME)["entries"][3]["links"][0]["approved"] is False
    assert len(calls) == 2


def test_view_drafts_only_when_exactly_true(tmp_path: Path) -> None:
    service = SessionsService(_folder(tmp_path))
    for drafts in (False, "yes", 1, None):
        assert DRAFT_SAY not in json.dumps(service.view(NAME, drafts))
    assert DRAFT_SAY in json.dumps(service.view(NAME, True))


# ---------- open folder, delete ----------

def test_open_folder_fixed_argv(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    seen: list[tuple[list[str], dict[str, Any]]] = []

    def run(argv, **kw):
        seen.append((argv, kw))
        return subprocess.CompletedProcess(argv, 0)

    service = SessionsService(folder, run=run, platform="darwin")
    assert "Finder" in service.open_folder()
    [(argv, kw)] = seen
    assert argv == [*OPEN_ARGV, str(folder.resolve())] and argv[0] == "/usr/bin/open"
    assert kw["check"] is False and "shell" not in kw and kw["timeout"] > 0


def test_open_folder_elsewhere_missing_or_failing(tmp_path: Path) -> None:
    ran: list[Any] = []
    run = lambda argv, **kw: ran.append(argv) or subprocess.CompletedProcess(argv, 1)  # noqa: E731
    folder = _folder(tmp_path)
    assert "macOS only" in SessionsService(folder, run=run, platform="linux").open_folder()
    assert "No sessions folder" in SessionsService(
        tmp_path / "none", run=run, platform="darwin").open_folder()
    assert ran == []
    with pytest.raises(SessionViewError, match="could not open"):
        SessionsService(folder, run=run, platform="darwin").open_folder()


def test_delete(tmp_path: Path) -> None:
    folder = _folder(tmp_path, NAME, "20261101T000000Z.jsonl")
    busy = [True]
    service = SessionsService(folder, busy=lambda: busy[0])
    with pytest.raises(SessionViewError, match="stop the call"):
        service.delete(NAME)
    busy[0] = False
    assert service.delete(NAME) == f"Deleted {NAME}."
    assert not (folder / NAME).exists() and (folder / "20261101T000000Z.jsonl").exists()
    with pytest.raises(SessionViewError, match="not found"):
        service.delete(NAME)
    (folder / "20261130T000000Z.jsonl").mkdir()
    with pytest.raises(SessionViewError):
        service.delete("20261130T000000Z.jsonl")


# ---------- WebSocket ----------

def _serve(service: Any, test, **kw):
    async def main() -> Any:
        server = EventServer(sessions=service, **kw)
        await server.start()
        try:
            return await test(server)
        finally:
            await server.close()

    return asyncio.run(main())


async def _msg(ws, kind: str, timeout: float = 3.0) -> dict[str, Any]:
    while True:
        data = json.loads(await _recv(ws, timeout))
        if data.get("type") == kind:
            return data


def test_ws_needs_token_and_origin(tmp_path: Path) -> None:
    service = SessionsService(_folder(tmp_path))

    async def test(server: EventServer) -> None:
        for token, origin in (("wrong", "same"), ("", "same"), (None, "http://evil.example")):
            with pytest.raises(InvalidStatus):
                async with _connect(server, token=token, origin=origin):
                    pass

    _serve(service, test)


def test_ws_list_view_and_open(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    service = SessionsService(folder, allowlist=_allow(DIAR))
    opened: list[str] = []

    async def test(server: EventServer) -> None:
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "sessions_list"}))
            listing = await _msg(ws, "sessions")
            assert listing["v"] == 1 and [s["name"] for s in listing["sessions"]] == [NAME]
            await ws.send(json.dumps({"type": "session_get", "name": NAME}))
            view = await _msg(ws, "session")
            assert view["name"] == NAME and view["drafts"] is False
            assert DRAFT_SAY not in json.dumps(view)
            # a draft URL or a never-approved URL is never opened
            for url in (EVIL + "/x", "https://developers.deepgram.com/docs/other"):
                await ws.send(json.dumps({"type": "open", "url": url}))
            await ws.send(json.dumps({"type": "open", "url": DIAR}))
            await _wait_for(lambda: opened)
            await ws.send(json.dumps({"type": "session_get", "name": NAME, "drafts": True}))
            view = await _msg(ws, "session")
            assert view["drafts"] is True and DRAFT_SAY in json.dumps(view)
            assert EVIL not in json.dumps(view)

    _serve(service, test, opener=opened.append)
    assert opened == [DIAR]


def test_ws_unapproved_session_link_is_not_opened(tmp_path: Path) -> None:
    service = SessionsService(_folder(tmp_path), allowlist=_allow())
    opened: list[str] = []

    async def test(server: EventServer) -> None:
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "session_get", "name": NAME}))
            view = await _msg(ws, "session")
            assert view["entries"][3]["links"][0]["approved"] is False
            await ws.send(json.dumps({"type": "open", "url": DIAR}))
            await asyncio.sleep(0.1)

    _serve(service, test, opener=opened.append)
    assert opened == []


def test_ws_bad_name_error_and_traversal(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    (tmp_path / "20261130T000000Z.jsonl").write_text("{}\n")  # outside the folder

    async def test(server: EventServer) -> None:
        async with _connect(server) as ws:
            for name in ("../20261130T000000Z.jsonl", "/etc/passwd", 5):
                await ws.send(json.dumps({"type": "session_get", "name": name}))
                view = await _msg(ws, "session")
                assert view["error"] == "unknown session file" and "entries" not in view
            await ws.send(json.dumps({"type": "session_delete", "name": "../" + NAME}))
            listing = await _msg(ws, "sessions")
            assert listing["error"] == "unknown session file"

    _serve(SessionsService(folder), test)
    assert (folder / NAME).exists() and (tmp_path / "20261130T000000Z.jsonl").exists()


def test_ws_open_folder_and_delete(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    argvs: list[list[str]] = []
    service = SessionsService(folder, platform="darwin",
                              run=lambda argv, **kw: argvs.append(argv)
                              or subprocess.CompletedProcess(argv, 0))

    async def test(server: EventServer) -> None:
        async with _connect(server) as ws:
            # a path from the page is ignored: the argv is fixed
            await ws.send(json.dumps({"type": "sessions_open_folder", "path": "/etc"}))
            listing = await _msg(ws, "sessions")
            assert "Finder" in listing["notice"]
            await ws.send(json.dumps({"type": "session_delete", "name": NAME}))
            listing = await _msg(ws, "sessions")
            assert listing["notice"] == f"Deleted {NAME}." and listing["sessions"] == []

    _serve(service, test)
    assert argvs == [["/usr/bin/open", str(folder.resolve())]]
    assert not (folder / NAME).exists()


def test_ws_backend_runs_in_worker_threads(tmp_path: Path) -> None:
    threads: list[int] = []

    class Recording(SessionsService):
        def snapshot(self):
            threads.append(threading.get_ident())
            return super().snapshot()

        def view(self, name, drafts=False):
            threads.append(threading.get_ident())
            return super().view(name, drafts)

    service = Recording(_folder(tmp_path))

    async def test(server: EventServer) -> int:
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "sessions_list"}))
            await _msg(ws, "sessions")
            await ws.send(json.dumps({"type": "session_get", "name": NAME}))
            await _msg(ws, "session")
        return threading.get_ident()

    loop_thread = _serve(service, test)
    assert len(threads) == 2 and loop_thread not in threads


def test_ws_without_sessions_backend_ignores_messages(tmp_path: Path) -> None:
    async def test(server: EventServer) -> None:
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "sessions_list"}))
            await ws.send(json.dumps({"type": "session_get", "name": NAME}))
            with pytest.raises(asyncio.TimeoutError):
                await _recv(ws, 0.3)

    _serve(None, test)


def test_ws_backend_crash_is_a_short_error(tmp_path: Path) -> None:
    class Broken:
        def snapshot(self):
            raise OSError(f"secret path {tmp_path}")

        def view(self, name, drafts=False):
            raise OSError(f"secret path {tmp_path}")

    async def test(server: EventServer) -> None:
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "sessions_list"}))
            listing = await _msg(ws, "sessions")
            assert listing["error"] == "could not list the sessions"
            await ws.send(json.dumps({"type": "session_get", "name": NAME}))
            view = await _msg(ws, "session")
            assert view["error"] == "can't show this session"

    _serve(Broken(), test)


# ---------- cli wiring ----------

def test_ui_calls_offers_sessions_from_the_session_log_folder(fakes) -> None:  # noqa: F811
    calls, _ = _ui_calls(fakes)
    service = calls.sessions_service
    assert service.folder == Path(cli.SESSIONS_DIR)
    is_allowed = calls.current_allowlist()
    assert is_allowed(DIAR) is True and is_allowed(EVIL) is False
    assert service._busy() is False
    calls.controller.state = "running"
    assert service._busy() is True


# ---------- page ----------

def test_page_renders_sessions_with_text_only() -> None:
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert 'id="home-sessions"' in html
    for needed in ('"sessions_list"', '"session_get"', '"sessions_open_folder"',
                   '"session_delete"', 'event.type === "sessions"', 'event.type === "session"',
                   "Show drafts (not approved)", "DRAFT — not approved"):
        assert needed in js, needed
    for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "target=", "href"):
        assert banned not in js, banned
    # drafts are requested only by the toggle: every newly opened session starts without
    assert 'send({ type: "session_get", name: s.name, drafts: false })' in js


# ---------- retry 1: malformed files, typed fields, current allowlist ----------

def test_parse_lines_skips_deep_nesting_and_huge_ints() -> None:
    text = "[" * 200000 + "\n" + '{"x": ' + "1" * 5000 + "}\n" + '{"type": "status"}\n'
    records, skipped = session_view.parse_lines(text)
    assert records == [{"type": "status"}] and skipped == 2


def test_one_file_that_fails_to_summarize_is_marked_unreadable(tmp_path: Path,
                                                              monkeypatch) -> None:
    folder = _folder(tmp_path, NAME, "20261101T000000Z.jsonl")
    real = session_view.summarize

    def flaky(name, records):
        if name == NAME:
            raise TypeError("bad field")
        return real(name, records)

    monkeypatch.setattr(session_view, "summarize", flaky)
    rows = SessionsService(folder).snapshot()["sessions"]
    assert rows[0]["name"] == NAME and rows[0]["unreadable"] is True
    assert rows[1]["name"] == "20261101T000000Z.jsonl" and rows[1]["cards"] == 1


def test_view_skips_wrongly_typed_entries(tmp_path: Path) -> None:
    folder = tmp_path / "sessions"
    folder.mkdir()
    lines = [
        {"ts": "2026-11-29T10:30:00", "type": "session", "retrieval": [1, 2], "package": "x"},
        {"ts": "2026-11-29T10:30:01.000Z", "type": "transcript", "speaker": "customer",
         "text": "mixed naive and aware times"},
        {"ts": "2026-11-29T10:30:02Z", "type": "card", "id": "a", "kind": "answer", "links": 5},
        {"ts": "2026-11-29T10:30:03Z", "type": "debug", "id": "b", "outcome": "no_card",
         "timings": [1, 2], "failed_checks": 7},
        {"ts": "2026-11-29T10:30:04Z", "type": "card", "id": "c", "kind": "answer",
         "say": "fine", "links": [{"title": "Diar", "url": DIAR}], "timings": [3]},
    ]
    (folder / NAME).write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    service = SessionsService(folder, allowlist=_allow(DIAR))
    view = service.view(NAME)
    assert view["bad_entries"] == 2
    assert view["header"] == ["(unreadable session header)"]
    turn, card = view["entries"]
    assert turn["text"] == "mixed naive and aware times" and turn["at"] == "--:--"
    assert card["say"] == "fine" and card["links"][0]["approved"] is True
    assert service.snapshot()["sessions"][0]["customer_turns"] == 1


def test_draft_link_flag_is_not_trusted_in_the_view() -> None:
    records = [{"type": "debug", "id": "d", "outcome": "no_card", "draft_links": [
        {"title": "x", "url": EVIL + "/y", "allowlisted": True},
        {"title": "Diar", "url": DIAR, "allowlisted": False}]}]
    links = timeline_json(records, drafts=True, is_allowed=lambda u: u == DIAR)[
        "entries"][0]["draft"]["links"]
    assert links == [{"title": "x", "url": "hxxps://evil[.]example[.]com/y", "rejected": True},
                     {"title": "Diar", "url": DIAR, "rejected": False}]
    assert EVIL not in json.dumps(links)
    # the CLI report is unchanged: it still prints what the log recorded
    assert any(EVIL + "/y" in line for line in session_view.draft_lines(records[0]))


def test_file_re_is_ascii_digits_only() -> None:
    with pytest.raises(SessionViewError):
        valid_name("٢٠٢٦١١٢٩T103000Z.jsonl")


def test_ws_session_link_rechecked_and_per_page(tmp_path: Path) -> None:
    folder = _folder(tmp_path)
    allowed = {DIAR}
    service = SessionsService(folder, allowlist=lambda: (lambda url: url in allowed))
    opened: list[str] = []
    clock = [0.0]

    async def test(server: EventServer) -> None:
        async with _connect(server) as ws, _connect(server) as other:
            await ws.send(json.dumps({"type": "session_get", "name": NAME}))
            assert (await _msg(ws, "session"))["entries"][3]["links"][0]["approved"]
            # another page never viewed it: refused
            await other.send(json.dumps({"type": "open", "url": DIAR}))
            await asyncio.sleep(0.1)
            assert opened == []
            # removed from the allowlist after viewing: refused at open time
            allowed.clear()
            await ws.send(json.dumps({"type": "open", "url": DIAR}))
            await asyncio.sleep(0.1)
            assert opened == []
            allowed.add(DIAR)
            clock[0] += 10
            await ws.send(json.dumps({"type": "open", "url": DIAR}))
            await _wait_for(lambda: opened)
            # a new view replaces the page's set (here: a view with no approved links)
            allowed.clear()
            await ws.send(json.dumps({"type": "session_get", "name": NAME}))
            await _msg(ws, "session")
            assert list(server._viewer_urls.values()) == [frozenset()]

    _serve(service, test, opener=opened.append, clock=lambda: clock[0])
    assert opened == [DIAR]


def test_ws_error_reply_names_the_request(tmp_path: Path) -> None:
    async def test(server: EventServer) -> None:
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "session_get", "name": "20261130T000000Z.jsonl",
                                      "drafts": True}))
            view = await _msg(ws, "session")
            assert view["error"] and view["name"] == "20261130T000000Z.jsonl"
            assert view["drafts"] is True

    _serve(SessionsService(_folder(tmp_path)), test)


def test_page_ignores_replies_that_do_not_match_the_request() -> None:
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    body = js[js.index("function renderSession(message)"):]
    guard = body.index("Boolean(message.drafts) !== showDrafts")
    assert body.index("clean(message.name) !== viewing") < body.index("if (message.error)")
    assert guard < body.index("if (message.error)")
