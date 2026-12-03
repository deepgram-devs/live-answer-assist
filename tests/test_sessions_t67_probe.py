"""T67 tester probes: script output stays byte-identical on varied logs written by the T60
SessionLog writer (goldens recorded from the pre-T67 script), drafts never leak over the
WebSocket when off, draft links (even allowlisted ones) and crafted log links are never
openable, FIFOs / symlink swaps are refused, deletes are refused while a call runs, and one
malformed file doesn't take the whole list down. No network, no keys.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from live_answer_assist.events import (
    CardEvent,
    DebugEvent,
    DraftLink,
    Link,
    StatusEvent,
    TranscriptEvent,
)
from live_answer_assist.session_log import SessionLog
from live_answer_assist.session_view import SessionsService, SessionViewError
from tests.test_session_log_t60 import report
from tests.test_sessions_t67 import _msg, _serve
from tests.test_web_display import _connect, _recv, _wait_for

REPO = Path(__file__).resolve().parent.parent
GOLDEN = REPO / "tests" / "golden" / "session_report"
DIAR = "https://developers.deepgram.com/docs/diarization"
OTHER = "https://developers.deepgram.com/docs/smart-format"
EVIL = "https://evil.example.com/a"
DRAFT_SAY = "Draft says it is 0.0043 per minute"
GUARD = "guard tripped on https://bad.example.org"
QUOTE = "quoted draft sentence"
NOTE = "draft confidence note"
BASE = datetime(2026, 11, 20, 10, 0, 0, tzinfo=timezone.utc)
HEADER = {"mode": "replay", "ui": "window", "debug": True, "package": "appeng",
          "package_version": "1.2", "writer_model": "w", "critic_model": "c", "min_score": 8,
          "stt": "deepgram", "stt_model": "nova-3",
          "retrieval": {"semantic": True, "quote_check": False}, "git_commit": "abc"}


def _cust(text: str) -> TranscriptEvent:
    return TranscriptEvent("customer", text, is_final=True, utterance_end=True)


def _write(folder: Path, start: datetime, events: list[Any], header: dict[str, Any] | None = None,
           tail: bytes | None = None) -> Path:
    clock = [start]

    def now() -> datetime:
        clock[0] += timedelta(seconds=7)
        return clock[0]

    log = SessionLog(folder, now=now, keep_days=100000)
    log.start(HEADER if header is None else header)
    log.knowledge(faq_version="2026-11-01", docs_cache_date="2026-11-02")
    for event in events:
        if isinstance(event, tuple):
            log.status(*event)
        else:
            log.observe(event)
    log.close()
    assert log.path is not None
    if tail is not None:
        with open(log.path, "ab") as f:
            f.write(tail)
    return log.path


def varied_logs(folder: Path) -> list[Path]:
    """Three logs: drafts with URLs, rejected links, control chars, a redirect, an orphan
    draft, statuses; a truncated last line; junk / non-object lines and odd card links."""
    return [
        _write(folder, BASE, [
            TranscriptEvent("rep", "hello\x1b[31m there\u202e", is_final=True,
                            utterance_end=True),
            _cust("Does Nova-3 support diarization?"),
            CardEvent("c1", "Does Nova-3 support diarization?", say="Yes.",
                      links=[Link("Diar", DIAR)], confidence=0.8, latency_ms=1800),
            DebugEvent("c1", question="Q", draft_say="Yes see https://evil.example.com/x",
                       draft_links=[DraftLink("Diar", DIAR, True),
                                    DraftLink("Evil", EVIL, False)],
                       critic_score=9, critic_passes=True, outcome="card",
                       guard_reasons=[GUARD], timings={"writer_ms": 900, "latency_ms": 1800}),
            _cust("What does it cost?"),
            CardEvent("c2", "What does it cost?", kind="no_answer", ask="Account team",
                      reason="critic"),
            DebugEvent("c2", question="What does it cost?", draft_say=DRAFT_SAY,
                       draft_links=[DraftLink("Smart", OTHER, True)], quote=QUOTE,
                       critic_score=5, critic_passes=False, failed_checks=["no_commitments"],
                       outcome="no_answer", reason="score 5 < 8", confidence_level="low",
                       confidence_note=NOTE),
            DebugEvent("c3", question="orphan draft", outcome="error", reason="timeout"),
            ("listening", "info"), ("boom \x07 error", "error"),
        ]),
        _write(folder, BASE + timedelta(hours=1), [_cust("hi"), ("x", "info")],
               header={"mode": "live"},
               tail=b'{"type": "card", "id": "trunc", "question": "half'),
        _write(folder, BASE + timedelta(hours=2), [
            CardEvent("d1", "docs?", links=[Link("A", "javascript:alert(1)"),
                                            Link("B", " " + DIAR)],
                      cached=True, confidence_level="high", confidence_note="see hxxp://x"),
        ], tail=b'not json\n[1,2]\n\n{"type":"transcript","speaker":"customer",'
                b'"text":"\\u0000nul"}\n'),
    ]


# ---------- script: byte-identical to the pre-T67 script on varied logs ----------

@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("all_status", [False, True])
def test_script_matches_pre_t67_goldens(tmp_path: Path, index: int, all_status: bool) -> None:
    path = varied_logs(tmp_path / "s")[index]
    out = io.StringIO()
    assert report.main([*(["-a"] if all_status else []), str(path)], out=out) == 0
    golden = GOLDEN / f"varied_{index}{'_all' if all_status else ''}.txt"
    assert out.getvalue() == golden.read_text(encoding="utf-8")


# ---------- drafts off: nothing drafted reaches the page ----------

def test_ws_drafts_off_sends_no_draft_content(tmp_path: Path) -> None:
    folder = tmp_path / "s"
    varied_logs(folder)
    service = SessionsService(folder, allowlist=lambda: (lambda url: url in (DIAR, OTHER)))
    seen: list[str] = []

    async def test(server) -> None:
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "sessions_list"}))
            listing = await _msg(ws, "sessions")
            seen.append(json.dumps(listing))
            for s in listing["sessions"]:
                for drafts in (False, "true", 1, None):
                    await ws.send(json.dumps({"type": "session_get", "name": s["name"],
                                              "drafts": drafts}))
                    seen.append(json.dumps(await _msg(ws, "session")))
            with pytest.raises(asyncio.TimeoutError):
                seen.append(await _recv(ws, 0.2))

    _serve(service, test)
    text = "\n".join(seen)
    for secret in (DRAFT_SAY, "evil", "bad.example", QUOTE, NOTE, "Smart", OTHER,
                   '"draft"', "score 5 < 8", "timeout"):
        assert secret not in text, secret


# ---------- open: draft links and crafted log lines never become openable ----------

def test_allowlisted_draft_link_is_not_openable(tmp_path: Path) -> None:
    """Design decision: a draft link stays text even when its URL is on the
    allowlist (it was not approved for the card); only card links are openable."""
    folder = tmp_path / "s"
    first = varied_logs(folder)[0]
    service = SessionsService(folder, allowlist=lambda: (lambda url: url in (DIAR, OTHER)))
    opened: list[str] = []

    async def test(server) -> None:
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "session_get", "name": first.name,
                                      "drafts": True}))
            view = await _msg(ws, "session")
            assert OTHER in json.dumps(view)  # shown as draft text
            await ws.send(json.dumps({"type": "open", "url": OTHER}))
            await ws.send(json.dumps({"type": "open", "url": DIAR}))  # a real card link
            await _wait_for(lambda: opened)
            await asyncio.sleep(0.1)

    _serve(service, test, opener=opened.append)
    assert opened == [DIAR]


def test_crafted_log_lines_cannot_make_a_url_openable(tmp_path: Path) -> None:
    folder = tmp_path / "s"
    folder.mkdir()
    crafted = [
        {"type": "card", "id": "x", "kind": "answer", "say": "s", "links": [
            {"title": "t", "url": EVIL, "approved": True},
            {"title": "t", "url": DIAR + " "}, {"title": "t", "url": DIAR + "#x"},
            {"title": "t", "url": DIAR.upper()}, {"title": "t", "url": DIAR + "/"},
            {"title": "t", "url": "HTTPS://developers.deepgram.com/docs/diarization"},
            {"title": "t", "url": ["list"]}, "not a dict"]},
        {"type": "debug", "id": "x", "outcome": "card",
         "draft_links": [{"title": "t", "url": EVIL, "allowlisted": True, "approved": True}]},
        {"type": "debug", "id": "y", "outcome": "card", "links": [
            {"title": "t", "url": EVIL, "approved": True}]},
        {"type": "transcript", "speaker": "customer", "text": EVIL,
         "links": [{"url": EVIL, "approved": True}]},
        {"type": "status", "message": EVIL, "links": [{"url": EVIL, "approved": True}]},
    ]
    name = "20261120T100000Z.jsonl"
    (folder / name).write_text("".join(json.dumps(r) + "\n" for r in crafted))
    service = SessionsService(folder, allowlist=lambda: (lambda url: url == DIAR))
    opened: list[str] = []
    tries = [EVIL, DIAR + " ", DIAR + "#x", DIAR.upper(), DIAR + "/",
             "HTTPS://developers.deepgram.com/docs/diarization", DIAR]

    async def test(server) -> None:
        async with _connect(server) as ws:
            for drafts in (False, True):
                await ws.send(json.dumps({"type": "session_get", "name": name,
                                          "drafts": drafts}))
                view = await _msg(ws, "session")
                assert "entries" in view, view
            for url in tries:
                await ws.send(json.dumps({"type": "open", "url": url}))
            await asyncio.sleep(0.2)

    _serve(service, test, opener=opened.append)
    assert opened == []  # no logged card link equals DIAR exactly


# ---------- files: FIFO, symlink swap after listing, busy delete ----------

def test_fifo_named_like_a_session_is_not_listed_read_or_deleted(tmp_path: Path) -> None:
    folder = tmp_path / "s"
    varied_logs(folder)
    fifo = folder / "20261130T000000Z.jsonl"
    os.mkfifo(fifo)
    service = SessionsService(folder)
    assert fifo.name not in [s["name"] for s in service.snapshot()["sessions"]]
    with pytest.raises(SessionViewError):
        service.view(fifo.name)
    service._names = lambda: [fifo.name]  # as if it was listed a moment ago
    with pytest.raises(SessionViewError):
        service.view(fifo.name)  # O_NONBLOCK + not a regular file: no hang
    with pytest.raises(SessionViewError):
        service.delete(fifo.name)
    assert fifo.exists()


def test_symlink_swapped_in_after_listing_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "s"
    path = varied_logs(folder)[0]
    outside = tmp_path / "secret.jsonl"
    outside.write_text('{"type":"transcript","speaker":"customer","text":"SECRET"}\n')
    service = SessionsService(folder)
    assert path.name in service._names()
    service._names = lambda: [path.name]
    path.unlink()
    path.symlink_to(outside)
    with pytest.raises(SessionViewError):
        service.view(path.name)
    with pytest.raises(SessionViewError):
        service.delete(path.name)
    assert outside.exists() and path.is_symlink()


def test_ws_delete_refused_while_a_call_runs(tmp_path: Path) -> None:
    folder = tmp_path / "s"
    paths = varied_logs(folder)
    busy = [True]
    service = SessionsService(folder, busy=lambda: busy[0])

    async def test(server) -> None:
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "session_delete", "name": paths[0].name}))
            listing = await _msg(ws, "sessions")
            assert listing["error"] == "stop the call before deleting a session"
            assert len(listing["sessions"]) == 3

    _serve(service, test)
    assert all(p.exists() for p in paths)


def test_huge_single_line_is_capped_not_read_whole(tmp_path: Path) -> None:
    folder = tmp_path / "s"
    folder.mkdir()
    name = "20261120T100000Z.jsonl"
    (folder / name).write_bytes(b'{"type":"transcript","text":"' + b"x" * 3000 + b'"}')
    service = SessionsService(folder, max_file_bytes=1000)
    view = service.view(name)
    assert view["entries"] == [] and view["truncated"] is True
    assert service.snapshot()["sessions"][0]["truncated"] is True


# ---------- malformed files: one bad file must not take the list down ----------

MALFORMED = {
    "deep_nesting": b"[" * 200000 + b"\n",
    "huge_int": b'{"type":"card","confidence":' + b"1" * 5000 + b"}\n",
}


@pytest.mark.parametrize("kind", sorted(MALFORMED))
def test_one_malformed_file_does_not_break_the_list(tmp_path: Path, kind: str) -> None:
    folder = tmp_path / "s"
    good = varied_logs(folder)
    bad = folder / "20261130T000000Z.jsonl"
    bad.write_bytes(MALFORMED[kind])
    snap = SessionsService(folder).snapshot()
    names = [s["name"] for s in snap["sessions"]]
    assert bad.name in names and all(p.name in names for p in good)


@pytest.mark.parametrize("kind", sorted(MALFORMED))
def test_malformed_file_view_is_a_short_error_over_ws(tmp_path: Path, kind: str) -> None:
    folder = tmp_path / "s"
    folder.mkdir()
    bad = folder / "20261130T000000Z.jsonl"
    bad.write_bytes(MALFORMED[kind])

    async def test(server) -> None:
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "session_get", "name": bad.name}))
            view = await _msg(ws, "session")
            # (retry 1) the bad line is skipped and counted; the view itself still works
            assert "error" not in view and view["entries"] == [] and view["skipped"] == 1

    _serve(SessionsService(folder), test)


def test_regenerate_helper_is_deterministic(tmp_path: Path) -> None:
    a = [p.read_bytes() for p in varied_logs(tmp_path / "a")]
    b = [p.read_bytes() for p in varied_logs(tmp_path / "b")]
    assert a == b
    shutil.rmtree(tmp_path / "a")


# ---------- retry 1: per-page viewer URLs, re-check at open, per-entry tolerance ----------

def _two_page_setup(tmp_path: Path):
    folder = tmp_path / "s"
    first = varied_logs(folder)[0]
    allowed = {DIAR, OTHER}
    service = SessionsService(folder, allowlist=lambda: (lambda url: url in allowed))
    return first, allowed, service


def test_viewer_urls_are_per_page_and_dropped_on_disconnect(tmp_path: Path) -> None:
    first, _, service = _two_page_setup(tmp_path)
    opened: list[str] = []

    async def test(server) -> None:
        async with _connect(server) as viewer, _connect(server) as other:
            await viewer.send(json.dumps({"type": "session_get", "name": first.name}))
            await _msg(viewer, "session")
            # the other page never viewed the session: it can't open its links
            await other.send(json.dumps({"type": "open", "url": DIAR}))
            await asyncio.sleep(0.2)
            assert opened == []
            assert len(server._viewer_urls) == 1
        await _wait_for(lambda: not server._viewer_urls)  # both pages gone: nothing kept
        async with _connect(server) as again:
            await again.send(json.dumps({"type": "open", "url": DIAR}))
            await asyncio.sleep(0.2)

    _serve(service, test, opener=opened.append)
    assert opened == []


def test_viewer_urls_replaced_by_the_next_view(tmp_path: Path) -> None:
    folder = tmp_path / "s"
    first, _, third = varied_logs(folder)
    service = SessionsService(folder, allowlist=lambda: (lambda url: url == DIAR))
    opened: list[str] = []

    async def test(server) -> None:
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "session_get", "name": first.name}))
            await _msg(ws, "session")
            # the third log's links are `javascript:` and " "+DIAR: nothing approved there
            await ws.send(json.dumps({"type": "session_get", "name": third.name}))
            await _msg(ws, "session")
            await ws.send(json.dumps({"type": "open", "url": DIAR}))
            await asyncio.sleep(0.2)
            # an error view also clears the page's links
            await ws.send(json.dumps({"type": "session_get", "name": first.name}))
            await _msg(ws, "session")
            await ws.send(json.dumps({"type": "session_get", "name": "../x.jsonl"}))
            err = await _msg(ws, "session")
            assert "error" in err
            await ws.send(json.dumps({"type": "open", "url": DIAR}))
            await asyncio.sleep(0.2)

    _serve(service, test, opener=opened.append)
    assert opened == []


def test_url_removed_from_allowlist_after_viewing_is_not_opened(tmp_path: Path) -> None:
    first, allowed, service = _two_page_setup(tmp_path)
    opened: list[str] = []

    async def test(server) -> None:
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "session_get", "name": first.name}))
            view = await _msg(ws, "session")
            assert view["entries"][2]["links"][0]["approved"] is True
            allowed.discard(DIAR)  # e.g. the user removed an added URL (T65)
            await ws.send(json.dumps({"type": "open", "url": DIAR}))
            await asyncio.sleep(0.3)

    _serve(service, test, opener=opened.append)
    assert opened == []


def test_recheck_allowlist_error_means_not_opened(tmp_path: Path) -> None:
    folder = tmp_path / "s"
    first = varied_logs(folder)[0]
    state = {"broken": False}

    def allowlist():
        if state["broken"]:
            raise RuntimeError("sources.csv unreadable")
        return lambda url: url == DIAR

    service = SessionsService(folder, allowlist=allowlist)
    opened: list[str] = []

    async def test(server) -> None:
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "session_get", "name": first.name}))
            await _msg(ws, "session")
            state["broken"] = True
            await ws.send(json.dumps({"type": "open", "url": DIAR}))
            await asyncio.sleep(0.3)

    _serve(service, test, opener=opened.append)
    assert opened == []


def test_viewed_link_still_on_allowlist_opens_once(tmp_path: Path) -> None:
    first, _, service = _two_page_setup(tmp_path)
    opened: list[str] = []

    async def test(server) -> None:
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "session_get", "name": first.name}))
            await _msg(ws, "session")
            for _ in range(3):
                await ws.send(json.dumps({"type": "open", "url": DIAR}))
            await _wait_for(lambda: opened)
            await asyncio.sleep(0.1)

    _serve(service, test, opener=opened.append)
    assert opened == [DIAR]


def test_draft_link_no_longer_allowlisted_is_defanged(tmp_path: Path) -> None:
    folder = tmp_path / "s"
    first = varied_logs(folder)[0]  # logged with allowlisted=True for DIAR and OTHER
    service = SessionsService(folder, allowlist=lambda: (lambda url: url == DIAR))
    view = service.view(first.name, True)
    drafts = [e["draft"] for e in view["entries"] if "draft" in e]
    links = [link for d in drafts for link in d["links"]]
    assert {"title": "Smart", "url": "hxxps://developers[.]deepgram[.]com/docs/smart-format",
            "rejected": True} in links
    assert {"title": "Diar", "url": DIAR, "rejected": False} in links
    assert OTHER not in json.dumps(view) and EVIL not in json.dumps(view)
    # a forged allowlisted flag in the log is not trusted either
    for check in (None, lambda url: False):
        view = SessionsService(folder, allowlist=(lambda c=check: c) if check else None
                               ).view(first.name, True)
        assert DIAR not in json.dumps(view) and OTHER not in json.dumps(view)


WRONG_TYPES = [
    {"type": "card", "id": "a", "links": 5},
    {"type": "card", "id": "b", "links": "https://evil.example.com"},
    {"type": "card", "id": "c", "links": [{"url": 5, "title": {"x": 1}}]},
    {"type": "card", "id": "d", "say": ["x"], "question": {"q": 1}, "kind": 7, "confidence": "hi",
     "latency_ms": "slow", "confidence_level": 3, "cached": "yes"},
    {"type": "card", "id": "e", "kind": "no_answer", "ask": [1], "reason": None},
    {"type": "debug", "id": "f", "timings": [1], "failed_checks": 3},
    {"type": "debug", "id": "g", "draft_links": 5, "guard_reasons": 7, "critic_score": [1]},
    {"type": "debug", "id": "h", "timings": {"x": [1]}, "critic_passes": "yes", "threshold": None},
    {"type": "transcript", "speaker": ["customer"], "text": {"t": 1}, "ts": 5},
    {"type": "status", "state": None, "message": ["m"], "ts": "2026-11-20T10:00:05"},
    {"type": "card", "id": {"unhashable": 1}},
    {"type": "debug", "id": ["x"], "draft_say": 1.5},
    {"type": "transcript", "speaker": "customer", "text": "still shown",
     "ts": "2026-11-20T10:00:09Z"},
]


@pytest.mark.parametrize("drafts", [False, True])
def test_wrong_types_skip_only_the_bad_entries(tmp_path: Path, drafts: bool) -> None:
    folder = tmp_path / "s"
    folder.mkdir()
    name = "20261120T100000Z.jsonl"
    header = {"type": "session", "ts": "2026-11-20T10:00:00Z", "retrieval": ["x"],
              "package": {"p": 1}}
    lines = [header, *WRONG_TYPES]
    (folder / name).write_text("".join(json.dumps(r) + "\n" for r in lines))
    service = SessionsService(folder, allowlist=lambda: (lambda url: url == DIAR))
    snap = service.snapshot()
    assert [s["name"] for s in snap["sessions"]] == [name]
    view = service.view(name, drafts)
    text = json.dumps(view)
    assert "error" not in view
    assert view["entries"][-1]["text"] == "still shown"
    assert view["bad_entries"] + len(view["entries"]) == len(WRONG_TYPES)
    assert "evil.example.com" not in text
    assert all(link.get("approved") is not True
               for e in view["entries"] for link in e.get("links") or [])
    json.loads(text)  # the reply is valid JSON (no NaN etc.)


def test_wrong_types_over_ws_give_a_view_not_an_error(tmp_path: Path) -> None:
    folder = tmp_path / "s"
    folder.mkdir()
    name = "20261120T100000Z.jsonl"
    (folder / name).write_text("".join(json.dumps(r) + "\n" for r in WRONG_TYPES)
                               + '{"type":"session","ts":"2026-11-20T10:00:00"}\n'
                               + '{"type":"transcript","speaker":"customer","text":"z",'
                               '"ts":"2026-11-20T10:00:01Z"}\n')  # naive start, aware entry

    async def test(server) -> None:
        async with _connect(server) as ws:
            await ws.send(json.dumps({"type": "session_get", "name": name, "drafts": True}))
            view = await _msg(ws, "session")
            assert "error" not in view and view["name"] == name
            await ws.send(json.dumps({"type": "sessions_list"}))
            listing = await _msg(ws, "sessions")
            assert listing["sessions"][0]["name"] == name and "error" not in listing

    _serve(SessionsService(folder), test)


@pytest.mark.parametrize("name", ["２０２６１１２０T１００００0Z.jsonl",
                                  "20261120T100000Z-١.jsonl", "٢٠٢٦١١٢٠T١٠٠٠٠٠Z.jsonl"])
def test_non_ascii_digits_are_refused(name: str, tmp_path: Path) -> None:
    from live_answer_assist.session_view import valid_name
    with pytest.raises(SessionViewError):
        valid_name(name)
