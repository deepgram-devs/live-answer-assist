"""T37: redirect log (no_answer cards, and debug-mode question-like no_card outcomes, appended to
`.cache/redirects/<date>.jsonl`) and `scripts/redirects_report.py`. Mocked LLM, no network."""

from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import os
import stat
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from live_answer_assist import cli
from live_answer_assist.engine.answer import redirect_reason
from live_answer_assist.engine.core import Core, aiter_events
from live_answer_assist.events import CardEvent, DebugEvent, EventError, Link, TranscriptEvent
from live_answer_assist.redirect_log import (
    UNKNOWN_REASON,
    LogContext,
    RedirectLog,
    guard_code,
    is_question_like,
    prune,
    redact_links,
)
from live_answer_assist.engine import guards
from live_answer_assist.engine.docs_index import DOCS_CACHE_VERSION
from live_answer_assist.engine.sources import Allowlist, load_sources
from live_answer_assist.packages import LoadedFaq
from tests.fakes import FakeLlm, critic_json
from tests.test_no_answer import DIAR, EVIL, _llm, _pipeline, card_text, checker  # noqa: F401

REPO = Path(__file__).resolve().parent.parent
NOW = datetime(2026, 11, 17, 10, 30).astimezone()
DRAFT_SAY = "Nova-3 drops fillers because of a secret internal reason."
QUESTION = "Does Nova-3 drop Japanese filler words?"
CONTEXT = LogContext(package="appeng", package_version="1", faq_version="2026-11-10-abc",
                     docs_cache_date="2026-11-15", threshold=8)


def _load_report():
    spec = importlib.util.spec_from_file_location(
        "redirects_report", REPO / "scripts" / "redirects_report.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["redirects_report"] = module
    spec.loader.exec_module(module)
    return module


report = _load_report()


def _events(*customer: str) -> list[TranscriptEvent]:
    return [TranscriptEvent(speaker="customer", text=t, is_final=True, utterance_end=True)
            for t in customer]


def _core_events(pipe, debug: bool, *utterances: str) -> list[CardEvent | DebugEvent]:
    async def collect():
        core = Core(pipe, debug=debug)
        return [e async for e in core.run(aiter_events(_events(*utterances)))]

    return asyncio.run(asyncio.wait_for(collect(), timeout=5))


def _log(folder: Path, debug: bool = False, warn=None) -> RedirectLog:
    redirects = RedirectLog(folder, context=CONTEXT, debug=debug, warn=warn, now=lambda: NOW)
    redirects.start()
    return redirects


def _records(folder: Path) -> list[dict[str, Any]]:
    path = folder / f"{NOW.date().isoformat()}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _feed(folder: Path, events, debug: bool) -> list[dict[str, Any]]:
    redirects = _log(folder, debug=debug)
    for event in events:
        redirects.observe(event)
    redirects.close()
    return _records(folder)


# ---------- reason code on the no_answer card ----------

@pytest.mark.parametrize(("reason", "code"), [
    ("critic_rejected: score=6 < min_score=8", "critic_rejected"),
    ("checks_failed: link not allowlisted: https://evil.example.com", "checks_failed"),
    ("not_covered", "not_covered"),
    ("critic_stop:max_tokens", "critic_stop"),
    ("timeout", "timeout"),
    ("Weird: text", "unknown"),
    ("", "unknown"),
])
def test_redirect_reason_is_a_code(reason: str, code: str) -> None:
    assert redirect_reason(reason) == code


def test_card_reason_must_be_a_code() -> None:
    CardEvent(id="x", question="q", kind="no_answer", reason="not_covered")
    with pytest.raises(EventError, match="reason"):
        CardEvent(id="x", question="q", kind="no_answer", reason="critic_rejected: score=6")
    assert CardEvent.from_json(CardEvent(id="x", question="q").to_json()).reason == ""


def test_no_answer_card_carries_reason_code_without_debug(checker) -> None:
    pipe = _pipeline(_llm(card_text(DRAFT_SAY), critic_json(score=6, passes=False)), checker)
    [card] = _core_events(pipe, False, QUESTION)
    assert card.kind == "no_answer" and card.reason == "critic_rejected"


def test_answer_card_has_empty_reason(checker) -> None:
    pipe = _pipeline(_llm(card_text("Diarization is on with diarize=true.")), checker)
    [card] = _core_events(pipe, False, QUESTION)
    assert card.kind == "answer" and card.reason == ""


# ---------- logging no_answer cards ----------

def test_no_answer_logged_without_debug_has_no_draft(tmp_path: Path, checker) -> None:
    pipe = _pipeline(_llm(card_text(DRAFT_SAY, f"- Diarization — {DIAR}"),
                          critic_json(score=6, passes=False)), checker)
    events = _core_events(pipe, False, QUESTION)
    [record] = _feed(tmp_path, events, debug=False)
    card = events[0]
    assert record["kind"] == "no_answer" and record["id"] == card.id
    assert record["question"] == card.question
    assert record["reason"] == "critic_rejected"
    assert record["ask"] == "Research"
    assert record["threshold"] == 8 and record["critic_score"] is None
    assert (record["package"], record["package_version"]) == ("appeng", "1")
    assert record["faq_version"] == "2026-11-10-abc"
    assert record["docs_cache_date"] == "2026-11-15"
    assert record["debug"] is False
    assert "draft_say" not in record
    text = (tmp_path / f"{NOW.date()}.jsonl").read_text(encoding="utf-8")
    assert "secret internal reason" not in text and DIAR not in text
    assert record["ts"].startswith("2026-11-17T10:30:00")


def test_no_answer_without_reason_code_is_unknown(tmp_path: Path) -> None:
    card = CardEvent(id="c1", question=QUESTION, kind="no_answer", ask="Support")
    [record] = _feed(tmp_path, [card], debug=False)
    assert record["reason"] == UNKNOWN_REASON


def test_answer_cards_are_not_logged(tmp_path: Path) -> None:
    card = CardEvent(id="c1", question=QUESTION, say="Yes.")
    assert _feed(tmp_path, [card], debug=False) == []
    assert _feed(tmp_path, [card], debug=True) == []


def test_no_answer_logged_with_debug_has_scores_and_draft_say_never_links(
    tmp_path: Path, checker
) -> None:
    pipe = _pipeline(_llm(card_text(DRAFT_SAY, f"- Diarization — {DIAR}"),
                          critic_json(score=6, passes=False, failed=("grounded",))),
                     checker, debug=True, min_score=7)
    events = _core_events(pipe, True, QUESTION)
    assert [type(e) for e in events] == [CardEvent, DebugEvent]
    [record] = _feed(tmp_path, events, debug=True)
    assert record["kind"] == "no_answer" and record["id"] == events[0].id
    assert record["reason"] == "critic_rejected"
    assert record["critic_score"] == 6 and record["threshold"] == 7
    assert record["failed_checks"] == ["grounded"]
    assert record["draft_say"] == DRAFT_SAY
    assert record["debug"] is True
    text = (tmp_path / f"{NOW.date()}.jsonl").read_text(encoding="utf-8")
    assert DIAR not in text and "Diarization —" not in text


def test_debug_guard_reasons_are_codes_without_urls(tmp_path: Path, checker) -> None:
    pipe = _pipeline(_llm(card_text(DRAFT_SAY, f"- Secret — {EVIL}")), checker, debug=True)
    events = _core_events(pipe, True, QUESTION)
    [record] = _feed(tmp_path, events, debug=True)
    assert record["reason"] == "checks_failed"
    assert record["guard_reasons"] == ["link not allowlisted"]
    text = (tmp_path / f"{NOW.date()}.jsonl").read_text(encoding="utf-8")
    assert "evil.example.com" not in text


@pytest.mark.parametrize(("reason", "code"), [
    ("link not allowlisted: https://evil.example.com/x", "link not allowlisted"),
    ("url in answer not allowlisted: https://e.example.com", "url in answer not allowlisted"),
    ("pricing: discount ('20% off for you')", "pricing: discount"),
    ("roadmap: date (\"in Q3\")", "roadmap: date"),
    ("something odd https://x.example.com", "something odd"),
])
def test_guard_code_drops_draft_text(reason: str, code: str) -> None:
    assert guard_code(reason) == code


def test_debug_card_without_debug_event_is_flushed_on_close(tmp_path: Path) -> None:
    card = CardEvent(id="c1", question=QUESTION, kind="no_answer", ask="Support",
                     reason="timeout")
    [record] = _feed(tmp_path, [card], debug=True)
    assert record["reason"] == "timeout" and "draft_say" not in record


def test_debug_card_with_other_debug_event_is_logged_alone(tmp_path: Path) -> None:
    card = CardEvent(id="c1", question=QUESTION, kind="no_answer", reason="error")
    other = DebugEvent(id="c2", question="thanks", outcome="no_card", reason="no_card")
    [record] = _feed(tmp_path, [card, other], debug=True)
    assert record["id"] == "c1" and "draft_say" not in record


def test_debug_draft_say_urls_are_redacted(tmp_path: Path, checker) -> None:
    say = "Pricing is at https://evil.example.com/secret-pricing for you."
    pipe = _pipeline(_llm(card_text(say)), checker, debug=True)
    events = _core_events(pipe, True, QUESTION)
    assert events[1].draft_say == say  # the DebugEvent itself keeps it (debug panel)
    [record] = _feed(tmp_path, events, debug=True)
    assert record["draft_say"] == "Pricing is at [link] for you."
    assert record["guard_reasons"] == ["url in answer not allowlisted"]
    text = (tmp_path / f"{NOW.date()}.jsonl").read_text(encoding="utf-8")
    assert "evil.example.com" not in text and "secret-pricing" not in text


def test_debug_draft_say_bare_domains_and_emails_are_redacted(tmp_path: Path, checker) -> None:
    say = "Email sales@evil.example.com or see evil.example.com/pricing and www.evil.example.org."
    pipe = _pipeline(_llm(card_text(say), critic_json(score=3, passes=False)), checker,
                     debug=True)
    [record] = _feed(tmp_path, _core_events(pipe, True, QUESTION), debug=True)
    assert "evil" not in (tmp_path / f"{NOW.date()}.jsonl").read_text(encoding="utf-8")
    assert record["draft_say"].count("[link]") == 3


@pytest.mark.parametrize("text", [
    "Nova-3.5 handles e.g. Spanish, i.e. most of it.", "Set diarize=true on v1/listen.",
])
def test_redact_links_keeps_ordinary_text(text: str) -> None:
    assert redact_links(text) == text


def test_guard_reason_format_matches_engine_reason_code() -> None:
    """guard_code (redirect log) and guards.reason_code (engine INFO logs) must agree on every
    real guard reason, so the two can't drift apart silently."""
    allowlist = Allowlist(load_sources(REPO / "sources.csv"))
    links = [Link("Evil", EVIL)]
    check = guards.check_card(
        "We can give you 20% off, see https://evil.example.com/deal.", links, allowlist)
    assert len(check.reasons) >= 3
    for reason in check.reasons:
        code = guard_code(reason)
        assert code == guards.reason_code(reason), reason
        assert "evil" not in code and "20%" not in code


def test_debug_no_answer_event_without_card_is_logged(tmp_path: Path) -> None:
    event = DebugEvent(id="d1", question=QUESTION, ask="Research", outcome="no_answer",
                       reason="critic_rejected: score=5 < min_score=8", critic_score=5,
                       draft_say="see https://evil.example.com")
    [record] = _feed(tmp_path, [event], debug=True)
    assert record["kind"] == "no_answer" and record["id"] == "d1"
    assert record["reason"] == "critic_rejected" and record["critic_score"] == 5
    assert record["draft_say"] == "see [link]"


# ---------- debug-mode no_card on question-like utterances ----------

@pytest.mark.parametrize("text", [
    "Does it support speaker labels",
    "so how do we get word timestamps",
    "Can you send me the docs on that",
    "We were wondering about Spanish support.",
    "okay, is there a limit on file size",
    "what about streaming?",
])
def test_question_like(text: str) -> None:
    assert is_question_like(text)


@pytest.mark.parametrize("text", [
    "", "Thanks, that sounds great.", "Okay cool.", "We tried it last week and it worked.",
    "I'm good, thanks for having us",
])
def test_not_question_like(text: str) -> None:
    assert not is_question_like(text)


def test_no_card_logged_only_with_debug(tmp_path: Path, checker) -> None:
    question = "Does it support speaker labels in the browser?"
    for debug in (False, True):
        pipe = _pipeline(_llm("NO_CARD"), checker, debug=debug)
        events = _core_events(pipe, debug, question)
        folder = tmp_path / str(debug)
        records = _feed(folder, events, debug=debug)
        if not debug:
            assert events == [] and records == []
        else:
            [record] = records
            assert record["kind"] == "no_card" and record["reason"] == "no_card"
            assert record["question"] == question
            assert record["draft_say"] == ""


def test_small_talk_no_card_not_logged_even_with_debug(tmp_path: Path, checker) -> None:
    pipe = _pipeline(_llm("NO_CARD"), checker, debug=True)
    events = _core_events(pipe, True, "Thanks, that sounds great.")
    assert [e.outcome for e in events] == ["no_card"]
    assert _feed(tmp_path, events, debug=True) == []


def test_error_outcome_not_logged(tmp_path: Path) -> None:
    event = DebugEvent(id="d1", question="Does it scale?", outcome="error", reason="error")
    assert _feed(tmp_path, [event], debug=True) == []


# ---------- files: permissions, pruning, failures ----------

def test_permissions_dir_0700_file_0600(tmp_path: Path) -> None:
    folder = tmp_path / "redirects"
    folder.mkdir(mode=0o755)
    os.chmod(folder, 0o755)
    _feed(folder, [CardEvent(id="c1", question=QUESTION, kind="no_answer")], debug=False)
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    path = folder / f"{NOW.date()}.jsonl"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_records_append(tmp_path: Path) -> None:
    cards = [CardEvent(id=f"c{i}", question=f"Q{i}?", kind="no_answer") for i in range(3)]
    _feed(tmp_path, cards[:2], debug=False)
    records = _feed(tmp_path, cards[2:], debug=False)
    assert [r["id"] for r in records] == ["c0", "c1", "c2"]


def test_prune_removes_only_old_dated_files(tmp_path: Path) -> None:
    today = date(2026, 11, 17)
    old = tmp_path / f"{today - timedelta(days=31)}.jsonl"
    edge = tmp_path / f"{today - timedelta(days=30)}.jsonl"
    new = tmp_path / f"{today}.jsonl"
    other = tmp_path / "notes.txt"
    bad = tmp_path / "2026-13-45.jsonl"
    for path in (old, edge, new, other, bad):
        path.write_text("{}\n")
    removed = prune(tmp_path, today)
    assert removed == [old]
    assert not old.exists() and edge.exists() and new.exists()
    assert other.exists() and bad.exists()


def test_start_prunes_old_files(tmp_path: Path) -> None:
    old = tmp_path / f"{NOW.date() - timedelta(days=40)}.jsonl"
    old.write_text("{}\n")
    _log(tmp_path)
    assert not old.exists()


def test_start_failure_disables_with_one_warning(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    warnings: list[str] = []
    redirects = _log(blocker / "redirects", warn=warnings.append)
    assert not redirects.enabled and len(warnings) == 1
    redirects.observe(CardEvent(id="c1", question=QUESTION, kind="no_answer"))
    assert len(warnings) == 1


def test_write_failure_warns_once_then_disables(tmp_path: Path) -> None:
    warnings: list[str] = []
    folder = tmp_path / "redirects"
    redirects = _log(folder, warn=warnings.append)
    os.chmod(folder, 0o500)  # read-only: the file can't be created
    try:
        for i in range(3):
            redirects.observe(CardEvent(id=f"c{i}", question=QUESTION, kind="no_answer"))
    finally:
        os.chmod(folder, 0o700)
    assert not redirects.enabled
    assert len(warnings) == 1 and "redirect log disabled" in warnings[0]
    assert QUESTION not in warnings[0]


def test_failing_warn_callback_never_raises(tmp_path: Path) -> None:
    def boom(_: str) -> None:
        raise RuntimeError("display gone")

    redirects = _log(tmp_path / "f", warn=boom)
    redirects._write = lambda record: (_ for _ in ()).throw(OSError("disk full"))
    redirects.observe(CardEvent(id="c1", question=QUESTION, kind="no_answer"))
    assert not redirects.enabled


def test_control_characters_are_cleaned(tmp_path: Path) -> None:
    card = CardEvent(id="c1", question="Does it\x1b[31m work‮?", kind="no_answer")
    [record] = _feed(tmp_path, [card], debug=False)
    assert record["question"] == "Does it [31m work ?"


# ---------- cli wiring ----------

REDIRECT_LLM = FakeLlm(handler=lambda call: (
    critic_json(score=5, passes=False) if "# Card to review" in call.user
    else card_text(DRAFT_SAY, question="Can you send me the diarization docs?")))


def _cli_files(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.jsonl")) if folder.is_dir() else []


def test_cli_logs_redirect_without_keys(cli_replay, monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "AnthropicLlm", lambda api_key, **kw: REDIRECT_LLM)
    assert cli.main(cli_replay["argv"]()) == 0
    out = capsys.readouterr().out
    assert "No approved answer" in out
    assert "logged locally" in out
    [path] = _cli_files(cli.REDIRECTS_DIR)
    text = path.read_text(encoding="utf-8")
    [record] = [json.loads(line) for line in text.splitlines()]
    assert record["question"] == "Can you send me the diarization docs?"
    assert record["reason"] == "critic_rejected"
    assert record["package"] == "appeng"
    for secret in ("dg-test-key", "an-test-key"):
        assert secret not in text
    assert "secret internal reason" not in text


def test_cli_record_has_faq_version_and_docs_cache_date(
    cli_replay, monkeypatch, tmp_path
) -> None:
    docs = tmp_path / "cache" / f"docs-{DOCS_CACHE_VERSION}"
    docs.mkdir(parents=True)
    page = docs / "page.md"
    page.write_text("cached page")
    stamp = datetime(2026, 11, 12, 12, 0).timestamp()
    os.utime(page, (stamp, stamp))
    faq = LoadedFaq(rows=[], version="2026-11-10-abc123", synced_at=datetime.now().astimezone(),
                    row_count=0)
    monkeypatch.setattr(cli, "read_faq", lambda path: faq)
    monkeypatch.setattr(cli, "AnthropicLlm", lambda api_key, **kw: REDIRECT_LLM)
    assert cli.main(cli_replay["argv"]()) == 0
    [path] = _cli_files(cli.REDIRECTS_DIR)
    [record] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert record["faq_version"] == "2026-11-10-abc123"
    assert record["docs_cache_date"] == "2026-11-12"
    assert record["threshold"] == 8


def test_cli_debug_logs_draft_say(cli_replay, monkeypatch) -> None:
    monkeypatch.setattr(cli, "AnthropicLlm", lambda api_key, **kw: REDIRECT_LLM)
    assert cli.main(cli_replay["argv"]("--debug")) == 0
    [path] = _cli_files(cli.REDIRECTS_DIR)
    [record] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert record["draft_say"] == DRAFT_SAY and record["critic_score"] == 5


def test_cli_no_redirect_log_writes_nothing(cli_replay, monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "AnthropicLlm", lambda api_key, **kw: REDIRECT_LLM)
    assert cli.main(cli_replay["argv"]("--no-redirect-log")) == 0
    out = capsys.readouterr().out
    assert "No approved answer" in out and "logged locally" not in out
    assert not cli.REDIRECTS_DIR.exists()


def test_cli_answer_card_writes_nothing(cli_replay) -> None:
    assert cli.main(cli_replay["argv"]()) == 0
    assert _cli_files(cli.REDIRECTS_DIR) == []


def test_cli_unwritable_log_does_not_break_call(cli_replay, monkeypatch, tmp_path, capsys) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("x")
    monkeypatch.setattr(cli, "REDIRECTS_DIR", blocker / "redirects")
    monkeypatch.setattr(cli, "AnthropicLlm", lambda api_key, **kw: REDIRECT_LLM)
    assert cli.main(cli_replay["argv"]()) == 0
    out = capsys.readouterr().out
    assert out.count("redirect log disabled") == 1
    assert "No approved answer" in out


def test_parser_redirect_log_default_on() -> None:
    parser = cli.build_parser()
    assert parser.parse_args(["--live"]).redirect_log is True
    assert parser.parse_args(["--live", "--no-redirect-log"]).redirect_log is False


# ---------- report ----------

def _write_day(folder: Path, day: str, records: list[dict[str, Any]]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r) for r in records]
    (folder / f"{day}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _rec(question: str, reason: str = "not_covered", kind: str = "no_answer",
         ask: str = "Research", **extra: Any) -> dict[str, Any]:
    return {"question": question, "reason": reason, "kind": kind, "ask": ask, **extra}


def _report_json(folder: Path, *argv: str, today: date = date(2026, 11, 17)) -> dict[str, Any]:
    out = io.StringIO()
    old, sys.stdout = sys.stdout, out
    try:
        assert report.main(["--dir", str(folder), "-j", *argv], today=today) == 0
    finally:
        sys.stdout = old
    return json.loads(out.getvalue())


def test_report_groups_by_reason_and_topic(tmp_path: Path) -> None:
    _write_day(tmp_path, "2026-11-16", [
        _rec("Does Nova-3 support diarization?", "critic_rejected"),
        _rec("Does Nova-3 support diarization?", "critic_rejected"),
        _rec("Can my voice agent call functions?"),
        _rec("What is the weather like?", "no_card", kind="no_card"),
        _rec("Anything", "timeout", topic="Custom topic"),
    ])
    (tmp_path / "2026-11-17.jsonl").write_text("not json\n[1]\n", encoding="utf-8")
    data = _report_json(tmp_path)
    assert data["records"] == 5 and data["skipped_lines"] == 2 and data["files"] == 2
    by_reason = data["by_reason"]
    assert list(by_reason) == ["critic_rejected", "no_card", "not_covered", "timeout"]
    [diar] = by_reason["critic_rejected"]["questions"]
    assert diar["count"] == 2 and by_reason["critic_rejected"]["count"] == 2
    topics = data["by_topic"]
    assert topics["Speech-to-text"]["count"] == 2
    assert topics["Voice Agent"]["questions"][0]["question"] == \
        "Can my voice agent call functions?"
    assert topics["Other"]["questions"][0]["question"] == "What is the weather like?"
    assert "Custom topic" in topics


def test_report_date_range(tmp_path: Path) -> None:
    _write_day(tmp_path, "2026-11-01", [_rec("Old?")])
    _write_day(tmp_path, "2026-11-10", [_rec("Mid?")])
    _write_day(tmp_path, "2026-11-17", [_rec("New?")])
    assert _report_json(tmp_path)["records"] == 1  # last 7 days
    assert _report_json(tmp_path, "-d", "8")["records"] == 2
    data = _report_json(tmp_path, "-s", "2026-11-01", "-u", "2026-11-10")
    assert data["records"] == 2 and (data["since"], data["until"]) == ("2026-11-01", "2026-11-10")


def test_report_bad_range_is_usage_error(tmp_path: Path, capsys) -> None:
    assert report.main(["--dir", str(tmp_path), "-s", "2026-11-10", "-u", "2026-11-01"]) == 2
    with pytest.raises(SystemExit):
        report.main(["-s", "yesterday"])


def test_report_text_output(tmp_path: Path, capsys) -> None:
    _write_day(tmp_path, "2026-11-17", [
        _rec("Does Nova-3 support\x1b diarization?", "critic_rejected"),
        _rec("What is the weather like?", "no_card", kind="no_card", ask=""),
    ])
    assert report.main(["--dir", str(tmp_path)], today=date(2026, 11, 17)) == 0
    out = capsys.readouterr().out
    assert "2 record(s)" in out
    assert "By reason" in out and "By topic" in out
    assert "critic_rejected (1)" in out
    assert "- Does Nova-3 support diarization?  [ask: Research]" in out
    assert "- What is the weather like?  [no_card]" in out
    assert "\x1b" not in out


def test_report_empty(tmp_path: Path, capsys) -> None:
    assert report.main(["--dir", str(tmp_path / "missing")]) == 0
    assert "nothing to review" in capsys.readouterr().out
