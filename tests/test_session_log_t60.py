"""T60: opt-in session log (`--session-log`, one JSONL file per run in .cache/sessions/) and
`scripts/session_report.py`. Mocked LLM and STT, no network, no keys."""

from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import logging
import os
import stat
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from live_answer_assist import cli
from live_answer_assist.events import (
    CardEvent,
    DebugEvent,
    DraftLink,
    Link,
    StatusEvent,
    TranscriptEvent,
    parse_event,
)
from live_answer_assist.profiles import ProfileError, parse_profile
from live_answer_assist.session_log import (
    DIR_MODE,
    FILE_MODE,
    SessionLog,
    is_logged_transcript,
    prune,
)
from tests.conftest import CLI_DIAR, CLI_QUESTION
from tests.fakes import FakeLlm, critic_json
from tests.test_cli import _restore_logging  # noqa: F401
from tests.test_no_answer import card_text

REPO = Path(__file__).resolve().parent.parent
FIXTURE = REPO / "tests" / "fixtures" / "sessions" / "20261129T103000Z.jsonl"
NOW = datetime(2026, 11, 29, 10, 30, 0, tzinfo=timezone.utc)
FAKE_DG = "dg-fake-key-0123456789abcdef"
FAKE_AN = "sk-ant-fake-key-0123456789abcdef"
DRAFT_SAY = "Nova-3 drops fillers because of a secret internal reason."


def _load_report():
    spec = importlib.util.spec_from_file_location(
        "session_report", REPO / "scripts" / "session_report.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["session_report"] = module
    spec.loader.exec_module(module)
    return module


report = _load_report()


def _log(folder: Path, now: datetime = NOW, **kw: Any) -> SessionLog:
    return SessionLog(folder, now=lambda: now, **kw)


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _card() -> CardEvent:
    return CardEvent(id="c1", question="Does Nova-3 support diarization?",
                     say="Yes, set diarize=true.", links=[Link("Speaker Diarization", CLI_DIAR)],
                     confidence=0.6, latency_ms=1800.0, utterance="does nova three diarize",
                     confidence_level="medium", confidence_note="check PCI scope")


def _debug() -> DebugEvent:
    return DebugEvent(id="c1", question="Does Nova-3 support diarization?",
                      draft_say="Yes, set diarize=true.",
                      draft_links=[DraftLink("Speaker Diarization", CLI_DIAR, True),
                                   DraftLink("Evil", "https://evil.example.com/x", False)],
                      ask="Research", critic_score=9, threshold=8, critic_passes=True,
                      outcome="card", reason="card", timings={"writer_ms": 800.0},
                      confidence_level="medium", confidence_note="check PCI scope")


# ---------- SessionLog ----------

def test_start_creates_private_file_with_header(tmp_path: Path) -> None:
    folder = tmp_path / "sessions"
    log = _log(folder)
    log.start({"package": "appeng", "min_score": 8})
    log.close()
    assert log.path == folder / "20261129T103000Z.jsonl"
    assert stat.S_IMODE(folder.stat().st_mode) == DIR_MODE
    assert stat.S_IMODE(log.path.stat().st_mode) == FILE_MODE
    [header] = _lines(log.path)
    assert header == {"ts": "2026-11-29T10:30:00.000Z", "type": "session", "v": 1,
                      "package": "appeng", "min_score": 8}


def test_same_second_runs_get_separate_files(tmp_path: Path) -> None:
    first, second = _log(tmp_path), _log(tmp_path)
    first.start({})
    second.start({})
    assert first.path != second.path and second.path.name == "20261129T103000Z-2.jsonl"


def test_events_round_trip(tmp_path: Path) -> None:
    log = _log(tmp_path)
    log.start({})
    events = [
        TranscriptEvent(speaker="customer", text="Does it diarize?", is_final=True,
                        utterance_end=True, start=1.0, end=2.5),
        _card(),
        _debug(),
        CardEvent(id="c2", question="Why?", kind="no_answer", ask="Research",
                  reason="critic_rejected"),
        StatusEvent(message="listening", state="listening"),
    ]
    for event in events:
        log.observe(event)
    log.status("error: RuntimeError", "error")
    log.knowledge(faq_version="v1", docs_cache_date="2026-11-28")
    log.close()
    records = _lines(log.path)
    assert all("ts" in record for record in records)
    decoded = [parse_event(json.dumps({k: v for k, v in r.items() if k != "ts"}))
               for r in records[1:6]]
    assert decoded == events
    assert records[6]["type"] == "status" and records[6]["state"] == "error"
    assert records[7] == {"ts": records[7]["ts"], "type": "knowledge", "v": 1,
                          "faq_version": "v1", "docs_cache_date": "2026-11-28"}
    assert records[3]["confidence_note"] == "check PCI scope"  # T61: the debug event has it


def test_transcript_interims_are_not_logged(tmp_path: Path) -> None:
    log = _log(tmp_path)
    log.start({})
    interim = TranscriptEvent(speaker="customer", text="does it", is_final=False)
    segment = TranscriptEvent(speaker="customer", text="does it dia", is_final=True)
    blank = TranscriptEvent(speaker="rep", text="  ", is_final=True, utterance_end=True)
    final = TranscriptEvent(speaker="rep", text="Hi there", is_final=True, utterance_end=True)
    for event in (interim, segment, blank, final):
        log.observe(event)
    log.close()
    assert [r.get("text") for r in _lines(log.path)[1:]] == ["Hi there"]
    assert not is_logged_transcript(interim) and is_logged_transcript(final)


def test_secret_values_are_never_written(tmp_path: Path) -> None:
    log = _log(tmp_path, secrets=[FAKE_DG, FAKE_AN, "", "short"])
    log.start({"note": f"key {FAKE_AN}"})
    log.status(f"bad key {FAKE_DG}")
    log.close()
    text = log.path.read_text(encoding="utf-8")
    assert FAKE_DG not in text and FAKE_AN not in text
    assert text.count("***") == 2


def test_prune_removes_only_old_session_files(tmp_path: Path) -> None:
    old = NOW - timedelta(days=31)
    names = {
        old.strftime("%Y%m%dT%H%M%SZ") + ".jsonl": False,
        old.strftime("%Y%m%dT%H%M%SZ") + "-2.jsonl": False,
        (NOW - timedelta(days=29)).strftime("%Y%m%dT%H%M%SZ") + ".jsonl": True,
        "notes.jsonl": True,
        "20200101.jsonl": True,
    }
    for name in names:
        (tmp_path / name).write_text("{}\n")
    removed = prune(tmp_path, NOW)
    assert len(removed) == 2
    assert {p.name for p in tmp_path.iterdir()} == {n for n, kept in names.items() if kept}


def test_start_prunes_old_files(tmp_path: Path) -> None:
    stale = tmp_path / "20261001T000000Z.jsonl"
    tmp_path.mkdir(exist_ok=True)
    stale.write_text("{}\n")
    _log(tmp_path).start({})
    assert not stale.exists()


def test_write_failure_warns_once_then_disables(tmp_path: Path) -> None:
    warnings: list[str] = []
    blocker = tmp_path / "file"
    blocker.write_text("not a folder")
    log = _log(blocker / "sessions", warn=warnings.append)
    log.start({})
    log.observe(_card())
    log.status("x")
    assert not log.enabled and len(warnings) == 1
    assert warnings[0].startswith("session log disabled")


def test_closed_log_never_raises(tmp_path: Path) -> None:
    warnings: list[str] = []
    log = _log(tmp_path, warn=warnings.append)
    log.start({})
    log.close()
    log.observe(_card())  # the file is closed: one warning, then disabled
    log.observe(_card())
    assert not log.enabled and len(warnings) == 1


# ---------- flag and profile precedence ----------

def _profile(settings: dict[str, Any]):
    return parse_profile("t", REPO / "profiles" / "appeng", {
        "description": "t", "audience_prompt": "../../prompts/audience_appeng.md",
        "sources": "../../sources.csv", "settings": settings})


def test_session_log_precedence_flag_profile_default() -> None:
    parser = cli.build_parser()
    base = ["--replay", "x.wav"]
    assert cli.apply_profile(parser.parse_args(base), _profile({}), {}).session_log is False
    on = _profile({"session_log": True})
    assert cli.apply_profile(parser.parse_args(base), on, {}).session_log is True
    args = parser.parse_args([*base, "--no-session-log"])
    assert cli.apply_profile(args, on, {}).session_log is False
    args = parser.parse_args([*base, "--session-log"])
    assert cli.apply_profile(args, _profile({"session_log": False}), {}).session_log is True


def test_profile_session_log_must_be_bool() -> None:
    with pytest.raises(ProfileError, match="session_log must be true or false"):
        _profile({"session_log": "yes"})


def test_shipped_profiles_leave_session_log_off() -> None:
    parser = cli.build_parser()
    for name in ("appeng", "sales"):
        profile = cli.load_profile(name, REPO / "profiles")
        args = cli.apply_profile(parser.parse_args(["--replay", "x.wav"]), profile, {})
        assert args.session_log is False


# ---------- cli wiring ----------

REDIRECT_LLM = FakeLlm(handler=lambda call: (
    critic_json(score=5, passes=False) if "# Card to review" in call.user
    else card_text(DRAFT_SAY, question="Can you send me the diarization docs?")))


def _session_files() -> list[Path]:
    folder = cli.SESSIONS_DIR
    return sorted(folder.glob("*.jsonl")) if folder.is_dir() else []


@pytest.fixture
def fake_keys(cli_replay, monkeypatch) -> dict[str, Any]:
    monkeypatch.setenv("DEEPGRAM_API_KEY", FAKE_DG)
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_AN)
    cli_replay["stt"].events = [
        TranscriptEvent(speaker="rep", text="Thanks for joining.", is_final=True,
                        utterance_end=True, start=0.0, end=1.0),
        TranscriptEvent(speaker="customer", text="Can you send", is_final=False),
        TranscriptEvent(speaker="customer", text=CLI_QUESTION, is_final=True,
                        utterance_end=True, start=1.5, end=3.0),
    ]
    return cli_replay


def test_default_writes_no_session_log(fake_keys, capsys) -> None:
    assert cli.main(fake_keys["argv"]()) == 0
    assert _session_files() == []
    assert "session log" not in capsys.readouterr().out


def test_session_log_without_debug_logs_drafts_but_never_shows_them(
    fake_keys, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(cli, "AnthropicLlm", lambda api_key, **kw: REDIRECT_LLM)
    assert cli.main(fake_keys["argv"]("--session-log")) == 0
    out = capsys.readouterr().out
    assert "No approved answer" in out
    assert "DEBUG" not in out and DRAFT_SAY not in out  # no debug panel on screen
    assert "session log on:" in out
    [path] = _session_files()
    assert stat.S_IMODE(path.stat().st_mode) == FILE_MODE
    text = path.read_text(encoding="utf-8")
    assert FAKE_DG not in text and FAKE_AN not in text
    records = _lines(path)
    header = records[0]
    assert header["type"] == "session" and header["debug"] is False
    assert header["package"] == "appeng" and header["min_score"] == 8
    assert header["writer_model"] == "claude-haiku-5-5"
    assert set(header["retrieval"]) >= {"semantic", "quote_check", "answer_cache"}
    assert "git_commit" in header
    types = [r["type"] for r in records]
    assert "knowledge" in types
    transcripts = [r for r in records if r["type"] == "transcript"]
    assert [(t["speaker"], t["text"]) for t in transcripts] == [
        ("rep", "Thanks for joining."), ("customer", CLI_QUESTION)]
    [card] = [r for r in records if r["type"] == "card"]
    [debug] = [r for r in records if r["type"] == "debug"]
    assert card["kind"] == "no_answer" and card["reason"] == "critic_rejected"
    assert debug["id"] == card["id"] and debug["draft_say"] == DRAFT_SAY
    assert debug["critic_score"] == 5 and debug["threshold"] == 8
    assert debug["outcome"] == "no_answer"
    assert debug["confidence_level"] == "low"
    assert debug["confidence_note"] == "check with the team"
    statuses = [r for r in records if r["type"] == "status"]
    assert any(s["state"] == "listening" for s in statuses)
    assert statuses[-1]["message"] == "replay finished"
    # the redirect log is unchanged by the session log: no draft without --debug
    [redirects] = sorted(cli.REDIRECTS_DIR.glob("*.jsonl"))
    assert DRAFT_SAY not in redirects.read_text(encoding="utf-8")


def test_session_log_with_debug_shows_and_logs(fake_keys, monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "AnthropicLlm", lambda api_key, **kw: REDIRECT_LLM)
    assert cli.main(fake_keys["argv"]("--session-log", "--debug")) == 0
    out = capsys.readouterr().out
    assert "DEBUG — draft, not approved" in out and DRAFT_SAY in out
    [path] = _session_files()
    records = _lines(path)
    assert records[0]["debug"] is True
    assert sum(r["type"] == "debug" for r in records) == 1


def test_answer_card_logged_with_confidence(fake_keys) -> None:
    assert cli.main(fake_keys["argv"]("--session-log")) == 0
    [path] = _session_files()
    [card] = [r for r in _lines(path) if r["type"] == "card"]
    assert card["kind"] == "answer" and card["confidence_level"] == "high"
    assert "confidence_note" not in card  # "CONFIDENCE: High — none" -> no note


class _RecordingDisplay:
    def __init__(self) -> None:
        self.shown: list[Any] = []
        self.statuses: list[str] = []

    def show(self, event: Any) -> None:
        self.shown.append(event)

    def status(self, msg: str, state: str = "info") -> None:
        self.statuses.append(msg)


def test_any_display_gets_no_debug_events_without_debug(fake_keys, monkeypatch) -> None:
    monkeypatch.setattr(cli, "AnthropicLlm", lambda api_key, **kw: REDIRECT_LLM)
    parser = cli.build_parser()
    args = parser.parse_args(fake_keys["argv"]("--session-log"))
    package = cli.resolve_package("appeng", cli.default_packages_dir(),
                                  cli.default_profiles_dir())
    cli.apply_package(args, package, {})
    display = _RecordingDisplay()
    asyncio.run(cli.run(args, {"DEEPGRAM_API_KEY": FAKE_DG, "ANTHROPIC_API_KEY": FAKE_AN},
                        display))
    assert display.shown and not any(isinstance(e, DebugEvent) for e in display.shown)
    [path] = _session_files()
    assert any(r["type"] == "debug" for r in _lines(path))


def test_engine_debug_stays_off_without_session_log_or_debug(fake_keys, monkeypatch) -> None:
    built: list[bool] = []
    real = cli.Core

    def spy(*args: Any, **kw: Any):
        built.append(kw["debug"])
        return real(*args, **kw)

    monkeypatch.setattr(cli, "Core", spy)
    assert cli.main(fake_keys["argv"]()) == 0
    assert cli.main(fake_keys["argv"]("--session-log")) == 0
    assert built == [False, True]


def test_unwritable_session_log_does_not_break_call(fake_keys, monkeypatch, tmp_path,
                                                    capsys) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("x")
    monkeypatch.setattr(cli, "SESSIONS_DIR", blocker / "sessions")
    assert cli.main(fake_keys["argv"]("--session-log")) == 0
    out = capsys.readouterr().out
    assert "session log disabled" in out and "ANSWER:" in out


def test_run_error_is_logged_by_type_only(fake_keys, monkeypatch) -> None:
    async def boom(*args: Any, **kw: Any):
        raise RuntimeError(f"failed with {FAKE_AN}")

    monkeypatch.setattr(cli, "load_docs_index", boom)
    assert cli.main(fake_keys["argv"]("--session-log")) == cli.EXIT_ERROR
    [path] = _session_files()
    text = path.read_text(encoding="utf-8")
    assert FAKE_AN not in text
    assert _lines(path)[-1]["message"] == "error: RuntimeError"


def test_session_header_has_no_keys_env_or_brief(fake_keys, monkeypatch) -> None:
    monkeypatch.setenv("SOME_SECRET_ENV", "env-value-should-not-appear")
    assert cli.main(fake_keys["argv"]("--session-log", "--brief-text", "Acme, PCI scope")) == 0
    [path] = _session_files()
    text = path.read_text(encoding="utf-8")
    for absent in (FAKE_DG, FAKE_AN, "env-value-should-not-appear", "Acme, PCI scope",
                   "DEEPGRAM_API_KEY", "ANTHROPIC_API_KEY"):
        assert absent not in text


# ---------- report ----------

def _report(*argv: str) -> tuple[int, str]:
    out = io.StringIO()
    code = report.main(list(argv), out=out)
    return code, out.getvalue()


def test_report_on_fixture() -> None:
    code, text = _report(str(FIXTURE))
    assert code == 0
    lines = text.splitlines()
    assert lines[0] == FIXTURE.name
    assert "package appeng 1 · writer claude-haiku-5-5" in text
    assert "FAQ 2026-11-10-abc · docs cache 2026-11-28" in text
    assert "[00:02] You       Thanks for joining." in lines
    assert "[00:05] Customer  Does Nova-3 support diarization?" in lines
    # answer card + its draft
    assert "[00:07] CARD answer · Q: Does Nova-3 support diarization?" in lines
    assert "          Answer: Yes, set diarize=true for pre-recorded and streaming." in lines
    assert "          Score: 9 / threshold 8 · critic passes: yes" in lines
    assert "          Confidence: Medium · check PCI scope" in lines
    assert "          Latency: 1.8s" in lines
    # redirect card + draft with a rejected link (never clickable) and failed checks
    assert "CARD no_answer · Q: Why is Japanese accuracy lower?" in text
    assert "No approved answer — ask: Research (reason critic_rejected)" in text
    assert "          Outcome: no_answer (critic_rejected: failed checks=grounded)" in lines
    assert "          Failed checks: grounded" in lines
    assert "hxxps://evil[.]example[.]com/x  REJECTED" in text
    assert "https://evil.example.com" not in text
    # no_card draft without a card
    assert "DRAFT no_card · Q: How's the weather?" in text
    # status lines only with -a; errors always
    assert "ERROR     error: RuntimeError" in text
    assert "status    listening" not in text
    _, everything = _report(str(FIXTURE), "-a")
    assert "status    listening (Ctrl-C to stop)" in everything


def test_report_latest_picks_newest(tmp_path: Path) -> None:
    for name in ("20261101T000000Z.jsonl", "20261129T103000Z.jsonl", "zzz.jsonl"):
        (tmp_path / name).write_text(FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
    code, text = _report("--dir", str(tmp_path))
    assert code == 0 and text.splitlines()[0] == "20261129T103000Z.jsonl"
    code, text = _report("-l", "--dir", str(tmp_path))
    assert code == 0 and text.splitlines()[0] == "20261129T103000Z.jsonl"


def test_report_missing_and_bad_lines(tmp_path: Path, capsys) -> None:
    code, _ = _report("--dir", str(tmp_path / "none"))
    assert code == 1
    path = tmp_path / "20261129T103000Z.jsonl"
    path.write_text('not json\n[1]\n{"type": "transcript", "speaker": "rep", "text": "hi\\u001b[31m"}\n')
    code, text = _report(str(path))
    assert code == 0 and "(2 unreadable line(s) skipped)" in text
    assert "\x1b" not in text and "(no session header)" in text


def test_report_rejects_file_and_latest(tmp_path: Path) -> None:
    code, _ = _report(str(FIXTURE), "-l")
    assert code == 2


def test_fixture_is_a_real_session_log() -> None:
    """The committed fixture parses with the real event classes (it is what the app writes)."""
    for record in _lines(FIXTURE):
        if record["type"] in ("transcript", "card", "debug", "status"):
            parse_event(json.dumps({k: v for k, v in record.items() if k != "ts"}))


GUARD_LLM = FakeLlm(handler=lambda call: (
    critic_json() if "# Card to review" in call.user
    else card_text("We can offer you a 20% discount on Nova-3 at https://evil.example.com/deal.",
                   links="- Deal — https://evil.example.com/deal",
                   question="Can you send me the diarization docs?")))


def _verbose_run(fake_keys, monkeypatch, capsys, caplog, *extra: str) -> tuple[str, str]:
    """Run with -v; return (stdout, every INFO+ log message, i.e. what -v puts on stderr)."""
    monkeypatch.setattr(cli, "AnthropicLlm", lambda api_key, **kw: GUARD_LLM)
    with caplog.at_level(logging.INFO, logger="live_answer_assist"):
        assert cli.main(fake_keys["argv"]("-v", *extra)) == 0
    captured = capsys.readouterr()
    logs = "\n".join(r.getMessage() for r in caplog.records) + captured.err
    return captured.out, logs


def test_session_log_with_verbose_logs_only_reason_codes(
    fake_keys, monkeypatch, capsys, caplog, _restore_logging  # noqa: F811
) -> None:
    """--session-log builds DebugEvents, but without --debug the -v INFO logs (stderr, the
    same terminal as the cards) keep reason codes only: no draft text, no rejected URL."""
    out, logs = _verbose_run(fake_keys, monkeypatch, capsys, caplog, "--session-log")
    assert "No approved answer" in out
    assert "reason=checks_failed: link not allowlisted" in logs  # codes are logged
    for leak in ("evil.example.com", "20% discount"):
        assert leak not in logs and leak not in out
    [path] = _session_files()  # the draft and guard details are in the local log only
    [debug] = [r for r in _lines(path) if r["type"] == "debug"]
    assert debug["guard_reasons"] and any("evil.example.com" in r for r in debug["guard_reasons"])


def test_debug_still_logs_full_reasons(
    fake_keys, monkeypatch, capsys, caplog, _restore_logging  # noqa: F811
) -> None:
    """Control for the test above: --debug (testing only) keeps the full reasons in -v logs."""
    _, logs = _verbose_run(fake_keys, monkeypatch, capsys, caplog, "--session-log", "--debug")
    assert "evil.example.com" in logs
