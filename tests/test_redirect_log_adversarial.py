"""T37 adversarial checks (tester): what can and can't reach the redirect log.

Mocked LLM, no network. Complements tests/test_redirect_log.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from live_answer_assist import cli
from live_answer_assist.events import CardEvent, DebugEvent, EventError
from tests.fakes import FakeLlm, critic_json
from tests.test_no_answer import DIAR, EVIL, _llm, _pipeline, card_text, checker  # noqa: F401
from tests.test_redirect_log import NOW, _core_events, _feed

EMAIL = "jane.doe@customer-corp.example"
URL_Q = "Can you send https://secret.customer-corp.example/wiki to me?"


def _text(folder: Path) -> str:
    return (folder / f"{NOW.date()}.jsonl").read_text(encoding="utf-8")


# ---------- without --debug: nothing but question line + codes ----------

@pytest.mark.parametrize("critic", [
    critic_json(score=6, passes=False),
    critic_json(score=9, passes=True, failed=("grounded",)),
])
def test_no_debug_log_has_no_draft_links_utterance_or_urls(tmp_path: Path, checker,
                                                           critic) -> None:
    say = f"See https://leak.example.org/x or mail {EMAIL} for a secret draft."
    question = f"Can you send {EVIL} and mail {EMAIL}?"
    pipe = _pipeline(_llm(card_text(say, f"- Diar — {DIAR}\n- Evil — {EVIL}",
                                    question=question), critic), checker)
    events = _core_events(pipe, False, f"raw utterance {URL_Q} {EMAIL}")
    assert [e.kind for e in events] == ["no_answer"]
    [record] = _feed(tmp_path, events, debug=False)
    text = _text(tmp_path)
    for leak in ("leak.example.org", EMAIL, "customer-corp", "evil.example.com", DIAR,
                 "secret draft", "raw utterance", "https://", "http://", "@"):
        assert leak not in text, leak
    assert "[link]" in record["question"]
    assert "draft_say" not in record
    assert set(record) == {
        "ts", "kind", "id", "question", "reason", "ask", "critic_score", "threshold",
        "failed_checks", "guard_reasons", "debug", "package", "package_version",
        "faq_version", "docs_cache_date",
    }
    assert record["critic_score"] is None and record["guard_reasons"] == []


def test_no_debug_question_falls_back_to_redacted_utterance(tmp_path: Path, checker) -> None:
    """Writer QUESTION is only a URL: it redacts to [link] (non-empty), never the raw URL."""
    pipe = _pipeline(_llm(card_text("x", question="https://q.example.net/a"),
                          critic_json(score=3, passes=False)), checker)
    events = _core_events(pipe, False, URL_Q)
    [record] = _feed(tmp_path, events, debug=False)
    assert "example" not in _text(tmp_path)
    assert record["question"]


def test_no_answer_card_cannot_carry_draft_fields() -> None:
    """The event itself refuses say/links on a no_answer card, so none can reach the log."""
    with pytest.raises(EventError):
        CardEvent(id="c1", question="Q?", kind="no_answer", say="draft secret", reason="error")
    with pytest.raises(EventError):
        CardEvent(id="c1", question="Q?", kind="no_answer", reason="error",
                  links=[{"title": "T", "url": EVIL}])


def test_no_debug_raw_utterance_never_logged(tmp_path: Path) -> None:
    card = CardEvent(id="c1", question="Q?", kind="no_answer", utterance=URL_Q, reason="error")
    _feed(tmp_path, [card], debug=False)
    assert "customer-corp" not in _text(tmp_path)


def test_no_debug_ignores_debug_events(tmp_path: Path) -> None:
    """A stray DebugEvent without debug mode: no_card outcomes are logged (by design only
    debug produces them), but never their draft links."""
    event = DebugEvent(id="d1", question="How does it work?", outcome="no_card",
                       reason="no_card", draft_links=[{"title": "T", "url": EVIL,
                                                       "allowlisted": False}])
    records = _feed(tmp_path, [event], debug=False)
    assert "evil" not in (_text(tmp_path) if records else "")


# ---------- with --debug: draft SAY yes, draft links / guard URLs never ----------

def test_debug_draft_links_and_guard_urls_never_logged(tmp_path: Path, checker) -> None:
    pipe = _pipeline(_llm(card_text("Use diarize=true.", f"- Diar — {DIAR}\n- Evil — {EVIL}"),
                          critic_json(score=9, passes=True)), checker, debug=True)
    events = _core_events(pipe, True, "Does it support diarization?")
    [record] = _feed(tmp_path, events, debug=True)
    text = _text(tmp_path)
    assert record["reason"] == "checks_failed"
    assert "evil.example.com" not in text and DIAR not in text
    assert "draft_links" not in record


def test_debug_commitment_guard_quote_not_logged(tmp_path: Path, checker) -> None:
    say = "We can give you a 20% discount if you sign this quarter."
    pipe = _pipeline(_llm(card_text(say)), checker, debug=True)
    events = _core_events(pipe, True, "Can we get a discount?")
    [record] = _feed(tmp_path, events, debug=True)
    assert record["reason"] == "checks_failed"
    for g in record["guard_reasons"]:
        assert "20%" not in g and "'" not in g and "(" not in g


def test_debug_no_card_record_question_is_redacted(tmp_path: Path, checker) -> None:
    pipe = _pipeline(_llm("NO_CARD"), checker, debug=True)
    events = _core_events(pipe, True, f"How do I reach {EMAIL} at {URL_Q}")
    [record] = _feed(tmp_path, events, debug=True)
    assert record["kind"] == "no_card"
    text = _text(tmp_path)
    assert EMAIL not in text and "customer-corp" not in text and "https://" not in text


def test_debug_draft_say_urls_and_emails_are_redacted(tmp_path: Path, checker) -> None:
    """With --debug the draft SAY is logged, but never a URL, bare domain or email from it."""
    say = f"See https://leak.example.org/x, www.leak2.example.org or docs.leak3.io, mail {EMAIL}."
    pipe = _pipeline(_llm(card_text(say), critic_json(score=6, passes=False)), checker,
                     debug=True)
    events = _core_events(pipe, True, "Does Nova-3 drop fillers?")
    [record] = _feed(tmp_path, events, debug=True)
    text = _text(tmp_path)
    for leak in ("leak.example.org", "leak2", "leak3", EMAIL, "customer-corp", "https://"):
        assert leak not in text, leak
    assert "[link]" in record["draft_say"]


# ---------- CardEvent.reason ----------

@pytest.mark.parametrize("bad", ["Critic", "a b", "x:y", "https://e.com", 5, None])
def test_card_reason_rejects_non_codes(bad) -> None:
    with pytest.raises(EventError):
        CardEvent(id="x", question="q", kind="no_answer", reason=bad)


def test_card_reason_round_trip_and_old_reader() -> None:
    card = CardEvent(id="x", question="q", kind="no_answer", ask="Support",
                     reason="critic_rejected")
    assert CardEvent.from_json(card.to_json()) == card
    data = json.loads(card.to_json())
    data.pop("reason")
    assert CardEvent.from_dict(data).reason == ""  # old writer -> new reader
    data["reason"] = "not_covered"
    data["future_field"] = 1  # new writer -> reader ignores unknown keys
    assert CardEvent.from_dict(data).reason == "not_covered"
    with pytest.raises(EventError):
        CardEvent.from_dict({**data, "reason": "Bad Reason: draft"})


# ---------- cli: web paths go through run() ----------

def test_run_web_logs_redirects(cli_replay, monkeypatch) -> None:
    """--ui browser (and window, which calls run_web) log through the same run()."""
    import asyncio

    from live_answer_assist.display.web.server import EventServer, WebDisplay

    monkeypatch.setattr(cli, "AnthropicLlm", lambda api_key, **kw: FakeLlm(handler=lambda c: (
        critic_json(score=5, passes=False) if "# Card to review" in c.user
        else card_text("draft", question="Can you send the docs?"))))
    from tests.fakes import FakeKeychain

    parser = cli.build_parser()
    args = parser.parse_args(cli_replay["argv"]("--ui", "browser"))
    cli.check_args(parser, args)
    args.brief_notes, args.brief_edits = "", cli.BriefEdits()
    calls = cli.UiCalls(args, environ=cli.os.environ,
                        store=cli.SettingsStore(environ=cli.os.environ), keystore=FakeKeychain())
    calls.display = WebDisplay(EventServer(calls=calls.controller), echo=lambda *a, **k: None)
    asyncio.run(cli.run_app(calls, open_page=lambda url: None, autostart=True))
    files = sorted(cli.REDIRECTS_DIR.glob("*.jsonl"))
    assert len(files) == 1
    [record] = [json.loads(x) for x in files[0].read_text(encoding="utf-8").splitlines()]
    assert record["question"] == "Can you send the docs?"
    assert "dg-test-key" not in files[0].read_text() and "draft" not in record
