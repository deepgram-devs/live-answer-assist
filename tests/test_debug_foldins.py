"""T30 fold-ins from the T29 review: no_card debug outcome, defanged rejected URLs, codes-only
INFO logs without debug, and the sales profile's min_score comment."""

from __future__ import annotations

import asyncio
import logging
import tomllib
from pathlib import Path

import pytest

from live_answer_assist.display.terminal import defang, defang_text, render_debug
from live_answer_assist.engine.core import Core
from live_answer_assist.engine.guards import reason_code
from live_answer_assist.events import DebugEvent, DraftLink
from live_answer_assist.profiles import load_profile
from tests.fakes import critic_json, is_redirect
from tests.test_debug import _core_run, _customer
from tests.test_no_answer import (  # noqa: F401  (checker is a fixture)
    DIAR,
    EVIL,
    UTTERANCE,
    _llm,
    _pipeline,
    _run,
    card_text,
    checker,
)

REPO = Path(__file__).resolve().parent.parent
LINKS = f"- Diarization — {DIAR}"
PROMISE = "We guarantee 99.99% uptime and 30% off."


# ---------- (a) no real QUESTION + drop -> outcome no_card ----------

@pytest.mark.parametrize(("say", "links", "critic"), [
    (PROMISE, "", critic_json()),                                          # commitment guard
    ("Diarization labels speakers.", f"- Secret — {EVIL}", critic_json()),  # allowlist guard
    ("Diarization labels speakers.", LINKS, critic_json(score=2)),        # under threshold
    ("Diarization labels speakers.", LINKS, critic_json(failed=("grounded",))),
    ("Diarization labels speakers.", LINKS, "garbage"),                   # critic error
    ("The approved docs don't cover this.", "", critic_json()),           # not covered
])
@pytest.mark.parametrize("question", ["none", ""])
def test_no_question_draft_dropped_is_no_card_not_error(say, links, critic, question,
                                                        checker) -> None:
    text = card_text(say, links, question=question)
    result = _run(_pipeline(_llm(text, critic), checker, debug=True), "Thanks, bye!")
    assert result.card is None
    assert result.debug.outcome == "no_card"
    assert result.debug.reason  # the drop reason is still shown


def test_same_drop_with_a_real_question_is_no_answer(checker) -> None:
    text = card_text(PROMISE, "")
    result = _run(_pipeline(_llm(text), checker, debug=True))
    assert is_redirect(result.card) and result.debug.outcome == "no_answer"


def test_core_debug_for_dropped_no_question_draft_is_no_card(checker) -> None:
    text = card_text("Diarization labels speakers.", LINKS, question="none")
    pipe = _pipeline(_llm(text, critic_json(score=2)), checker, debug=True)
    events = _core_run(Core(pipe, debug=True), [_customer("Thanks, have a great weekend!")])
    assert [type(e) for e in events] == [DebugEvent]
    assert events[0].outcome == "no_card"


def test_writer_error_and_timeout_stay_error(checker) -> None:
    result = _run(_pipeline(_llm(RuntimeError("boom")), checker, debug=True))
    assert result.card is None and result.debug.outcome == "error"

    class SlowLlm:
        async def complete(self, **kw):
            await asyncio.sleep(1)

        async def complete_with_meta(self, **kw):
            await asyncio.sleep(1)

    pipe = _pipeline(SlowLlm(), checker, debug=True, deadline_s=0.01)
    result = asyncio.run(pipe.run("[Customer] hi", "hi there friend"))
    assert result.card is None and result.debug.outcome == "error"
    assert result.reason == "timeout"


def test_exception_after_a_no_question_draft_is_error(checker) -> None:
    def broken(say, links):
        raise RuntimeError("checker broke")

    text = card_text("Diarization labels speakers.", LINKS, question="none")
    result = _run(_pipeline(_llm(text), broken, debug=True), "Thanks, bye!")
    assert result.card is None and result.debug.outcome == "error"


# ---------- (b) defang rejected URLs ----------

@pytest.mark.parametrize(("url", "expected"), [
    ("https://evil.example.com/secret-pricing", "hxxps://evil[.]example[.]com/secret-pricing"),
    ("http://evil.example.com", "hxxp://evil[.]example[.]com"),
    ("HTTPS://Evil.Example.com/A", "hxxps://Evil[.]Example[.]com/A"),
    ("ftp://files.example.com/x", "ftp[:]//files[.]example[.]com/x"),
    ("mailto:a@b.com", "mailto[:]a@b[.]com"),
    ("evil.example.com/path", "evil[.]example[.]com/path"),
    ("https://a.com/?next=https://b.com", "hxxps://a[.]com/?next=https[:]//b.com"),
    ("", ""),
])
def test_defang(url, expected) -> None:
    assert defang(url) == expected


def test_defang_text_only_touches_url_tokens() -> None:
    text = "link not allowlisted: https://evil.example.com/x; see www.evil.com and v1.2"
    assert defang_text(text) == (
        "link not allowlisted: hxxps://evil[.]example[.]com/x; see www[.]evil[.]com and v1.2"
    )


def test_render_debug_never_shows_a_linkable_rejected_url() -> None:
    event = DebugEvent(
        id="d1",
        question="Q?",
        draft_say=f"See {EVIL} for details.",
        draft_links=[DraftLink(EVIL, EVIL, False), DraftLink("Diarization", DIAR, True)],
        guard_reasons=[f"link not allowlisted: {EVIL}", f"url in answer not allowlisted: {EVIL}"],
        outcome="no_answer",
        ask="Research",
        reason=f"checks_failed: link not allowlisted: {EVIL}",
    )
    out = render_debug(event)
    assert "https://evil" not in out and "evil.example.com" not in out
    assert "hxxps://evil[.]example[.]com/secret-pricing  REJECTED" in out
    assert f"Diarization — {DIAR}" in out  # approved links stay readable


# ---------- (c) INFO logs: guard reason codes only, unless debug or -vv ----------

def test_reason_code_strips_urls_and_quoted_text() -> None:
    assert reason_code(f"link not allowlisted: {EVIL}") == "link not allowlisted"
    assert reason_code(f"url in answer not allowlisted: {EVIL}") == "url in answer not allowlisted"
    assert reason_code("pricing: percent off ('30% off')") == "pricing: percent off"
    assert reason_code("answer text must be a string") == "answer text must be a string"


def _guard_drop_logs(checker, caplog, *, debug: bool, level: int) -> str:
    caplog.set_level(level, logger="live_answer_assist")
    text = card_text(PROMISE, f"- Secret — {EVIL}\n{LINKS}")
    pipe = _pipeline(_llm(text), checker, debug=debug)
    _core_run(Core(pipe, debug=debug), [_customer(UTTERANCE)])
    return "\n".join(r.getMessage() for r in caplog.records)


def test_info_logs_without_debug_carry_reason_codes_only(checker, caplog) -> None:
    logs = _guard_drop_logs(checker, caplog, debug=False, level=logging.INFO)
    assert "card pipeline: reason=checks_failed: " in logs
    assert "link not allowlisted" in logs and "sla: " in logs and "pricing: " in logs
    assert "evil.example.com" not in logs
    assert "99.99" not in logs and "30% off" not in logs and "guarantee'" not in logs
    assert "card timing: reason=checks_failed: link not allowlisted;" in logs
    assert "no_answer card: reason=checks_failed: link not allowlisted;" in logs


@pytest.mark.parametrize(("debug", "level"), [(True, logging.INFO), (False, logging.DEBUG)])
def test_debug_or_vv_logs_keep_the_detail(checker, caplog, debug, level) -> None:
    logs = _guard_drop_logs(checker, caplog, debug=debug, level=level)
    assert f"link not allowlisted: {EVIL}" in logs


def test_non_guard_reasons_are_logged_unchanged(checker, caplog) -> None:
    caplog.set_level(logging.INFO, logger="live_answer_assist")
    _run(_pipeline(_llm(card_text("Diarization labels speakers.", LINKS), critic_json(score=2)),
                   checker))
    assert "card pipeline: reason=critic_rejected: score=2 < min_score=8" in caplog.text


# ---------- (d) sales profile documents min_score ----------

def test_sales_profile_has_commented_min_score() -> None:
    path = REPO / "profiles" / "sales" / "profile.toml"
    text = path.read_text(encoding="utf-8")
    assert "# min_score = 8" in text
    assert "min_score" not in tomllib.loads(text).get("settings", {})  # comment only
    assert load_profile("sales", REPO / "profiles").settings.get("min_score") is None
