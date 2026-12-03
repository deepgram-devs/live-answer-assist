"""Redirect log: a local record of the questions the app couldn't answer, for later review.

Every `no_answer` card (and, in debug mode, every `no_card` DebugEvent on a question-like
utterance) is appended as one JSON line to `<dir>/<YYYY-MM-DD>.jsonl` (local date). Review the
files with `scripts/redirects_report.py`.

Privacy: records hold the card's question line (already sanitized and URL-redacted by the
engine), reason codes, the team, critic numbers and the package/FAQ/docs versions. Never keys,
raw utterances or draft links; the draft SAY and QUOTE (display-sanitized, URLs and emails as
[link]) only in debug mode. Files are local only (`.cache/` is gitignored), mode 0600 in a 0700
folder, and pruned after 30 days.

A write failure never affects the call: one warning, then the log disables itself.

Only cli.py uses this module (the engine core never writes files). It reads events, nothing else.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from live_answer_assist.events import CARD_NO_ANSWER, CardEvent, DebugEvent

DEFAULT_DIR = Path(".cache") / "redirects"
KEEP_DAYS = 30
DIR_MODE, FILE_MODE = 0o700, 0o600
FILE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.jsonl$")
UNKNOWN_REASON = "unknown (run with --debug)"
_CODE_RE = re.compile(r"[a-z0-9_]+")
# URL-like tokens: schemes, www., emails and bare domains (e.g. evil.example.com/path). A token
# never ends in sentence punctuation or a closing parenthesis, so "(see x.com/a)." keeps ")."
_URL_RE = re.compile(
    r"(?:[a-z][a-z0-9+.-]*://|www\.)\S*[^\s).,;:!?]"
    r"|[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
    r"|\b(?:[a-z0-9-]+\.)+[a-z]{2,}\b(?:[/?#](?:\S*[^\s).,;:!?])?)?",
    re.IGNORECASE,
)
LINK_PLACEHOLDER = "[link]"
_GUARD_CUT_RE = re.compile(r"\s\(|['\"‘’“”]|https?:|www\.", re.IGNORECASE)
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f​-‏ -‮⁠-⁩]")
# Question-like: a "?", a leading question/aux word (after fillers), or a request phrase.
_FILLERS = frozenset({"so", "and", "but", "also", "okay", "ok", "um", "uh", "well", "hey",
                      "right", "yeah", "hmm", "oh", "then"})
_QUESTION_WORDS = frozenset({
    "what", "what's", "whats", "how", "how's", "why", "when", "where", "where's", "which",
    "who", "whose", "does", "do", "did", "is", "are", "was", "were", "can", "could", "would",
    "will", "should", "shall", "may", "might", "has", "have", "any", "isn't", "doesn't",
    "don't", "aren't", "can't", "won't",
})
_REQUEST_RE = re.compile(
    r"\b(?:can|could|would|will) you\b|\b(?:send|share|show|give|point|tell|walk) (?:me|us)\b"
    r"|\bdo you (?:have|support|offer|know)\b|\bis there\b|\bare there\b"
    r"|\b(?:i|we) (?:need|want|'d like|would like|wonder|was wondering|were wondering)\b"
    r"|\blooking for\b|\bwondering\b|\bany (?:docs|documentation|guide|example)\b",
    re.IGNORECASE,
)

log = logging.getLogger("live_answer_assist.redirect_log")


def is_question_like(text: str) -> bool:
    """A cheap, general check: does this utterance look like a question or a request?

    Used only to decide which debug-mode `no_card` outcomes are worth logging (the writer said
    NO_CARD, but it may have missed a real question). No topic words, no FAQ phrases.
    """
    text = text.strip()
    if not text:
        return False
    if "?" in text:
        return True
    words = [w.strip(",.;:!-—").lower() for w in text.split()]
    words = [w for w in words if w]
    while words and words[0] in _FILLERS:
        words.pop(0)
    if words and words[0] in _QUESTION_WORDS:
        return True
    return _REQUEST_RE.search(text) is not None


def clean(text: str) -> str:
    """Single-line text without control or bidi characters (for the log and the report)."""
    return " ".join(_CONTROL_RE.sub(" ", text).split())


def redact_links(text: str) -> str:
    """`clean` text with every URL-like token (URL, www., email, bare domain) as "[link]"."""
    return clean(_URL_RE.sub(LINK_PLACEHOLDER, text))


def reason_code(reason: str) -> str:
    """The short code of an engine reason (its part before ':'), else 'unknown'."""
    code = reason.split(":", 1)[0].strip()
    return code if _CODE_RE.fullmatch(code) else "unknown"


def guard_code(reason: str) -> str:
    """A guard reason without its quoted draft text or URL (e.g. ``link not allowlisted`` or
    ``pricing: discount``): cut at the first URL, quote or parenthesis."""
    if " not allowlisted:" in reason:
        reason = reason.split(":", 1)[0]
    return clean(_GUARD_CUT_RE.split(reason, 1)[0]).rstrip(" :")


def docs_cache_date(folder: Path) -> str | None:
    """Local date of the newest cached docs page in `folder` (None if there is none)."""
    try:
        mtimes = [p.stat().st_mtime for p in Path(folder).glob("*.md")]
    except OSError:
        return None
    if not mtimes:
        return None
    return datetime.fromtimestamp(max(mtimes)).date().isoformat()


def prune(folder: Path, today: date, keep_days: int = KEEP_DAYS) -> list[Path]:
    """Delete `<date>.jsonl` files older than `keep_days`; other files are left alone."""
    removed: list[Path] = []
    if not folder.is_dir():
        return removed
    cutoff = today - timedelta(days=keep_days)
    for path in folder.iterdir():
        match = FILE_RE.match(path.name)
        if match is None:
            continue
        try:
            day = date.fromisoformat(match.group(1))
        except ValueError:
            continue
        if day < cutoff:
            path.unlink(missing_ok=True)
            removed.append(path)
    return removed


@dataclass(frozen=True)
class LogContext:
    """What every record carries besides the question (all non-secret, set at startup)."""

    package: str = ""
    package_version: str = ""
    faq_version: str = ""
    docs_cache_date: str | None = None
    threshold: int | None = None


class RedirectLog:
    """Appends redirect records to `<folder>/<YYYY-MM-DD>.jsonl`. Call `observe` with every
    event the core yields (in order), and `close` at the end.

    With `debug`, a no_answer card is held until its DebugEvent (same id, right after it) adds
    the reason, critic numbers and draft SAY; without debug it is written at once with the
    card's reason code. `warn(msg)` is called once if writing fails; the log is then disabled.
    """

    def __init__(
        self,
        folder: Path = DEFAULT_DIR,
        *,
        context: LogContext = LogContext(),
        debug: bool = False,
        warn: Callable[[str], None] | None = None,
        now: Callable[[], datetime] = lambda: datetime.now().astimezone(),
        keep_days: int = KEEP_DAYS,
    ) -> None:
        self.folder = Path(folder)
        self.context = context
        self.debug = debug
        self.enabled = True
        self.written = 0
        self._warn = warn
        self._now = now
        self.keep_days = keep_days
        self._pending: CardEvent | None = None

    def start(self) -> None:
        """Create the folder (0700) and prune old files. A failure disables the log."""
        try:
            self.folder.mkdir(parents=True, exist_ok=True, mode=DIR_MODE)
            os.chmod(self.folder, DIR_MODE)
            prune(self.folder, self._now().date(), self.keep_days)
        except OSError as exc:
            self._disable(exc)

    def observe(self, event: Any) -> None:
        """Record a no_answer card, or (debug) a question-like no_card DebugEvent."""
        if not self.enabled:
            return
        try:
            self._observe(event)
        except Exception as exc:  # never break the call
            self._disable(exc)

    def close(self) -> None:
        """Write a no_answer card still waiting for its DebugEvent."""
        if self._pending is not None and self.enabled:
            card, self._pending = self._pending, None
            try:
                self._write(self._card_record(card, None))
            except Exception as exc:
                self._disable(exc)

    def _observe(self, event: Any) -> None:
        if isinstance(event, DebugEvent):
            pending, self._pending = self._pending, None
            if pending is not None and pending.id == event.id:
                self._write(self._card_record(pending, event))
                return
            if pending is not None:
                self._write(self._card_record(pending, None))
            if event.outcome == "no_answer":  # its card was not seen: log from the debug info
                self._write(self._no_answer_debug_record(event))
            elif event.outcome == "no_card" and is_question_like(event.question):
                self._write(self._no_card_record(event))
            return
        self.close()  # any other event: a held card's DebugEvent isn't coming
        if isinstance(event, CardEvent) and event.kind == CARD_NO_ANSWER:
            if self.debug:
                self._pending = event
            else:
                self._write(self._card_record(event, None))

    def _base(self, kind: str, event_id: str, question: str, ask: str) -> dict[str, Any]:
        ctx = self.context
        return {
            "ts": self._now().isoformat(timespec="seconds"),
            "kind": kind,
            "id": event_id,
            "question": redact_links(question),
            "reason": UNKNOWN_REASON,
            "ask": ask,
            "critic_score": None,
            "threshold": ctx.threshold,
            "failed_checks": [],
            "guard_reasons": [],
            "debug": self.debug,
            "package": ctx.package,
            "package_version": ctx.package_version,
            "faq_version": ctx.faq_version,
            "docs_cache_date": ctx.docs_cache_date,
        }

    def _add_debug(self, record: dict[str, Any], debug: DebugEvent) -> None:
        """Reason code, critic numbers, guard codes, and the sanitized draft SAY and QUOTE
        (no links)."""
        record["reason"] = reason_code(debug.reason)
        record["critic_score"] = debug.critic_score
        record["threshold"] = debug.threshold
        record["failed_checks"] = [clean(name) for name in debug.failed_checks]
        record["guard_reasons"] = [guard_code(reason) for reason in debug.guard_reasons]
        record["draft_say"] = redact_links(debug.draft_say)  # never a URL from the draft
        record["quote"] = redact_links(debug.quote)  # the writer's QUOTE line, same redaction

    def _card_record(self, card: CardEvent, debug: DebugEvent | None) -> dict[str, Any]:
        record = self._base("no_answer", card.id, card.question, card.ask)
        if card.reason:
            record["reason"] = card.reason
        if debug is not None:
            self._add_debug(record, debug)
        return record

    def _no_answer_debug_record(self, debug: DebugEvent) -> dict[str, Any]:
        record = self._base("no_answer", debug.id, debug.question, debug.ask)
        self._add_debug(record, debug)
        return record

    def _no_card_record(self, debug: DebugEvent) -> dict[str, Any]:
        record = self._base("no_card", debug.id, debug.question, debug.ask)
        self._add_debug(record, debug)
        return record

    def _write(self, record: dict[str, Any]) -> None:
        path = self.folder / f"{self._now().date().isoformat()}.jsonl"
        line = json.dumps(record, ensure_ascii=False) + "\n"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, FILE_MODE)
        try:
            os.fchmod(fd, FILE_MODE)
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)
        self.written += 1

    def _disable(self, exc: BaseException) -> None:
        self.enabled = False
        self._pending = None
        message = f"redirect log disabled: could not write to {self.folder} ({type(exc).__name__})"
        if self._warn is None:
            log.warning("%s", message)
            return
        with contextlib.suppress(Exception):
            self._warn(message)
