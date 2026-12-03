"""Session log (opt-in, ``--session-log``): one JSONL file per run with everything the call
produced, for reviewing a session afterwards with ``scripts/session_report.py``.

`<dir>/<UTC timestamp>.jsonl`, one JSON object per line, each with a `ts` (UTC, ISO 8601):
- a `session` header (package, models, threshold, retrieval settings, git commit; never keys or
  environment values), and a `knowledge` record once the FAQ/docs versions are known;
- transcript turns of both speakers (finished utterances only, never interim results);
- every CardEvent (answer and no_answer) and every DebugEvent (draft SAY, draft links with their
  allowlisted flag, critic score, threshold, failed checks, guard reasons, outcome, reason,
  confidence + note, timings), as the event's own JSON, so `parse_event` reads them back;
- status and error lines (StatusEvents).

Privacy: this stores what the customer said (and the rep), locally only (`.cache/` is
gitignored), mode 0600 in a 0700 folder; off by default; files older than 30 days are deleted at
startup. Any configured secret value that somehow reaches a line is replaced by "***".

A write failure never affects the call: one warning, then the log disables itself.

Only cli.py uses this module (the engine core never writes files). It reads events, nothing else.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from live_answer_assist.events import CardEvent, DebugEvent, StatusEvent, TranscriptEvent

DEFAULT_DIR = Path(".cache") / "sessions"
KEEP_DAYS = 30
DIR_MODE, FILE_MODE = 0o700, 0o600
# File name: the run's UTC start time (no colons, sorts by time), e.g. 20261129T103000Z.jsonl;
# a second run in the same second gets a "-2" suffix.
NAME_FORMAT = "%Y%m%dT%H%M%SZ"
FILE_RE = re.compile(r"^(\d{8}T\d{6}Z)(?:-\d+)?\.jsonl$")
SESSION, KNOWLEDGE = "session", "knowledge"
REDACTED = "***"
# Shorter "secrets" are ignored: replacing them would mangle ordinary text.
MIN_SECRET_LEN = 8

log = logging.getLogger("live_answer_assist.session_log")


def _utc(now: datetime) -> datetime:
    return now.astimezone(timezone.utc)


def prune(folder: Path, now: datetime, keep_days: int = KEEP_DAYS) -> list[Path]:
    """Delete session files whose start time is more than `keep_days` before `now`; other
    files are left alone."""
    removed: list[Path] = []
    if not folder.is_dir():
        return removed
    cutoff = _utc(now) - timedelta(days=keep_days)
    for path in folder.iterdir():
        match = FILE_RE.match(path.name)
        if match is None:
            continue
        try:
            started = datetime.strptime(match.group(1), NAME_FORMAT).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        if started < cutoff:
            path.unlink(missing_ok=True)
            removed.append(path)
    return removed


def is_logged_transcript(event: TranscriptEvent) -> bool:
    """Only finished turns are logged (they carry the whole utterance); never interims."""
    return event.is_final and event.utterance_end and bool(event.text.strip())


class SessionLog:
    """Writes one run's events to `<folder>/<UTC start time>.jsonl`.

    Call `start(header)` once, then `observe(event)` for every transcript turn, card, debug and
    status event, and `close()` at the end. `secrets` are values (e.g. API keys) that must never
    appear in the file: any line containing one has it replaced by "***". `warn(msg)` is called
    once if writing fails; the log is then disabled.
    """

    def __init__(
        self,
        folder: Path = DEFAULT_DIR,
        *,
        secrets: Iterable[str] = (),
        warn: Callable[[str], None] | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        keep_days: int = KEEP_DAYS,
    ) -> None:
        self.folder = Path(folder)
        self.path: Path | None = None
        self.enabled = True
        self.written = 0
        self.keep_days = keep_days
        self._secrets = [s for s in secrets if len(s) >= MIN_SECRET_LEN]
        self._warn = warn
        self._now = now
        self._fd: int | None = None

    def start(self, header: dict[str, Any]) -> None:
        """Create the folder (0700), prune old files, create this run's file (0600) and write
        the `session` header. A failure disables the log."""
        try:
            self.folder.mkdir(parents=True, exist_ok=True, mode=DIR_MODE)
            os.chmod(self.folder, DIR_MODE)
            prune(self.folder, self._now(), self.keep_days)
            self._open()
            self._write({"type": SESSION, "v": 1, **header})
        except Exception as exc:
            self._disable(exc)

    def knowledge(self, **versions: Any) -> None:
        """A `knowledge` record (e.g. faq_version, docs_cache_date) once they are known."""
        self._safe(lambda: self._write({"type": KNOWLEDGE, "v": 1, **versions}))

    def observe(self, event: Any) -> None:
        """Log a card, debug or status event, or a finished transcript turn. Never raises."""
        if isinstance(event, TranscriptEvent) and not is_logged_transcript(event):
            return
        if not isinstance(event, (CardEvent, DebugEvent, StatusEvent, TranscriptEvent)):
            return
        self._safe(lambda: self._write(event.to_dict()))

    def status(self, message: str, state: str = "info") -> None:
        """Log a status line (the same text the display shows)."""
        self._safe(lambda: self._write(StatusEvent(message=message, state=state).to_dict()))

    def close(self) -> None:
        if self._fd is not None:
            with contextlib.suppress(OSError):
                os.close(self._fd)
            self._fd = None

    def _safe(self, write: Callable[[], None]) -> None:
        if not self.enabled:
            return
        try:
            write()
        except Exception as exc:  # never break the call
            self._disable(exc)

    def _open(self) -> None:
        stem = _utc(self._now()).strftime(NAME_FORMAT)
        for n in range(1, 100):
            path = self.folder / (f"{stem}.jsonl" if n == 1 else f"{stem}-{n}.jsonl")
            try:
                self._fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND,
                                   FILE_MODE)
            except FileExistsError:
                continue
            os.fchmod(self._fd, FILE_MODE)
            self.path = path
            return
        raise FileExistsError(f"no free session file name for {stem}")

    def _write(self, record: dict[str, Any]) -> None:
        if self._fd is None:
            raise OSError("session log is not open")
        ts = _utc(self._now()).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        line = json.dumps({"ts": ts, **record}, ensure_ascii=False)
        # Masking runs on the serialized line: it assumes secret values (API keys) need no
        # JSON escaping, i.e. appear verbatim in the line (no quotes, backslashes, controls).
        for secret in self._secrets:
            line = line.replace(secret, REDACTED)
        os.write(self._fd, (line + "\n").encode("utf-8"))
        self.written += 1

    def _disable(self, exc: BaseException) -> None:
        self.enabled = False
        self.close()
        message = f"session log disabled: could not write to {self.folder} ({type(exc).__name__})"
        if self._warn is None:
            log.warning("%s", message)
            return
        with contextlib.suppress(Exception):
            self._warn(message)
