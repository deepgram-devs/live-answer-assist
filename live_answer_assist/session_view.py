"""Read session logs (T60, ``.cache/sessions/<UTC time>.jsonl``) back as a timeline: one
implementation for ``scripts/session_report.py`` (text lines) and the Home view's "Recent
sessions" (T67, structured JSON for the card page).

Safety (the logs hold drafts the critic or the guards did not approve):
- Draft text, draft links, guard reasons and draft notes are plain text; URLs in them that are
  not on an approved card are defanged (``hxxps://a[.]b``) here, in Python.
- In the JSON timeline, draft content is left out unless ``drafts=True`` (the page's "show
  drafts — not approved" toggle asks for it again).
- A card link is marked ``approved`` only if it is exactly on the CURRENT allowlist (checked by
  the caller's ``is_allowed``); anything else is defanged text.
- Files are picked by name only (``FILE_RE``, no paths, no symlinks: ``O_NOFOLLOW`` and a
  regular-file check), read up to ``MAX_FILE_BYTES``, and a timeline returns at most
  ``MAX_ENTRIES`` entries (and ``MAX_REPLY_CHARS`` of JSON).

``SessionsService`` is what cli.py injects into the web display for the Home view (list, view,
open the folder in Finder, delete one file). Blocking: the server calls it in worker threads.
"""

from __future__ import annotations

import json
import os
import re
import stat
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from live_answer_assist.display.terminal import defang, defang_text

FILE_RE = re.compile(r"^[0-9]{8}T[0-9]{6}Z(?:-[0-9]+)?\.jsonl$")
MAX_NAME_LEN = 64
INDENT = " " * 10
_CONTROL_RE = re.compile("[\x00-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2060-\u2069]")
# Caps for the Home view (the script reads whole files, as before).
MAX_FILE_BYTES = 4 * 1024 * 1024
MAX_ENTRIES = 1000
MAX_LIST = 100
MAX_TEXT = 2000
MAX_REPLY_CHARS = 800_000  # stays under a WebSocket client's default 1 MiB frame limit
OPEN_ARGV = ("/usr/bin/open",)
OPEN_TIMEOUT_S = 10.0
OPEN_SCHEMES = ("http", "https")


class SessionViewError(ValueError):
    """A refused request; the message is safe to show on the page (no paths from the page)."""


# ---------- shared parsing (script + Home view) ----------

def clean(text: Any) -> str:
    """Single-line printable text (the file is local, but print it safely)."""
    return " ".join(_CONTROL_RE.sub(" ", "" if text is None else str(text)).split())


def latest(folder: Path) -> Path | None:
    """The newest session file in `folder` (names sort by start time), or None."""
    if not folder.is_dir():
        return None
    names = sorted(p for p in folder.iterdir() if FILE_RE.match(p.name))
    return names[-1] if names else None


def parse_lines(text: str) -> tuple[list[dict[str, Any]], int]:
    """The JSON-object lines of `text`, and how many lines were skipped as unreadable."""
    records: list[dict[str, Any]] = []
    skipped = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except (ValueError, RecursionError):  # bad JSON, a huge int, too deeply nested
            skipped += 1
            continue
        if isinstance(record, dict):
            records.append(record)
        else:
            skipped += 1
    return records, skipped


def read_records(path: Path) -> tuple[list[dict[str, Any]], int]:
    """The JSON-object lines of `path`, and how many lines were skipped as unreadable."""
    return parse_lines(path.read_text(encoding="utf-8", errors="replace"))


def _time(ts: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(ts))
    except ValueError:
        return None


def elapsed(ts: Any, start: datetime | None) -> str:
    """`[mm:ss]` since the session started (`[--:--]` if unknown)."""
    now = _time(ts)
    if now is None or start is None:
        return "[--:--]"
    seconds = max(0, int((now - start).total_seconds()))
    minutes, seconds = divmod(seconds, 60)
    return f"[{minutes:02d}:{seconds:02d}]"


def _on(value: Any) -> str:
    return "on" if value else "off"


def header_lines(header: dict[str, Any] | None, knowledge: dict[str, Any] | None) -> list[str]:
    """The run's settings in two or three short lines."""
    if header is None:
        return ["(no session header)"]
    retrieval = header.get("retrieval") or {}
    lines = [
        f"Session started {clean(header.get('ts'))} · {clean(header.get('mode'))} · "
        f"ui {clean(header.get('ui'))} · debug {_on(header.get('debug'))}",
        f"package {clean(header.get('package')) or '-'} {clean(header.get('package_version'))}"
        f" · writer {clean(header.get('writer_model'))} · critic "
        f"{clean(header.get('critic_model'))} · min score {clean(header.get('min_score'))} · "
        f"stt {clean(header.get('stt'))} ({clean(header.get('stt_model'))})",
        f"semantic {_on(retrieval.get('semantic'))} · quote check "
        f"{_on(retrieval.get('quote_check'))} · answer cache {_on(retrieval.get('answer_cache'))}"
        f" · notes {_on(retrieval.get('notes'))} · git {clean(header.get('git_commit')) or '-'}",
    ]
    if knowledge is not None:
        lines.append(f"FAQ {clean(knowledge.get('faq_version')) or '-'} · docs cache "
                     f"{clean(knowledge.get('docs_cache_date')) or '-'}")
    return lines


def _confidence(level: Any, note: Any) -> str:
    level = clean(level)
    if not level:
        return ""
    note = defang_text(clean(note))
    return level.capitalize() + (f" · {note}" if note else "")


def _card_level(card: dict[str, Any]) -> str:
    """The card's confidence word; older records have only the number."""
    level = clean(card.get("confidence_level"))
    if level:
        return level
    try:
        value = float(card.get("confidence") or 0.0)
    except (TypeError, ValueError):
        return ""
    return "high" if value >= 0.75 else "medium" if value >= 0.45 else "low"


def _timings(timings: Any) -> str:
    if not isinstance(timings, dict):
        return ""
    return " · ".join(f"{clean(k).removesuffix('_ms')} {_ms(v)}ms" for k, v in timings.items())


def _ms(value: Any) -> str:
    try:
        return f"{float(value):g}"
    except (TypeError, ValueError):
        return clean(value)


def _latency(card: dict[str, Any] | None, debug: dict[str, Any] | None) -> str:
    """`1.8s` (the card's latency, else the draft's), or "" if unknown."""
    source = card or debug or {}
    latency = source.get("latency_ms") if card is not None else (
        (debug or {}).get("timings") or {}).get("latency_ms")
    if latency is None:
        return ""
    try:
        return f"{float(latency) / 1000:.1f}s"
    except (TypeError, ValueError):
        return ""


def _score_line(debug: dict[str, Any]) -> tuple[str, str, str]:
    """(score, threshold, critic passes) as shown: `—` for a missing score / passes."""
    score = debug.get("critic_score")
    passes = {True: "yes", False: "no"}.get(debug.get("critic_passes"), "—")
    return ("—" if score is None else clean(score)), clean(debug.get("threshold")), passes


def card_lines(card: dict[str, Any] | None, debug: dict[str, Any] | None) -> list[str]:
    """One card (and/or its draft) as labelled lines."""
    lines: list[str] = []
    source = card or debug or {}
    if card is not None:
        kind = clean(card.get("kind")) or "answer"
        lines.append(f"CARD {kind} · Q: {clean(card.get('question'))}")
        if kind == "no_answer":
            lines.append(f"{INDENT}No approved answer — ask: {clean(card.get('ask'))}"
                         f" (reason {clean(card.get('reason')) or '-'})")
        else:
            if clean(card.get("say")):
                lines.append(f"{INDENT}Answer: {clean(card.get('say'))}")
            for link in card.get("links") or []:
                if isinstance(link, dict):
                    lines.append(f"{INDENT}Link: {clean(link.get('title'))} — "
                                 f"{clean(link.get('url'))}")
            if card.get("cached"):
                lines.append(f"{INDENT}cached (reused approved card)")
    else:
        lines.append(f"DRAFT {clean(source.get('outcome'))} · Q: {clean(source.get('question'))}")
    answer = card is not None and clean(card.get("kind")) != "no_answer"
    if debug is not None:  # an answer card shows its own confidence line below
        lines += draft_lines(debug, with_confidence=not answer)
    if answer:
        confidence = _confidence(_card_level(card), card.get("confidence_note"))
        lines.append(f"{INDENT}Confidence: {confidence}")
    latency = _latency(card, debug)
    if latency:
        lines.append(f"{INDENT}Latency: {latency}")
    return lines


def _draft_link(link: dict[str, Any]) -> tuple[str, str, bool]:
    """(title, url, rejected) of a draft link: rejected (not allowlisted) ones defanged."""
    title, url = clean(link.get("title")), clean(link.get("url"))
    if link.get("allowlisted"):
        return title, url, False
    return defang_text(title), defang(url), True


def draft_lines(debug: dict[str, Any], with_confidence: bool = True) -> list[str]:
    """Outcome, reason, draft, links, score, checks and timings of a DebugEvent record."""
    reason = defang_text(clean(debug.get("reason")))
    lines = [f"{INDENT}Outcome: {clean(debug.get('outcome'))}" + (f" ({reason})" if reason else "")]
    lines.append(f"{INDENT}Draft: {defang_text(clean(debug.get('draft_say'))) or '(none)'}")
    for link in debug.get("draft_links") or []:
        if not isinstance(link, dict):
            continue
        title, url, rejected = _draft_link(link)
        lines.append(f"{INDENT}  • {title} — {url}" + ("  REJECTED" if rejected else ""))
    if clean(debug.get("ask")):
        lines.append(f"{INDENT}Ask: {clean(debug.get('ask'))}")
    score, threshold, passes = _score_line(debug)
    lines.append(f"{INDENT}Score: {score} / threshold {threshold} · critic passes: {passes}")
    failed = [clean(x) for x in debug.get("failed_checks") or []]
    if failed:
        lines.append(f"{INDENT}Failed checks: {', '.join(failed)}")
    for guard in debug.get("guard_reasons") or []:
        lines.append(f"{INDENT}Guard: {defang_text(clean(guard))}")
    confidence = _confidence(debug.get("confidence_level"), debug.get("confidence_note"))
    if confidence and with_confidence:
        lines.append(f"{INDENT}Draft confidence: {confidence}")
    timings = _timings(debug.get("timings"))
    if timings:
        lines.append(f"{INDENT}Timings: {timings}")
    return lines


Entry = tuple[str, "dict[str, Any] | None", "dict[str, Any] | None"]


def session_parts(
    records: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, datetime | None]:
    """(session header, knowledge record, start time) of a session's records."""
    header = next((r for r in records if r.get("type") == "session"), None)
    knowledge = next((r for r in records if r.get("type") == "knowledge"), None)
    start = _time(header.get("ts")) if header is not None else None
    return header, knowledge, start


def entries(records: list[dict[str, Any]]) -> list[Entry]:
    """(kind, record, debug) in order: transcript and status records, and cards, each paired
    with the DebugEvent that follows it (same id); a draft without a card is ("card", None,
    debug)."""
    out: list[Entry] = []
    cards: dict[str, int] = {}
    for record in records:
        kind = record.get("type")
        if kind == "card":
            cards[clean(record.get("id"))] = len(out)
            out.append(("card", record, None))
        elif kind == "debug":
            at = cards.get(clean(record.get("id")))
            if at is not None and out[at][2] is None:
                out[at] = ("card", out[at][1], record)
            else:
                out.append(("card", None, record))
        elif kind in ("transcript", "status"):
            out.append((kind, record, None))
    return out


def timeline(records: list[dict[str, Any]], all_status: bool = False) -> list[str]:
    """The whole report as lines."""
    header, knowledge, start = session_parts(records)
    lines = header_lines(header, knowledge) + [""]
    for kind, record, debug in entries(records):
        source = record if record is not None else debug or {}
        when = elapsed(source.get("ts"), start)
        if kind == "transcript":
            who = "Customer" if record.get("speaker") == "customer" else "You"
            lines.append(f"{when} {who:<9} {clean(record.get('text'))}")
        elif kind == "status":
            state = clean(record.get("state"))
            if all_status or state == "error":
                label = "ERROR" if state == "error" else "status"
                lines.append(f"{when} {label:<9} {clean(record.get('message'))}")
        else:
            entry = card_lines(record, debug)
            lines.append(f"{when} {entry[0]}")
            lines += entry[1:]
    return lines


# ---------- Home view: structured JSON ----------

def _text(value: Any) -> str:
    """`clean` capped at MAX_TEXT characters (one field of the page's timeline)."""
    text = clean(value)
    return text if len(text) <= MAX_TEXT else text[:MAX_TEXT - 1] + "…"


def _at(ts: Any, start: datetime | None) -> str:
    try:
        return elapsed(ts, start)[1:-1]
    except (TypeError, ValueError, OverflowError):  # e.g. naive and aware times mixed
        return "--:--"


def link_approved(url: Any, is_allowed: Callable[[str], bool] | None) -> bool:
    """True only for an http(s) URL (no surrounding whitespace) on the current allowlist."""
    if not isinstance(url, str) or url != url.strip() or is_allowed is None:
        return False
    scheme = url.split(":", 1)[0].lower() if ":" in url else ""
    try:
        return scheme in OPEN_SCHEMES and bool(is_allowed(url))
    except Exception:
        return False


def _card_link(link: dict[str, Any], is_allowed: Callable[[str], bool] | None) -> dict[str, Any]:
    """A logged card link: `approved` (clickable via the server) only if its URL is exactly on
    the current allowlist; otherwise the URL is defanged text."""
    url = link.get("url")
    approved = link_approved(url, is_allowed)
    title = _text(link.get("title"))
    if approved:
        return {"title": title, "url": url, "approved": True}
    return {"title": defang_text(title), "url": defang(_text(url)), "approved": False}


def _draft_json(
    debug: dict[str, Any], with_confidence: bool, is_allowed: Callable[[str], bool] | None
) -> dict[str, Any]:
    """The draft part of a DebugEvent record (only sent with drafts=True): all plain text,
    never a link. A draft link counts as allowlisted only if it is on the CURRENT allowlist
    (the log's own `allowlisted` flag is not trusted here); every other URL is defanged."""
    links = []
    for link in debug.get("draft_links") or []:
        if isinstance(link, dict):
            title, url = clean(link.get("title")), clean(link.get("url"))
            if not link_approved(link.get("url"), is_allowed):
                title, url = defang_text(title), defang(url)
                links.append({"title": _text(title), "url": _text(url), "rejected": True})
            else:
                links.append({"title": _text(title), "url": _text(url), "rejected": False})
    draft: dict[str, Any] = {
        "say": _text(defang_text(clean(debug.get("draft_say")))),
        "links": links,
        "quote": _text(defang_text(clean(debug.get("quote")))),
        "reason": _text(defang_text(clean(debug.get("reason")))),
        "ask": _text(debug.get("ask")),
        "guard_reasons": [_text(defang_text(clean(g))) for g in debug.get("guard_reasons") or []],
    }
    if with_confidence:
        draft["confidence"] = _text(_confidence(debug.get("confidence_level"),
                                                debug.get("confidence_note")))
    return draft


def card_json(
    card: dict[str, Any] | None,
    debug: dict[str, Any] | None,
    *,
    drafts: bool,
    is_allowed: Callable[[str], bool] | None,
) -> dict[str, Any]:
    """One card (and/or its draft) for the page. Without `drafts`, nothing the writer drafted
    is included: only the shown card, the outcome and the critic's score and failed checks."""
    source = card or debug or {}
    out: dict[str, Any] = {"kind": "card", "question": _text(source.get("question"))}
    answer = False
    if card is not None:
        card_kind = clean(card.get("kind")) or "answer"
        answer = card_kind != "no_answer"
        out["card"] = card_kind
        if answer:
            out["say"] = _text(card.get("say"))
            out["links"] = [_card_link(link, is_allowed)
                            for link in (card.get("links") or [])[:3] if isinstance(link, dict)]
            out["cached"] = bool(card.get("cached"))
            out["confidence"] = _text(_confidence(_card_level(card), card.get("confidence_note")))
        else:
            out["ask"] = _text(card.get("ask"))
            out["reason"] = _text(card.get("reason"))
    else:
        out["card"] = ""
    if debug is not None:
        out["outcome"] = _text(debug.get("outcome"))
        out["score"], out["threshold"], out["critic_passes"] = _score_line(debug)
        out["failed_checks"] = [_text(x) for x in debug.get("failed_checks") or []]
        out["timings"] = _text(_timings(debug.get("timings")))
        if drafts:
            out["draft"] = _draft_json(debug, with_confidence=not answer,
                                       is_allowed=is_allowed)
    out["latency"] = _latency(card, debug)
    return out


def _local(moment: datetime | None) -> str:
    return moment.astimezone().strftime("%Y-%m-%d %H:%M") if moment is not None else ""


def _duration(seconds: int | None) -> str:
    if seconds is None:
        return ""
    if seconds < 60:
        return f"{seconds} s"
    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes} min"
    return f"{minutes // 60} h {minutes % 60:02d} min"


def _name_time(name: str) -> datetime | None:
    try:
        return datetime.strptime(name[:16], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def summarize(name: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    """One row of the session list: local start time, duration, cards, redirects, customer
    turns and package."""
    header, _, start = session_parts(records)
    if start is not None and start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    start = start or _name_time(name)
    times = [t for t in (_time(r.get("ts")) for r in records) if t is not None]
    times = [t if t.tzinfo is not None else t.replace(tzinfo=timezone.utc) for t in times]
    seconds = (max(0, int((max(times) - start).total_seconds()))
               if times and start is not None else None)
    kinds = [clean(r.get("kind")) or "answer" for r in records if r.get("type") == "card"]
    return {
        "name": name,
        "started": start.isoformat() if start is not None else "",
        "started_local": _local(start),
        "duration_s": seconds,
        "duration": _duration(seconds),
        "cards": sum(1 for k in kinds if k != "no_answer"),
        "redirects": sum(1 for k in kinds if k == "no_answer"),
        "customer_turns": sum(1 for r in records if r.get("type") == "transcript"
                              and r.get("speaker") == "customer"),
        "package": _text((header or {}).get("package")),
    }


def timeline_json(
    records: list[dict[str, Any]],
    *,
    drafts: bool = False,
    is_allowed: Callable[[str], bool] | None = None,
    max_entries: int = MAX_ENTRIES,
) -> dict[str, Any]:
    """The session for the page: header lines and up to `max_entries` timeline entries."""
    header, knowledge, start = session_parts(records)
    out: list[dict[str, Any]] = []
    grouped = entries(records)
    bad = 0
    for kind, record, debug in grouped[:max_entries]:
        try:
            out.append(_entry_json(kind, record, debug, start, drafts, is_allowed))
        except Exception:  # a wrongly typed field: skip this entry, keep the rest
            bad += 1
    try:
        lines = header_lines(header, knowledge)
    except Exception:
        lines = ["(unreadable session header)"]
    return {"header": lines, "entries": out, "drafts": drafts,
            "truncated": len(grouped) > max_entries, "bad_entries": bad}


def _entry_json(
    kind: str,
    record: dict[str, Any] | None,
    debug: dict[str, Any] | None,
    start: datetime | None,
    drafts: bool,
    is_allowed: Callable[[str], bool] | None,
) -> dict[str, Any]:
    """One timeline entry for the page (may raise on a wrongly typed field)."""
    source = record if record is not None else debug or {}
    at = _at(source.get("ts"), start)
    if kind == "transcript":
        assert record is not None
        who = "customer" if record.get("speaker") == "customer" else "rep"
        return {"kind": "transcript", "at": at, "speaker": who,
                "text": _text(record.get("text"))}
    if kind == "status":
        assert record is not None
        return {"kind": "status", "at": at, "state": _text(record.get("state")),
                "message": _text(defang_text(clean(record.get("message"))))}
    entry = card_json(record, debug, drafts=drafts, is_allowed=is_allowed)
    entry["at"] = at
    return entry


# ---------- Home view: files ----------

def valid_name(name: Any) -> str:
    """`name` if it is a plain session file name (no path), else SessionViewError."""
    if (not isinstance(name, str) or len(name) > MAX_NAME_LEN or not FILE_RE.fullmatch(name)
            or os.path.basename(name) != name):
        raise SessionViewError("unknown session file")
    return name


def read_capped(path: Path, max_bytes: int = MAX_FILE_BYTES) -> tuple[bytes, bool]:
    """Up to `max_bytes` of a regular file (never through a symlink), cut at the last full
    line if the file is longer; and whether it was cut."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        raise SessionViewError("session file not found") from None
    except OSError:
        raise SessionViewError("can't read this session file") from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise SessionViewError("can't read this session file")
        chunks: list[bytes] = []
        size = 0
        while size <= max_bytes:
            chunk = os.read(fd, min(1024 * 1024, max_bytes + 1 - size))
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
    finally:
        os.close(fd)
    data = b"".join(chunks)
    if len(data) <= max_bytes:
        return data, False
    data = data[:max_bytes]
    cut = data.rfind(b"\n")
    return (data[:cut + 1] if cut >= 0 else b""), True


def _fits(payload: dict[str, Any], limit: int) -> dict[str, Any]:
    """Drop timeline entries from the end until the JSON is at most `limit` characters."""
    while len(json.dumps(payload, ensure_ascii=False)) > limit and payload["entries"]:
        payload["entries"] = payload["entries"][:len(payload["entries"]) * 3 // 4]
        payload["truncated"] = True
    return payload


class SessionsService:
    """The Home view's "Recent sessions" (cli.py injects it into the web display).

    `folder` is fixed by cli.py (the folder the session log writes to); the page can only name
    a file from the list. `allowlist()` returns the current allowlist check (called per view;
    an error means no link is clickable). `busy()` is True while a call runs (no deletes then:
    the running call's file is open). All methods block (the server runs them in threads).
    """

    def __init__(
        self,
        folder: Path,
        *,
        allowlist: Callable[[], Callable[[str], bool]] | None = None,
        busy: Callable[[], bool] = lambda: False,
        run: Callable[..., Any] = subprocess.run,
        platform: str = sys.platform,
        max_file_bytes: int = MAX_FILE_BYTES,
        max_entries: int = MAX_ENTRIES,
        max_list: int = MAX_LIST,
        max_reply_chars: int = MAX_REPLY_CHARS,
    ) -> None:
        self.folder = Path(folder)
        self._allowlist = allowlist
        self._busy = busy
        self._run = run
        self._platform = platform
        self.max_file_bytes = max_file_bytes
        self.max_entries = max_entries
        self.max_list = max_list
        self.max_reply_chars = max_reply_chars
        # name -> ((size, mtime_ns), summary): a list re-reads only changed files.
        self._summaries: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}

    def _names(self) -> list[str]:
        """Session file names in the folder, newest first (regular files only, no symlinks)."""
        if not self.folder.is_dir():
            return []
        names = []
        with os.scandir(self.folder) as found:
            for item in found:
                if FILE_RE.fullmatch(item.name) and item.is_file(follow_symlinks=False):
                    names.append(item.name)
        return sorted(names, reverse=True)

    def _records(self, name: str) -> tuple[list[dict[str, Any]], int, bool]:
        data, truncated = read_capped(self.folder / valid_name(name), self.max_file_bytes)
        records, skipped = parse_lines(data.decode("utf-8", errors="replace"))
        return records, skipped, truncated

    def snapshot(self) -> dict[str, Any]:
        """The list: newest first, at most `max_list` files, each summarized."""
        names = self._names()
        sessions = []
        for name in names[:self.max_list]:
            try:
                info = os.lstat(self.folder / name)
                key = (info.st_size, info.st_mtime_ns)
                kept = self._summaries.get(name)
                if kept is None or kept[0] != key:
                    records, _, truncated = self._records(name)
                    summary = summarize(name, records)
                    summary["truncated"] = truncated
                    kept = (key, summary)
                    self._summaries[name] = kept
                sessions.append(kept[1])
            except Exception:  # one bad file never takes the list down
                sessions.append({"name": name, "unreadable": True,
                                 "started_local": _local(_name_time(name))})
        self._summaries = {k: v for k, v in self._summaries.items() if k in set(names)}
        return {"folder": str(self.folder.resolve()), "sessions": sessions,
                "more": max(0, len(names) - self.max_list),
                "open_folder": self._platform == "darwin"}

    def view(self, name: Any, drafts: Any = False) -> dict[str, Any]:
        """One session's timeline (drafts only if `drafts` is exactly True)."""
        name = valid_name(name)
        if name not in self._names():
            raise SessionViewError("session file not found")
        records, skipped, truncated = self._records(name)
        is_allowed = None
        if self._allowlist is not None:
            try:
                is_allowed = self._allowlist()
            except Exception:
                is_allowed = None  # no link is clickable; the timeline still shows
        payload = timeline_json(records, drafts=drafts is True, is_allowed=is_allowed,
                                max_entries=self.max_entries)
        try:
            summary = summarize(name, records)
        except Exception:
            summary = {"name": name, "started_local": _local(_name_time(name))}
        payload.update({"name": name, "summary": summary, "skipped": skipped})
        payload["truncated"] = payload["truncated"] or truncated
        return _fits(payload, self.max_reply_chars)

    def link_allowed(self, url: Any) -> bool:
        """Whether `url` is on the current allowlist now (checked again before the server opens
        a link from a viewed session). False if the allowlist can't be read."""
        if self._allowlist is None:
            return False
        try:
            is_allowed = self._allowlist()
        except Exception:
            return False
        return link_approved(url, is_allowed)

    def open_folder(self) -> str:
        """Open the sessions folder in Finder (macOS; a fixed argv, never a path from the page).
        Returns a notice for the page."""
        if self._platform != "darwin":
            return f"Open folder works on macOS only. The folder is {self.folder.resolve()}"
        if not self.folder.is_dir():
            return "No sessions folder yet (turn on the session log and run a call)."
        try:
            result = self._run([*OPEN_ARGV, str(self.folder.resolve())], check=False,
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=OPEN_TIMEOUT_S)
        except (OSError, subprocess.SubprocessError):
            raise SessionViewError("could not open the folder") from None
        if getattr(result, "returncode", 0) != 0:
            raise SessionViewError("could not open the folder")
        return "Opened the sessions folder in Finder."

    def delete(self, name: Any) -> str:
        """Delete one session file (a regular file in the folder, never a symlink); refused
        while a call runs."""
        name = valid_name(name)
        if self._busy():
            raise SessionViewError("stop the call before deleting a session")
        path = self.folder / name
        try:
            info = os.lstat(path)
        except FileNotFoundError:
            raise SessionViewError("session file not found") from None
        except OSError:
            raise SessionViewError("could not delete the session") from None
        if not stat.S_ISREG(info.st_mode):
            raise SessionViewError("can't delete this session file")
        try:
            path.unlink()
        except OSError:
            raise SessionViewError("could not delete the session") from None
        self._summaries.pop(name, None)
        return f"Deleted {name}."
