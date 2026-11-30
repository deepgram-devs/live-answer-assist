"""Print a session log as a readable timeline.

Usage:
    .venv/bin/python scripts/session_report.py [FILE] [-l] [-a] [--dir DIR]

Reads one `.cache/sessions/<UTC time>.jsonl` file (written with `dg-link-helper --session-log`,
see README "Session log"); with no FILE (or `-l`) the newest one in `--dir`. Prints the run's
settings, then in order: elapsed time, You / Customer lines, and for each card or draft its
outcome and reason, answer and links, the draft, `score N / threshold M`, failed checks, guard
reasons, confidence + note and latency. Status lines with `-a` (errors always).

Draft text and links are printed as plain text: URLs not on an approved card are defanged
(``hxxps://a[.]b``) so a terminal can't make them clickable.

Exit codes: 0 ok, 1 no session file found / unreadable, 2 bad usage.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dg_link_helper.display.terminal import defang, defang_text  # noqa: E402

PROG = "session_report"
DEFAULT_DIR = Path(".cache") / "sessions"
FILE_RE = re.compile(r"^\d{8}T\d{6}Z(?:-\d+)?\.jsonl$")
EXIT_OK, EXIT_MISSING, EXIT_USAGE = 0, 1, 2
INDENT = " " * 10
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f​-‏‪-‮⁠-⁩]")


def clean(text: Any) -> str:
    """Single-line printable text (the file is local, but print it safely)."""
    return " ".join(_CONTROL_RE.sub(" ", "" if text is None else str(text)).split())


def latest(folder: Path) -> Path | None:
    """The newest session file in `folder` (names sort by start time), or None."""
    if not folder.is_dir():
        return None
    names = sorted(p for p in folder.iterdir() if FILE_RE.match(p.name))
    return names[-1] if names else None


def read_records(path: Path) -> tuple[list[dict[str, Any]], int]:
    """The JSON-object lines of `path`, and how many lines were skipped as unreadable."""
    records: list[dict[str, Any]] = []
    skipped = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            skipped += 1
            continue
        if isinstance(record, dict):
            records.append(record)
        else:
            skipped += 1
    return records, skipped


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
    latency = source.get("latency_ms") if card is not None else (
        (debug or {}).get("timings") or {}).get("latency_ms")
    if latency is not None:
        try:
            lines.append(f"{INDENT}Latency: {float(latency) / 1000:.1f}s")
        except (TypeError, ValueError):
            pass
    return lines


def draft_lines(debug: dict[str, Any], with_confidence: bool = True) -> list[str]:
    """Outcome, reason, draft, links, score, checks and timings of a DebugEvent record."""
    reason = defang_text(clean(debug.get("reason")))
    lines = [f"{INDENT}Outcome: {clean(debug.get('outcome'))}" + (f" ({reason})" if reason else "")]
    lines.append(f"{INDENT}Draft: {defang_text(clean(debug.get('draft_say'))) or '(none)'}")
    for link in debug.get("draft_links") or []:
        if not isinstance(link, dict):
            continue
        title, url = clean(link.get("title")), clean(link.get("url"))
        if link.get("allowlisted"):
            lines.append(f"{INDENT}  • {title} — {url}")
        else:
            lines.append(f"{INDENT}  • {defang_text(title)} — {defang(url)}  REJECTED")
    if clean(debug.get("ask")):
        lines.append(f"{INDENT}Ask: {clean(debug.get('ask'))}")
    score = debug.get("critic_score")
    passes = {True: "yes", False: "no"}.get(debug.get("critic_passes"), "—")
    lines.append(f"{INDENT}Score: {'—' if score is None else clean(score)} / threshold "
                 f"{clean(debug.get('threshold'))} · critic passes: {passes}")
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


def timeline(records: list[dict[str, Any]], all_status: bool = False) -> list[str]:
    """The whole report as lines."""
    header = next((r for r in records if r.get("type") == "session"), None)
    knowledge = next((r for r in records if r.get("type") == "knowledge"), None)
    start = _time(header.get("ts")) if header is not None else None
    lines = header_lines(header, knowledge) + [""]
    # A card is followed by its DebugEvent (same id): print them as one entry.
    entries: list[tuple[str, dict[str, Any] | None, dict[str, Any] | None]] = []
    cards: dict[str, int] = {}
    for record in records:
        kind = record.get("type")
        if kind == "card":
            cards[clean(record.get("id"))] = len(entries)
            entries.append(("card", record, None))
        elif kind == "debug":
            at = cards.get(clean(record.get("id")))
            if at is not None and entries[at][2] is None:
                entries[at] = ("card", entries[at][1], record)
            else:
                entries.append(("card", None, record))
        elif kind in ("transcript", "status"):
            entries.append((kind, record, None))
    for kind, record, debug in entries:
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=PROG, description="Print a session log as a timeline.")
    parser.add_argument("file", nargs="?", type=Path, default=None,
                        help="session file (default: the newest in --dir)")
    parser.add_argument("-l", "--latest", action="store_true",
                        help="the newest session in --dir (the default without FILE)")
    parser.add_argument("-a", "--all-status", action="store_true",
                        help="also list status lines (errors are always listed)")
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR,
                        help=f"session log folder (default: ./{DEFAULT_DIR})")
    return parser


def main(argv: list[str] | None = None, out: TextIO | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    out = out or sys.stdout
    if args.file is not None and args.latest:
        print(f"{PROG}: error: give a FILE or --latest, not both", file=sys.stderr)
        return EXIT_USAGE
    path = args.file if args.file is not None else latest(args.dir)
    if path is None:
        print(f"{PROG}: no session files in {args.dir} (run with --session-log)", file=sys.stderr)
        return EXIT_MISSING
    try:
        records, skipped = read_records(path)
    except OSError as exc:
        print(f"{PROG}: error: can't read {path} ({type(exc).__name__})", file=sys.stderr)
        return EXIT_MISSING
    print(f"{path.name}", file=out)
    for line in timeline(records, args.all_status):
        print(line, file=out)
    if skipped:
        print(f"({skipped} unreadable line(s) skipped)", file=out)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
