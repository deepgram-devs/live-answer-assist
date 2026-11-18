"""Summarize the redirect log: which customer questions got "No approved answer", and why.

Usage:
    .venv/bin/python scripts/redirects_report.py [-s YYYY-MM-DD] [-u YYYY-MM-DD] [-d DAYS]
                                                 [--dir DIR] [--sources CSV] [-j]

Reads `.cache/redirects/<YYYY-MM-DD>.jsonl` (written by the app, see README "Reviewing
redirects") for a date range (default: the last 7 days, today included), groups the records by
reason and by topic, and prints the count and the questions in each group (or JSON with `-j`).

Topic: the record's own `topic` if it has one, else a simple keyword match of the question
against the titles and topics of the `customer_safe=yes` rows in sources.csv (`Other` when
nothing matches). It is a rough sort for review, not a classifier.

Stdlib only. Exit codes: 0 ok (also when there is nothing to report), 2 bad usage.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterable

PROG = "redirects_report"
REPO = Path(__file__).resolve().parent.parent
DEFAULT_DIR = Path(".cache") / "redirects"
DEFAULT_SOURCES = REPO / "sources.csv"
DEFAULT_DAYS = 7
OTHER = "Other"
UNKNOWN = "unknown"
EXIT_OK, EXIT_USAGE = 0, 2
FILE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.jsonl$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f​-‏ -‮⁠-⁩]")
_WORD_RE = re.compile(r"[a-z0-9][a-z0-9+]*")
# Words too common to say anything about a topic.
_STOPWORDS = frozenset("""
a an and are as at be by can could do does for from get has have how i if in into is it its
me my of on or our that the their them there this to us use using we what when where which
who why will with would you your deepgram api docs doc documentation guide overview page
about any all also more other some than then these those was were been being not no yes
""".split())


class ReportError(ValueError):
    """Bad usage (e.g. an invalid date)."""


def clean(text: Any) -> str:
    """Single-line printable text (records come from a local file, but print them safely)."""
    return " ".join(_CONTROL_RE.sub(" ", str(text)).split())


def parse_day(value: str) -> date:
    """A YYYY-MM-DD date (argparse type)."""
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a date (YYYY-MM-DD): {value!r}") from None


def positive_int(value: str) -> int:
    """An integer >= 1 (argparse type)."""
    if not value.isdigit() or int(value) < 1:
        raise argparse.ArgumentTypeError(f"must be a whole number >= 1: {value!r}")
    return int(value)


def date_range(since: date | None, until: date | None, days: int, today: date) -> tuple[date, date]:
    """The inclusive range: --until (default today) back to --since (default days-1 earlier)."""
    end = until or today
    start = since or end - timedelta(days=days - 1)
    if start > end:
        raise ReportError(f"--since {start} is after --until {end}")
    return start, end


def log_files(folder: Path, start: date, end: date) -> list[Path]:
    """The `<date>.jsonl` files in the range, oldest first."""
    if not folder.is_dir():
        return []
    found = []
    for path in folder.iterdir():
        match = FILE_RE.match(path.name)
        if match is None:
            continue
        try:
            day = date.fromisoformat(match.group(1))
        except ValueError:
            continue
        if start <= day <= end:
            found.append((day, path))
    return [path for _, path in sorted(found)]


def read_records(paths: Iterable[Path]) -> tuple[list[dict[str, Any]], int]:
    """All JSON-object lines from `paths`, and how many lines were skipped as unreadable."""
    records: list[dict[str, Any]] = []
    skipped = 0
    for path in paths:
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            skipped += 1
            continue
        for line in lines:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            if isinstance(record, dict) and clean(record.get("question", "")):
                records.append(record)
            else:
                skipped += 1
    return records, skipped


def _words(text: str) -> set[str]:
    words = set()
    for word in _WORD_RE.findall(text.lower()):
        if len(word) > 4 and word.endswith("s"):
            word = word[:-1]
        if len(word) >= 3 and word not in _STOPWORDS:
            words.add(word)
    return words


def topic_keywords(sources_csv: Path) -> dict[str, set[str]]:
    """Topic -> words from the titles and topic name of its approved sources.

    Words that appear in more than half of the topics are dropped (they don't tell topics
    apart). A missing or unreadable CSV gives {} (every question is then `Other`).
    """
    keywords: dict[str, set[str]] = {}
    try:
        with open(sources_csv, encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except (OSError, csv.Error):
        return {}
    for row in rows:
        topic = clean(row.get("topic") or "")
        if not topic or (row.get("customer_safe") or "").strip().lower() != "yes":
            continue
        keywords.setdefault(topic, _words(topic)).update(_words(row.get("title") or ""))
    counts = Counter(word for words in keywords.values() for word in words)
    common = {word for word, n in counts.items() if n > max(len(keywords) // 2, 1)}
    return {topic: words - common for topic, words in keywords.items()}


def topic_of(record: dict[str, Any], keywords: dict[str, set[str]]) -> str:
    """The record's own topic, else the topic sharing the most words with the question."""
    own = clean(record.get("topic") or "")
    if own:
        return own
    words = _words(clean(record.get("question", "")))
    best, best_score = OTHER, 0
    for topic in sorted(keywords):
        score = len(words & keywords[topic])
        if score > best_score:
            best, best_score = topic, score
    return best


def group(records: list[dict[str, Any]], key) -> dict[str, dict[str, Any]]:
    """Group name -> {count, questions: [{question, count, kinds, asks}]}, biggest first."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        groups.setdefault(key(record), []).append(record)
    out: dict[str, dict[str, Any]] = {}
    for name, items in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        questions: dict[str, dict[str, Any]] = {}
        for record in items:
            text = clean(record.get("question", ""))
            entry = questions.setdefault(
                text.lower(), {"question": text, "count": 0, "kinds": [], "asks": []})
            entry["count"] += 1
            for field, value in (("kinds", record.get("kind")), ("asks", record.get("ask"))):
                value = clean(value or "")
                if value and value not in entry[field]:
                    entry[field].append(value)
        ordered = sorted(questions.values(), key=lambda q: (-q["count"], q["question"].lower()))
        out[name] = {"count": len(items), "questions": ordered}
    return out


def reason_of(record: dict[str, Any]) -> str:
    return clean(record.get("reason") or "") or UNKNOWN


def build_report(
    records: list[dict[str, Any]], keywords: dict[str, set[str]], start: date, end: date,
    files: int, skipped: int,
) -> dict[str, Any]:
    """The report as plain data (also the `-j` output)."""
    return {
        "since": start.isoformat(),
        "until": end.isoformat(),
        "files": files,
        "records": len(records),
        "skipped_lines": skipped,
        "by_reason": group(records, reason_of),
        "by_topic": group(records, lambda r: topic_of(r, keywords)),
    }


def _print_groups(title: str, groups: dict[str, dict[str, Any]], out: Any) -> None:
    print(f"\n{title}", file=out)
    for name, data in groups.items():
        print(f"  {name} ({data['count']})", file=out)
        for q in data["questions"]:
            times = f" x{q['count']}" if q["count"] > 1 else ""
            notes = ", ".join(
                part for part in (
                    "/".join(k for k in q["kinds"] if k != "no_answer"),
                    "ask: " + "/".join(q["asks"]) if q["asks"] else "",
                ) if part
            )
            print(f"    - {q['question']}{times}" + (f"  [{notes}]" if notes else ""), file=out)


def print_report(report: dict[str, Any], out: Any = None) -> None:
    """Human-readable report: counts per reason and per topic, with the questions."""
    out = out or sys.stdout
    head = (f"Redirects {report['since']} .. {report['until']}: {report['records']} record(s) "
            f"in {report['files']} file(s)")
    if report["skipped_lines"]:
        head += f", {report['skipped_lines']} unreadable line(s) skipped"
    print(head, file=out)
    if not report["records"]:
        print("nothing to review in this range", file=out)
        return
    _print_groups("By reason", report["by_reason"], out)
    _print_groups("By topic", report["by_topic"], out)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG, description="Group logged redirect cards by reason and topic for review.")
    parser.add_argument("-s", "--since", type=parse_day, default=None,
                        help="first day, YYYY-MM-DD (default: --days before --until)")
    parser.add_argument("-u", "--until", type=parse_day, default=None,
                        help="last day, YYYY-MM-DD (default: today)")
    parser.add_argument("-d", "--days", type=positive_int, default=DEFAULT_DAYS,
                        help=f"number of days when --since is not given (default: {DEFAULT_DAYS})")
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR,
                        help=f"redirect log folder (default: ./{DEFAULT_DIR})")
    parser.add_argument("--sources", type=Path, default=DEFAULT_SOURCES,
                        help="approved sources CSV whose topics group the questions "
                             "(default: the repo's sources.csv)")
    parser.add_argument("-j", "--json", action="store_true", help="print JSON instead of text")
    return parser


def main(argv: list[str] | None = None, today: date | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        start, end = date_range(args.since, args.until, args.days, today or date.today())
    except ReportError as exc:
        print(f"{PROG}: error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    paths = log_files(args.dir, start, end)
    records, skipped = read_records(paths)
    report = build_report(records, topic_keywords(args.sources), start, end, len(paths), skipped)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print_report(report)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
