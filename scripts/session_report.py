"""Print a session log as a readable timeline.

Usage:
    .venv/bin/python scripts/session_report.py [FILE] [-l] [-a] [--dir DIR]

Reads one `.cache/sessions/<UTC time>.jsonl` file (written with `live-answer-assist --session-log`,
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
import sys
from pathlib import Path
from typing import TextIO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# One implementation, shared with the Home view's "Recent sessions" (T67).
from live_answer_assist.session_view import (  # noqa: E402,F401
    FILE_RE,
    INDENT,
    card_lines,
    clean,
    draft_lines,
    elapsed,
    header_lines,
    latest,
    read_records,
    timeline,
)

PROG = "session_report"
DEFAULT_DIR = Path(".cache") / "sessions"
EXIT_OK, EXIT_MISSING, EXIT_USAGE = 0, 1, 2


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
