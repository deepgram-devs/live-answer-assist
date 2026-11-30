"""Build a knowledge package's internal FAQ (`packages/<pkg>/data/faq.json`) from raw FAQ rows.

Usage:
    .venv/bin/python scripts/build_package.py RAW_JSON [--package appeng] [--packages-dir DIR]

RAW_JSON is what the sync-faq skill writes (`.cache/faq-raw/questions_raw.json`):
`{source, fetched_at, rows: [{question, current_answer, sources, answer_status, topic, segment,
last_verified, time_sensitive}]}`. The output is `{version, synced_at, row_count, rows}`, written
atomically (temp file + rename, mode 0600), so the app always finds the last good copy.

Rules (stdlib only; the URL neutralizer is the one internal notes use):
- Only `Verified` rows become knowledge. Unanswered, Defer to Sales, Changed, Needs review and
  any other status are left out (counted). "DUPLICATE ..." rows and rows without a question or
  answer are skipped.
- Only the allowed columns are kept. Any other column (e.g. Accounts or rollups) is dropped with
  a warning that names the column, never its values.
- Sources: only public developers.deepgram.com URLs are kept, as `doc_hints` (hints only; cards
  still link only allowlisted URLs). Everything else (Slack, Avoma, Notion, Drive, other hosts,
  free text) is dropped.
- Question and answer text: every URL-like form becomes "[internal link]", internal-channel
  mentions ("Slack #name", "#channel-name") become "[internal channel]", and parenthetical or
  bracketed attributions to internal tools, meetings or threads are removed.
- Optional `packages/<pkg>/data/redact_terms.txt` (one term per line, `#` comments): each term
  (e.g. a customer or partner name) is replaced, case-insensitively and as a whole word, with
  "a customer".
- `version` = sync date + a short sha256 of the rows. An empty result is refused (exit 1) and
  the existing faq.json is kept.

Exit codes: 0 written, 1 refused (nothing usable, or the write failed), 2 bad input or usage.
"""

from __future__ import annotations

import argparse
import os  # noqa: F401  (tests patch os.replace through this module)
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# The build rules live in dg_link_helper/faq_build.py (shared with the app's "Sync FAQ now").
from dg_link_helper.faq_build import (  # noqa: E402,F401  (re-exported for callers and tests)
    ALLOWED_COLUMNS,
    DOCS_HOST,
    EXCLUDED_STATUSES,
    INTERNAL_CHANNEL,
    MAX_DOC_HINTS,
    MAX_REDACT_TERMS,
    REDACT_FILE,
    REDACTED,
    VERIFIED,
    BuildError,
    build_rows,
    clean_text,
    doc_hints,
    load_raw,
    load_redact_terms,
    make_faq,
    redact,
    strip_internal_mentions,
    validate_faq,
    write_atomic,
)
from dg_link_helper.packages import (  # noqa: E402
    DATA_DIR,
    FAQ_FILE,
    PACKAGE_FILE,
    PackageError,
    available_packages,
    default_packages_dir,
    parse_time,
    resolve_faq_path,
)

PROG = "build_package"
EXIT_OK, EXIT_REFUSED, EXIT_USAGE = 0, 1, 2


# ---------- command line ----------

def package_faq_path(name: str, packages_dir: Path) -> Path:
    """Where `name`'s faq.json goes: its package.toml `faq` entry, else data/faq.json.

    Only names of existing package folders are accepted (no path traversal).
    """
    names = available_packages(packages_dir)
    if name not in names:
        raise BuildError(f"unknown package {name!r}; available: {', '.join(names) or 'none'}")
    package_dir = packages_dir / name
    try:
        with (package_dir / PACKAGE_FILE).open("rb") as handle:
            data = tomllib.load(handle)
        path = resolve_faq_path(package_dir, data.get("faq"), str(package_dir / PACKAGE_FILE))
    except (OSError, tomllib.TOMLDecodeError, PackageError) as exc:
        raise BuildError(f"cannot use {package_dir / PACKAGE_FILE}: {exc}") from None
    if path is None:
        print(f"note: {name}/{PACKAGE_FILE} has no `faq` entry; writing {DATA_DIR}/{FAQ_FILE} "
              f"(add faq = \"{DATA_DIR}/{FAQ_FILE}\" so the app loads it)")
        path = (package_dir / DATA_DIR / FAQ_FILE).resolve()
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build_package.py",
        description="Build packages/<pkg>/data/faq.json from raw FAQ rows (Verified only).",
    )
    parser.add_argument("raw", type=Path, help="raw rows JSON (from the sync-faq skill)")
    parser.add_argument("--package", default="appeng", help="package name (default: appeng)")
    parser.add_argument("--packages-dir", type=Path, default=None,
                        help="packages folder (default: the repo's packages/)")
    return parser


def _report(counts: dict[str, int], dropped: dict[str, int]) -> None:
    for column, rows in sorted(dropped.items()):
        shown = column if len(column) <= 60 else column[:57] + "..."
        print(f"warning: dropped column {shown!r} ({rows} row(s)): not allowed in packages",
              file=sys.stderr)
    excluded = ", ".join(f"{count} {reason}" for reason, count in counts.items()
                         if reason != "verified" and count)
    print(f"kept {counts['verified']} Verified row(s); excluded: {excluded or 'none'}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    packages_dir = args.packages_dir or default_packages_dir()
    try:
        out = package_faq_path(args.package, packages_dir)
        raw = load_raw(args.raw)
        terms_path = out.parent / REDACT_FILE
        terms = load_redact_terms(terms_path)
    except BuildError as exc:
        print(f"{PROG}: error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if terms is None:
        print(f"note: no {REDACT_FILE} in {out.parent} (skipped); add customer/partner names "
              "there, one per line, to replace them with \"a customer\"")
        terms = []
    else:
        print(f"{REDACT_FILE}: {len(terms)} term(s) applied")
    rows, counts, dropped = build_rows(raw["rows"], terms)
    _report(counts, dropped)
    if not rows:
        print(f"{PROG}: error: no usable Verified rows; keeping the existing {out.name}",
              file=sys.stderr)
        return EXIT_REFUSED
    synced_at = parse_time(raw.get("fetched_at")) or datetime.now(timezone.utc)
    faq = make_faq(rows, synced_at)
    try:
        validate_faq(faq)
        write_atomic(out, faq)
    except (BuildError, OSError) as exc:
        detail = exc if isinstance(exc, BuildError) else type(exc).__name__
        print(f"{PROG}: error: {detail}; keeping the existing {out.name}", file=sys.stderr)
        return EXIT_REFUSED
    print(f"wrote {out} (version {faq['version']}, {faq['row_count']} rows)")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
