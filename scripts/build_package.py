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
import hashlib
import json
import os
import re
import sys
import tempfile
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dg_link_helper.engine.notes import INTERNAL_LINK, neutralize_urls  # noqa: E402
from dg_link_helper.eval.sets import DUPLICATE_PREFIX, question_id  # noqa: E402
from dg_link_helper.packages import (  # noqa: E402
    DATA_DIR,
    FAQ_FILE,
    PACKAGE_FILE,
    PackageError,
    available_packages,
    default_packages_dir,
    parse_time,
    read_faq,
    resolve_faq_path,
)

PROG = "build_package"
EXIT_OK, EXIT_REFUSED, EXIT_USAGE = 0, 1, 2
ALLOWED_COLUMNS = ("question", "current_answer", "sources", "answer_status", "topic", "segment",
                   "last_verified", "time_sensitive")
VERIFIED = "verified"
# Excluded statuses, in the order they are reported; anything else counts as "other status".
EXCLUDED_STATUSES = ("unanswered", "defer to sales", "changed", "needs review")
REDACT_FILE = "redact_terms.txt"
REDACTED = "a customer"
INTERNAL_CHANNEL = "[internal channel]"
DOCS_HOST = "developers.deepgram.com"
MAX_DOC_HINTS = 5
MAX_REDACT_TERMS = 1000
_URL_RE = re.compile(r"https?://[^\s<>\"'(){}\[\]|,]+", re.IGNORECASE)
_URL_TRAILING = ".,;:!?*_`)]"
# "Slack #name", "Slack channel #name", then any remaining "#channel-name" token (a "#" right
# after a word character, as in "C#", is not a channel).
_SLACK_CHANNEL_RE = re.compile(r"\bslack\s+(?:channel\s+)?#[\w-]{1,80}", re.IGNORECASE)
_CHANNEL_RE = re.compile(r"(?<![\w&#/])#[a-z][\w-]{1,79}", re.IGNORECASE)
# Words that mark an attribution to an internal source: tools, meetings, threads.
_ATTRIBUTION = (
    r"slack|avoma|notion|asana|gong|jira|zendesk|salesforce|hubspot|glean|devrev|google\s+docs?"
    r"|gdoc|google\s+drive|gdrive|internal|huddle|stand-?up"
    r"|meeting\s+(?:notes?|recording|with|on)"
    r"|(?:from|in|during|on)\s+(?:the|a|an|our)\s+(?:\w+\s+)?(?:meeting|call|sync)"
    r"|(?:slack|email)\s+thread|(?-i:DM(?:'?d)?)"
)
_PAREN_ATTRIBUTION_RE = re.compile(
    r"[ \t]*\([^()\n]{0,300}?\b(?:" + _ATTRIBUTION + r")\b[^()\n]{0,300}?\)", re.IGNORECASE
)
# Bracketed attributions, but never our own "[internal link]" / "[internal channel]" markers.
_BRACKET_ATTRIBUTION_RE = re.compile(
    r"[ \t]*\[(?!internal link\]|internal channel\])[^\[\]\n]{0,300}?\b(?:" + _ATTRIBUTION
    + r")\b[^\[\]\n]{0,300}?\]",
    re.IGNORECASE,
)
_SPACES_RE = re.compile(r"[ \t]{2,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([.,;:!?])")


class BuildError(ValueError):
    """The raw input or the package is unusable (exit 2)."""


# ---------- cleaning ----------

def strip_internal_mentions(text: str) -> str:
    """Replace internal-channel mentions and remove attributions to internal sources."""
    text = _SLACK_CHANNEL_RE.sub(INTERNAL_CHANNEL, text)
    text = _CHANNEL_RE.sub(INTERNAL_CHANNEL, text)
    text = _PAREN_ATTRIBUTION_RE.sub("", text)
    text = _BRACKET_ATTRIBUTION_RE.sub("", text)
    text = _SPACES_RE.sub(" ", text)
    return _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)


def redact(text: str, terms: Iterable[str]) -> str:
    """Replace each term (case-insensitive, whole word; any whitespace run between its words)
    with "a customer"; longest first."""
    for term in sorted({t for t in terms if t}, key=len, reverse=True):
        words = (re.escape(word) for word in term.split())
        pattern = r"(?<!\w)" + r"\s+".join(words) + r"(?!\w)"  # any whitespace between words
        text = re.sub(pattern, REDACTED, text, flags=re.IGNORECASE)
    return text


def clean_text(value: Any, terms: Iterable[str] = ()) -> str:
    """FAQ free text made safe for knowledge: links, channels, attributions, redact terms."""
    text = str(value or "").replace("\r\n", "\n").strip()
    text = strip_internal_mentions(neutralize_urls(text))
    text = redact(text, terms)
    return "\n".join(line.strip() for line in text.split("\n")).strip()


def doc_hints(sources: Any) -> list[str]:
    """Public docs URLs (https://developers.deepgram.com/...) from a Sources value; nothing else."""
    if isinstance(sources, (list, tuple)):
        text = " ".join(str(s) for s in sources)
    else:
        text = str(sources or "")
    hints: list[str] = []
    for raw in _URL_RE.findall(text):
        url = raw.rstrip(_URL_TRAILING)
        parts = urlsplit(url)
        if parts.scheme.lower() != "https" or parts.netloc.lower() != DOCS_HOST:
            continue
        if url not in hints:
            hints.append(url)
    return hints[:MAX_DOC_HINTS]


def _flag(value: Any) -> bool:
    """Notion checkbox values (`__YES__`, "Yes", true, 1) as a bool."""
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"__yes__", "yes", "true", "1", "y", "x"}


def _date(value: Any) -> str:
    """`YYYY-MM-DD` from an ISO date/date-time or a Notion `{start: ...}` value; "" if none."""
    if isinstance(value, dict):
        value = value.get("start")
    parsed = parse_time(value)
    return parsed.date().isoformat() if parsed is not None else ""


def _column(name: Any) -> str:
    """Normalized column key: "Answer status" -> "answer_status", "Time-sensitive" -> ..."""
    return re.sub(r"[\s-]+", "_", str(name).strip().lower())


def _status(row: dict[str, Any]) -> str:
    return " ".join(str(row.get("answer_status") or "").lower().split())


# ---------- building ----------

def load_raw(path: Path) -> dict[str, Any]:
    """The raw rows file; BuildError if it isn't `{..., rows: [...]}`."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise BuildError(f"raw rows file not found: {path}") from None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BuildError(f"cannot read raw rows file {path}: {type(exc).__name__}") from None
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
        raise BuildError(f"raw rows file {path} has no 'rows' list")
    return data


def load_redact_terms(path: Path) -> list[str] | None:
    """Terms from redact_terms.txt (blank lines and `#` comments skipped); None if missing."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as exc:
        raise BuildError(f"cannot read {path.name}: {type(exc).__name__}") from None
    terms = [" ".join(line.split()) for line in lines]
    terms = [t for t in terms if t and not t.startswith("#")]
    if len(terms) > MAX_REDACT_TERMS:
        raise BuildError(f"{path.name} has over {MAX_REDACT_TERMS} terms")
    return terms


def build_rows(
    raw_rows: list[Any], terms: Iterable[str] = ()
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, int]]:
    """Verified rows cleaned for the package, counts by reason, and dropped columns -> rows."""
    terms = list(terms)
    counts = {"verified": 0, **{s: 0 for s in EXCLUDED_STATUSES}, "other status": 0,
              "duplicate": 0, "no question or answer": 0, "repeated question": 0,
              "not an object": 0}
    dropped: dict[str, int] = {}
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in raw_rows:
        if not isinstance(raw, dict):
            counts["not an object"] += 1
            continue
        row: dict[str, Any] = {}
        for key, value in raw.items():
            column = _column(key)
            if column in ALLOWED_COLUMNS:
                row[column] = value
            else:
                dropped[column] = dropped.get(column, 0) + 1
        question = " ".join(str(row.get("question") or "").split())
        if question.lower().startswith(DUPLICATE_PREFIX):
            counts["duplicate"] += 1
            continue
        status = _status(row)
        if status != VERIFIED:
            counts[status if status in EXCLUDED_STATUSES else "other status"] += 1
            continue
        clean_question = clean_text(question, terms)
        answer = clean_text(row.get("current_answer"), terms)
        if not clean_question or not answer:
            counts["no question or answer"] += 1
            continue
        row_id = question_id(question)
        if row_id in seen:
            counts["repeated question"] += 1
            continue
        seen.add(row_id)
        counts["verified"] += 1
        rows.append({
            "id": row_id,
            "question": clean_question,
            "current_answer": answer,
            "doc_hints": doc_hints(row.get("sources")),
            "answer_status": "Verified",
            "topic": clean_text(row.get("topic"), terms),
            "segment": clean_text(row.get("segment"), terms),
            "last_verified": _date(row.get("last_verified")),
            "time_sensitive": _flag(row.get("time_sensitive")),
        })
    return rows, counts, dropped


def _utc(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_faq(rows: list[dict[str, Any]], synced_at: datetime) -> dict[str, Any]:
    """The faq.json document; `version` = sync date + short sha256 of the rows."""
    digest = hashlib.sha256(
        json.dumps(rows, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return {
        "version": f"{synced_at.astimezone(timezone.utc).date().isoformat()}-{digest[:8]}",
        "synced_at": _utc(synced_at),
        "row_count": len(rows),
        "rows": rows,
    }


def validate_faq(data: dict[str, Any]) -> None:
    """BuildError unless `data` has the shape the app loads (`{version, synced_at, ...}`)."""
    if not isinstance(data.get("version"), str) or not data["version"]:
        raise BuildError("output has no version")
    if parse_time(data.get("synced_at")) is None:
        raise BuildError("output has no valid synced_at")
    rows = data.get("rows")
    if not isinstance(rows, list) or data.get("row_count") != len(rows) or not rows:
        raise BuildError("output rows are empty or do not match row_count")
    for row in rows:
        if not isinstance(row, dict) or set(row) - {"id", *ALLOWED_COLUMNS, "doc_hints"}:
            raise BuildError("output row has unexpected fields")
        if "sources" in row:
            raise BuildError("output row still has raw sources")


def write_atomic(path: Path, data: dict[str, Any]) -> None:
    """Write JSON to a 0600 temp file next to `path`, check the app can load it, then rename."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        loaded = read_faq(Path(tmp))
        if not loaded.ok:
            raise BuildError(f"written file does not load: {loaded.error}")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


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
