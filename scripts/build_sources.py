"""Regenerate sources.csv from Deepgram's public docs index (llms.txt).

Usage:
    .venv/bin/python scripts/build_sources.py [--llms-url URL] [--manual PATH] [--out PATH]

What it does:
- Reads the "## Docs" and "## API Docs" sections of llms.txt. Every entry that links to a
  developers.deepgram.com page ending in ``.md`` becomes one row; the stored URL drops the
  ``.md`` (that is the customer-facing page). Changelog, Ask AI and the OpenAPI/AsyncAPI spec
  files are excluded.
- ``type`` is the first URL path segment (docs, reference, guides, developer-tools, ...);
  single-segment pages (home, support) get ``docs``.
- ``notes`` is the llms.txt one-line description ('' if none).
- ``topic``:
  * API Docs entries: the first breadcrumb after the "REST API" root
    ("REST API > Manage > Keys" -> "Manage").
  * Pages under a known nested path use PATH_TOPICS (e.g. docs/flux/* -> Speech-to-text).
  * Flat pages (most of /docs/*) inherit the topic of the sidebar section they sit in: llms.txt
    lists pages in sidebar order, and SECTION_STARTS marks the first page of each section.
    If Deepgram adds a new section, its pages inherit the previous section's topic until an
    entry is added to SECTION_STARTS.
- Manual rows (``scripts/manual_sources.csv``) are merged in: their non-empty cells win, blank
  cells are filled from llms.txt. Manual-only rows (e.g. the GitHub link) are appended at the end.
- Rows are deduplicated by URL; output order is llms.txt order, then manual-only rows.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Iterable
from urllib.parse import urlparse

import requests

LLMS_URL = "https://developers.deepgram.com/llms.txt"
DOCS_HOST = "developers.deepgram.com"
REPO = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO / "sources.csv"
DEFAULT_MANUAL = REPO / "scripts" / "manual_sources.csv"
COLUMNS = ("url", "title", "type", "customer_safe", "notes", "topic")

INCLUDED_SECTIONS = ("Docs", "API Docs")
EXCLUDED_PATHS = ("ask-ai",)
EXCLUDED_FIRST_SEGMENTS = ("changelog",)
BREADCRUMB_ROOT = "REST API"

# Path prefix -> topic for nested pages (checked longest prefix first). Does not change the
# running sidebar section.
PATH_TOPICS = {
    "developer-tools/": "Developer Tools",
    "trust-security/": "Trust & Security",
    "sdks/": "SDKs",
    "self-hosted/": "Self-Hosted",
    "guides/": "Platform",
    "docs/stt/": "Speech-to-text",
    "docs/flux/": "Speech-to-text",
    "docs/flux-tts/": "Text-to-speech",
    "docs/llm/": "LLM",
}

# First page of each sidebar section (path without .md) -> topic for it and the flat pages after it.
SECTION_STARTS = {
    "home": "Platform",
    "docs/build-voice-agent-with-pipecat-and-deepgram": "Integrations",
    "reference/deepgram-api-overview": "API",
    "docs/voice-agent": "Voice Agent",
    "docs/stt/getting-started": "Speech-to-text",
    "docs/tts-models-languages-overview": "Text-to-speech",
    "docs/llm": "LLM",
    "docs/audio-intelligence": "Audio Intelligence",
    "docs/text-intelligence": "Text Intelligence",
    "docs/self-hosted-introduction": "Self-Hosted",
}

_SECTION_RE = re.compile(r"^##\s+(?P<name>.+?)\s*$")
_ENTRY_RE = re.compile(
    r"^-\s+(?:(?P<crumbs>[^\[]+?)\s+)?\[(?P<title>[^\]]+)\]\((?P<url>[^)\s]+)\)"
    r"(?::\s*(?P<desc>.*))?$"
)


@dataclass(frozen=True)
class Row:
    """One sources.csv row."""

    url: str
    title: str
    type: str
    customer_safe: str = "yes"
    notes: str = ""
    topic: str = ""

    def as_dict(self) -> dict[str, str]:
        return {c: getattr(self, c) for c in COLUMNS}


@dataclass(frozen=True)
class Entry:
    """One parsed llms.txt link line."""

    section: str
    title: str
    url: str
    description: str
    breadcrumb: tuple[str, ...]


def parse_llms(text: str) -> list[Entry]:
    """Parse link entries from the included sections of llms.txt, in file order."""
    entries: list[Entry] = []
    section = ""
    for raw in text.splitlines():
        line = raw.strip()
        heading = _SECTION_RE.match(line)
        if heading:
            section = heading.group("name")
            continue
        if section not in INCLUDED_SECTIONS:
            continue
        match = _ENTRY_RE.match(line)
        if not match:
            continue
        crumbs = match.group("crumbs") or ""
        entries.append(
            Entry(
                section=section,
                title=match.group("title").strip(),
                url=match.group("url").strip(),
                description=(match.group("desc") or "").strip(),
                breadcrumb=tuple(c.strip() for c in crumbs.split(">") if c.strip()),
            )
        )
    return entries


def page_path(md_url: str) -> str | None:
    """Return the page path without '.md' (e.g. 'docs/diarization'), or None if not a docs page."""
    parsed = urlparse(md_url)
    if parsed.scheme != "https" or parsed.netloc != DOCS_HOST or parsed.query or parsed.fragment:
        return None
    path = parsed.path.strip("/")
    if not path.endswith(".md"):
        return None
    path = path[: -len(".md")]
    if not path or path in EXCLUDED_PATHS or path.split("/")[0] in EXCLUDED_FIRST_SEGMENTS:
        return None
    return path


def breadcrumb_topic(breadcrumb: tuple[str, ...]) -> str:
    """First breadcrumb under the 'REST API' root ('' if none)."""
    crumbs = list(breadcrumb)
    if crumbs and crumbs[0] == BREADCRUMB_ROOT:
        crumbs = crumbs[1:]
    return crumbs[0] if crumbs else ""


def path_topic(path: str) -> str:
    """Topic from PATH_TOPICS for a nested page path ('' if no prefix matches)."""
    for prefix in sorted(PATH_TOPICS, key=len, reverse=True):
        if path.startswith(prefix):
            return PATH_TOPICS[prefix]
    return ""


def rows_from_llms(text: str) -> list[Row]:
    """Turn llms.txt text into deduplicated rows (first occurrence wins), in file order."""
    rows: dict[str, Row] = {}
    section_topic = ""
    for entry in parse_llms(text):
        path = page_path(entry.url)
        if path is None:
            continue
        section_topic = SECTION_STARTS.get(path, section_topic)
        topic = breadcrumb_topic(entry.breadcrumb) or path_topic(path) or section_topic
        url = f"https://{DOCS_HOST}/{path}"
        if url in rows:
            continue
        rows[url] = Row(
            url=url,
            title=entry.title,
            type=path.split("/")[0] if "/" in path else "docs",
            notes=entry.description,
            topic=topic,
        )
    return list(rows.values())


def read_manual(path: Path) -> list[Row]:
    """Read manual rows (columns as sources.csv; 'topic' optional). Missing file -> []."""
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows: dict[str, Row] = {}
        for rec in reader:
            cells = {c: (rec.get(c) or "").strip() for c in COLUMNS}
            if cells["url"] and cells["url"] not in rows:
                rows[cells["url"]] = Row(**cells)
    return list(rows.values())


def merge(generated: Iterable[Row], manual: Iterable[Row]) -> list[Row]:
    """Apply manual rows over generated ones (non-empty manual cells win); append manual-only rows."""
    by_url = {row.url: row for row in manual}
    merged: list[Row] = []
    for row in generated:
        override = by_url.pop(row.url, None)
        if override is not None:
            row = replace(row, **{c: v for c, v in override.as_dict().items() if v})
        merged.append(row)
    return merged + list(by_url.values())


def write_rows(rows: Iterable[Row], out: Path) -> None:
    """Write rows to a CSV with COLUMNS header and '\\n' line endings."""
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row.as_dict())


def topic_counts(rows: Iterable[Row]) -> list[tuple[str, int]]:
    """Rows per topic, most first (ties by name); a blank topic is reported as '(none)'."""
    counts: dict[str, int] = {}
    for row in rows:
        name = row.topic or "(none)"
        counts[name] = counts.get(name, 0) + 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


def fetch_llms(url: str) -> str:
    """Download llms.txt."""
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return resp.text


def build(
    llms_url: str, manual: Path, out: Path, fetch: Callable[[str], str] = fetch_llms
) -> list[Row]:
    """Fetch llms.txt, merge with manual rows and write ``out``. Returns the rows written."""
    rows = merge(rows_from_llms(fetch(llms_url)), read_manual(manual))
    write_rows(rows, out)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Regenerate sources.csv from Deepgram llms.txt.")
    parser.add_argument("--llms-url", default=LLMS_URL, help=f"llms.txt URL (default: {LLMS_URL})")
    parser.add_argument("--manual", type=Path, default=DEFAULT_MANUAL,
                        help="manual rows merged into the output (default: scripts/manual_sources.csv)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="output CSV (default: sources.csv in the repo root)")
    args = parser.parse_args(argv)
    try:
        rows = build(args.llms_url, args.manual, args.out)
    except requests.RequestException as exc:
        print(f"build_sources: error: could not fetch {args.llms_url}: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {len(rows)} rows to {args.out}")
    for topic, count in topic_counts(rows):
        print(f"  {count:>4}  {topic}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
