"""Approved sources (sources.csv) and the URL allowlist built from them.

Only rows with ``customer_safe == "yes"`` are loaded. The allowlist is exact-match: a URL is
approved only if it equals an approved source URL after trimming surrounding whitespace.
An optional ``topic`` column is read when present; older CSVs without it still load.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

REQUIRED_COLUMNS = ("url", "title", "type", "customer_safe", "notes")
OPTIONAL_COLUMNS = ("topic",)


class SourcesError(ValueError):
    """Raised when the sources file is missing or malformed."""


@dataclass(frozen=True)
class Source:
    """One approved, customer-safe source."""

    url: str
    title: str
    type: str
    notes: str = ""
    topic: str = ""


def _cell(row: dict[str, str | None], name: str) -> str:
    """Return a stripped cell value ('' if missing)."""
    return (row.get(name) or "").strip()


def load_sources(path: str | Path) -> list[Source]:
    """Load customer-safe sources from a CSV with columns url,title,type,customer_safe,notes.

    An optional ``topic`` column is read if present (empty otherwise).
    """
    path = Path(path)
    if not path.is_file():
        raise SourcesError(f"sources file not found: {path}")
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = [(name or "").strip() for name in (reader.fieldnames or [])]
        missing = [c for c in REQUIRED_COLUMNS if c not in header]
        if missing:
            raise SourcesError(
                f"sources file {path} is missing column(s) {', '.join(missing)}; "
                f"expected columns: {', '.join(REQUIRED_COLUMNS)}"
            )
        reader.fieldnames = header
        sources = []
        for row in reader:
            url = _cell(row, "url")
            if not url or _cell(row, "customer_safe").lower() != "yes":
                continue
            sources.append(
                Source(
                    url=url,
                    title=_cell(row, "title") or url,
                    type=_cell(row, "type"),
                    notes=_cell(row, "notes"),
                    topic=_cell(row, "topic"),
                )
            )
    return sources


def load_unsafe_urls(path: str | Path) -> list[str]:
    """URLs of the rows in a sources CSV whose customer_safe is not ``yes`` (in file order).

    Same file and columns as `load_sources`, same errors. These pages must not reach a card
    any other way (e.g. as package extra sources).
    """
    path = Path(path)
    if not path.is_file():
        raise SourcesError(f"sources file not found: {path}")
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [(name or "").strip() for name in (reader.fieldnames or [])]
        missing = [c for c in REQUIRED_COLUMNS if c not in reader.fieldnames]
        if missing:
            raise SourcesError(f"sources file {path} is missing column(s) {', '.join(missing)}")
        return [url for row in reader
                if (url := _cell(row, "url")) and _cell(row, "customer_safe").lower() != "yes"]


class Allowlist:
    """Exact-match URL allowlist built from approved sources."""

    def __init__(self, sources: Iterable[Source]) -> None:
        self._titles: dict[str, str] = {}
        for source in sources:
            self._titles.setdefault(source.url.strip(), source.title)

    def is_allowed(self, url: object) -> bool:
        """True only if ``url`` exactly equals an approved URL (whitespace-trimmed)."""
        return isinstance(url, str) and url.strip() in self._titles

    def title_for(self, url: str) -> str | None:
        """Approved title for ``url``, or None if it is not allowlisted."""
        return self._titles.get(url.strip()) if isinstance(url, str) else None

    @property
    def urls(self) -> list[str]:
        """All approved URLs, in source order."""
        return list(self._titles)

    def __len__(self) -> int:
        return len(self._titles)

    def __contains__(self, url: object) -> bool:
        return self.is_allowed(url)
