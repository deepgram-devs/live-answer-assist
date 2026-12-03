"""Invariants for the committed repo sources.csv (the production allowlist)."""

import csv
from pathlib import Path
from urllib.parse import urlparse

from live_answer_assist.engine.sources import Allowlist, load_sources

REPO = Path(__file__).resolve().parent.parent
SOURCES = REPO / "sources.csv"
MANUAL = REPO / "scripts" / "manual_sources.csv"
DOCS_HOST = "developers.deepgram.com"
NON_DOCS_URLS = {"https://github.com/deepgram"}


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_repo_sources_urls_are_clean() -> None:
    urls = [r["url"] for r in _rows(SOURCES)]
    assert urls, "sources.csv is empty"
    assert len(urls) == len(set(urls)), "duplicate URLs"
    for url in urls:
        assert url == url.strip() and " " not in url, url
        assert url.startswith("https://"), url
        assert not url.endswith(".md"), url
        lower = url.lower()
        assert "/changelog" not in lower, url
        assert "ask-ai" not in lower, url
        assert not lower.endswith((".json", ".yaml", ".yml")), url
        assert "openapi" not in lower and "asyncapi" not in lower, url


def test_repo_sources_all_customer_safe_with_titles() -> None:
    rows = _rows(SOURCES)
    assert all(r["customer_safe"] == "yes" for r in rows)
    assert all(r["title"].strip() for r in rows)
    sources = load_sources(SOURCES)
    assert len(sources) == len(rows)
    assert len(Allowlist(sources).urls) == len(rows)


def test_repo_sources_keep_manual_rows_verbatim() -> None:
    by_url = {r["url"]: r for r in _rows(SOURCES)}
    manual = _rows(MANUAL)
    assert len(manual) == 6
    for m in manual:
        assert m["url"] in by_url, m["url"]
        got = by_url[m["url"]]
        for col in ("title", "type", "customer_safe"):
            assert got[col] == m[col], (m["url"], col)
        if m["notes"]:
            assert got["notes"] == m["notes"], m["url"]


def test_repo_sources_hosts_are_docs_except_github() -> None:
    urls = [r["url"] for r in _rows(SOURCES)]
    others = {u for u in urls if urlparse(u).hostname != DOCS_HOST}
    assert others == NON_DOCS_URLS
