"""The committed scorecard sets in tests/eval/ stay valid and free of internal content.

No network, no private data needed: the FAQ-overlap check runs only when the gitignored frozen
sets exist locally (skipped otherwise).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from live_answer_assist.engine.sources import Allowlist, load_sources
from live_answer_assist.eval import sets as es

ROOT = Path(__file__).resolve().parent.parent
COMMITTED = ROOT / "tests" / "eval"
FROZEN = ROOT / "packages" / "appeng" / "data" / "eval"
ALLOWLIST = Allowlist(load_sources(ROOT / "sources.csv"))
# Hosts whose links are internal and must never appear in committed eval text.
INTERNAL_MARKERS = ("notion.so", "slack.com", "avoma.com", "collection://")


def _load(name: str) -> list[dict]:
    return es.load_jsonl(COMMITTED / name)


def _outside() -> list[dict]:
    return es.validate_outside(_load("outside.jsonl"), ALLOWLIST)


def test_outside_is_valid_and_large_enough():
    records = _outside()
    assert len(records) >= 30
    for record in records:
        assert all(url.startswith("https://" + es.DOCS_HOST) for url in record["expected_pages"])


def test_outside_spans_many_pages():
    pages = {url for r in _outside() for url in r["expected_pages"]}
    assert len(pages) >= 25


def test_garbled_is_outside_only_and_resolves():
    raw = _load("garbled.jsonl")
    assert raw, "committed garbled set is empty"
    assert {r["source_set"] for r in raw} == {es.OUTSIDE}
    records = es.validate_garbled(raw, {es.OUTSIDE: _outside()})
    assert all(r["expected_fact"] and r["expected_pages"] for r in records)


def test_garbled_differs_from_its_source():
    outside = {r["id"]: r["question"] for r in _outside()}
    for record in _load("garbled.jsonl"):
        source = outside[record["source_id"]]
        assert es.normalize_question(record["question"]) != es.normalize_question(source)


def test_not_covered_is_valid_and_ids_unique_across_files():
    not_covered = es.validate_not_covered(_load("not_covered.jsonl"))
    assert len(not_covered) >= 10
    ids = [r["id"] for name in ("outside.jsonl", "garbled.jsonl", "not_covered.jsonl")
           for r in _load(name)]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("name", ["outside.jsonl", "garbled.jsonl", "not_covered.jsonl"])
def test_committed_sets_have_no_internal_links_or_fields(name: str):
    text = (COMMITTED / name).read_text(encoding="utf-8").lower()
    for marker in INTERNAL_MARKERS:
        assert marker not in text
    allowed = {"id", "question", "expected_pages", "expected_fact", "source_id", "source_set"}
    for line in text.splitlines():
        assert set(json.loads(line)) <= allowed


@pytest.mark.skipif(not (FROZEN / "manifest.json").is_file(),
                    reason="private frozen FAQ sets not present")
def test_committed_questions_are_not_faq_questions():
    faq = {es.question_hash(r["question"])
           for name in es.FROZEN_SETS for r in es.load_jsonl(FROZEN / f"{name}.jsonl")}
    es.validate_outside(_load("outside.jsonl"), ALLOWLIST, faq)
    for name in ("garbled.jsonl", "not_covered.jsonl"):
        for record in _load(name):
            assert es.question_hash(record["question"]) not in faq
