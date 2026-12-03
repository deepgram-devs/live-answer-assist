"""T53: the committed mixed / small_talk scorecard sets stay valid, reproducible and free of
internal content. No network; the FAQ-overlap check runs only when the private frozen sets
exist locally."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from live_answer_assist.engine.sources import Allowlist, load_sources
from live_answer_assist.eval import sets as es

ROOT = Path(__file__).resolve().parent.parent
COMMITTED = ROOT / "tests" / "eval"
FROZEN = ROOT / "packages" / "appeng" / "data" / "eval"
ALLOWLIST = Allowlist(load_sources(ROOT / "sources.csv"))
INTERNAL_MARKERS = ("notion.so", "slack.com", "avoma.com", "collection://")


def _load(name: str) -> list[dict]:
    return es.load_jsonl(COMMITTED / name)


def _generator():
    spec = importlib.util.spec_from_file_location("make_mixed", COMMITTED / "make_mixed.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_mixed_is_valid_and_matches_outside_facts():
    records = es.validate_outside(_load("mixed.jsonl"), ALLOWLIST, where=es.MIXED)
    assert len(records) >= 30
    outside = {r["id"]: r for r in _load("outside.jsonl")}
    for raw in _load("mixed.jsonl"):
        src = outside[raw["source_id"]]
        assert raw["expected_fact"] == src["expected_fact"]
        assert raw["expected_pages"] == src["expected_pages"]
        assert es.normalize_question(raw["question"]) != es.normalize_question(src["question"])


def test_mixed_is_reproducible_from_generator():
    generated = _generator().build()
    assert generated == _load("mixed.jsonl")


def test_mixed_covers_each_variant_kind():
    kinds = {r["id"].split("-", 2)[2] for r in _load("mixed.jsonl")}
    assert {"it", "both", "stq_before", "stq_after", "before"} <= kinds


def test_small_talk_is_valid_and_large_enough():
    records = es.validate_small_talk(_load("small_talk.jsonl"))
    assert len(records) >= 20
    assert sum(r["question"].rstrip().endswith("?") for r in records) >= 5  # small-talk Qs


def test_ids_unique_across_committed_sets():
    ids = [r["id"] for name in ("outside.jsonl", "garbled.jsonl", "not_covered.jsonl",
                                "multiturn.jsonl", "mixed.jsonl", "small_talk.jsonl")
           for r in _load(name)]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("name,allowed", [
    ("mixed.jsonl", {"id", "question", "expected_pages", "expected_fact", "source_id"}),
    ("small_talk.jsonl", {"id", "question"}),
])
def test_no_internal_links_or_fields(name: str, allowed: set[str]):
    text = (COMMITTED / name).read_text(encoding="utf-8")
    for marker in INTERNAL_MARKERS:
        assert marker not in text.lower()
    for line in text.splitlines():
        assert set(json.loads(line)) <= allowed


@pytest.mark.skipif(not (FROZEN / "manifest.json").is_file(),
                    reason="private frozen FAQ sets not present")
def test_mixed_and_small_talk_are_not_faq_questions():
    faq = {es.question_hash(r["question"])
           for name in es.FROZEN_SETS for r in es.load_jsonl(FROZEN / f"{name}.jsonl")}
    es.validate_outside(_load("mixed.jsonl"), ALLOWLIST, faq, where=es.MIXED)
    es.validate_small_talk(_load("small_talk.jsonl"), faq)
