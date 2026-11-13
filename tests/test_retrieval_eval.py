"""T24c offline retrieval eval: hit@k of realistic customer questions over a committed docs
snapshot (no network), recorded as a golden with a floor; plus an optional report against the
real docs cache (skipped when `.cache/sources/docs-v1/` has no pages).

Regenerate the golden intentionally with: UPDATE_GOLDEN=1 pytest tests/test_retrieval_eval.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from dg_link_helper.engine.sources import load_sources
from tests.retrieval_eval import (
    SNAPSHOT_FILE,
    SOURCES_FILE,
    hit_rate,
    load_eval,
    real_cache_index,
    real_cache_pages,
    run_eval,
    snapshot_index,
)

REPO = Path(__file__).resolve().parent.parent
GOLDEN = REPO / "tests" / "golden" / "retrieval_eval.json"
FIXTURE_FLOOR = 0.9
REAL_CACHE_FLOOR = 0.85
# The two live-call misses that motivated T24c must stay fixed.
MUST_HIT = ("python-sdk-async", "python-sdk-a-sync-mistranscribed",
            "word-timestamps-after-sdk-question")


@pytest.fixture(scope="module")
def results():
    return run_eval(snapshot_index())


def test_eval_cases_are_well_formed() -> None:
    data = load_eval()
    approved = {s.url for s in load_sources(SOURCES_FILE)}
    ids = [c["id"] for c in data["cases"]]
    assert data["k"] == 6
    assert 25 <= len(ids) <= 40 and len(set(ids)) == len(ids)
    for case in data["cases"]:
        assert case["question"].strip() and case["acceptable"]
        assert set(case["acceptable"]) <= approved, case["id"]  # allowlisted pages only
        for turn in case.get("prior", []):
            assert turn["speaker"] in ("customer", "rep") and turn["text"].strip()


def test_snapshot_pages_are_approved_and_small() -> None:
    pages = json.loads(SNAPSHOT_FILE.read_text(encoding="utf-8"))["pages"]
    approved = {s.url for s in load_sources(SOURCES_FILE)}
    assert set(pages) <= approved
    assert SNAPSHOT_FILE.stat().st_size < 300_000


def test_fixture_hit_rate_golden(results) -> None:
    actual = {
        "k": load_eval()["k"],
        "hit_rate": round(hit_rate(results), 4),
        "cases": {r.id: {"hit": r.hit, "pages": r.pages} for r in results},
    }
    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN.write_text(json.dumps(actual, indent=2) + "\n", encoding="utf-8")
    assert GOLDEN.exists(), f"missing golden {GOLDEN}; run with UPDATE_GOLDEN=1"
    assert actual == json.loads(GOLDEN.read_text(encoding="utf-8"))


def test_fixture_hit_rate_floor(results) -> None:
    misses = [r.id for r in results if not r.hit]
    assert hit_rate(results) >= FIXTURE_FLOOR, misses
    assert not set(MUST_HIT) & set(misses)


def test_eval_is_deterministic(results) -> None:
    assert run_eval(snapshot_index()) == results


@pytest.mark.skipif(not real_cache_pages(), reason="no real docs cache under .cache/sources/")
def test_real_cache_hit_rate_report(capsys) -> None:
    results = run_eval(real_cache_index())
    misses = [r.id for r in results if not r.hit]
    with capsys.disabled():
        print(f"\nreal-cache retrieval hit@{load_eval()['k']}: "
              f"{sum(r.hit for r in results)}/{len(results)}; misses: {misses or 'none'}")
    assert hit_rate(results) >= REAL_CACHE_FLOOR, misses
