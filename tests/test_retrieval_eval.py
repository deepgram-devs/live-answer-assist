"""T24c offline retrieval eval: hit@k of realistic customer questions over a committed docs
snapshot (no network), recorded as a golden with a floor. The fixture hit rate is optimistic by
construction (see tests/retrieval_eval.py); it guards against regressions only.

Real-docs-cache reports (tuned set, the two T24d held-out sets and the T43c multiturn cases) are
OPT-IN, so local cache state never fails the default suite:

    DG_RETRIEVAL_REAL=1 .venv/bin/python -m pytest -q tests/test_retrieval_eval.py

Regenerate the golden intentionally with: UPDATE_GOLDEN=1 pytest tests/test_retrieval_eval.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from dg_link_helper.engine.sources import load_sources
import tests.retrieval_eval as harness
from tests.retrieval_eval import (
    EVAL_FILE,
    HELDOUT2_FILE,
    HELDOUT_FILE,
    SNAPSHOT_FILE,
    SOURCES_FILE,
    hit_rate,
    load_eval,
    load_multiturn,
    real_cache_index,
    real_cache_pages,
    run_eval,
    snapshot_index,
)

REPO = Path(__file__).resolve().parent.parent
GOLDEN = REPO / "tests" / "golden" / "retrieval_eval.json"
FIXTURE_FLOOR = 0.9
REAL_CACHE_FLOOR = 0.85
# Honest held-out hits on the real cache (T24d: same before and after its search changes).
HELDOUT_REAL_MIN_HITS = 6  # of 11
HELDOUT2_REAL_MIN_HITS = 6  # of 11
# Multiturn (T43c): the scorecard's multiturn set as retrieval cases (setting stated earlier in
# the call). BM25 hit@6 on the real cache was 9/16 before setting carryover, 11/16 after.
MULTITURN_REAL_MIN_HITS = 11  # of 16
REAL_ENV = "DG_RETRIEVAL_REAL"
# The two live-call misses that motivated T24c must stay fixed.
MUST_HIT = ("python-sdk-async", "python-sdk-a-sync-mistranscribed",
            "word-timestamps-after-sdk-question")


@pytest.fixture(scope="module")
def results():
    return run_eval(snapshot_index())


def _assert_well_formed(data: dict, approved: set[str]) -> None:
    assert data["k"] == 6
    ids = [c["id"] for c in data["cases"]]
    assert len(set(ids)) == len(ids)
    for case in data["cases"]:
        assert case["question"].strip() and case["acceptable"]
        assert set(case["acceptable"]) <= approved, case["id"]  # allowlisted pages only
        for turn in case.get("prior", []):
            assert turn["speaker"] in ("customer", "rep") and turn["text"].strip()


def test_eval_cases_are_well_formed() -> None:
    data = load_eval()
    _assert_well_formed(data, {s.url for s in load_sources(SOURCES_FILE)})
    assert 25 <= len(data["cases"]) <= 40


@pytest.mark.parametrize("path", [HELDOUT_FILE, HELDOUT2_FILE], ids=["heldout", "heldout2"])
def test_heldout_cases_are_well_formed_and_separate(path) -> None:
    heldout = load_eval(path)
    _assert_well_formed(heldout, {s.url for s in load_sources(SOURCES_FILE)})
    assert len(heldout["cases"]) == 11
    others = [load_eval(), load_eval(HELDOUT2_FILE if path == HELDOUT_FILE else HELDOUT_FILE)]
    for other in others:
        assert not {c["id"] for c in heldout["cases"]} & {c["id"] for c in other["cases"]}
        assert not ({c["question"].lower() for c in heldout["cases"]}
                    & {c["question"].lower() for c in other["cases"]})


def test_snapshot_is_built_from_tuned_cases_only(monkeypatch, tmp_path) -> None:
    """The held-out set must never shape the committed snapshot."""
    seen: list[dict] = []
    monkeypatch.setattr(harness, "real_cache_index", lambda: None)
    monkeypatch.setattr(harness, "snapshot_pages", lambda index, data: seen.append(data) or {})
    harness.write_snapshot(tmp_path / "snapshot.json")
    assert seen == [load_eval(EVAL_FILE)]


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


def _real_index():
    if not os.environ.get(REAL_ENV):
        pytest.skip(f"real-cache eval is opt-in: set {REAL_ENV}=1")
    if not real_cache_pages():
        pytest.skip("no real docs cache under .cache/sources/")
    return real_cache_index()


@pytest.fixture(scope="module")
def real_index():
    return _real_index()


def test_real_cache_hit_rate_report(real_index, capsys) -> None:
    results = run_eval(real_index)
    misses = [r.id for r in results if not r.hit]
    with capsys.disabled():
        print(f"\nreal-cache tuned hit@{load_eval()['k']}: "
              f"{sum(r.hit for r in results)}/{len(results)}; misses: {misses or 'none'}")
    assert hit_rate(results) >= REAL_CACHE_FLOOR, misses


@pytest.mark.parametrize(
    ("name", "path", "min_hits"),
    [("HELD-OUT", HELDOUT_FILE, HELDOUT_REAL_MIN_HITS),
     ("HELD-OUT-2", HELDOUT2_FILE, HELDOUT2_REAL_MIN_HITS)],
    ids=["heldout", "heldout2"],
)
def test_real_cache_heldout_report(real_index, capsys, name, path, min_hits) -> None:
    data = load_eval(path)
    results = run_eval(real_index, data)
    misses = [r.id for r in results if not r.hit]
    hits = sum(r.hit for r in results)
    with capsys.disabled():
        print(f"\nreal-cache {name} hit@{data['k']}: {hits}/{len(results)}; "
              f"misses: {misses or 'none'}")
    assert hits >= min_hits, misses


def test_real_cache_multiturn_report(real_index, capsys) -> None:
    data = load_multiturn()
    results = run_eval(real_index, data)
    misses = [r.id for r in results if not r.hit]
    hits = sum(r.hit for r in results)
    with capsys.disabled():
        print(f"\nreal-cache MULTITURN hit@{data['k']}: {hits}/{len(results)}; "
              f"misses: {misses or 'none'}")
    assert hits >= MULTITURN_REAL_MIN_HITS, misses
