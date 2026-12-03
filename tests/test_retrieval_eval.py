"""T24c offline retrieval eval: hit@k of realistic customer questions over a committed docs
snapshot (no network), recorded as a golden with a floor. The fixture hit rate is optimistic by
construction (see tests/retrieval_eval.py); it guards against regressions only.

Real-docs-cache reports (tuned set, the two T24d held-out sets, the T43c multiturn cases and the
T43e topic-switch cases; hybrid ones also need the local embedding model in .cache/models) and
the pipeline-faithful check (tests/pipeline_retrieval.py; also needs packages/appeng/data) are
OPT-IN, so local cache state never fails the default suite:

    DG_RETRIEVAL_REAL=1 .venv/bin/python -m pytest -q tests/test_retrieval_eval.py

Regenerate the golden intentionally with: UPDATE_GOLDEN=1 pytest tests/test_retrieval_eval.py
"""

from __future__ import annotations

import functools
import json
import os
from pathlib import Path

import pytest

from live_answer_assist.engine.search import CallSearch
from live_answer_assist.engine.sources import load_sources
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
    load_topic_switch,
    real_cache_index,
    real_cache_pages,
    real_semantic,
    run_eval,
    snapshot_index,
    without_prior,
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
# T43e: hybrid multiturn hit@6 was 11/16 at T43c and stays there.
MULTITURN_HYBRID_REAL_MIN_HITS = 11  # of 16
# Topic-switch (T43e): unrelated earlier statements must not cost hits vs the same questions
# asked with no prior, nor vs setting memory off (tolerance 0 beyond these documented
# exceptions; real cache 2026-11-18, identical at HEAD b680494):
# - vs no prior, BM25: ts-tts-voices and ts-tts-websocket miss after their prior with setting
#   memory off too: the older context weight / topic carryover of the prior turns, not the
#   setting;
# - vs setting off, hybrid: ts-tts-voices (its in-context statement "we already use your
#   speech-to-text ..." is embedded in the semantic setting query) while ts-summaries-sentiment
#   gains (net 0). The semantic setting query keeps in-context statements on purpose (retry 1:
#   skipping them lost multiturn pages in the real pipeline).
TOPIC_SWITCH_KNOWN_LOSSES = {
    "bm25": {"ts-tts-voices", "ts-tts-websocket"},
    "hybrid": set(),
}
TOPIC_SWITCH_KNOWN_SETTING_LOSSES = {
    "bm25": set(),
    "hybrid": {"ts-tts-voices"},
}
# Pipeline-faithful check (tests/pipeline_retrieval.py: Core + the appeng package's FAQ-capped
# retriever, k=DEFAULT_RETRIEVAL_K, fake NO_CARD writer): expected page among the writer's
# retrieved URLs. Floors = HEAD b680494 (before T43e), real cache 2026-11-18: multiturn hybrid
# 12/16 (T43e retry 0 had 9/16), BM25 10/16. Topic-switch: no loss vs no prior or vs setting
# off beyond the documented hybrid swap above (hybrid 27/30, no prior 26, setting off 27;
# BM25 27/27/27).
PIPELINE_MULTITURN_MIN_HITS = {"hybrid": 12, "bm25": 10}  # of 16
PIPELINE_KNOWN_SETTING_LOSSES = {"hybrid": {"ts-tts-voices"}, "bm25": set()}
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


def _real_semantic(index):
    semantic = real_semantic(index, REPO / ".cache" / "models", REPO / ".cache" / "embeddings")
    if semantic is None:
        pytest.skip("embedding model unavailable (fastembed or .cache/models)")
    return semantic


@pytest.fixture(scope="module")
def real_hybrid(real_index):
    return _real_semantic(real_index)


def _hits(results) -> set[str]:
    return {r.id for r in results if r.hit}


@pytest.mark.parametrize("mode", ["bm25", "hybrid"])
def test_real_cache_topic_switch_report(real_index, request, capsys, monkeypatch, mode) -> None:
    """Unrelated earlier statements cost no hit vs no prior, and setting carryover no hit vs
    setting memory off, beyond the documented ones (tolerance 0)."""
    semantic = request.getfixturevalue("real_hybrid") if mode == "hybrid" else None
    data = load_topic_switch()
    with_prior = run_eval(real_index, data, semantic)
    bare = run_eval(real_index, without_prior(data), semantic)
    monkeypatch.setattr(harness, "CallSearch", functools.partial(CallSearch, setting_turns=0))
    setting_off = run_eval(real_index, data, semantic)
    lost = _hits(bare) - _hits(with_prior)
    lost_to_setting = _hits(setting_off) - _hits(with_prior)
    with capsys.disabled():
        print(f"\nreal-cache TOPIC-SWITCH {mode} hit@{data['k']}: "
              f"{len(_hits(with_prior))}/{len(with_prior)} (no prior {len(_hits(bare))}, "
              f"setting off {len(_hits(setting_off))}); lost vs no prior: "
              f"{sorted(lost) or 'none'}")
    assert lost <= TOPIC_SWITCH_KNOWN_LOSSES[mode], lost
    assert lost_to_setting <= TOPIC_SWITCH_KNOWN_SETTING_LOSSES[mode], lost_to_setting


def test_real_cache_multiturn_hybrid_report(real_index, real_hybrid, capsys) -> None:
    data = load_multiturn()
    results = run_eval(real_index, data, real_hybrid)
    misses = [r.id for r in results if not r.hit]
    hits = sum(r.hit for r in results)
    with capsys.disabled():
        print(f"\nreal-cache MULTITURN hybrid hit@{data['k']}: {hits}/{len(results)}; "
              f"misses: {misses or 'none'}")
    assert hits >= MULTITURN_HYBRID_REAL_MIN_HITS, misses


# ---------- pipeline-faithful retrieval (Core + package retriever, fake writer) ----------

def _pipeline_setup(mode: str, monkeypatch):
    import asyncio  # noqa: PLC0415

    from live_answer_assist import cli  # noqa: PLC0415
    from live_answer_assist.engine import semantic  # noqa: PLC0415
    from tests import pipeline_retrieval  # noqa: PLC0415

    _real_index()  # opt-in + docs cache checks
    # Opt-in: the real local model (conftest swaps it for a stub in every other test); model
    # files and chunk vectors come from the repo's .cache (build_setup sets both dirs).
    monkeypatch.setattr(cli, "FastEmbedder", semantic.FastEmbedder)
    try:
        return asyncio.run(pipeline_retrieval.build_setup(semantic=mode == "hybrid"))
    except pipeline_retrieval.PipelineUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.parametrize("mode", ["hybrid", "bm25"])
def test_real_pipeline_retrieval_report(capsys, monkeypatch, mode) -> None:
    import asyncio  # noqa: PLC0415

    from tests import pipeline_retrieval as pr  # noqa: PLC0415

    setup = _pipeline_setup(mode, monkeypatch)
    results = asyncio.run(pr.report(setup))
    multiturn = results["multiturn"]
    with_prior = pr.hits(results["topic-switch"])
    bare = pr.hits(results["topic-switch-no-prior"])
    off = pr.hits(results["topic-switch-setting-off"])
    with capsys.disabled():
        print(f"\nreal PIPELINE {mode}: multiturn {len(pr.hits(multiturn))}/{len(multiturn)}"
              f" (misses {sorted(r.id for r in multiturn if not r.hit)}); topic-switch "
              f"{len(with_prior)}/{len(results['topic-switch'])} (no prior {len(bare)}, "
              f"setting off {len(off)}); LLM calls {setup.llm.calls} (fake)")
    assert setup.llm.calls == len(multiturn) + 3 * len(results["topic-switch"])
    assert len(pr.hits(multiturn)) >= PIPELINE_MULTITURN_MIN_HITS[mode]
    assert not bare - with_prior, bare - with_prior
    assert off - with_prior <= PIPELINE_KNOWN_SETTING_LOSSES[mode], off - with_prior
