"""T49 adversarial: errors, mixed runs-per-question, multi-outcome flips, combined grouping."""

from __future__ import annotations

import asyncio
import json

from live_answer_assist.eval import scorecard as sc
from tests.fakes import FakeLlm
from tests.test_consistency_t49 import SECRET, _r


def test_error_run_counts_as_outcome_and_input_unknown():
    runs = [_r("q", "correct"), _r("q", "correct"), _r("q", "error", retrieval="", transcript="")]
    c = sc.consistency_set(runs)
    assert c["all_same"] == 0 and c["flipped"]["total"] == 1
    assert c["flipped"]["input_unknown"] == 1
    assert c["flipped"]["same_input"] == 0 and c["flipped"]["input_varied"] == 0
    assert list(c["flips"]) == ["correct<->error"]
    assert c["modal_share_mean"] == round(2 / 3, 3)


def test_error_plus_known_varied_inputs_still_counts_varied():
    runs = [_r("q", "correct", retrieval="a"), _r("q", "redirect", retrieval="b"),
            _r("q", "error", retrieval="", transcript="")]
    assert sc.consistency_set(runs)["flipped"]["input_varied"] == 1


def test_mixed_runs_per_question_and_single_run_questions_skipped():
    runs = ([_r("a", "correct")] * 5 + [_r("b", "redirect"), _r("b", "correct")]
            + [_r("c", "nothing")])
    c = sc.consistency_set(runs)
    assert c["questions"] == 2  # "c" ran once: excluded
    assert c["runs_per_question"] == {"min": 2, "max": 5}
    assert c["modal_share_mean"] == round((1.0 + 0.5) / 2, 3)
    assert c["all_same_pct"] == 50.0
    table = sc.format_consistency_table({"outside": c})
    assert "2-5" in table


def test_three_outcomes_count_every_pair_once():
    runs = [_r("q", "correct"), _r("q", "redirect"), _r("q", "nothing"), _r("q", "redirect")]
    c = sc.consistency_set(runs)
    assert c["flipped"]["total"] == 1
    assert c["flips"] == {"correct<->nothing": 1, "correct<->redirect": 1,
                          "redirect<->nothing": 1}


def test_combined_row_does_not_merge_same_id_across_sets():
    results = [_r("x", "correct", set_name="outside"), _r("x", "correct", set_name="outside"),
               _r("x", "redirect", set_name="heldout"), _r("x", "redirect", set_name="heldout")]
    out = sc.consistency(results, sc.ALL_SETS)
    assert out[sc.COMBINED]["questions"] == 2
    assert out[sc.COMBINED]["all_same"] == 2
    assert out[sc.COMBINED]["flipped"]["total"] == 0


def test_summary_file_has_no_question_text_ids_or_hashes_anywhere(tmp_path):
    results = []
    for n in range(4):
        for run, outcome in enumerate(("correct", "redirect", "error")):
            results.append({**_r(f"secret-id-{n}", outcome, retrieval=f"rhash{n}{run}",
                                 transcript=f"thash{n}", set_name="heldout"),
                            "run": run + 1})
    report = sc.build_report(sc.RunState(results=results), sc.ALL_SETS,
                             {"package": "appeng", "notes": [SECRET]})
    path = tmp_path / "c.json"
    sc.save_json(path, sc.consistency_baseline(report))
    text = path.read_text()
    assert SECRET not in text and "secret-id" not in text
    assert "rhash" not in text and "thash" not in text
    data = json.loads(text)
    assert set(data) == {"v", "meta", "consistency"}


def test_recorder_complete_with_meta_returns_inner_result_unchanged():
    fake = FakeLlm(responses=["exact text"])
    recorder = sc.RetrievalRecorder(fake)
    result = asyncio.run(recorder.complete_with_meta(model="m", system="sys", user="u",
                                                     max_tokens=5))
    assert result.text == "exact text"
    assert recorder.blocks == []
    assert fake.calls[0].system == "sys"
