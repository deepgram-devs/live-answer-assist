"""T49: scorecard consistency metric (all-same, modal share, flip pairs, input split)."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any

import pytest

from live_answer_assist import cli
from live_answer_assist.engine.answer import WARMUP_CRITIC_USER, WARMUP_WRITER_USER
from live_answer_assist.engine.docs_index import Chunk, DocsIndex
from live_answer_assist.eval import scorecard as sc
from tests.fakes import FakeLlm, LlmCall, critic_json
from tests.test_scorecard import KEYTERM, PROFANITY, _committed, _verdict, frozen  # noqa: F401

SECRET = "SECRET QUESTION TEXT"


def _r(qid: str, outcome: str, retrieval: str = "r1", transcript: str = "t1",
       set_name: str = "outside") -> dict[str, Any]:
    return {"set": set_name, "id": qid, "question": SECRET, "run": 1, "outcome": outcome,
            "handled": outcome == "correct", "detail": {}, "guard_trip": False,
            "latency_ms": 1000.0, "timings": {}, "usage": {},
            "retrieval_hash": retrieval, "transcript_hash": transcript}


# ---------- pure metric ----------

def test_all_same_outcomes():
    block = sc.consistency_set([_r("a", "correct") for _ in range(3)]
                               + [_r("b", "redirect") for _ in range(3)])
    assert block["questions"] == 2 and block["runs_per_question"] == {"min": 3, "max": 3}
    assert block["all_same"] == 2 and block["all_same_pct"] == 100.0
    assert block["modal_share_mean"] == 1.0
    assert block["flips"] == {} and block["flipped"]["total"] == 0


def test_flips_and_modal_share():
    results = ([_r("a", "correct"), _r("a", "redirect"), _r("a", "redirect")]
               + [_r("b", "correct"), _r("b", "wrong"), _r("b", "nothing")]
               + [_r("c", "nothing")] * 3)
    block = sc.consistency_set(results)
    assert block["questions"] == 3 and block["all_same"] == 1
    assert block["all_same_pct"] == pytest.approx(33.3)
    assert block["modal_share_mean"] == pytest.approx(round((2 / 3 + 1 / 3 + 1) / 3, 3))
    assert block["flipped"]["total"] == 2


def test_flip_pair_counts_are_questions_per_pair_in_outcome_order():
    results = ([_r("a", "redirect"), _r("a", "correct"), _r("a", "correct")]
               + [_r("b", "correct"), _r("b", "redirect")]
               + [_r("c", "nothing"), _r("c", "wrong"), _r("c", "correct")])
    flips = sc.consistency_set(results)["flips"]
    # pair keys follow OUTCOMES order (correct, wrong, ..., redirect, nothing), never reversed
    assert flips == {"correct<->redirect": 2, "correct<->wrong": 1,
                     "correct<->nothing": 1, "wrong<->nothing": 1}
    assert "redirect<->correct" not in flips


def test_input_varied_vs_same_input_split():
    results = (
        # same inputs, output flipped: the model alone
        [_r("same", "correct"), _r("same", "redirect")]
        # retrieval differed across runs
        + [_r("ret", "correct", retrieval="r1"), _r("ret", "redirect", retrieval="r2")]
        # transcript differed across runs
        + [_r("tr", "correct", transcript="t1"), _r("tr", "nothing", transcript="t2")]
        # a run never reached the pipeline (no hashes)
        + [_r("unk", "correct"), _r("unk", "error", retrieval="", transcript="")]
        # inputs varied but the outcome did not flip
        + [_r("steady", "redirect", retrieval="x"), _r("steady", "redirect", retrieval="y")]
    )
    block = sc.consistency_set(results)
    assert block["flipped"] == {"total": 4, "input_varied": 2, "same_input": 1,
                                "input_unknown": 1}
    assert block["input_varied"] == {"any": 3, "retrieval": 2, "transcript": 1}


def test_single_runs_give_no_consistency_and_combined_row():
    assert sc.consistency_set([_r("a", "correct")]) is None
    results = ([_r("a", "correct", set_name="heldout")] * 2
               + [_r("a", "redirect", set_name="outside")] * 2  # same id, other set
               + [_r("z", "correct", set_name="tune")])          # one run only
    out = sc.consistency(results, sc.ALL_SETS)
    assert list(out) == ["heldout", "outside", sc.COMBINED]
    # the combined row groups by (set, id): two all-same questions, not one flip
    assert out[sc.COMBINED]["questions"] == 2 and out[sc.COMBINED]["all_same"] == 2


def test_table_and_summary_file_have_no_question_text_ids_or_hashes():
    results = [_r("qid-secret-1", "correct", retrieval="hash-aaaa"),
               _r("qid-secret-1", "redirect", retrieval="hash-bbbb")]
    report = sc.build_report(sc.RunState(results=results), sc.ALL_SETS,
                             {"package": "appeng", "notes": ["note text"], "runs": 2})
    assert report["consistency"]["outside"]["flips"] == {"correct<->redirect": 1}
    summary = sc.consistency_baseline(report)
    text = json.dumps(summary)
    for leak in (SECRET, "qid-secret-1", "hash-aaaa", "hash-bbbb", "note text"):
        assert leak not in text
    assert "results" not in summary and summary["meta"]["package"] == "appeng"
    out = io.StringIO()
    sc.print_report(report, out)
    printed = out.getvalue()
    assert "all same" in printed and "correct<->redirect 1" in printed
    for leak in (SECRET, "hash-aaaa"):
        assert leak not in printed


def test_print_report_without_repeats_has_no_consistency_table():
    report = sc.build_report(sc.RunState(results=[_r("a", "correct")]), sc.ALL_SETS,
                             {"package": "appeng"})
    assert report["consistency"] == {}
    out = io.StringIO()
    sc.print_report(report, out)
    assert "all same" not in out.getvalue()


def test_repeat_is_an_alias_of_runs():
    args = sc.build_parser().parse_args(["run", "--repeat", "5"])
    assert args.runs == 5
    assert sc.build_parser().parse_args(["run"]).consistency_out is None


# ---------- harness input hashes ----------

def test_retrieval_recorder_passes_through_and_notes_blocks():
    fake = FakeLlm(responses=["one", "two"])
    recorder = sc.RetrievalRecorder(fake)
    block = {"type": "text", "text": "# Knowledge sources\n" + sc.RETRIEVED_HEADER + "\nX"}
    kwargs = dict(model="m", system=[{"type": "text", "text": "rules"}, block], user="u",
                  max_tokens=10)
    assert asyncio.run(recorder.complete(**kwargs)) == "one"
    assert asyncio.run(recorder.complete(**kwargs)) == "two"
    assert recorder.blocks == [block["text"]]  # writer + critic share one block
    assert fake.calls[0].system == kwargs["system"] and fake.calls[0].user == "u"
    assert sc.retrieved_text("plain system") is None


# ---------- end to end (fake LLM scripted to vary across runs) ----------

def _scripted_handler() -> Any:
    """Swear-word question: card, NO_CARD, card on successive writer calls (same input).
    Other questions: always NO_CARD."""
    writer_calls = {"n": 0}

    def handler(call: LlmCall) -> str:
        if call.system == sc.JUDGE_SYSTEM:
            return _verdict("correct")
        if call.user in (WARMUP_WRITER_USER, WARMUP_CRITIC_USER):
            return "NO_CARD" if call.user == WARMUP_WRITER_USER else "{}"
        if "# Card to review" in call.user:
            return critic_json()
        utterance = call.user.split("# Latest customer utterance\n", 1)[1]
        if "swear" not in utterance:
            return "NO_CARD"
        writer_calls["n"] += 1
        if writer_calls["n"] == 2:
            return "NO_CARD"
        return (f"QUESTION: How do I mask profanity?\nSAY THIS: Set profanity_filter=true.\n"
                f"DETAILS:\nLINKS:\n- Profanity filtering — {PROFANITY}\n"
                "CONFIDENCE: High — none\nASK: Product / Engineering")

    return handler


def test_end_to_end_consistency_run(tmp_path: Path, frozen: Path, monkeypatch,  # noqa: F811
                                    capsys):
    for name in ("WRITER_MODEL", "CRITIC_MODEL", "WRITER_EFFORT", "CRITIC_EFFORT",
                 "MIN_CRITIC_SCORE", "JUDGE_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-SECRET-789")
    fake = FakeLlm(handler=_scripted_handler())
    monkeypatch.setattr(sc, "AnthropicLlm", lambda key: fake)
    index = DocsIndex([
        Chunk(url=PROFANITY, title="Profanity filtering", text="profanity_filter=true masks "
              "swear words in the transcript.", topic="STT"),
        Chunk(url=KEYTERM, title="Keyterm Prompting", text="keyterm boosts rare product "
              "names.", topic="STT"),
    ])

    async def fake_index(args, sources, status):
        return index

    monkeypatch.setattr(cli, "load_index", fake_index)
    committed = _committed(tmp_path, "outside.jsonl")
    out_dir, summary_path = tmp_path / "out", tmp_path / "consistency_baseline.json"
    code = sc.main(["run", "--eval-dir", str(frozen), "--committed-dir", str(committed),
                    "--sets", "outside", "--repeat", "3", "--concurrency", "1",
                    "--out-dir", str(out_dir), "--consistency-out", str(summary_path),
                    "--cache-dir", str(tmp_path / "nocache")])
    assert code == sc.EXIT_OK
    captured = capsys.readouterr()
    assert "sk-test-SECRET-789" not in captured.out + captured.err
    (report_path,) = out_dir.glob("*.json")
    report = json.loads(report_path.read_text())
    swear = [r for r in report["results"] if r["id"] == "out-fx-1"]
    assert sorted(r["outcome"] for r in swear) == ["correct", "correct", "nothing"]
    # identical question + retrieval on every run: one transcript and one retrieval hash
    assert len({r["transcript_hash"] for r in swear}) == 1
    assert len({r["retrieval_hash"] for r in swear}) == 1
    assert all(r["transcript_hash"] and r["retrieval_hash"] for r in swear)
    other = next(r for r in report["results"] if r["id"] == "out-fx-2")
    assert other["transcript_hash"] != swear[0]["transcript_hash"]
    block = report["consistency"]["outside"]
    assert block["questions"] == 2 and block["all_same"] == 1
    assert block["flips"] == {"correct<->nothing": 1}
    assert block["flipped"] == {"total": 1, "input_varied": 0, "same_input": 1,
                                "input_unknown": 0}
    assert block["modal_share_mean"] == pytest.approx(round((2 / 3 + 1) / 2, 3))
    text = summary_path.read_text()
    for leak in ("swear", "rare product", "Fixture outside", "out-fx-1", "out-fx-2",
                 swear[0]["retrieval_hash"], swear[0]["transcript_hash"]):
        assert leak not in text
    summary = json.loads(text)
    assert summary["consistency"]["outside"]["flips"] == {"correct<->nothing": 1}
    assert summary["meta"]["runs"] == 3 and "results" not in summary
