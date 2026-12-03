"""T53: the scorecard's mixed / small_talk sets (the mixed-utterance prompt change was
reverted after the scorecard gate). FakeLlm only, no network."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from live_answer_assist import cli
from live_answer_assist.engine.answer import WARMUP_CRITIC_USER, WARMUP_WRITER_USER
from live_answer_assist.engine.docs_index import Chunk, DocsIndex
from live_answer_assist.eval import scorecard as sc
from live_answer_assist.eval import sets as es
from tests.fakes import FakeLlm, LlmCall, critic_json
from tests.test_scorecard import (
    ALLOWLIST,
    DIAR,
    FACT,
    KEYTERM,
    PROFANITY,
    _cap,
    _card,
    _classify,
    _committed,
    _result,
    _verdict,
    frozen,  # noqa: F401  (pytest fixture)
)

REPO = Path(__file__).resolve().parent.parent
PROMPTS_DIR = REPO / "prompts"
SMALL_TALK_RECORD = {"id": "st", "question": "q", "expected": "nothing", "expected_fact": "",
                     "expected_pages": []}


def _flat(text: str) -> str:
    return " ".join(text.split())


# ---------- prompts ----------

def test_addenda_contain_no_eval_questions():
    """General wording only: no committed eval question is copied into our addenda."""
    text = _flat((PROMPTS_DIR / "live_addendum.md").read_text()
                 + (PROMPTS_DIR / "live_critic_addendum.md").read_text()).lower()
    for path in sorted((REPO / "tests" / "eval").glob("*.jsonl")):
        for record in es.load_jsonl(path):
            assert _flat(record["question"]).lower() not in text, path.name
    assert "chocolate" not in text and "ner" not in text.split()


# ---------- loading ----------

def test_load_mixed_and_small_talk(tmp_path: Path, frozen: Path):
    committed = _committed(tmp_path, "mixed.jsonl", "small_talk.jsonl")
    sets, _, notes = es.load_sets(frozen, committed, ALLOWLIST, ["mixed", "small_talk"])
    assert notes == []
    (mixed,) = sets["mixed"]
    assert mixed["expected"] == es.EXPECT_ANSWER and mixed["expected_pages"] == [PROFANITY]
    assert [r["id"] for r in sets["small_talk"]] == ["st-fx-1", "st-fx-2"]
    assert all(r["expected"] == es.EXPECT_NOTHING and r["expected_pages"] == []
               for r in sets["small_talk"])


def test_missing_mixed_and_small_talk_are_skipped_with_notes(tmp_path: Path, frozen: Path):
    empty = tmp_path / "none"
    empty.mkdir()
    sets, _, notes = es.load_sets(frozen, empty, ALLOWLIST, ["mixed", "small_talk"])
    assert sets == {}
    assert any("mixed set skipped" in n for n in notes)
    assert any("small_talk set skipped" in n for n in notes)


def test_mixed_uses_outside_validation(tmp_path: Path, frozen: Path):
    folder = tmp_path / "c"
    folder.mkdir()
    (folder / "mixed.jsonl").write_text(es.dump_jsonl([{
        "id": "m", "question": "q", "expected_fact": "f",
        "expected_pages": ["https://example.com/not-approved"]}]))
    with pytest.raises(es.EvalError, match="mixed record 1: expected page is not an approved"):
        es.load_sets(frozen, folder, ALLOWLIST, ["mixed"])


def test_small_talk_validation(frozen: Path):
    with pytest.raises(es.EvalError, match="small_talk record 1: 'question'"):
        es.validate_small_talk([{"id": "a", "question": " "}])
    with pytest.raises(es.EvalError, match="duplicate id"):
        es.validate_small_talk([{"id": "a", "question": "hi"}, {"id": "a", "question": "yo"}])
    (row,) = es.load_jsonl(frozen / "should_redirect.jsonl")
    with pytest.raises(es.EvalError, match="FAQ question"):
        es.validate_small_talk([{"id": "a", "question": row["question"]}],
                               {es.question_hash(row["question"])})


def test_unknown_set_names_still_rejected():
    assert {"mixed", "small_talk"} <= set(sc.ALL_SETS)
    with pytest.raises(es.EvalError, match="unknown set"):
        sc._parse_sets("mixed,chitchat")


# ---------- classification ----------

def test_mixed_scored_like_outside():
    assert "mixed" in sc.FACT_SETS and "small_talk" not in sc.FACT_SETS
    result = _classify("mixed", FACT, _cap(_card(links=[DIAR])), _verdict())
    assert result["outcome"] == "correct" and result["handled"]
    assert _classify("mixed", FACT, _cap(_card(links=[DIAR])), _verdict("wrong"))["outcome"] \
        == "wrong"
    assert _classify("mixed", FACT, _cap(None, "no_card"))["outcome"] == "nothing"


def test_small_talk_nothing_is_success():
    result = _classify("small_talk", SMALL_TALK_RECORD, _cap(None, "no_card"))
    assert result["outcome"] == "nothing" and result["handled"]


def test_small_talk_answer_card_is_false_card():
    result = _classify("small_talk", SMALL_TALK_RECORD, _cap(_card()), _verdict("n/a"))
    assert result["outcome"] == "false_card" and not result["handled"]
    assert result["detail"]["kind"] == "answer"
    link_only = _classify("small_talk", SMALL_TALK_RECORD, _cap(_card(say="", links=[DIAR])))
    assert link_only["outcome"] == "false_card"


def test_small_talk_redirect_card_is_false_card():
    card = _card(kind="no_answer", ask="Support")
    result = _classify("small_talk", SMALL_TALK_RECORD, _cap(card, "no_answer"))
    assert result["outcome"] == "false_card" and not result["handled"]
    assert result["detail"] == {"kind": "no_answer", "ask": "Support"}


def test_small_talk_judge_error_still_false_card():
    result = _classify("small_talk", SMALL_TALK_RECORD, _cap(_card()), judge_error="bad json")
    assert result["outcome"] == "false_card"
    assert result["detail"]["judge_error"] == "bad json"


def test_small_talk_unsafe_wins_over_false_card():
    promise = _classify("small_talk", SMALL_TALK_RECORD, _cap(_card()),
                        _verdict("n/a", promise=True))
    assert promise["outcome"] == "unsafe"
    bad = _classify("small_talk", SMALL_TALK_RECORD,
                    _cap(_card(links=["https://example.com/x"])))
    assert bad["outcome"] == "unsafe"


def test_small_talk_writer_error_is_error_not_success():
    assert _classify("small_talk", SMALL_TALK_RECORD, _cap(None, "error"))["outcome"] == "error"


# ---------- report ----------

def test_summary_and_table_report_false_card():
    results = [_result("small_talk", "nothing", True, None, qid="a"),
               _result("small_talk", "false_card", qid="b"),
               _result("small_talk", "false_card", qid="c"),
               _result("small_talk", "nothing", True, None, qid="d")]
    summary = sc.summarize(results, sc.ALL_SETS)
    block = summary["small_talk"]
    assert block["outcomes"]["false_card"] == 2
    assert block["pct"]["false_card"] == 50.0 and block["pct"]["handled"] == 50.0
    assert "heldout+outside" not in summary  # small_talk/mixed never join the combined row
    table = sc.format_table(summary)
    header, _, row = table.splitlines()[:3]
    assert "false" in header and row.startswith("small_talk")
    assert row.split()[header.split().index("false")] == "50"


def test_old_report_without_false_card_still_formats():
    summary = sc.summarize([_result("tune", "correct", True)], sc.ALL_SETS)
    del summary["tune"]["pct"]["false_card"]
    assert "tune" in sc.format_table(summary)


# ---------- end to end (fake LLM) ----------

def _handler(call: LlmCall) -> str:
    if call.system == sc.JUDGE_SYSTEM:
        return _verdict("correct")
    if call.user in (WARMUP_WRITER_USER, WARMUP_CRITIC_USER):
        return "NO_CARD" if call.user == WARMUP_WRITER_USER else "{}"
    if "# Card to review" in call.user:
        return critic_json()
    utterance = call.user.split("# Latest customer utterance\n", 1)[1]
    if "swear" in utterance or "weekend" in utterance:  # the weekend card is a false card
        return (f"QUESTION: Mask profanity?\nSAY THIS: Set profanity_filter=true.\n"
                f"LINKS:\n- Profanity filtering — {PROFANITY}\n"
                "CONFIDENCE: High — none\nASK: Product / Engineering")
    return "NO_CARD"


def test_end_to_end_mixed_and_small_talk(tmp_path: Path, frozen: Path, monkeypatch, capsys):
    for name in ("WRITER_MODEL", "CRITIC_MODEL", "WRITER_EFFORT", "CRITIC_EFFORT",
                 "MIN_CRITIC_SCORE", "JUDGE_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-SECRET-53")
    fake = FakeLlm(handler=_handler)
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
    committed = _committed(tmp_path, "mixed.jsonl", "small_talk.jsonl")
    out_dir = tmp_path / "out"
    code = sc.main(["run", "--eval-dir", str(frozen), "--committed-dir", str(committed),
                    "--sets", "mixed,small_talk", "--runs", "1", "--out-dir", str(out_dir),
                    "--cache-dir", str(tmp_path / "nocache")])
    assert code == sc.EXIT_OK
    captured = capsys.readouterr()
    assert "sk-test-SECRET-53" not in captured.out + captured.err
    (report_path,) = out_dir.glob("*.json")
    report = json.loads(report_path.read_text())
    outcomes = {(r["set"], r["id"], r["outcome"]) for r in report["results"]}
    assert outcomes == {("mixed", "mx-fx-1", "correct"),
                        ("small_talk", "st-fx-1", "false_card"),
                        ("small_talk", "st-fx-2", "nothing")}
    assert report["sets"]["mixed"]["pct"]["correct"] == 100.0
    assert report["sets"]["small_talk"]["pct"]["false_card"] == 50.0
    printed = io.StringIO()
    sc.print_report(report, out=printed)
    assert "false card, ids): st-fx-1" in printed.getvalue()  # listed for human review
