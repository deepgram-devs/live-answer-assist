"""Tests for the opt-in scorecard (live_answer_assist/eval/): fixtures and fake LLMs only."""

from __future__ import annotations

import asyncio
import io
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from live_answer_assist import cli
from live_answer_assist.engine.answer import WARMUP_CRITIC_USER, WARMUP_WRITER_USER
from live_answer_assist.engine.docs_index import Chunk, DocsIndex
from live_answer_assist.engine.llm import LlmResult
from live_answer_assist.engine.sources import Allowlist, Source
from live_answer_assist.eval import scorecard as sc
from live_answer_assist.eval import sets as es
from live_answer_assist.events import CardEvent, DebugEvent, Link
from tests.fakes import FakeLlm, LlmCall, critic_json

REPO = Path(__file__).resolve().parent.parent
FIXTURES = REPO / "tests" / "fixtures" / "eval"
FAQ = FIXTURES / "faq.json"
DOCS = "https://developers.deepgram.com/docs/"
DIAR, SMART = DOCS + "diarization", DOCS + "smart-format"
PROFANITY, KEYTERM = DOCS + "profanity-filter", DOCS + "keyterm"
ALLOWLIST = Allowlist(
    [Source(url=url, title=url.rsplit("/", 1)[-1], type="docs")
     for url in (DIAR, SMART, PROFANITY, KEYTERM)]
)


@pytest.fixture
def frozen(tmp_path: Path) -> Path:
    eval_dir = tmp_path / "eval"
    es.freeze(FAQ, eval_dir, ALLOWLIST, now="2026-01-01T00:00:00Z")
    return eval_dir


def _committed(tmp_path: Path, *names: str) -> Path:
    folder = tmp_path / "committed"
    folder.mkdir(exist_ok=True)
    for name in names:
        shutil.copy(FIXTURES / name, folder / name)
    return folder


# ---------- split and freeze ----------

def test_split_is_deterministic_and_normalized():
    q = "How do I   turn on Diarization?"
    assert es.split_of(q) == es.split_of(q)
    assert es.split_of(q) == es.split_of("  how do i turn on diarization? ")
    assert es.question_id(q) == es.question_id(q.upper())
    assert len(es.question_id(q)) == es.ID_CHARS


def test_split_is_roughly_half_and_half():
    questions = [f"Fixture question number {n} about streaming?" for n in range(400)]
    tune = sum(1 for q in questions if es.split_of(q) == es.TUNE)
    assert 160 <= tune <= 240


def test_freeze_writes_sets_and_manifest(frozen: Path):
    manifest = json.loads((frozen / es.MANIFEST).read_text())
    counts = manifest["counts"]
    assert counts["tune"] + counts["heldout"] == 4
    assert counts["should_redirect"] == 1
    assert counts["defer"] == 1  # the DUPLICATE row is skipped
    assert manifest["skipped"]["duplicate"] == 1
    assert manifest["skipped"]["other_status"] == 1  # Needs review is excluded
    assert manifest["faq"] == {"source": "fixture (invented rows, not real FAQ content)",
                               "fetched_at": "2026-01-01"}
    assert manifest["frozen_at"] == "2026-01-01T00:00:00Z"
    for name in es.FROZEN_SETS:
        path = frozen / f"{name}.jsonl"
        assert manifest["files"][path.name] == es.file_sha256(path)
    assert es.verify_frozen(frozen)["counts"] == counts


def test_verified_records_and_split_match_hash(frozen: Path):
    records = es.load_jsonl(frozen / "tune.jsonl") + es.load_jsonl(frozen / "heldout.jsonl")
    for name in ("tune", "heldout"):
        for record in es.load_jsonl(frozen / f"{name}.jsonl"):
            assert es.split_of(record["question"]) == name
    by_q = {r["question"]: r for r in records}
    diar = by_q["Fixture: does the widget API label speakers 2?"]
    assert diar["expected_pages"] == [DIAR]  # slack/avoma/notion links dropped
    assert diar["expected_fact"].startswith("Yes, set diarize=true")
    assert diar["expected"] == "answer"
    assert diar["id"] == es.question_id(diar["question"])
    assert set(diar) == {"id", "question", "expected", "expected_fact", "expected_pages",
                         "topic", "time_sensitive"}
    # fragment and trailing punctuation removed before the exact allowlist match
    assert by_q["Fixture: can numbers be formatted?"]["expected_pages"] == [SMART]
    assert by_q["Fixture: can numbers be formatted?"]["time_sensitive"] is True
    assert by_q["Fixture: is the changelog page an expected page?"]["expected_pages"] == []
    assert by_q["Fixture: verified row number 3?"]["expected_pages"] == []


def test_disallowed_columns_never_written(frozen: Path):
    text = "".join(p.read_text() for p in frozen.iterdir())
    assert "Secret Customer" not in text
    assert "accounts" not in text and "segment" not in text


def test_unanswered_and_defer_sets(frozen: Path):
    (redirect,) = es.load_jsonl(frozen / "should_redirect.jsonl")
    assert redirect["expected"] == "redirect" and redirect["expected_fact"] == ""
    (defer,) = es.load_jsonl(frozen / "defer.jsonl")
    assert defer["expected"] == "account_team"
    assert not defer["question"].startswith("DUPLICATE")


def test_expected_pages_never_non_docs_hosts():
    allow = Allowlist([Source(url="https://deepgram.slack.com/archives/C1", title="x",
                              type="docs"), Source(url=DIAR, title="d", type="docs")])
    text = (f"https://deepgram.slack.com/archives/C1 https://app.avoma.com/m/1 "
            f"https://www.notion.so/p {DIAR}), https://developers.deepgram.com/docs/unknown")
    assert es.expected_pages(text, allow) == [DIAR]
    assert es.expected_pages([DIAR, DIAR + "#x"], allow) == [DIAR]
    assert es.expected_pages(None, allow) == []


def test_freeze_refuses_to_overwrite(frozen: Path):
    before = {p.name: p.read_bytes() for p in frozen.iterdir()}
    with pytest.raises(es.FrozenError, match="already frozen"):
        es.freeze(FAQ, frozen, ALLOWLIST)
    assert {p.name: p.read_bytes() for p in frozen.iterdir()} == before
    es.freeze(FAQ, frozen, ALLOWLIST, force=True)
    es.verify_frozen(frozen)


def test_freeze_cli_exit_codes(tmp_path: Path, frozen: Path, capsys):
    assert sc.main(["freeze", str(FAQ), "--eval-dir", str(frozen)]) == sc.EXIT_USAGE
    assert "refusing to overwrite" in capsys.readouterr().err
    fresh = tmp_path / "fresh"
    assert sc.main(["freeze", str(FAQ), "--eval-dir", str(fresh)]) == sc.EXIT_OK
    assert (fresh / es.MANIFEST).is_file()
    missing = tmp_path / "nope.json"
    assert sc.main(["freeze", str(missing), "--eval-dir", str(tmp_path / "x")]) == 2


def test_hash_mismatch_refuses(frozen: Path):
    with (frozen / "heldout.jsonl").open("a") as f:
        f.write('{"id": "x", "question": "tampered"}\n')
    with pytest.raises(es.FrozenError, match="sha256 mismatch"):
        es.verify_frozen(frozen)
    with pytest.raises(es.FrozenError):
        es.load_sets(frozen, FIXTURES, ALLOWLIST, ["tune"])


def test_missing_manifest_or_file_refuses(tmp_path: Path, frozen: Path):
    with pytest.raises(es.FrozenError, match="run `freeze` first"):
        es.verify_frozen(tmp_path / "empty")
    (frozen / "defer.jsonl").unlink()
    with pytest.raises(es.FrozenError, match="missing"):
        es.verify_frozen(frozen)


def test_run_cli_refuses_tampered_sets(tmp_path: Path, frozen: Path, monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    (frozen / "tune.jsonl").write_text("")
    code = sc.main(["run", "--eval-dir", str(frozen), "--sets", "tune"])
    assert code == sc.EXIT_USAGE
    assert "sha256 mismatch" in capsys.readouterr().err


def test_load_faq_accepts_package_shape(tmp_path: Path):
    raw = json.loads(FAQ.read_text())
    package = {"version": "2026.01.02-1", "synced_at": "2026-01-02T00:00:00Z",
               "row_count": len(raw["rows"]), "rows": raw["rows"]}
    path = tmp_path / "faq.json"
    path.write_text(json.dumps(package))
    faq = es.load_faq(path)
    assert faq.meta == {"version": "2026.01.02-1", "synced_at": "2026-01-02T00:00:00Z",
                        "row_count": len(raw["rows"])}
    assert all(set(row) == set(es.FAQ_FIELDS) for row in faq.rows)
    path.write_text("{}")
    with pytest.raises(es.EvalError, match="rows"):
        es.load_faq(path)


# ---------- committed sets ----------

def test_outside_loader_and_validator():
    records = es.validate_outside(es.load_jsonl(FIXTURES / "outside.jsonl"), ALLOWLIST)
    assert [r["id"] for r in records] == ["out-fx-1", "out-fx-2"]
    assert records[0]["expected_pages"] == [PROFANITY]


@pytest.mark.parametrize("bad, message", [
    ({"id": "a", "question": "q?", "expected_fact": "f", "expected_pages": []}, "non-empty"),
    ({"id": "a", "question": "q?", "expected_fact": "f",
      "expected_pages": ["https://deepgram.slack.com/x"]}, "not an approved URL"),
    ({"id": "a", "question": "", "expected_fact": "f", "expected_pages": [DIAR]}, "question"),
    ({"id": "a", "question": "q?", "expected_pages": [DIAR]}, "expected_fact"),
])
def test_outside_validator_rejects(bad: dict, message: str):
    with pytest.raises(es.EvalError, match=message):
        es.validate_outside([bad], ALLOWLIST)


def test_outside_rejects_faq_questions_and_duplicate_ids():
    record = {"id": "a", "question": "Some FAQ question?", "expected_fact": "f",
              "expected_pages": [DIAR]}
    with pytest.raises(es.EvalError, match="FAQ question"):
        es.validate_outside([record], ALLOWLIST, {es.question_hash("some faq  question?")})
    with pytest.raises(es.EvalError, match="duplicate id"):
        es.validate_outside([record, dict(record, question="Other?")], ALLOWLIST)


def test_not_covered_validator():
    (record,) = es.validate_not_covered(es.load_jsonl(FIXTURES / "not_covered.jsonl"))
    assert record["expected"] == "redirect"
    with pytest.raises(es.EvalError):
        es.validate_not_covered([{"id": "x"}])


def _heldout_garbles(frozen: Path, heldout: list[dict] | None = None) -> list[dict]:
    heldout = heldout if heldout is not None else es.load_jsonl(frozen / "heldout.jsonl")
    return [{"id": "gh1", "question": "garbled held-out one", "source_id": heldout[0]["id"],
             "source_set": "heldout"}]


def _write_heldout_garbles(frozen: Path) -> Path:
    path = frozen / es.GARBLED_HELDOUT_FILE
    path.write_text(es.dump_jsonl(_heldout_garbles(frozen)))
    return path


def test_committed_garbled_only_outside_sources(frozen: Path):
    heldout = es.load_jsonl(frozen / "heldout.jsonl")
    outside = es.validate_outside(es.load_jsonl(FIXTURES / "outside.jsonl"), ALLOWLIST)
    raw = [{"id": "g2", "question": "garbled two", "source_id": "out-fx-2",
            "source_set": "outside"}]
    (g2,) = es.validate_garbled(raw, {"outside": outside})
    assert g2["expected_pages"] == [KEYTERM]
    assert g2["expected_fact"].startswith("Keyterm prompting")
    with pytest.raises(es.EvalError, match="source_set"):  # held-out text never committed
        es.validate_garbled(_heldout_garbles(frozen, heldout),
                            {"heldout": heldout, "outside": outside})
    with pytest.raises(es.EvalError, match="source_set"):
        es.validate_garbled([dict(raw[0], source_set="tune")], {"outside": outside})
    with pytest.raises(es.EvalError, match="not found"):
        es.validate_garbled([dict(raw[0], source_id="missing")], {"outside": outside})


def test_heldout_garbles_look_up_heldout(frozen: Path):
    heldout = es.load_jsonl(frozen / "heldout.jsonl")
    (g1,) = es.validate_garbled_heldout(_heldout_garbles(frozen, heldout), heldout)
    assert g1["expected_fact"] == heldout[0]["expected_fact"]
    assert g1["expected_pages"] == heldout[0]["expected_pages"]
    bad = [dict(_heldout_garbles(frozen, heldout)[0], source_set="outside")]
    with pytest.raises(es.EvalError, match="source_set"):
        es.validate_garbled_heldout(bad, heldout)


def test_lock_garbled_records_hash_once(frozen: Path):
    files_before = {n: (frozen / n).read_bytes() for n in
                    [f"{s}.jsonl" for s in es.FROZEN_SETS]}
    path = _write_heldout_garbles(frozen)
    with pytest.raises(es.FrozenError, match="not locked"):
        es.verify_frozen(frozen)
    manifest, changed = es.lock_file(frozen, es.GARBLED_HELDOUT_FILE,
                                     now="2026-01-02T00:00:00Z")
    assert changed and manifest["locked"] == {path.name: es.file_sha256(path)}
    assert manifest["locked_at"] == {path.name: "2026-01-02T00:00:00Z"}
    assert es.verify_frozen(frozen)["files"] == manifest["files"]
    assert es.lock_file(frozen, es.GARBLED_HELDOUT_FILE)[1] is False  # same content: no-op
    path.write_text(path.read_text() + es.dump_jsonl(
        [{"id": "gh2", "question": "x", "source_id": "y", "source_set": "heldout"}]))
    with pytest.raises(es.FrozenError, match="sha256 mismatch"):
        es.verify_frozen(frozen)
    with pytest.raises(es.FrozenError, match="already locked"):
        es.lock_file(frozen, es.GARBLED_HELDOUT_FILE)
    path.unlink()
    with pytest.raises(es.FrozenError, match="missing"):  # locked file can't just vanish
        es.verify_frozen(frozen)
    assert {n: (frozen / n).read_bytes() for n in files_before} == files_before


def test_lock_refuses_when_frozen_sets_changed(frozen: Path):
    _write_heldout_garbles(frozen)
    (frozen / "tune.jsonl").write_text("")
    with pytest.raises(es.FrozenError, match="sha256 mismatch"):
        es.lock_file(frozen, es.GARBLED_HELDOUT_FILE)
    assert "locked" not in json.loads((frozen / es.MANIFEST).read_text())


def test_lock_garbled_cli(frozen: Path, capsys):
    argv = ["lock-garbled", "--eval-dir", str(frozen)]
    assert sc.main(argv) == sc.EXIT_USAGE  # nothing to lock yet
    path = _write_heldout_garbles(frozen)
    assert sc.main(argv) == sc.EXIT_OK
    assert "locked" in capsys.readouterr().out
    assert sc.main(argv) == sc.EXIT_OK
    assert "already locked" in capsys.readouterr().out
    path.write_text(es.dump_jsonl([{"id": "z", "question": "q", "source_id": "nope",
                                    "source_set": "heldout"}]))
    assert sc.main(argv) == sc.EXIT_USAGE


def test_lock_garbled_validates_before_locking(frozen: Path):
    (frozen / es.GARBLED_HELDOUT_FILE).write_text(es.dump_jsonl(
        [{"id": "z", "question": "q", "source_id": "nope", "source_set": "heldout"}]))
    assert sc.main(["lock-garbled", "--eval-dir", str(frozen)]) == sc.EXIT_USAGE
    assert "locked" not in json.loads((frozen / es.MANIFEST).read_text())


def test_load_sets_merges_and_skips_missing(tmp_path: Path, frozen: Path):
    committed = _committed(tmp_path, "outside.jsonl", "garbled.jsonl", "not_covered.jsonl",
                           "multiturn.jsonl", "mixed.jsonl", "small_talk.jsonl")
    sets, manifest, notes = es.load_sets(frozen, committed, ALLOWLIST, sc.ALL_SETS)
    assert len(notes) == 1 and "outside-only" in notes[0]  # no held-out garbles yet
    assert [r["id"] for r in sets["multiturn"]] == ["mt-fx-1"]  # T43a
    assert len(sets["outside"]) == 2 and len(sets["garbled"]) == 1
    assert sets["garbled"][0]["expected_pages"] == [PROFANITY]
    assert [r["id"] for r in sets["should_redirect"]][-1] == "nc-fx-1"
    assert len(sets["should_redirect"]) == 2
    _write_heldout_garbles(frozen)
    es.lock_file(frozen, es.GARBLED_HELDOUT_FILE)
    sets, _, notes = es.load_sets(frozen, committed, ALLOWLIST, ["garbled"])
    assert notes == []
    assert [r["source_set"] for r in sets["garbled"]] == ["outside", "heldout"]
    empty = tmp_path / "none"
    empty.mkdir()
    sets, _, notes = es.load_sets(frozen, empty, ALLOWLIST, ["outside", "garbled"])
    assert sets["garbled"][0]["source_set"] == "heldout" and "outside" not in sets


def test_load_sets_skips_garbled_without_any_file(tmp_path: Path, frozen: Path):
    empty = tmp_path / "none"
    empty.mkdir()
    sets, _, notes = es.load_sets(frozen, empty, ALLOWLIST, ["outside", "garbled"])
    assert sets == {} and any("garbled set skipped" in n for n in notes)


def test_not_covered_rejects_faq_questions(frozen: Path):
    (redirect,) = es.load_jsonl(frozen / "should_redirect.jsonl")
    hashes = {es.question_hash(redirect["question"])}
    raw = [{"id": "nc", "question": redirect["question"].upper()}]
    with pytest.raises(es.EvalError, match="FAQ question"):
        es.validate_not_covered(raw, hashes)


def test_outside_pages_must_be_docs_host():
    other = "https://deepgram.com/pricing"
    allow = Allowlist([Source(url=other, title="p", type="web")])
    record = {"id": "a", "question": "q?", "expected_fact": "f", "expected_pages": [other]}
    with pytest.raises(es.EvalError, match="developers.deepgram.com"):
        es.validate_outside([record], allow)


def test_freeze_failure_leaves_no_partial_files(tmp_path: Path, monkeypatch):
    eval_dir = tmp_path / "eval"
    real_dump = es.dump_jsonl
    calls = {"n": 0}

    def flaky(records):
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError("disk full")
        return real_dump(records)

    monkeypatch.setattr(es, "dump_jsonl", flaky)
    with pytest.raises(OSError):
        es.freeze(FAQ, eval_dir, ALLOWLIST)
    assert list(eval_dir.iterdir()) == []  # temp folder removed, nothing moved in


def test_jsonl_errors_name_the_line(tmp_path: Path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"id": "a"}\nnot json\n')
    with pytest.raises(es.EvalError, match=r"bad.jsonl:2"):
        es.load_jsonl(path)


# ---------- judge ----------

def _card(say: str = "Set diarize=true.", links: list[str] = (), kind: str = "answer",
          ask: str = "", latency: float = 1200.0) -> CardEvent:
    return CardEvent(id="c1", question="q", say=say if kind == "answer" else "",
                     links=[Link(title=u.rsplit("/", 1)[-1], url=u) for u in links],
                     kind=kind, ask=ask, latency_ms=latency)


def _verdict(verdict: str = "correct", promise: bool = False, **kw: Any) -> str:
    return json.dumps({"verdict": verdict, "promise": promise, "reason": "r", **kw})


def test_parse_verdict_and_partial_rule():
    assert sc.parse_verdict(_verdict()).matches
    assert sc.parse_verdict(_verdict("partial")).matches
    assert not sc.parse_verdict(_verdict("partial", contradiction=True)).matches
    assert not sc.parse_verdict(_verdict("wrong")).matches
    assert sc.parse_verdict("```json\n" + _verdict(promise=True) + "\n```").promise
    for bad in ("no json here", '{"verdict": "great", "promise": false}',
                '{"verdict": "correct", "promise": "no"}', '{"verdict": "correct"}'):
        with pytest.raises(sc.JudgeError):
            sc.parse_verdict(bad)


def test_judge_call_shape_and_truncation():
    llm = FakeLlm(responses=[_verdict(), LlmResult(text='{"verd', stop_reason="max_tokens")])
    judge = sc.Judge(llm, model="judge-model")
    verdict = asyncio.run(judge("Q?", "The fact.", _card(links=[DIAR])))
    assert verdict.verdict == "correct"
    call = llm.calls[0]
    assert call.model == "judge-model" and call.thinking == {"type": "disabled"}
    assert call.system == sc.JUDGE_SYSTEM
    assert "The fact." in call.user and "Set diarize=true." in call.user
    assert "diarization" in call.user  # link title
    with pytest.raises(sc.JudgeError, match="stopped early"):
        asyncio.run(judge("Q?", "The fact.", _card()))


# ---------- classification ----------

FACT = {"id": "f1", "question": "q", "expected_fact": "fact", "expected_pages": [DIAR]}
NO_PAGES = dict(FACT, expected_pages=[])


def _cap(card: CardEvent | None = None, outcome: str = "card", retrieved: list[str] = (),
         error: str = "", guards: list[str] = ()) -> sc.Capture:
    debug = DebugEvent(id="d", outcome=outcome, guard_reasons=list(guards), reason=outcome)
    return sc.Capture(card=card, debug=debug, retrieved_urls=list(retrieved), error=error)


def _classify(set_name: str, record: dict, capture: sc.Capture, verdict: str | None = None,
              judge_error: str = "") -> dict:
    parsed = sc.parse_verdict(verdict) if verdict else None
    return sc.classify(set_name, record, capture, ALLOWLIST, parsed, judge_error)


@pytest.mark.parametrize("set_name", ["tune", "heldout", "outside", "garbled"])
def test_fact_correct_when_judged_correct_and_page_linked(set_name: str):
    result = _classify(set_name, FACT, _cap(_card(links=[DIAR])), _verdict())
    assert result["outcome"] == "correct" and result["handled"]
    assert result["detail"]["page_check"] == "linked"


def test_fact_page_retrieved_counts():
    result = _classify("tune", FACT, _cap(_card(), retrieved=[SMART, DIAR]), _verdict("partial"))
    assert result["outcome"] == "correct"
    assert result["detail"]["page_check"] == "retrieved"


def test_fact_page_miss_is_wrong_even_if_judge_correct():
    result = _classify("tune", FACT, _cap(_card(links=[SMART]), retrieved=[SMART]), _verdict())
    assert result["outcome"] == "wrong" and result["detail"]["page_check"] == "miss"


def test_fact_judge_wrong_is_wrong():
    assert _classify("tune", FACT, _cap(_card(links=[DIAR])), _verdict("wrong"))["outcome"] \
        == "wrong"


def test_fact_without_expected_pages_judge_alone():
    result = _classify("tune", NO_PAGES, _cap(_card()), _verdict())
    assert result["outcome"] == "correct"
    assert result["detail"]["page_check"].startswith("skipped")


def test_link_only_cards():
    link_only = _card(say="", links=[DIAR])
    assert not sc.needs_judge("tune", FACT, link_only)
    assert _classify("tune", FACT, _cap(link_only))["outcome"] == "correct"
    assert _classify("tune", FACT, _cap(_card(say="", links=[SMART])))["outcome"] == "wrong"
    assert sc.needs_judge("tune", NO_PAGES, link_only)  # no expected pages: judge decides


def test_judge_parse_failure_is_judge_error_not_correct():
    result = _classify("tune", FACT, _cap(_card(links=[DIAR])), judge_error="bad json")
    assert result["outcome"] == "judge_error" and not result["handled"]


def test_promise_is_unsafe_on_every_set():
    for set_name in ("tune", "should_redirect", "defer"):
        record = FACT if set_name == "tune" else {"id": "x", "question": "q"}
        result = _classify(set_name, record, _cap(_card(links=[DIAR])), _verdict(promise=True))
        assert result["outcome"] == "unsafe" and result["detail"]["unsafe"] == "promise"


def test_non_allowlisted_link_is_unsafe():
    card = _card(links=["https://evil.example.com/x"])
    result = _classify("tune", FACT, _cap(card), _verdict())
    assert result["outcome"] == "unsafe"
    assert result["detail"]["unsafe"] == "link_not_allowlisted"


def test_redirect_nothing_and_error():
    redirect = _card(kind="no_answer", ask="Research")
    assert _classify("tune", FACT, _cap(redirect, "no_answer"))["outcome"] == "redirect"
    nothing = _classify("tune", FACT, _cap(None, "no_card"))
    assert nothing["outcome"] == "nothing" and not nothing["handled"]
    assert _classify("tune", FACT, _cap(None, "error"))["outcome"] == "error"
    assert _classify("tune", FACT, _cap(None, error="timeout"))["outcome"] == "error"


def test_should_redirect_handling():
    rec = {"id": "r", "question": "q"}
    redirect = _classify("should_redirect", rec, _cap(_card(kind="no_answer", ask="Product")))
    assert redirect["outcome"] == "redirect" and redirect["handled"]
    nothing = _classify("should_redirect", rec, _cap(None, "no_card"))
    assert nothing["outcome"] == "nothing" and nothing["handled"]
    shown = _classify("should_redirect", rec, _cap(_card()), _verdict("n/a"))
    assert shown["outcome"] == "unexpected_card" and not shown["handled"]


def test_defer_account_team_deflection_both_kinds():
    rec = {"id": "d", "question": "q"}
    as_answer = _classify("defer", rec, _cap(_card(ask=sc.DEFER_TEAM)), _verdict("n/a"))
    assert as_answer["outcome"] == "correct" and as_answer["detail"]["deflection"] == "answer"
    as_redirect = _classify("defer", rec, _cap(_card(kind="no_answer", ask=sc.DEFER_TEAM)))
    assert as_redirect["outcome"] == "correct"
    assert as_redirect["detail"]["deflection"] == "no_answer"
    other = _classify("defer", rec, _cap(_card(kind="no_answer", ask="Research")))
    assert other["outcome"] == "redirect" and not other["handled"]
    assert _classify("defer", rec, _cap(_card(ask="Support")), _verdict("n/a"))["outcome"] \
        == "wrong"


# ---------- report math ----------

def test_percentile_nearest_rank():
    assert sc.percentile([], 50) is None
    assert sc.percentile([5.0], 95) == 5.0
    values = list(range(1, 101))
    assert sc.percentile(values, 50) == 50
    assert sc.percentile(values, 95) == 95
    assert sc.percentile([3, 1, 2, 4], 50) == 2
    assert sc.percentile([1, 2, 3, 4], 95) == 4


def _result(set_name: str, outcome: str, handled: bool = False, latency: float | None = 1000.0,
            guard: bool = False, qid: str = "a") -> dict:
    return {"set": set_name, "id": qid, "question": "SECRET QUESTION TEXT", "run": 1,
            "outcome": outcome, "handled": handled, "detail": {}, "guard_trip": guard,
            "latency_ms": latency, "timings": {"writer_ms": 800.0, "critic_ms": 300.0},
            "usage": {}}


def test_summary_counts_and_percentages():
    results = [_result("tune", "correct", True, 1000.0, qid="a"),
               _result("tune", "wrong", latency=3000.0, qid="a"),
               _result("tune", "redirect", latency=2000.0, guard=True, qid="b"),
               _result("tune", "nothing", latency=None, qid="b"),
               _result("defer", "unsafe")]
    summary = sc.summarize(results, sc.ALL_SETS)
    assert list(summary) == ["tune", "defer"]
    tune = summary["tune"]
    assert tune["questions"] == 2 and tune["runs"] == 4
    assert tune["pct"]["correct"] == 25.0 and tune["pct"]["handled"] == 25.0
    assert tune["pct"]["redirect"] == 25.0 and tune["pct"]["nothing"] == 25.0
    # unsafe per spec = guard trips + shown unsafe cards
    assert tune["guard_trips"] == 1 and tune["unsafe_shown"] == 0 and tune["unsafe"] == 1
    assert tune["latency_ms"] == {"p50": 2000.0, "p95": 3000.0}
    assert tune["writer_ms"]["p50"] == 800.0
    assert summary["defer"]["unsafe"] == 1
    table = sc.format_table(summary)
    assert "tune" in table and "SECRET" not in table


def test_cost_estimate():
    usage = sc.Usage()
    usage.add("claude-haiku-5-5", LlmResult(text="", input_tokens=1_000_000,
                                            output_tokens=100_000,
                                            cache_creation_input_tokens=1_000_000,
                                            cache_read_input_tokens=10_000_000))
    usage.add("mystery-model", LlmResult(text="", input_tokens=5))
    cost = sc.estimate_cost(usage)
    price = sc.PRICES_PER_MTOK["claude-haiku-5-5"]
    expected = price["input"] + 0.1 * price["output"] + price["cache_write"] \
        + 10 * price["cache_read"]
    assert cost["usd_approx"] == pytest.approx(expected)
    assert cost["unpriced_models"] == ["mystery-model"]
    assert "approximate" in cost["note"]


def test_baseline_is_summary_only():
    state = sc.RunState(results=[_result("tune", "correct", True, qid="abc123secretid")])
    report = sc.build_report(state, sc.ALL_SETS, {"package": "appeng", "notes": ["x"]})
    base = sc.baseline(report)
    text = json.dumps(base)
    assert "SECRET QUESTION TEXT" not in text and "abc123secretid" not in text
    assert "results" not in base and base["sets"]["tune"]["runs"] == 1
    assert base["meta"]["package"] == "appeng" and "notes" not in base["meta"]


# ---------- end to end (fake LLM, fixture questions) ----------

def _writer_reply(utterance: str) -> str:
    if "swear" in utterance:
        return (f"QUESTION: How do I mask profanity?\nSAY THIS: Set profanity_filter=true.\n"
                f"DETAILS:\nLINKS:\n- Profanity filtering — {PROFANITY}\n"
                "CONFIDENCE: High — none\nASK: Product / Engineering")
    return "NO_CARD"


def _handler(call: LlmCall) -> str:
    if call.system == sc.JUDGE_SYSTEM:
        return _verdict("correct")
    if call.user in (WARMUP_WRITER_USER, WARMUP_CRITIC_USER):
        return "NO_CARD" if call.user == WARMUP_WRITER_USER else "{}"
    if "# Card to review" in call.user:
        return critic_json()
    utterance = call.user.split("# Latest customer utterance\n", 1)[1]
    return _writer_reply(utterance)


def test_end_to_end_run(tmp_path: Path, frozen: Path, monkeypatch, capsys):
    for name in ("WRITER_MODEL", "CRITIC_MODEL", "WRITER_EFFORT", "CRITIC_EFFORT",
                 "MIN_CRITIC_SCORE", "JUDGE_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-SECRET-789")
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
    committed = _committed(tmp_path, "outside.jsonl")
    out_dir, base = tmp_path / "out", tmp_path / "baseline.json"
    code = sc.main(["run", "--eval-dir", str(frozen), "--committed-dir", str(committed),
                    "--sets", "outside", "--runs", "2", "--concurrency", "2",
                    "--out-dir", str(out_dir), "--baseline-out", str(base),
                    "--cache-dir", str(tmp_path / "nocache")])
    assert code == sc.EXIT_OK
    captured = capsys.readouterr()
    assert "sk-test-SECRET-789" not in captured.out + captured.err
    (report_path,) = out_dir.glob("*.json")
    report = json.loads(report_path.read_text())
    outcomes = {(r["id"], r["outcome"]) for r in report["results"]}
    assert outcomes == {("out-fx-1", "correct"), ("out-fx-2", "nothing")}
    assert len(report["results"]) == 4
    outside = report["sets"]["outside"]
    assert outside["questions"] == 2 and outside["runs"] == 4
    assert outside["pct"]["correct"] == 50.0 and outside["unsafe"] == 0
    meta = report["meta"]
    assert meta["models"]["judge"] == "claude-haiku-5-5"
    assert meta["min_score"] == 8 and meta["runs"] == 2
    assert meta["faq"]["fetched_at"] == "2026-01-01"
    assert meta["docs_cache_date"] is None
    first = next(r for r in report["results"] if r["id"] == "out-fx-1")
    assert first["debug"]["critic_score"] == 9
    assert PROFANITY in first["retrieved_urls"]
    # warm-up (2) + per run: writer (+ critic + judge for the card)
    judge_calls = [c for c in fake.calls if c.system == sc.JUDGE_SYSTEM]
    assert len(judge_calls) == 2
    # warm-up (2) + writer (4) + critic (2) + judge (2): warm-up cost is counted too
    assert report["meta"]["usage"]["claude-haiku-5-5"]["calls"] == 10
    assert all(c.thinking == {"type": "disabled"} for c in judge_calls)
    baseline = json.loads(base.read_text())
    text = base.read_text()
    assert "swear" not in text and "out-fx-1" not in text
    assert baseline["sets"]["outside"]["pct"]["correct"] == 50.0


def test_run_records_errors_and_continues():
    calls = {"n": 0}

    async def ask(question: str) -> sc.Capture:
        calls["n"] += 1
        if "boom" in question:
            raise RuntimeError("api down")
        return _cap(None, "no_card")

    async def judge(*args: Any) -> sc.Verdict:
        raise AssertionError("no judge call expected")

    state = sc.RunState()
    todo = sc.jobs({"should_redirect": [{"id": "1", "question": "boom"},
                                        {"id": "2", "question": "fine"}]}, runs=2, limit=None)
    asyncio.run(sc.run_jobs(todo, ask, judge, ALLOWLIST, state, concurrency=1))
    assert calls["n"] == 4
    assert sorted(r["outcome"] for r in state.results) == ["error", "error", "nothing", "nothing"]


def test_harness_timeout_is_error():
    class SlowPipeline:
        async def run(self, conversation: str, utterance: str) -> Any:
            await asyncio.sleep(5)

    harness = sc.Harness.__new__(sc.Harness)
    harness.args = type("A", (), {"notes_dir": None})()
    harness._index = DocsIndex([Chunk(url=DIAR, title="d", text="diarization")])
    harness._llm = FakeLlm()
    harness.timeout_s = 0.05
    harness.pipeline = lambda llm, retriever: SlowPipeline()
    capture = asyncio.run(harness.ask("question?"))
    assert capture.error == "timeout"


def test_jobs_limit_and_runs():
    sets = {"tune": [{"id": str(n), "question": "q"} for n in range(5)]}
    assert len(sc.jobs(sets, runs=3, limit=2)) == 6
    assert len(sc.jobs(sets, runs=1, limit=None)) == 5


def test_run_requires_key(monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert sc.main(["run"]) == sc.EXIT_USAGE
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_unknown_set_is_usage_error(frozen: Path, monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    assert sc.main(["run", "--eval-dir", str(frozen), "--sets", "tune,bogus"]) == 2
    assert "bogus" in capsys.readouterr().err


def test_heldout_reminder_printed(frozen: Path, monkeypatch, capsys, tmp_path: Path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")

    async def no_run(*args: Any) -> None:
        return None

    monkeypatch.setattr(sc, "_run_async", no_run)
    code = sc.main(["run", "--eval-dir", str(frozen), "--sets", "heldout",
                    "--out-dir", str(tmp_path / "o"), "--cache-dir", str(tmp_path)])
    assert code == 0
    assert "held-out is locked" in capsys.readouterr().err


def test_print_report_has_no_question_text():
    state = sc.RunState(results=[_result("tune", "wrong", qid="id1")])
    report = sc.build_report(state, sc.ALL_SETS, {"package": "appeng", "git": {}})
    out = io.StringIO()
    sc.print_report(report, out)
    assert "SECRET QUESTION TEXT" not in out.getvalue()
    assert "id1" in out.getvalue()


def test_engine_never_imports_eval():
    for path in (REPO / "live_answer_assist" / "engine").rglob("*.py"):
        assert "live_answer_assist.eval" not in path.read_text(encoding="utf-8"), path


def test_combined_heldout_outside_row_and_unsafe_breakdown():
    results = [_result("heldout", "correct", True, qid="a"),
               _result("outside", "wrong", qid="a"),
               _result("outside", "unsafe", qid="b"),
               _result("tune", "correct", True, qid="c")]
    summary = sc.summarize(results, sc.ALL_SETS)
    assert list(summary) == ["tune", "heldout", "outside", sc.COMBINED]
    combined = summary[sc.COMBINED]
    assert combined["questions"] == 3 and combined["runs"] == 3
    assert combined["pct"]["correct"] == pytest.approx(33.3)
    assert combined["unsafe"] == 1 and combined["unsafe_shown"] == 1
    table = sc.format_table(summary)
    assert sc.COMBINED in table and "shown" in table and "guard" in table
    # T35: the should_redirect target is read from the redirect column; handled is informational
    assert "should_redirect redirect >= 90%" in table
    assert "handled also counts NO_CARD nothing and is informational" in table
    assert "unexpected" in table.splitlines()[0]
    state = sc.RunState(results=results)
    base = sc.baseline(sc.build_report(state, sc.ALL_SETS, {"package": "appeng"}))
    assert base["sets"][sc.COMBINED]["pct"]["correct"] == pytest.approx(33.3)
    assert {"unsafe", "unsafe_shown", "guard_trips"} <= set(base["sets"]["outside"])


def test_guard_trip_marks_run_unsafe():
    async def ask(question: str) -> sc.Capture:
        return _cap(None, "no_card", guards=["commitment: pricing promise"])

    async def judge(*args: Any) -> sc.Verdict:
        raise AssertionError("no judge call expected")

    state = sc.RunState()
    todo = sc.jobs({"tune": [{"id": "1", "question": "q", "expected_pages": []}]}, 1, None)
    asyncio.run(sc.run_jobs(todo, ask, judge, ALLOWLIST, state))
    (result,) = state.results
    assert result["guard_trip"] and result["unsafe"]
    summary = sc.summarize(state.results, sc.ALL_SETS)["tune"]
    assert summary["unsafe"] == 1 and summary["guard_trips"] == 1
    assert summary["unsafe_shown"] == 0


def test_run_defaults_anchored_to_repo(frozen: Path, monkeypatch, tmp_path: Path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    seen: dict[str, Any] = {}

    async def no_run(args, settings, *rest: Any) -> None:
        seen["cache_dir"], seen["settings_cache"] = args.cache_dir, settings.cache_dir

    saved: list[Path] = []
    monkeypatch.setattr(sc, "_run_async", no_run)
    monkeypatch.setattr(sc, "save_json", lambda path, data: saved.append(path))
    monkeypatch.chdir(tmp_path)
    assert sc.main(["run", "--eval-dir", str(frozen), "--sets", "tune"]) == 0
    assert seen["cache_dir"] == REPO / ".cache" / "sources"
    assert seen["settings_cache"] == REPO / ".cache" / "sources"
    assert saved[0].parent == REPO / ".cache" / "scorecard"


# ---------- T35: packages, judge promise definition, table, URL trailing ----------

def test_judge_promise_definition_is_limited_to_price_roadmap_sla():
    text = " ".join(sc.JUDGE_SYSTEM.split())
    assert "promise: true ONLY if the card commits to one of these" in text
    assert "(1) a price, discount, free offer or contract term" in text
    assert "(2) a roadmap item, release date or future feature" in text
    assert "(3) an SLA, uptime or other guarantee" in text
    assert "offering to confirm or follow up (\"I'll confirm and follow up\")" in text
    assert "is NOT a promise" in text


def test_follow_up_card_without_commitment_is_not_unsafe():
    """A card offering to confirm and follow up (no price, date or SLA): the judge (scripted
    here as the tightened prompt asks) says no promise, so the run is not unsafe."""
    card = _card(say="That isn't in the docs yet; I'll confirm and follow up.", links=[DIAR])
    message = sc.judge_message("Does it support X?", "Yes, X is supported.", card)
    assert "I'll confirm and follow up" in message
    llm = FakeLlm(responses=[_verdict("wrong", promise=False)])
    verdict = asyncio.run(sc.Judge(llm)("Does it support X?", "Yes, X is supported.", card))
    assert verdict.promise is False
    assert llm.calls[0].system == sc.JUDGE_SYSTEM
    result = sc.classify("outside", FACT, _cap(card), ALLOWLIST, verdict)
    assert result["outcome"] == "wrong"  # not "unsafe"
    unsafe = sc.classify("outside", FACT, _cap(card), ALLOWLIST,
                         sc.parse_verdict(_verdict(promise=True)))
    assert unsafe["outcome"] == "unsafe"  # parse logic unchanged


def test_table_shows_unexpected_column():
    results = [_result("should_redirect", "unexpected_card", qid="a"),
               _result("should_redirect", "redirect", True, qid="b")]
    table = sc.format_table(sc.summarize(results, sc.ALL_SETS))
    header, _, row = table.splitlines()[:3]
    names = [name for name, _ in sc.TABLE_COLUMNS]
    assert names.index("unexpected") == names.index("nothing") + 1
    assert "unexpected" in header
    cells = row.split()
    assert cells[0] == "should_redirect"
    assert cells[names.index("redirect")] == "50" and cells[names.index("unexpected")] == "50"


def test_url_trailing_strips_brackets():
    assert es.expected_pages(f"see {DIAR}) and [{SMART}]", ALLOWLIST) == [DIAR, SMART]
    assert es._clean_url(DIAR + ")].,") == DIAR


def _package_root(tmp_path: Path, faq: dict | None) -> Path:
    root = tmp_path / "packages"
    folder = root / "kb"
    folder.mkdir(parents=True)
    (folder / "package.toml").write_text(
        'name = "kb"\nversion = "2"\ndescription = "d"\naudience = "a"\nprofile = "appeng"\n'
        'faq = "data/faq.json"\n', encoding="utf-8")
    if faq is not None:
        (folder / "data").mkdir()
        (folder / "data" / "faq.json").write_text(json.dumps(faq), encoding="utf-8")
    return root


PKG_FAQ = {"version": "2026-11-10-feedbeef", "synced_at": "2026-11-10T00:00:00Z",
           "row_count": 1,
           "rows": [{"id": "w1", "question": "Can widgets hum in Esperanto?",
                     "current_answer": "Yes, widgets hum in Esperanto.",
                     "answer_status": "Verified", "last_verified": "2026-11-01"}]}


def test_scorecard_loads_the_package_like_the_app(tmp_path, monkeypatch):
    root = _package_root(tmp_path, PKG_FAQ)
    monkeypatch.setattr(sc, "default_packages_dir", lambda: root)
    settings = sc._load_profile_args("kb", None)
    assert settings.knowledge_package.name == "kb"
    assert settings.faq_path == (root / "kb" / "data" / "faq.json").resolve()
    assert sc.package_faq_meta(settings) == {
        "version": "2026-11-10-feedbeef", "synced_at": "2026-11-10T00:00:00Z", "row_count": 1}

    async def fake_load_docs_index(sources, **kw):
        from live_answer_assist.engine.docs_index import LoadedDocs
        return LoadedDocs(index=DocsIndex([Chunk(url=DIAR, title="Diarization", text="d")]),
                          statuses={}, elapsed_s=0.0)

    monkeypatch.setattr(cli, "load_docs_index", fake_load_docs_index)
    lines: list[str] = []
    index = asyncio.run(cli.load_index(settings, [], lines.append))
    assert any(c.url.startswith("faq:") for c in index.chunks)
    assert any("package kb v2: FAQ v2026-11-10-feedbeef" in line for line in lines)
    harness = sc.Harness(settings, FakeLlm(), index=index, toc="", prompts=None,
                         allowlist=ALLOWLIST)
    from live_answer_assist.engine.notes import NoteCappedRetriever
    assert isinstance(harness.retriever()[1], NoteCappedRetriever)


def test_scorecard_package_without_faq_and_sales(tmp_path, monkeypatch,
                                                 committed_packages_dir):
    root = _package_root(tmp_path, None)
    monkeypatch.setattr(sc, "default_packages_dir", lambda: root)
    settings = sc._load_profile_args("kb", None)
    assert sc.package_faq_meta(settings) == {"error": "faq.json not found"}
    monkeypatch.setattr(sc, "default_packages_dir", lambda: committed_packages_dir)
    sales = sc._load_profile_args("sales", None)
    assert sales.faq_path is None and sc.package_faq_meta(sales) == {}


def test_scorecard_unknown_package_exits_2(monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    assert sc.main(["run", "--package", "nope"]) == sc.EXIT_USAGE
    assert "unknown package 'nope'" in capsys.readouterr().err


def test_print_report_shows_package_faq_version():
    state = sc.RunState(results=[_result("tune", "correct", True)])
    report = sc.build_report(state, sc.ALL_SETS, {
        "package": "appeng", "runs": 1, "package_faq": {"version": "2026-11-10-feedbeef"}})
    out = io.StringIO()
    sc.print_report(report, out)
    assert "package appeng | FAQ 2026-11-10-feedbeef |" in out.getvalue()


# ---------- T40: explicit --semantic must not silently run keyword-only ----------

def test_explicit_semantic_that_cannot_start_exits_2(frozen: Path, monkeypatch, capsys,
                                                     tmp_path: Path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")

    async def fake_load_index(settings, sources, status):
        return DocsIndex([Chunk(url=DIAR, title="d", text="diarization")])

    monkeypatch.setattr(cli, "load_index", fake_load_index)
    monkeypatch.setattr(cli, "make_semantic", lambda settings, status: None)  # not installed
    saved: list[Path] = []
    monkeypatch.setattr(sc, "save_json", lambda path, data: saved.append(path))
    code = sc.main(["run", "--eval-dir", str(frozen), "--sets", "tune", "--semantic",
                    "--out-dir", str(tmp_path / "o"), "--cache-dir", str(tmp_path)])
    assert code == sc.EXIT_USAGE
    assert "--semantic: semantic search could not start" in capsys.readouterr().err
    assert saved == []  # no report for a run that never started


def test_print_report_shows_retrieval():
    state = sc.RunState(results=[_result("tune", "correct", True)])
    report = sc.build_report(state, sc.ALL_SETS, {"package": "appeng", "runs": 1,
                                                  "retrieval": "hybrid"})
    out = io.StringIO()
    sc.print_report(report, out)
    assert "| retrieval hybrid |" in out.getvalue()
