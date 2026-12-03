"""Tests for scripts/build_package.py (raw FAQ rows -> packages/<pkg>/data/faq.json).

All rows are invented fixtures (no real FAQ content, no customer names). No network.
"""

from __future__ import annotations

import importlib.util
import json
import os
import stat
import sys
from pathlib import Path
from typing import Any

import pytest

from live_answer_assist.engine.faq import faq_chunks
from live_answer_assist.eval.sets import load_faq
from live_answer_assist.packages import read_faq

REPO = Path(__file__).resolve().parent.parent
DOC = "https://developers.deepgram.com/docs/widgets"


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "build_package", REPO / "scripts" / "build_package.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_package"] = module
    spec.loader.exec_module(module)
    return module


bp = _load_script()


def _row(question: str, status: str = "Verified", **extra: Any) -> dict[str, Any]:
    return {"question": question, "current_answer": f"Answer to {question}",
            "sources": "", "answer_status": status, "topic": "Widgets", "segment": "",
            "last_verified": "2026-11-01", "time_sensitive": "__NO__", **extra}


ROWS = [
    _row("Does the widget API support Esperanto?"),
    _row("Can widgets be green?", time_sensitive="__YES__"),
    _row("Is there a widget SLA?", "Unanswered"),
    _row("What does a widget cost?", "Defer to Sales"),
    _row("Do widgets float?", "Changed"),
    _row("Do widgets sink?", "Needs review"),
    _row("Do widgets fly?", "Draft"),
    _row("DUPLICATE - Does the widget API support Esperanto?"),
]


@pytest.fixture
def pkgs(tmp_path: Path) -> Path:
    """A packages dir with package "kb" (faq = data/faq.json)."""
    root = tmp_path / "packages"
    (root / "kb").mkdir(parents=True)
    (root / "kb" / "package.toml").write_text(
        'name = "kb"\nversion = "1"\ndescription = "d"\naudience = "a"\nprofile = "appeng"\n'
        'faq = "data/faq.json"\n', encoding="utf-8")
    return root


def _raw(tmp_path: Path, rows: list[Any], fetched_at: str = "2026-11-17") -> Path:
    path = tmp_path / "questions_raw.json"
    path.write_text(json.dumps({"source": "fixture", "fetched_at": fetched_at, "rows": rows}),
                    encoding="utf-8")
    return path


def _run(tmp_path: Path, pkgs: Path, rows: list[Any], *extra: str, **kw: Any) -> int:
    return bp.main([str(_raw(tmp_path, rows, **kw)), "--package", "kb",
                    "--packages-dir", str(pkgs), *extra])


def _out(pkgs: Path) -> dict[str, Any]:
    return json.loads((pkgs / "kb" / "data" / "faq.json").read_text(encoding="utf-8"))


# ---------- statuses ----------

def test_only_verified_rows_are_kept_and_counts_printed(tmp_path, pkgs, capsys):
    assert _run(tmp_path, pkgs, ROWS) == 0
    data = _out(pkgs)
    assert [r["question"] for r in data["rows"]] == [
        "Does the widget API support Esperanto?", "Can widgets be green?"]
    assert data["row_count"] == 2
    assert all(r["answer_status"] == "Verified" for r in data["rows"])
    assert data["rows"][1]["time_sensitive"] is True and data["rows"][0]["time_sensitive"] is False
    out = capsys.readouterr().out
    assert ("kept 2 Verified row(s); excluded: 1 unanswered, 1 defer to sales, 1 changed, "
            "1 needs review, 1 other status, 1 duplicate") in out


def test_repeated_and_empty_rows_are_skipped():
    rows, counts, _ = bp.build_rows([
        _row("Same?"), _row("  same?  "), _row("Empty?", current_answer=" "),
        _row("", current_answer="x"), "nope",
    ])
    assert [r["question"] for r in rows] == ["Same?"]
    assert counts["repeated question"] == 1 and counts["no question or answer"] == 2
    assert counts["not an object"] == 1


def test_column_names_are_normalized():
    raw = {"Question": "Widgets?", "Current answer": "Yes.", "Answer status": "Verified",
           "Time-sensitive": True, "Last verified": {"start": "2026-10-02"}}
    rows, _, dropped = bp.build_rows([raw])
    assert rows[0]["current_answer"] == "Yes." and rows[0]["time_sensitive"] is True
    assert rows[0]["last_verified"] == "2026-10-02"
    assert dropped == {}


# ---------- columns ----------

def test_disallowed_columns_are_dropped_with_a_warning_naming_only_the_column(
        tmp_path, pkgs, capsys):
    rows = [_row("Widgets?", Accounts="Secret Customer Inc", accounts_rollup=["Other Co"])]
    assert _run(tmp_path, pkgs, rows) == 0
    captured = capsys.readouterr()
    assert "warning: dropped column 'accounts' (1 row(s))" in captured.err
    assert "warning: dropped column 'accounts_rollup' (1 row(s))" in captured.err
    text = (pkgs / "kb" / "data" / "faq.json").read_text(encoding="utf-8")
    for leaked in ("Secret Customer", "Other Co"):
        assert leaked not in text and leaked not in captured.out + captured.err
    assert set(_out(pkgs)["rows"][0]) == {
        "id", "question", "current_answer", "doc_hints", "answer_status", "topic", "segment",
        "last_verified", "time_sensitive"}


# ---------- sources ----------

def test_sources_keep_only_public_docs_urls_as_hints():
    sources = (f"Docs: {DOC}), Slack #widget-help https://acme.slack.com/archives/C1/p2, "
               "Avoma call https://app.avoma.com/meetings/abc, "
               "https://www.notion.so/widgets-123 https://app.asana.com/0/1 "
               "https://drive.google.com/file/d/x http://developers.deepgram.com/docs/insecure "
               f"https://evil.example/{DOC} Internal: ask the widget team "
               "https://developers.deepgram.com/reference/widgets#query].")
    assert bp.doc_hints(sources) == [
        DOC, "https://developers.deepgram.com/reference/widgets#query"]
    assert bp.doc_hints([DOC, "Slack thread"]) == [DOC]
    assert bp.doc_hints(None) == []


def test_output_rows_have_hints_not_raw_sources(tmp_path, pkgs):
    assert _run(tmp_path, pkgs, [_row("Widgets?", sources=f"{DOC} and Slack #x")]) == 0
    row = _out(pkgs)["rows"][0]
    assert row["doc_hints"] == [DOC] and "sources" not in row


# ---------- text cleaning ----------

def test_answer_urls_channels_and_attributions_are_neutralized():
    text = bp.clean_text(
        "Yes (per Slack #widget-eng, 3/4). See https://acme.slack.com/x and "
        f"{DOC} or www.widgets.example. Ask in #widget-help or Slack channel #ops. "
        "Works in C# too [from the Avoma call]. One request per API call (see the docs). "
        "Mail widgets@example.com (internal only). Confirmed during a sync with eng.")
    assert "slack.com" not in text and "developers.deepgram.com/docs" not in text
    assert "#widget" not in text and "#ops" not in text and "Avoma" not in text
    assert "widgets@example.com" not in text and "internal only" not in text
    assert "[internal link]" in text and "[internal channel]" in text
    assert "C# too." in text  # "C#" is not a channel
    assert "(see the docs)" in text  # a non-attribution parenthetical stays
    assert "per API call" in text


def test_question_text_is_cleaned_too(tmp_path, pkgs):
    rows = [_row("Can I see https://notion.so/widgets in #widget-help?")]
    assert _run(tmp_path, pkgs, rows) == 0
    question = _out(pkgs)["rows"][0]["question"]
    assert "notion.so" not in question and "#widget-help" not in question


# ---------- redact terms ----------

def test_redact_terms_replace_whole_words_case_insensitively(tmp_path, pkgs, capsys):
    data = pkgs / "kb" / "data"
    data.mkdir()
    (data / "redact_terms.txt").write_text(
        "# customer names\nWidgetCo\n\nGizmo Labs\n", encoding="utf-8")
    rows = [_row("Does WIDGETCO use this?",
                 current_answer="widgetco and Gizmo Labs use it; WidgetCorp and gizmo do not.")]
    assert _run(tmp_path, pkgs, rows) == 0
    row = _out(pkgs)["rows"][0]
    assert row["question"] == "Does a customer use this?"
    assert row["current_answer"] == ("a customer and a customer use it; WidgetCorp and gizmo "
                                     "do not.")
    assert "redact_terms.txt: 2 term(s) applied" in capsys.readouterr().out


def test_missing_redact_terms_is_a_one_line_note(tmp_path, pkgs, capsys):
    assert _run(tmp_path, pkgs, [_row("Widgets?")]) == 0
    notes = [line for line in capsys.readouterr().out.splitlines() if "redact_terms.txt" in line]
    assert len(notes) == 1 and notes[0].startswith("note: no redact_terms.txt")


# ---------- output file ----------

def test_atomic_write_mode_version_and_app_can_load_it(tmp_path, pkgs):
    assert _run(tmp_path, pkgs, ROWS, fetched_at="2026-11-17T09:30:00Z") == 0
    path = pkgs / "kb" / "data" / "faq.json"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert [p.name for p in path.parent.iterdir()] == ["faq.json"]  # no temp file left
    data = _out(pkgs)
    assert data["synced_at"] == "2026-11-17T09:30:00Z"
    assert data["version"].startswith("2026-11-17-") and len(data["version"]) == 19
    faq = read_faq(path)
    assert faq.ok and faq.row_count == 2 and faq.version == data["version"]
    assert len(faq_chunks(faq.rows)) == 2
    # Same rows -> same version; changed rows -> new version.
    assert _run(tmp_path, pkgs, ROWS, fetched_at="2026-11-17T10:00:00Z") == 0
    assert _out(pkgs)["version"] == data["version"]
    assert _run(tmp_path, pkgs, ROWS[:1], fetched_at="2026-11-17T10:00:00Z") == 0
    assert _out(pkgs)["version"] != data["version"]


def test_scorecard_can_read_the_package_file(tmp_path, pkgs):
    assert _run(tmp_path, pkgs, [_row("Widgets?", sources=DOC)]) == 0
    faq = load_faq(pkgs / "kb" / "data" / "faq.json")
    assert faq.rows[0]["sources"] == [DOC]  # doc_hints stand in for Sources
    assert faq.meta["version"] and faq.meta["row_count"] == 1


def test_empty_result_is_refused_and_last_good_file_kept(tmp_path, pkgs, capsys):
    assert _run(tmp_path, pkgs, ROWS) == 0
    path = pkgs / "kb" / "data" / "faq.json"
    before = path.read_bytes()
    assert _run(tmp_path, pkgs, [_row("Only unanswered?", "Unanswered")]) == 1
    assert "no usable Verified rows; keeping the existing faq.json" in capsys.readouterr().err
    assert path.read_bytes() == before
    assert _run(tmp_path, pkgs, []) == 1
    assert path.read_bytes() == before


def test_failed_write_keeps_last_good_file(tmp_path, pkgs, monkeypatch, capsys):
    assert _run(tmp_path, pkgs, ROWS) == 0
    path = pkgs / "kb" / "data" / "faq.json"
    before = path.read_bytes()

    def broken_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(bp.os, "replace", broken_replace)
    assert _run(tmp_path, pkgs, ROWS[:1]) == 1
    assert "keeping the existing faq.json" in capsys.readouterr().err
    assert path.read_bytes() == before
    assert [p.name for p in path.parent.iterdir()] == ["faq.json"]


def test_validate_faq_rejects_bad_shapes():
    good = bp.make_faq([{"id": "x", "question": "q", "current_answer": "a"}],
                       bp.datetime(2026, 11, 17, tzinfo=bp.timezone.utc))
    bp.validate_faq(good)
    for bad in ({**good, "version": ""}, {**good, "synced_at": "nope"},
                {**good, "row_count": 9}, {**good, "rows": [], "row_count": 0},
                {**good, "rows": [{"question": "q", "accounts": "x"}]},
                {**good, "rows": [{"question": "q", "sources": "x"}]}):
        with pytest.raises(bp.BuildError):
            bp.validate_faq(bad)


# ---------- usage errors ----------

@pytest.mark.parametrize("content", ["{nope", "[]", '{"rows": {}}'])
def test_bad_input_exits_2(tmp_path, pkgs, content, capsys):
    raw = tmp_path / "raw.json"
    raw.write_text(content, encoding="utf-8")
    assert bp.main([str(raw), "--package", "kb", "--packages-dir", str(pkgs)]) == 2
    assert capsys.readouterr().err.startswith("build_package: error: ")
    assert not (pkgs / "kb" / "data" / "faq.json").exists()


@pytest.mark.parametrize("name", ["nope", "..", "../packages/kb", "kb/../kb", ""])
def test_unknown_or_traversal_package_exits_2(tmp_path, pkgs, name, capsys):
    raw = _raw(tmp_path, ROWS)
    assert bp.main([str(raw), "--package", name, "--packages-dir", str(pkgs)]) == 2
    assert "unknown package" in capsys.readouterr().err


def test_package_without_faq_entry_writes_default_path_with_note(tmp_path, pkgs, capsys):
    toml = pkgs / "kb" / "package.toml"
    toml.write_text(toml.read_text(encoding="utf-8").replace('faq = "data/faq.json"\n', ""),
                    encoding="utf-8")
    assert _run(tmp_path, pkgs, ROWS) == 0
    assert "has no `faq` entry" in capsys.readouterr().out
    assert (pkgs / "kb" / "data" / "faq.json").is_file()


def test_data_dir_is_private(tmp_path, pkgs):
    assert _run(tmp_path, pkgs, ROWS) == 0
    mode = stat.S_IMODE((pkgs / "kb" / "data").stat().st_mode)
    assert mode & (stat.S_IRWXG | stat.S_IRWXO) == 0 or os.name != "posix"
