"""Tests for scripts/build_sources.py (llms.txt -> sources.csv). No network."""

import importlib.util
import sys
from pathlib import Path

import pytest
import requests

from live_answer_assist.engine.sources import Allowlist, load_sources

REPO = Path(__file__).resolve().parent.parent
LLMS_FIXTURE = REPO / "tests" / "fixtures" / "llms" / "llms.txt"
DOCS = "https://developers.deepgram.com"


def _load_script():
    spec = importlib.util.spec_from_file_location("build_sources", REPO / "scripts" / "build_sources.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_sources"] = module
    spec.loader.exec_module(module)
    return module


bs = _load_script()


@pytest.fixture
def llms_text() -> str:
    return LLMS_FIXTURE.read_text(encoding="utf-8")


@pytest.fixture
def rows(llms_text):
    return {r.url: r for r in bs.rows_from_llms(llms_text)}


def test_docs_entry_parsed_without_md_suffix(rows) -> None:
    row = rows[f"{DOCS}/docs/diarization"]
    assert row.title == "Speaker Diarization"
    assert row.type == "docs"
    assert row.customer_safe == "yes"
    assert row.notes == "Recognize speaker changes."
    assert row.topic == "Speech-to-text"
    assert all(not url.endswith(".md") for url in rows)


def test_reference_breadcrumb_entry_topic(rows) -> None:
    agent = rows[f"{DOCS}/reference/voice-agent/voice-agent"]
    assert agent.title == "Build a Voice Agent"
    assert agent.type == "reference"
    assert agent.topic == "Voice Agent"
    assert agent.notes == ""
    keys = rows[f"{DOCS}/reference/manage/keys/list"]
    assert keys.topic == "Manage"
    assert keys.notes == "List keys."


def test_entry_without_description_has_empty_notes(rows) -> None:
    row = rows[f"{DOCS}/docs/voice-agents-function-calling"]
    assert row.notes == ""
    assert row.title == "Function calling"


def test_excluded_entries(rows) -> None:
    urls = set(rows)
    assert not any("changelog" in u for u in urls)
    assert f"{DOCS}/ask-ai" not in urls
    assert not any(u.endswith((".json", ".yaml", ".txt")) for u in urls)
    assert not any("openapi" in u or "asyncapi" in u for u in urls)
    assert not any("example.com" in u for u in urls)
    assert f"{DOCS}/docs/instructions-only" not in urls


def test_duplicate_url_kept_once_first_wins(llms_text) -> None:
    urls = [r.url for r in bs.rows_from_llms(llms_text)]
    assert urls.count(f"{DOCS}/docs/diarization") == 1
    row = next(r for r in bs.rows_from_llms(llms_text) if r.url == f"{DOCS}/docs/diarization")
    assert row.title == "Speaker Diarization"


def test_types_and_topics_from_path_and_sidebar_section(rows) -> None:
    assert rows[f"{DOCS}/home"].type == "docs"
    assert rows[f"{DOCS}/home"].topic == "Platform"
    assert rows[f"{DOCS}/developer-tools/cli/installation"].type == "developer-tools"
    assert rows[f"{DOCS}/developer-tools/cli/installation"].topic == "Developer Tools"
    assert rows[f"{DOCS}/guides/fundamentals/authenticating"].type == "guides"
    # Flat page inherits the sidebar section it follows.
    assert rows[f"{DOCS}/docs/supported-audio-formats"].topic == "Platform"
    assert rows[f"{DOCS}/docs/voice-agent"].topic == "Voice Agent"
    assert rows[f"{DOCS}/docs/voice-agents-function-calling"].topic == "Voice Agent"
    assert rows[f"{DOCS}/docs/flux/quickstart"].topic == "Speech-to-text"


def test_order_is_source_order(llms_text) -> None:
    urls = [r.url for r in bs.rows_from_llms(llms_text)]
    assert urls[0] == f"{DOCS}/home"
    assert urls[-1] == f"{DOCS}/reference/manage/keys/list"
    assert bs.rows_from_llms(llms_text) == bs.rows_from_llms(llms_text)


def test_merge_manual_rows_win_and_manual_only_appended() -> None:
    generated = [
        bs.Row(url=f"{DOCS}/docs/keyterm", title="Keyterm prompting", type="docs",
               notes="Boost terms.", topic="Speech-to-text"),
        bs.Row(url=f"{DOCS}/docs/other", title="Other", type="docs"),
    ]
    manual = [
        bs.Row(url="https://github.com/deepgram", title="Deepgram on GitHub", type="github",
               notes="public SDKs and examples"),
        bs.Row(url=f"{DOCS}/docs/keyterm", title="Keyterm Prompting", type="docs", notes=""),
    ]
    merged = bs.merge(generated, manual)
    assert [r.url for r in merged] == [
        f"{DOCS}/docs/keyterm", f"{DOCS}/docs/other", "https://github.com/deepgram",
    ]
    keyterm = merged[0]
    assert keyterm.title == "Keyterm Prompting"  # manual value wins
    assert keyterm.notes == "Boost terms."  # blank manual cell filled from llms.txt
    assert keyterm.topic == "Speech-to-text"


def test_build_writes_loadable_csv(tmp_path, llms_text) -> None:
    manual = tmp_path / "manual.csv"
    manual.write_text(
        "url,title,type,customer_safe,notes\n"
        f"{DOCS}/docs/diarization,Speaker Diarization (manual),docs,yes,\n"
        "https://github.com/deepgram,Deepgram on GitHub,github,yes,public SDKs and examples\n",
        encoding="utf-8",
    )
    out = tmp_path / "sources.csv"
    calls: list[str] = []

    def fake_fetch(url: str) -> str:
        calls.append(url)
        return llms_text

    rows = bs.build("https://llms.example/llms.txt", manual, out, fetch=fake_fetch)
    assert calls == ["https://llms.example/llms.txt"]
    text = out.read_text(encoding="utf-8")
    assert text.splitlines()[0] == "url,title,type,customer_safe,notes,topic"
    assert "\r" not in text
    sources = load_sources(out)
    assert len(sources) == len(rows)
    assert len({s.url for s in sources}) == len(sources)
    diar = next(s for s in sources if s.url == f"{DOCS}/docs/diarization")
    assert diar.title == "Speaker Diarization (manual)"
    assert diar.topic == "Speech-to-text"
    assert sources[-1].url == "https://github.com/deepgram"
    assert Allowlist(sources).is_allowed(f"{DOCS}/reference/manage/keys/list")
    # Re-running is idempotent.
    bs.build("https://llms.example/llms.txt", manual, out, fetch=fake_fetch)
    assert out.read_text(encoding="utf-8") == text


def test_main_uses_requests_and_reports_fetch_error(tmp_path, monkeypatch, llms_text, capsys) -> None:
    class Resp:
        text = llms_text

        def raise_for_status(self) -> None:
            pass

    seen: list[str] = []
    monkeypatch.setattr(bs.requests, "get", lambda url, timeout: seen.append(url) or Resp())
    out = tmp_path / "out.csv"
    code = bs.main(["--llms-url", "https://llms.example/x", "--out", str(out),
                    "--manual", str(tmp_path / "none.csv")])
    assert code == 0
    assert seen == ["https://llms.example/x"]
    assert load_sources(out)
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].startswith("wrote ")
    counts = bs.topic_counts(bs.rows_from_llms(llms_text))
    assert printed[1:] == [f"  {n:>4}  {t}" for t, n in counts]

    def boom(url, timeout):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(bs.requests, "get", boom)
    assert bs.main(["--out", str(tmp_path / "x.csv")]) == 1
    assert "could not fetch" in capsys.readouterr().err


def test_topic_counts_sorted_and_blank_named() -> None:
    rows = [
        bs.Row(url="a", title="a", type="docs", topic="STT"),
        bs.Row(url="b", title="b", type="docs", topic="TTS"),
        bs.Row(url="c", title="c", type="docs", topic="STT"),
        bs.Row(url="d", title="d", type="github"),
    ]
    assert bs.topic_counts(rows) == [("STT", 2), ("(none)", 1), ("TTS", 1)]


def test_manual_file_keeps_original_rows() -> None:
    manual = bs.read_manual(bs.DEFAULT_MANUAL)
    urls = [r.url for r in manual]
    assert "https://github.com/deepgram" in urls
    assert f"{DOCS}/docs/diarization" in urls
    assert len(urls) == 6
