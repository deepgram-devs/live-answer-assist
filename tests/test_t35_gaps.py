"""Tester gap coverage for T35 (knowledge packages + FAQ sync).

Adversarial inputs for scripts/build_package.py cleaning, FAQ chunks never linkable, the
combined notes+FAQ cap via the CLI wiring, and status-line edges. All content is invented;
no real FAQ data, no network, no keys.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from live_answer_assist import cli
from live_answer_assist.engine.answer import format_retrieved
from live_answer_assist.engine.docs_index import Chunk, DocsIndex
from live_answer_assist.engine.faq import faq_chunk, faq_chunks
from live_answer_assist.engine.guards import check_card
from live_answer_assist.engine.notes import (
    FAQ_URL_PREFIX,
    NoteCappedRetriever,
    is_internal_chunk,
    with_notes,
)
from live_answer_assist.engine.sources import Allowlist, load_sources
from live_answer_assist.packages import (
    MAX_FAQ_BYTES,
    LoadedFaq,
    Package,
    faq_status,
    read_faq,
)
from live_answer_assist.profiles import load_profile
from tests.test_build_package import bp

REPO = Path(__file__).resolve().parent.parent
DOC = "https://developers.deepgram.com/docs/widgets"
NOW = datetime(2026, 11, 17, 12, 0, tzinfo=timezone.utc)


# ---------- build_package: URL / channel / attribution neutralization ----------

@pytest.mark.parametrize("text, leaked", [
    ("See https%3A%2F%2Fwidgets.example.com%2Fx for details.", "widgets.example.com"),
    ("See hxxps://widgets.example.com/a", "widgets.example.com"),
    ("Go to www.widgets.example/path now.", "widgets.example"),
    ("Open notion.so/abc123 or app.avoma.com/m/1", "notion.so"),
    ("Open notion.so/abc123 or app.avoma.com/m/1", "avoma.com"),
    ("Mail mailto:ops@widgets.example", "ops@widgets.example"),
    ("HTTPS://WIDGETS.EXAMPLE.COM/UPPER", "WIDGETS.EXAMPLE.COM"),
    ("Thread: <https://team.slack.com/archives/C123>", "slack.com"),
    ("Docs: developers.deepgram.com/docs/widgets", "developers.deepgram.com"),
    ("Odd: widgets[.]example.com/foo", "example.com"),
])
def test_clean_text_neutralizes_url_forms(text, leaked):
    out = bp.clean_text(text)
    assert leaked not in out
    assert "[internal link]" in out


@pytest.mark.parametrize("text, leaked", [
    ("Ping SLACK #widget-help please", "#widget-help"),
    ("Ask in slack Channel #ops-team.", "#ops-team"),
    ("Ask in #proj-widget3 first", "#proj-widget3"),
])
def test_clean_text_replaces_channel_mentions(text, leaked):
    out = bp.clean_text(text)
    assert leaked not in out and "[internal channel]" in out


def test_clean_text_keeps_language_names_and_issue_numbers():
    out = bp.clean_text("Use the C# or F# SDK; see issue #123.")
    assert out == "Use the C# or F# SDK; see issue #123."


@pytest.mark.parametrize("text", [
    "Widgets float (per Slack thread with eng).",
    "Widgets float [from the Avoma recording].",
    "Widgets float (from the weekly sync).",
    "Widgets float (confirmed during a call with the team, internal).",
    "Widgets float (Gong call 3/4).",
])
def test_clean_text_removes_parenthetical_attributions(text):
    assert bp.clean_text(text) == "Widgets float."


def test_clean_text_keeps_own_markers_and_plain_parentheticals():
    out = bp.clean_text("See https://widgets.example/x (see the docs page) [beta].")
    assert out == "See [internal link] (see the docs page) [beta]."


def test_nested_parenthetical_attribution_leaves_no_tool_name():
    out = bp.clean_text("Widgets float (a (Slack) b) fine.")
    assert "Slack" not in out


@pytest.mark.parametrize("hint", [
    "http://developers.deepgram.com/docs/widgets",          # not https
    "https://developers.deepgram.com.evil.example/docs/x",  # lookalike host
    "https://user@developers.deepgram.com/docs/x",          # userinfo
    "https://developers.deepgram.com:8443/docs/x",          # explicit port
    "https://deepgram.slack.com/archives/C1",
    "https://www.notion.so/widgets",
])
def test_doc_hints_reject_non_public_docs_urls(hint):
    assert bp.doc_hints([hint]) == []


def test_doc_hints_strip_trailing_punctuation_and_split_commas():
    hints = bp.doc_hints(f"see {DOC}). and {DOC}-b,{DOC}-c")
    assert hints == [DOC, f"{DOC}-b", f"{DOC}-c"]


# ---------- build_package: redact terms ----------

@pytest.mark.parametrize("text, expected", [
    ("Bob and Bo and Boston", "Bob and a customer and Boston"),
    ("Acmeton is not Acme", "Acmeton is not a customer"),
    ("ACME's team and acme too", "a customer's team and a customer too"),
    ("Acme_x and xAcme stay", "Acme_x and xAcme stay"),
    ("Big Co and BigCo", "a customer and BigCo"),
    ("A.B. Inc and A.B. Incorporated", "a customer and A.B. Incorporated"),
])
def test_redact_whole_words_only(text, expected):
    assert bp.redact(text, ["Acme", "Bo", "Big Co", "A.B. Inc"]) == expected


def test_redact_longest_term_first():
    assert bp.redact("Widget Labs uses it", ["Widget", "Widget Labs"]) == "a customer uses it"


def test_redact_multiword_term_across_whitespace_variants():
    out = bp.redact("Big  Co and Big\nCo and big\tco", ["Big Co"])
    assert "Big" not in out and "big" not in out


def test_build_rows_redacts_topic_segment_and_channel_before_terms():
    rows, counts, _ = bp.build_rows([{
        "Question": "Does Acme use widgets?", "Current answer": "Yes, ask #Acme-help.",
        "Answer status": "Verified", "Topic": "Acme rollout", "Segment": "Acme enterprise",
        "Sources": "", "Last verified": {"start": "2026-11-02"}, "Time-sensitive": "__YES__",
    }], ["Acme"])
    assert counts["verified"] == 1
    row = rows[0]
    dumped = json.dumps(row)
    assert "Acme" not in dumped and "acme" not in dumped.lower()
    assert row["last_verified"] == "2026-11-02" and row["time_sensitive"] is True


def test_disallowed_column_values_never_reach_output_even_nested():
    secret = "Hidden Customer Ltd"
    rows, _, dropped = bp.build_rows([{
        "question": "Widgets?", "current_answer": "Yes.", "answer_status": "Verified",
        "Accounts": [{"name": secret, "url": "https://crm.example/1"}],
        "Accounts (rollup)": secret, "Meetings": secret,
    }])
    assert secret not in json.dumps(rows) and "crm.example" not in json.dumps(rows)
    assert set(dropped) == {"accounts", "accounts_(rollup)", "meetings"}


# ---------- FAQ chunks are knowledge only, never links ----------

def _faq_row(**extra) -> dict:
    return {"id": "bbbb222222", "question": "Do widgets float in Esperanto?",
            "current_answer": "Yes, widgets float when lang=eo is set.",
            "doc_hints": [DOC, "https://widgets.example/hint"], "answer_status": "Verified",
            "last_verified": "2026-11-01", "time_sensitive": False, **extra}


def test_faq_chunk_never_carries_doc_hints_or_urls():
    chunk = faq_chunk(_faq_row(current_answer="See https://widgets.example/z and www.x.example."))
    assert chunk is not None and chunk.url.startswith(FAQ_URL_PREFIX)
    blob = chunk.title + chunk.text
    assert "http" not in blob and "widgets.example" not in blob and DOC not in blob


def test_faq_only_retrieval_returns_no_page_urls():
    chunks = faq_chunks([_faq_row(), _faq_row(id="cccc333333", question="Do widgets sink?")])
    text, urls = format_retrieved(chunks, 2000)
    assert urls == []
    assert "URL:" not in text and FAQ_URL_PREFIX not in text


@pytest.mark.parametrize("link", ["faq:bbbb222222", "https://widgets.example/hint"])
def test_draft_linking_faq_key_or_faq_only_url_is_rejected(link):
    allowlist = Allowlist(load_sources(REPO / "sources.csv"))
    result = check_card("Yes, widgets float.", [{"title": "FAQ", "url": link}], allowlist)
    assert not result.ok and result.links == []


def test_faq_only_url_in_say_text_is_rejected():
    allowlist = Allowlist(load_sources(REPO / "sources.csv"))
    result = check_card("See https://widgets.example/hint for details.", [], allowlist)
    assert not result.ok


def test_cli_retriever_caps_faq_without_notes():
    docs = [Chunk(url=f"https://developers.deepgram.com/docs/d{i}", title=f"Doc {i}",
                  text=f"widget esperanto page {i}") for i in range(6)]
    faq = [Chunk(url=f"{FAQ_URL_PREFIX}f{i}", title="widget esperanto widget esperanto",
                 text="widget esperanto widget esperanto") for i in range(5)]
    index = with_notes(DocsIndex(docs), faq)
    args = cli.build_parser().parse_args(["--live"])
    assert args.notes_dir is None
    _, retriever = cli.make_retriever(index, cli.has_internal(args, index))
    assert isinstance(retriever, NoteCappedRetriever)
    picked = retriever.search("widget esperanto", 6)
    assert len(picked) == 6 and sum(map(is_internal_chunk, picked)) == 2


# ---------- package FAQ file + status line ----------

def _package() -> Package:
    return Package(name="kb", version="2", description="d", audience="a",
                   profile=load_profile("appeng", REPO / "profiles"),
                   faq_path=Path("/x/faq.json"))


def test_status_just_over_seven_days_warns():
    faq = LoadedFaq(rows=[{}], version="v", synced_at=NOW - timedelta(days=7, seconds=1),
                    row_count=1)
    lines = faq_status(_package(), faq, NOW)
    assert len(lines) == 2 and lines[1].startswith("warning:")
    assert "synced 7 d ago" in lines[0]


def test_status_hours_old_shows_hours_and_no_warning():
    faq = LoadedFaq(rows=[{}], version="v", synced_at=NOW - timedelta(hours=5), row_count=4)
    assert faq_status(_package(), faq, NOW) == [
        "package kb v2: FAQ vv synced 5 h ago, 4 rows; docs + internal FAQ (FAQ never linked)"]


def test_status_lines_never_contain_faq_text(tmp_path):
    path = tmp_path / "faq.json"
    row = _faq_row(question="Secret widget question?", current_answer="Secret widget answer.")
    path.write_text(json.dumps({"version": "v1", "synced_at": "2026-11-16T00:00:00Z",
                                "row_count": 1, "rows": [row]}), encoding="utf-8")
    faq = read_faq(path)
    assert faq.ok
    joined = "\n".join(faq_status(_package(), faq, NOW))
    assert "Secret" not in joined and "1 rows" in joined


def test_naive_synced_at_is_treated_as_utc(tmp_path):
    path = tmp_path / "faq.json"
    path.write_text(json.dumps({"version": "v1", "synced_at": "2026-11-17T10:00:00",
                                "row_count": 1, "rows": [_faq_row()]}), encoding="utf-8")
    faq = read_faq(path)
    assert faq.ok and faq.synced_at == datetime(2026, 11, 17, 10, tzinfo=timezone.utc)
    assert "synced 2 h ago" in faq_status(_package(), faq, NOW)[0]


def test_oversize_faq_file_is_refused_without_raising(tmp_path):
    path = tmp_path / "faq.json"
    with path.open("wb") as handle:
        handle.truncate(MAX_FAQ_BYTES + 1)
    faq = read_faq(path)
    assert not faq.ok and "over" in faq.error
    assert "unavailable" in faq_status(_package(), faq, NOW)[0]


def test_faq_json_that_is_a_directory_never_raises(tmp_path):
    path = tmp_path / "faq.json"
    path.mkdir()
    faq = read_faq(path)
    assert not faq.ok
