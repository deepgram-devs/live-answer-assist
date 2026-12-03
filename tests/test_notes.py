"""Tests for internal notes (T26): knowledge-only Notion Markdown, never linked.

Notes are loaded from tmp dirs; the LLM is faked. No network, no API keys.
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

import pytest

from live_answer_assist import cli
from live_answer_assist.engine.answer import CardPipeline, Prompts, format_retrieved
from live_answer_assist.engine.docs_index import Chunk, DocsIndex
from live_answer_assist.engine.guards import check_card, find_urls
from live_answer_assist.engine.notes import (
    INTERNAL_LINK,
    MAX_TOKEN_CHARS,
    NOTE_URL_PREFIX,
    NoteCappedRetriever,
    NotesError,
    is_note_chunk,
    load_notes,
    neutralize_urls,
    note_title,
    with_notes,
)
from live_answer_assist.engine.search import CallSearch
from live_answer_assist.engine.sources import Allowlist, load_sources
from live_answer_assist.events import TranscriptEvent
from live_answer_assist.profiles import ProfileError, load_profile, parse_profile
from tests.fakes import FakeLlm, LlmCall, critic_json, is_redirect

REPO = Path(__file__).resolve().parent.parent
HEX = "0123456789abcdef0123456789abcdef"
DIAR = "https://developers.deepgram.com/docs/diarization"
NOTION_URL = "https://www.notion.so/acme/Escalation-Runbook-" + HEX
QUESTION = "How do escalations for streaming outages work?"

NOTE_MD = f"""# Escalation Runbook

## Streaming outages
Streaming outages page the on-call engineer within minutes.
See [the dashboard]({NOTION_URL}) and <https://grafana.internal.example/d/abc>.
Email ops-team@example.com or open wiki.internal.example/ops/escalations.
![diagram](Escalation%20Runbook%20{HEX}/diagram.png)

## Batch jobs
Batch failures are retried automatically overnight.
"""


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def notes_dir(tmp_path: Path) -> Path:
    root = tmp_path / "notes"
    _write(root / f"Escalation Runbook {HEX}.md", NOTE_MD)
    _write(root / f"Sales Playbook {HEX}" / f"Objections {HEX[::-1]}.md",
           "# Objections\n\nCustomers ask about accuracy on noisy calls.\n")
    _write(root / "Database.csv", "a,b\n1,2\n")
    _write(root / ".hidden.md", "# Hidden\n\nsecret text\n")
    return root


# ---------- titles and URL neutralization ----------

@pytest.mark.parametrize(
    ("name", "title"),
    [
        (f"Escalation Runbook {HEX}.md", "Escalation Runbook"),
        (f"Sales Playbook {HEX.upper()}", "Sales Playbook"),
        ("Plain note.md", "Plain note"),
        (f"{HEX}.md", HEX),  # nothing but an id: keep it rather than an empty title
        ("Version 2 deadbeef.md", "Version 2 deadbeef"),  # short hex is part of the title
    ],
)
def test_note_title_strips_notion_id(name, title):
    assert note_title(name) == title


def test_neutralize_urls_replaces_every_link_form():
    text = neutralize_urls(NOTE_MD)
    for leaked in (NOTION_URL, "notion.so", "grafana.internal", "ops-team@example.com",
                   "wiki.internal.example", "diagram.png", "http"):
        assert leaked not in text
    assert f"See the dashboard {INTERNAL_LINK} and {INTERNAL_LINK}." in text
    assert f"open {INTERNAL_LINK}." in text
    assert "Email [internal link] or" in text
    assert "Streaming outages page the on-call engineer" in text


def test_neutralize_urls_keeps_plain_text_and_public_deepgram_hosts():
    text = ("Use nova-3 (e.g. for calls, i.e. live) with api.deepgram.com. Version 1.2 works, "
            "v1.2.3 too, at 99.9% on Node.js with audio.wav; see deepgram.com, "
            "developers.deepgram.com and console.deepgram.com.")
    assert neutralize_urls(text) == text
    assert neutralize_urls("[](https://x.example/a)") == INTERNAL_LINK
    assert neutralize_urls("www.example.com/page, then") == f"{INTERNAL_LINK}, then"


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("Our wiki is acme-internal.atlassian.net.", "atlassian"),
        ("Tickets live in jira.acme.io, ask ops.", "jira.acme"),
        ("Docs at developers.deepgram.com/internal/x", "/internal"),  # a path is never kept
        ("Connect to 10.0.0.12:8080/admin", "10.0.0.12"),
        ("Connect to 192.168.1.5 now", "192.168"),
        ("open localhost:3000/x", "localhost"),
        ("Call tel:+1-555-0100 today", "555"),
        ("Inline data:text/html;base64,PHNjcmlwdD4= here", "base64"),
        ("Click javascript:alert(document.cookie)", "alert"),
        ("Go https%3A%2F%2Fsecret.example%2Fx now", "secret"),
        ("Go hxxps://secret[.]example/x now", "secret"),
        ("Go secret(dot)example now", "secret"),
    ],
)
def test_neutralize_urls_hosts_ips_and_obfuscated_forms(text, secret):
    out = neutralize_urls(text)
    assert secret not in out and INTERNAL_LINK in out, out
    assert find_urls(out) == [], out


# ---------- linear-time scanning (no catastrophic backtracking) ----------

SIZE = 200_000
# Generous bound: each case takes well under 0.2 s locally; this only catches quadratic blowups.
MAX_SECONDS = 2.0


def _tokens(unit: str) -> str:
    """SIZE chars of whitespace-separated tokens just under the long-token cutoff."""
    token = (unit * (MAX_TOKEN_CHARS // len(unit) + 1))[:MAX_TOKEN_CHARS]
    return ((token + " ") * (SIZE // (MAX_TOKEN_CHARS + 1) + 1))[:SIZE]


PATHOLOGICAL = {
    "one_token": "a" * SIZE,
    "dot_run": "a." * (SIZE // 2),
    "at_heavy": "a@" * (SIZE // 2),
    "at_dot_heavy": "a@b." * (SIZE // 4),
    "max_tokens": _tokens("a"),
    "max_dot_tokens": _tokens("a."),
    "max_dash_tokens": _tokens("a-"),
    "max_at_tokens": _tokens("a@"),
    "open_brackets": _tokens("["),
    "link_starts": _tokens("[]("),
    "brackets_spaced": "[a " * (SIZE // 3),
    "angle_starts": _tokens("<a:"),
    "ipv6_starts": _tokens("[0:0:"),
    "scheme_starts": _tokens("ab%3a"),
}


@pytest.mark.parametrize("case", sorted(PATHOLOGICAL))
def test_neutralize_is_fast_on_pathological_input(case):
    text = PATHOLOGICAL[case]
    started = time.perf_counter()
    out = neutralize_urls(text)
    assert time.perf_counter() - started < MAX_SECONDS
    assert len(out) <= len(text) + len(INTERNAL_LINK) * (len(text) // MAX_TOKEN_CHARS + 1)


def test_long_token_is_replaced_wholesale():
    blob = "data=" + "QUJD" * 1000  # e.g. base64 in a code block, over MAX_TOKEN_CHARS
    assert neutralize_urls(f"before {blob} after") == f"before {INTERNAL_LINK} after"
    ok = "x" * MAX_TOKEN_CHARS
    assert neutralize_urls(ok) == ok


def test_200kb_note_of_urls_loads_fast(tmp_path):
    lines = [f"- see https://acme{i}.example/p/{i}, ops{i}@acme.io, 10.0.{i % 255}.1:80/x "
             f"and [page](Page%20{HEX}.md)" for i in range(2500)]
    body = "# Links\n\n" + "\n".join(lines)
    root = tmp_path / "notes"
    _write(root / "Links.md", body[:199_000])
    started = time.perf_counter()
    loaded = load_notes(root)
    assert time.perf_counter() - started < MAX_SECONDS
    assert loaded.files == 1
    text = "\n".join(c.text for c in loaded.chunks)
    assert "acme" not in text and HEX not in text and "10.0." not in text


# ---------- loading and chunking ----------

def test_load_notes_chunks_by_heading_without_urls(notes_dir):
    loaded = load_notes(notes_dir)
    assert loaded.files == 2 and loaded.skipped == []
    by_heading = {(c.title, c.heading): c for c in loaded.chunks}
    assert set(by_heading) == {
        ("Escalation Runbook", "Streaming outages"),
        ("Escalation Runbook", "Batch jobs"),
        ("Objections", ""),
    }
    for chunk in loaded.chunks:
        assert is_note_chunk(chunk) and chunk.topic == ""
        assert "http" not in chunk.text and "notion.so" not in chunk.text
    runbook = by_heading[("Escalation Runbook", "Streaming outages")]
    assert runbook.url == f"{NOTE_URL_PREFIX}Escalation Runbook {HEX}.md"
    nested = by_heading[("Objections", "")]
    assert nested.url.startswith(NOTE_URL_PREFIX + f"Sales Playbook {HEX}/")
    assert all("secret text" not in c.text for c in loaded.chunks)  # hidden file ignored


def test_load_notes_is_sorted_and_stable(notes_dir):
    assert load_notes(notes_dir).chunks == load_notes(notes_dir).chunks


def test_missing_notes_dir_raises(tmp_path):
    with pytest.raises(NotesError, match="notes directory not found"):
        load_notes(tmp_path / "nope")
    _write(tmp_path / "file.md", "x")
    with pytest.raises(NotesError):
        load_notes(tmp_path / "file.md")


def test_symlinked_note_is_skipped(tmp_path):
    outside = _write(tmp_path / "outside.md", "# Outside\n\nshould not load\n")
    root = tmp_path / "notes"
    root.mkdir()
    (root / "link.md").symlink_to(outside)
    assert load_notes(root).chunks == []


def test_caps_skip_and_log(tmp_path, caplog):
    root = tmp_path / "notes"
    for i in range(4):
        _write(root / f"Note {i}.md", f"# Note {i}\n\nbody {i}\n")
    _write(root / "Big.md", "# Big\n\n" + "x" * 500)
    caplog.set_level(logging.INFO, logger="live_answer_assist.engine.notes")

    loaded = load_notes(root, max_files=3)
    assert loaded.files == 3
    assert [p for p, _ in loaded.skipped] == ["Note 2.md", "Note 3.md"]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "skipped 2 file(s)" in warnings[0] and "2 max files reached" in warnings[0]
    assert "Note 2.md" not in warnings[0]  # paths may name customers: DEBUG only
    caplog.clear()
    caplog.set_level(logging.DEBUG, logger="live_answer_assist.engine.notes")
    load_notes(root, max_files=3)
    debug = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert "notes: skipped Note 2.md (max files reached)" in debug

    loaded = load_notes(root, max_file_bytes=200)
    assert ("Big.md", "over 200 bytes") in loaded.skipped
    assert loaded.files == 4

    loaded = load_notes(root, max_chunks=2)
    assert len(loaded.chunks) == 2 and loaded.files == 2
    assert all("chunk budget of 2 reached" in reason for _, reason in loaded.skipped)
    assert len(loaded.skipped) == 3


# ---------- retrieval ----------

def _docs_index() -> DocsIndex:
    return DocsIndex([
        Chunk(url=DIAR, title="Speaker Diarization", text="Set diarize=true to label speakers.",
              topic="Speech-to-text"),
    ])


def test_with_notes_merges_into_one_search(notes_dir):
    docs = _docs_index()
    assert with_notes(docs, []) is docs
    merged = with_notes(docs, load_notes(notes_dir).chunks)
    assert len(merged) == len(docs) + 3
    assert merged.max_per_page == docs.max_per_page and merged.topic_boost == docs.topic_boost
    top = merged.search(QUESTION, 3)
    assert top and is_note_chunk(top[0]) and top[0].heading == "Streaming outages"
    assert merged.search("diarize speakers", 1)[0].url == DIAR


def test_retrieved_block_labels_notes_without_url(notes_dir):
    index = with_notes(_docs_index(), load_notes(notes_dir).chunks)
    chunks = index.search(QUESTION + " diarization speakers", 6)
    text, urls = format_retrieved(chunks, 3500)
    assert "internal note: Escalation Runbook" in text
    assert f"{NOTE_URL_PREFIX}Escalation" not in text and "notion.so" not in text
    assert "URL: note" not in text
    assert f"URL: {DIAR}" in text
    assert urls == [DIAR]  # note keys are never reported as URLs


WRITER_NOTE_LINK = f"""QUESTION: {QUESTION}
SAY THIS: Streaming outages are escalated to on-call engineers quickly.
LINKS:
- Escalation Runbook — {NOTION_URL}
CONFIDENCE: Medium — none"""


def _pipeline(llm: FakeLlm, retriever, allowlist: Allowlist) -> CardPipeline:
    return CardPipeline(
        llm,
        prompts=Prompts(writer="WRITER", critic="CRITIC"),
        retriever=retriever,
        checker=lambda say, links: check_card(say, links, allowlist),
    )


def test_card_linking_a_notes_url_is_dropped(notes_dir):
    allowlist = Allowlist(load_sources(REPO / "sources.csv"))
    index = with_notes(_docs_index(), load_notes(notes_dir).chunks)

    def handler(call: LlmCall) -> str:
        return critic_json() if "# Card to review" in call.user else WRITER_NOTE_LINK

    llm = FakeLlm(handler=handler)
    result = asyncio.run(_pipeline(llm, CallSearch(index), allowlist).run(
        f"[Customer] {QUESTION}", QUESTION))
    assert is_redirect(result.card)
    assert result.reason.startswith("checks_failed")
    assert len(llm.calls) == 1  # dropped by code before the critic
    retrieved = llm.calls[0].system[-1]["text"]
    assert "internal note: Escalation Runbook" in retrieved
    assert NOTION_URL not in retrieved and INTERNAL_LINK in retrieved


def test_note_informed_card_without_link_passes(notes_dir):
    allowlist = Allowlist(load_sources(REPO / "sources.csv"))
    index = with_notes(_docs_index(), load_notes(notes_dir).chunks)
    writer = WRITER_NOTE_LINK.replace(f"- Escalation Runbook — {NOTION_URL}\n", "")
    llm = FakeLlm(responses=[writer, critic_json()])
    result = asyncio.run(_pipeline(llm, CallSearch(index), allowlist).run(
        f"[Customer] {QUESTION}", QUESTION))
    assert result.card is not None and result.card.links == []


def _note_chunk(i: int) -> Chunk:
    return Chunk(url=f"{NOTE_URL_PREFIX}n{i}.md", title=f"Note {i}",
                 text="streaming outages escalation streaming outages escalation")


def test_note_capped_retriever_keeps_at_most_two_notes():
    docs = [Chunk(url=f"https://developers.deepgram.com/docs/d{i}", title=f"Doc {i}",
                  text=f"streaming outages page {i}", topic="Speech-to-text") for i in range(6)]
    index = DocsIndex([*docs, *(_note_chunk(i) for i in range(5))])
    query = "streaming outages escalation"
    assert sum(map(is_note_chunk, index.search(query, 6)[:4])) == 4  # notes outscore docs
    capped = NoteCappedRetriever(CallSearch(index)).search(query, 6)
    assert len(capped) == 6
    assert [is_note_chunk(c) for c in capped[:2]] == [True, True]  # rank order kept
    assert sum(map(is_note_chunk, capped)) == 2
    no_notes = NoteCappedRetriever(index, max_notes=0).search(query, 3)
    assert len(no_notes) == 3 and not any(map(is_note_chunk, no_notes))


def test_overfetch_leaves_call_search_state_unchanged():
    """CallSearch state (topic scores, prepared interim candidates) depends only on its top
    TOPIC_TURN_CHUNKS results, and the top-k is a prefix of the top-3k, so asking for 3k
    instead of k changes nothing but the tail the capped retriever may use."""
    docs = [Chunk(url=f"https://developers.deepgram.com/docs/d{i}", title=f"Doc {i}",
                  text=f"streaming outages page {i}", topic=f"Topic {i % 3}") for i in range(9)]
    index = DocsIndex([*docs, *(_note_chunk(i) for i in range(5))])
    query = "streaming outages escalation page"

    def run(k: int) -> tuple[CallSearch, list[Chunk]]:
        search = CallSearch(index, clock=lambda: 0.0)
        for text in ("streaming", "streaming outages"):
            search.observe(TranscriptEvent(speaker="customer", text=text, is_final=False))
        search.observe(TranscriptEvent(speaker="customer", text=query, is_final=True,
                                       utterance_end=True))
        return search, search.search(query, k)

    plain, top6 = run(6)
    wide, top18 = run(18)
    assert top18[:6] == top6
    assert plain.topic_scores() == wide.topic_scores()
    assert plain.current_topics() == wide.current_topics()
    assert plain._prepared == wide._prepared == {}  # the utterance's candidates were consumed
    capped = NoteCappedRetriever(CallSearch(index)).search(query, 6)
    assert sum(map(is_note_chunk, capped)) == 2 and len(capped) == 6


def test_note_capped_retriever_searches_inner_once_with_overfetch():
    calls: list[tuple] = []

    class Inner:
        def search(self, query, k=6, *, context="", topics=()):
            calls.append((query, k, context, tuple(topics)))
            return [_note_chunk(i) for i in range(4)]

    out = NoteCappedRetriever(Inner()).search("q", 6, context="c", topics=["t"])
    assert calls == [("q", 18, "c", ("t",))]
    assert len(out) == 2  # only notes matched: no more than the cap
    assert NoteCappedRetriever(Inner()).search("q", 0) == []


def test_retrieved_log_line_counts_notes_separately(caplog):
    class Fixed:
        def search(self, query, k=6, *, context="", topics=()):
            return [_docs_index().chunks[0], _note_chunk(1), _note_chunk(2)]

    caplog.set_level(logging.INFO, logger="live_answer_assist.engine.answer")
    llm = FakeLlm(responses=["NO_CARD"])
    allowlist = Allowlist(load_sources(REPO / "sources.csv"))
    asyncio.run(_pipeline(llm, Fixed(), allowlist).run(f"[Customer] {QUESTION}", QUESTION))
    assert "retrieved 1 chunk(s) from 1 page(s) + 2 note(s)" in caplog.text


def test_non_utf8_and_unreadable_notes_do_not_crash(tmp_path, monkeypatch, caplog):
    root = tmp_path / "notes"
    root.mkdir()
    (root / "Latin1.md").write_bytes(b"# Latin1\n\nCaf\xe9 notes \xff\xfe about outages.\n")
    _write(root / "Locked.md", "# Locked\n\nsecret\n")
    _write(root / "Ok.md", "# Ok\n\nfine\n")
    real = Path.read_text

    def read_text(self: Path, *a, **k) -> str:
        if self.name == "Locked.md":
            raise PermissionError(13, "Permission denied")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", read_text)
    caplog.set_level(logging.WARNING, logger="live_answer_assist.engine.notes")
    loaded = load_notes(root)
    assert loaded.files == 2
    assert loaded.skipped == [("Locked.md", "unreadable: Permission denied")]
    latin = [c for c in loaded.chunks if c.title == "Latin1"]
    assert latin and "�" in latin[0].text and "outages" in latin[0].text
    assert "Locked.md" not in caplog.text and "1 unreadable: Permission denied" in caplog.text


# ---------- prompts ----------

def test_addenda_cover_internal_notes():
    writer = " ".join((REPO / "prompts" / "live_addendum.md").read_text().split())
    critic = " ".join((REPO / "prompts" / "live_critic_addendum.md").read_text().split())
    assert 'labeled "internal note: <title>"' in writer
    assert "never linked" in writer and "unreleased plans" in writer
    assert "customer names" in writer and "people" in writer
    assert 'labeled "internal note: <title>"' in critic
    assert "Fail no_commitments if SAY THIS reveals internal-only details" in critic


# ---------- config: profile and flag ----------

def _profile_data(**extra: str) -> dict:
    return {
        "description": "test",
        "audience_prompt": str(REPO / "prompts" / "audience_appeng.md"),
        "sources": str(REPO / "sources.csv"),
        **extra,
    }


def test_profile_notes_dir_is_optional_and_relative(tmp_path):
    assert parse_profile("t", tmp_path, _profile_data()).notes_dir is None
    profile = parse_profile("t", tmp_path, _profile_data(notes_dir="../notes"))
    assert profile.notes_dir == (tmp_path.parent / "notes").resolve()
    with pytest.raises(ProfileError, match="notes_dir must be a non-empty string"):
        parse_profile("t", tmp_path, _profile_data(notes_dir="  "))


def test_feature_off_by_default():
    args = cli.build_parser().parse_args(["--live"])
    assert args.notes_dir is None
    for name in ("appeng", "sales"):
        profile = load_profile(name, REPO / "profiles")
        assert profile.notes_dir is None
        assert cli.apply_profile(cli.build_parser().parse_args(["--live"]), profile,
                                 {}).notes_dir is None


def test_flag_overrides_profile_notes_dir(tmp_path):
    profile = parse_profile("t", tmp_path, _profile_data(notes_dir="from-profile"))
    args = cli.apply_profile(cli.build_parser().parse_args(["--live"]), profile, {})
    assert args.notes_dir == tmp_path.resolve() / "from-profile"
    args = cli.build_parser().parse_args(["--live", "--notes-dir", "mine"])
    assert cli.apply_profile(args, profile, {}).notes_dir == Path("mine")


def test_missing_notes_dir_flag_is_a_usage_error(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "x")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "y")

    def boom(*a, **k):
        raise AssertionError("must not start")

    monkeypatch.setattr(cli, "load_sources", boom)
    code = cli.main(["--live", "--notes-dir", str(tmp_path / "missing")])
    assert code == 2
    assert "notes directory not found" in capsys.readouterr().err


def test_gitignore_ignores_local_notes_folders():
    lines = (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "/notes/" in lines and "/.notes/" in lines  # repo root only
