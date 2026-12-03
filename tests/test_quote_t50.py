"""T50: quote-backed answers (QUOTE line verified against the retrieved block; mocked LLM)."""

from __future__ import annotations

import asyncio
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import pytest

from live_answer_assist import cli
from live_answer_assist.display.terminal import render_debug
from live_answer_assist.engine.answer import (
    CardPipeline,
    PromptError,
    Prompts,
    QUOTE_CRITIC_FILE,
    QUOTE_EXTRA_MAX_TOKENS,
    QUOTE_WRITER_FILE,
    RETRIEVED_HEADER,
    load_prompts,
    parse_card,
)
from live_answer_assist.engine.docs_index import Chunk, DocsIndex
from live_answer_assist.engine.guards import check_card, is_deflection
from live_answer_assist.engine.quote import (
    MIN_FRAGMENT_WORDS,
    normalize,
    quote_segments,
    split_quote,
    verify_quote,
)
from live_answer_assist.engine.sources import Allowlist, load_sources
from live_answer_assist.eval import scorecard as sc
from live_answer_assist.events import DebugEvent, parse_event
from live_answer_assist.profiles import load_profile
from live_answer_assist.redirect_log import RedirectLog
from tests.fakes import FakeLlm, LlmCall, critic_json, is_redirect
from tests.test_scorecard import _committed, frozen  # noqa: F401

REPO = Path(__file__).resolve().parent.parent
PROMPTS = REPO / "prompts"
DIAR = "https://developers.deepgram.com/docs/diarization"
WRITER_SYS = "WRITER INSTRUCTIONS"
CRITIC_SYS = "CRITIC INSTRUCTIONS"
WRITER_QUOTE = "WRITER QUOTE ADDENDUM"
CRITIC_QUOTE = "CRITIC QUOTE ADDENDUM"
UTTERANCE = "Can the widget API label who is speaking?"
OVERVIEW = "The widget API turns audio into text for every plan."
LEAD = "Speaker labels are added to each word when labeling is enabled on a request."
SHORT = "Labeling is optional."
SECOND = "Labels are numbered from zero in the order speakers first appear."
OTHER_PAGE = "The gadget endpoint returns a summary of the whole recording at the end."

CHUNKS = [
    Chunk(url=DIAR, title="Speaker labels", text=f"{LEAD} {SHORT}", topic="STT",
          heading="Usage", seq=1, page_summary=OVERVIEW),
    Chunk(url=DIAR, title="Speaker labels", text=SECOND, topic="STT", seq=2,
          page_summary=OVERVIEW),
    Chunk(url="https://developers.deepgram.com/docs/summarization", title="Summaries",
          text=OTHER_PAGE, topic="Intelligence", seq=3),
]


class FakeRetriever:
    def __init__(self, chunks: Sequence[Chunk] = CHUNKS) -> None:
        self.chunks = list(chunks)

    def search(self, query: str, k: int = 6, *, context: str = "",
               topics: Sequence[str] = ()) -> Sequence[Chunk]:
        return self.chunks


@pytest.fixture(scope="module")
def checker():
    allowlist = Allowlist(load_sources(REPO / "sources.csv"))
    return lambda say, links: check_card(say, links, allowlist)


def card_text(say: str, quote: str | None = None, links: str = "",
              question: str = "Can the widget API label speakers?") -> str:
    lines = [f"QUESTION: {question}"]
    if quote is not None:
        lines.append(f"QUOTE: {quote}")
    lines += [f"SAY THIS: {say}", "LINKS:", links, "CONFIDENCE: High — none",
              "ASK: Research"]
    return "\n".join(lines)


def _is_writer(call: LlmCall) -> bool:
    return "# Card to review" not in call.user


def _llm(writer: str, critic: str = critic_json()) -> FakeLlm:
    return FakeLlm(handler=lambda call: writer if _is_writer(call) else critic)


def _prompts(**kw: str) -> Prompts:
    return Prompts(writer=WRITER_SYS, critic=CRITIC_SYS, writer_quote=WRITER_QUOTE,
                   critic_quote=CRITIC_QUOTE, **kw)


def _pipeline(llm: Any, checker, quote_check: bool = True, **kw: Any) -> CardPipeline:
    kw.setdefault("prompts", _prompts())
    kw.setdefault("retriever", FakeRetriever())
    return CardPipeline(llm, knowledge_text="(toc)", checker=checker,
                        quote_check=quote_check, **kw)


def _run(pipe: CardPipeline, utterance: str = UTTERANCE):
    return asyncio.run(pipe.run(f"[Customer] {utterance}", utterance))


def _block() -> str:
    """The retrieved text the pipeline builds for CHUNKS (what the writer saw)."""
    from live_answer_assist.engine.answer import format_retrieved
    return format_retrieved(CHUNKS, 3500)[0]


def _verify(quote: str, block: str | None = None):
    from live_answer_assist.engine.answer import EXTRA_PAGE_LABEL, PAGE_OVERVIEW_LABEL
    return verify_quote(quote, _block() if block is None else block,
                        overview_label=PAGE_OVERVIEW_LABEL,
                        header_labels=("URL: ", "Topic: ", EXTRA_PAGE_LABEL))


# ---------- verification (pure) ----------

def test_exact_sentence_verifies():
    assert _verify(LEAD).ok


@pytest.mark.parametrize("quote", [
    LEAD.upper(),
    "  Speaker   labels are added\nto each word when labeling is enabled on a request ",
    "“Speaker labels are added to each word when labeling is enabled on a request”",
    "Speaker labels are added to each word, when labeling is enabled on a request!",
    "Ｓｐｅａｋｅｒ labels are added to each word when labeling is enabled on a request.",
    "**Speaker labels** are added to each word when labeling is enabled on a request.",
    "[S1] Speaker labels are added to each word when labeling is enabled on a request.",
    "Speaker la​bels are added to each word when labeling is enabled on a request.",
])
def test_normalization_case_space_quotes_punct_unicode(quote):
    assert _verify(quote).ok, quote


def test_curly_apostrophes_match_straight_ones():
    block = "[S1] T\nURL: https://x.example/a\nIt doesn't store audio after the request ends."
    assert _verify("It doesn’t store audio after the request ends.", block).ok


def test_paraphrase_is_not_found():
    check = _verify("Speaker labels get added to every word once labeling is turned on.")
    assert not check.ok and check.detail == "not in retrieved text"


def test_short_fragment_rejected_but_short_whole_sentence_accepted():
    fragment = "labels are added to each word"  # 6 words, not a whole sentence
    assert len(fragment.split()) < MIN_FRAGMENT_WORDS
    check = _verify(fragment)
    assert not check.ok and check.detail == "too short"
    assert _verify(SHORT).ok  # 3-word complete sentence
    assert _verify("Labeling is optional").ok  # end punctuation optional
    assert not _verify("is optional").ok  # too few words even as a sentence end


def test_eight_word_fragment_from_mid_sentence_is_accepted():
    assert _verify("added to each word when labeling is enabled").ok


def test_two_adjacent_sentences_and_ellipsis_parts():
    assert _verify(f"{LEAD} {SHORT}").ok
    assert _verify(f"{LEAD} ... {SECOND}").ok
    assert _verify(f"{SHORT} … {OTHER_PAGE}").ok
    bad = _verify(f"{LEAD} ... Labels are always numbered from one.")
    assert not bad.ok


def test_too_many_parts_rejected():
    assert _verify(" ... ".join([LEAD, SHORT, SECOND, OTHER_PAGE])).detail == "too many parts"


@pytest.mark.parametrize("quote", ["", "   ", "...", "[S1]"])
def test_missing_quote(quote):
    check = _verify(quote)
    assert not check.ok and check.detail == "missing"


def test_overview_line_is_quotable_but_headers_are_not():
    block = (
        "[S1] Speaker labels\nURL: https://developers.deepgram.com/docs/diarization\n"
        "Topic: STT\nPage overview (applies to the whole page): " + OVERVIEW + "\n"
        "## Usage\n" + LEAD
    )
    assert _verify(OVERVIEW, block).ok
    for header in ("Speaker labels", "Topic: STT", "Usage",
                   "URL: https://developers.deepgram.com/docs/diarization"):
        assert not _verify(header, block).ok, header
    segments = quote_segments(block, overview_label="Page overview (applies to the whole page): ",
                              header_labels=("URL: ", "Topic: "))
    assert segments == [OVERVIEW, LEAD]


def test_quote_cannot_span_a_heading_or_page_boundary():
    block = "[S1] A\nURL: u\nFirst part of the text is here.\n## Next section\nSecond half follows now."
    assert not _verify("First part of the text is here. Second half follows now.", block).ok
    assert _verify("First part of the text is here. ... Second half follows now.", block).ok
    # across pages: the last chunk of page 1 and the first of page 2
    assert not _verify(f"{SECOND} {OTHER_PAGE}").ok


def test_adjacent_chunks_of_one_page_read_as_contiguous_text():
    # Chunks 1 and 2 of the same page are shown one after the other (no heading in between).
    assert _verify(f"{SHORT} {SECOND}").ok


def test_urls_and_markdown_link_targets_ignored_on_both_sides():
    block = "[S1] A\nURL: u\nSee [the labels guide](https://x.example/guide) for every option it has."
    assert _verify("See the labels guide for every option it has.", block).ok
    assert normalize("a https://x.example/b c") == "a c"


def test_split_quote_and_no_retrieved_block():
    assert split_quote("a ... b … c") == ["a", "b", "c"]
    assert not _verify(LEAD, "(No approved docs matched this question.)").ok


# ---------- deflection exemption ----------

@pytest.mark.parametrize(("say", "expected"), [
    ("I can't speak to pricing on this call; your account team can follow up.", True),
    ("I can't commit to dates on the roadmap; I'll have your AE follow up after the call.", True),
    ("Good question. We can't share pricing details here, but your account team can help.", True),
    ("Labels are added to each word.", False),
    ("I can't confirm that labels are added to each word.", False),
    ("We can't share the audio with third parties.", False),
    ("I can't speak to pricing, but labels are free.", False),
    ("", False),
])
def test_is_deflection(say, expected):
    assert is_deflection(say) is expected


# ---------- parsing ----------

def test_parse_quote_line_inline_and_with_inline_ask():
    draft = parse_card(card_text("Yes.", quote=LEAD), quote=True)
    assert draft.quote == LEAD and draft.say == "Yes."
    inline = parse_card(f"QUESTION: q?\nSAY THIS: Yes, it does. QUOTE: {LEAD}\nLINKS:\n"
                        "CONFIDENCE: High — none\nASK: Research", quote=True)
    assert inline.say == "Yes, it does." and inline.quote == LEAD
    with_ask = parse_card(f"QUESTION: q?\nQUOTE: {LEAD} ASK: Research\nSAY THIS: Yes.\n",
                          quote=True)
    assert with_ask.quote == LEAD and with_ask.ask == "Research" and with_ask.say == "Yes."
    multi = parse_card(f"QUESTION: q?\nQUOTE: Speaker labels are added\nto each word.\nSAY THIS: Y",
                       quote=True)
    assert multi.quote == "Speaker labels are added to each word."
    assert parse_card(card_text("Yes.", quote="none"), quote=True).quote == ""
    assert parse_card(card_text("Yes."), quote=True).quote == ""


@pytest.mark.parametrize("text", [
    f"QUESTION: q?\nSAY THIS: Yes, it does.\nQuote: {LEAD}\nLINKS:\nCONFIDENCE: High — none",
    f"QUESTION: q?\nSAY THIS: Yes, it does. QUOTE: {LEAD}\nLINKS:\nCONFIDENCE: High — none",
    f"QUESTION: q?\nQUOTE: {LEAD}\nSAY THIS: Yes.\nASK: Research\n",
    f"QUESTION: q?\nSAY THIS: Yes.\nASK: Research\nquote: {LEAD}\n",
])
def test_parse_without_quote_check_is_as_before_t50(text):
    """Off (the default), `QUOTE:`/`Quote:` is not a heading: the parse equals the pre-T50
    parser's (the QUOTE text stays in the section above it, or is dropped before QUESTION)."""
    import re
    from live_answer_assist.engine import answer

    pre_t50 = re.compile(
        r"^\s*\**\s*(QUESTION|SAY THIS|DETAILS|LINKS|CONFIDENCE|ASK)\s*\**\s*:\s*\**\s*(.*)$",
        re.IGNORECASE,
    )
    assert answer._HEADING_RE.pattern == pre_t50.pattern
    draft = parse_card(text)
    assert parse_card(text, quote=False) == draft
    assert draft.quote == ""
    sections = answer._split_sections(text.strip())
    assert "QUOTE" not in sections and "QUOTE_INLINE" not in sections
    if "SAY THIS: Yes, it does." in text:
        assert LEAD in draft.say  # a Quote line is plain SAY THIS text, as before


# ---------- pipeline, quote check on ----------

def test_quote_found_gives_card_and_critic_sees_quote(checker):
    llm = _llm(card_text("Yes, each word gets a speaker label when labeling is on.", quote=LEAD))
    result = _run(_pipeline(llm, checker))
    assert result.reason == "card" and result.card.kind == "answer"
    writer, critic = llm.calls
    assert WRITER_QUOTE in writer.system[-2]["text"]  # cached instructions block
    assert "cache_control" in writer.system[-2]
    assert CRITIC_QUOTE in critic.system[-2]["text"]
    assert writer.max_tokens == 400 + QUOTE_EXTRA_MAX_TOKENS
    assert f"QUOTE: {LEAD}" in critic.user
    assert "SAY THIS: Yes, each word" in critic.user
    # the critic sees exactly the retrieved block the writer saw
    assert writer.system[-1] == critic.system[-1]
    assert RETRIEVED_HEADER in critic.system[-1]["text"]


def test_quote_never_on_the_card_or_its_json(checker):
    marker = "labeling is enabled on a request"
    result = _run(_pipeline(_llm(card_text("Yes, with labeling on.", quote=LEAD)), checker))
    assert result.card is not None
    assert marker not in result.card.to_json()
    assert "quote" not in json.loads(result.card.to_json())


@pytest.mark.parametrize("quote", [
    "Speaker labels get added to every word once labeling is turned on.",  # paraphrase
    "Labels are always numbered from one in every request we process today.",  # invented
    None,  # missing
    "labels are added",  # too short
])
def test_bad_or_missing_quote_redirects_without_draft(checker, quote):
    say = "Secret draft answer about labels."
    llm = _llm(card_text(say, quote=quote, links=f"- Labels — {DIAR}"))
    result = _run(_pipeline(llm, checker, debug=True))
    assert is_redirect(result.card)
    assert result.card.reason == "quote_not_found"
    assert result.reason.startswith("quote_not_found")
    assert len(llm.calls) == 1  # no critic call
    data = result.card.to_json()
    assert "Secret draft" not in data and DIAR not in data
    assert result.debug.outcome == "no_answer" and result.debug.reason.startswith("quote_not")


def test_link_only_card_is_exempt(checker):
    llm = _llm(card_text("", links=f"- Speaker labels — {DIAR}"))
    result = _run(_pipeline(llm, checker))
    assert result.reason == "card" and result.card.links and not result.card.say
    assert len(llm.calls) == 2


def test_deflection_card_is_exempt(checker):
    say = "I can't speak to pricing on this call; your account team can follow up."
    result = _run(_pipeline(_llm(card_text(say)), checker), "Can we get a discount?")
    assert result.reason == "card" and result.card.say == say


def test_no_card_and_not_covered_unchanged(checker):
    assert _run(_pipeline(FakeLlm(responses=["NO_CARD"]), checker)).card is None
    result = _run(_pipeline(_llm(card_text("The approved docs don't cover this.")), checker))
    assert is_redirect(result.card) and result.card.reason == "not_covered"


def test_guards_run_before_the_quote_check(checker):
    llm = _llm(card_text("Labels are optional.", quote="nope",
                         links="- Evil — https://evil.example.com/x"))
    result = _run(_pipeline(llm, checker))
    assert is_redirect(result.card) and result.card.reason == "checks_failed"


def test_no_retriever_checks_against_knowledge_text(checker):
    llm = _llm(card_text("Labels are optional.", quote=SHORT))
    pipe = CardPipeline(llm, knowledge_text=f"Facts\n{SHORT}", prompts=_prompts(),
                        checker=checker, quote_check=True)
    assert _run(pipe).reason == "card"


def test_quote_check_needs_the_quote_prompts(checker):
    with pytest.raises(PromptError, match="quote_check"):
        CardPipeline(FakeLlm(), prompts=Prompts(writer="W", critic="C"), checker=checker,
                     quote_check=True)


# ---------- debug event, displays, redirect log ----------

def test_debug_event_carries_sanitized_quote(checker):
    quote = LEAD.replace("each", "each\x07")
    result = _run(_pipeline(_llm(card_text("Yes, with labeling.", quote=quote)), checker,
                            debug=True))
    assert result.debug.quote == LEAD  # control char dropped (display-sanitized)
    assert parse_event(result.debug.to_json()) == result.debug


def test_debug_event_quote_is_additive():
    old = DebugEvent(id="x").to_dict()
    del old["quote"]
    assert DebugEvent.from_dict(old).quote == ""
    with pytest.raises(Exception, match="quote"):
        DebugEvent(id="x", quote=None)


def test_terminal_debug_panel_shows_quote_only_when_set():
    event = DebugEvent(id="x", question="Q?", draft_say="d", outcome="card",
                       quote="See https://evil.example.com/x for it")
    text = render_debug(event)
    assert "Quote: See" in text and "https://evil.example.com" not in text
    assert "Quote:" not in render_debug(DebugEvent(id="x", question="Q?", outcome="card"))


def test_web_page_renders_quote_in_debug_panel():
    js = (REPO / "live_answer_assist/display/web/static/app.js").read_text()
    assert 'debugLine("Quote", event.quote)' in js


def test_redirect_log_records_redacted_quote(tmp_path: Path, checker):
    quote = "Mail help@example.com or see https://evil.example.com/x for labels on each word."
    result = _run(_pipeline(_llm(card_text("Labels.", quote=quote)), checker, debug=True))
    assert is_redirect(result.card)
    log = RedirectLog(tmp_path, debug=True,
                      now=lambda: datetime(2026, 11, 24, tzinfo=timezone.utc))
    log.start()
    log.observe(result.card)
    log.observe(result.debug)
    log.close()
    (path,) = tmp_path.glob("*.jsonl")
    record = json.loads(path.read_text())
    assert record["reason"] == "quote_not_found"
    assert "example.com" not in record["quote"] and "@" not in record["quote"]
    assert record["quote"].count("[link]") == 2


# ---------- off: requests exactly as before ----------

def _requests(prompts: Prompts, checker, quote_check: bool) -> list[tuple]:
    llm = _llm(card_text("Yes, with labeling on.", quote="paraphrased, not in the docs"))
    pipe = _pipeline(llm, checker, quote_check=quote_check, prompts=prompts)
    result = _run(pipe)
    asyncio.run(pipe.warm_up())
    return [(c.model, json.dumps(c.system), c.user, c.max_tokens) for c in llm.calls], result


def test_off_requests_are_byte_identical_to_pre_t50(checker):
    loaded = load_prompts(PROMPTS)
    assert loaded.writer_quote and loaded.critic_quote  # repo has the quote files
    before = Prompts(writer=loaded.writer, critic=loaded.critic,
                     writer_faq=loaded.writer_faq, critic_faq=loaded.critic_faq)
    off, result = _requests(loaded, checker, quote_check=False)
    old, _ = _requests(before, checker, quote_check=False)
    assert off == old
    assert result.reason == "card"  # quote is ignored when off
    blob = "".join(s + u for _, s, u, _ in off)
    assert loaded.writer_quote[:60] not in blob and loaded.critic_quote[:60] not in blob
    # Off, a stray QUOTE line is not parsed: it stays QUESTION text, exactly as before T50.
    assert "QUESTION: Can the widget API label speakers? QUOTE: paraphrased" in off[1][2]
    assert "\nQUOTE:" not in off[1][2]  # never rendered as its own line
    assert {max_tokens for *_, max_tokens in off[:2]} == {400}


def test_off_writer_and_critic_text_is_the_original_files():
    loaded = load_prompts(PROMPTS)
    read = lambda name: (PROMPTS / name).read_text(encoding="utf-8").strip()  # noqa: E731
    reader = "# Who reads the card\n" + read("audience_appeng.md")
    assert loaded.writer == "\n\n".join([read("answer_writer.md"), read("live_addendum.md"),
                                         reader])
    assert loaded.critic == "\n\n".join([read("answer_critic.md"),
                                         read("live_critic_addendum.md"), reader])
    assert loaded.writer_quote == read(QUOTE_WRITER_FILE)
    assert loaded.critic_quote == read(QUOTE_CRITIC_FILE)


def test_quote_prompts_are_generic():
    """No scorecard question text in the quote addenda (anti-overfitting)."""
    text = (read := lambda n: (PROMPTS / n).read_text(encoding="utf-8").lower())(
        QUOTE_WRITER_FILE) + read(QUOTE_CRITIC_FILE)
    for path in (REPO / "tests" / "eval").glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                question = str(json.loads(line).get("question", "")).lower().strip()
                assert not question or question not in text


# ---------- cli, profile, scorecard ----------

def test_cli_flag_profile_and_default(monkeypatch):
    parser = cli.build_parser()
    assert parser.parse_args(["--replay", "x.wav"]).quote_check is None
    assert parser.parse_args(["--replay", "x.wav", "--quote-check"]).quote_check is True
    assert parser.parse_args(["--replay", "x.wav", "--no-quote-check"]).quote_check is False
    profile = load_profile("appeng", REPO / "profiles")
    args = parser.parse_args(["--replay", "x.wav"])
    cli.apply_profile(args, profile, {})
    assert args.quote_check is cli.DEFAULT_QUOTE_CHECK
    on = parser.parse_args(["--replay", "x.wav"])
    cli.apply_profile(on, profile.__class__(**{**profile.__dict__,
                                               "settings": {"quote_check": True}}), {})
    assert on.quote_check is True
    flag = parser.parse_args(["--replay", "x.wav", "--no-quote-check"])
    cli.apply_profile(flag, profile.__class__(**{**profile.__dict__,
                                                 "settings": {"quote_check": True}}), {})
    assert flag.quote_check is False


def test_profile_setting_validated(tmp_path: Path):
    from live_answer_assist.profiles import ProfileError
    folder = tmp_path / "p"
    folder.mkdir()
    (folder / "profile.toml").write_text(
        'description = "d"\naudience_prompt = "a.md"\nsources = "s.csv"\n'
        '[settings]\nquote_check = "yes"\n')
    (folder / "a.md").write_text("a")
    (folder / "s.csv").write_text("x")
    with pytest.raises(ProfileError, match="quote_check"):
        load_profile("p", tmp_path)


def test_build_pipeline_passes_quote_check(checker):
    args = cli.build_parser().parse_args(["--replay", "x.wav", "--quote-check"])
    cli.apply_profile(args, load_profile("appeng", REPO / "profiles"), {})
    args.debug = False
    allowlist = Allowlist(load_sources(REPO / "sources.csv"))
    pipe = cli.build_pipeline(args, FakeLlm(), toc="", prompts=load_prompts(PROMPTS),
                              retriever=FakeRetriever(), allowlist=allowlist)
    assert pipe.quote_check is True
    args.quote_check = False
    pipe = cli.build_pipeline(args, FakeLlm(), toc="", prompts=load_prompts(PROMPTS),
                              retriever=FakeRetriever(), allowlist=allowlist)
    assert pipe.quote_check is False


def test_scorecard_quote_check_option():
    parser = sc.build_parser()
    assert parser.parse_args(["run"]).quote_check is None
    assert parser.parse_args(["run", "--quote-check"]).quote_check is True
    assert parser.parse_args(["run", "--no-quote-check"]).quote_check is False


# ---------- T49 nits: recorder detects the real layout; no block -> unknown hash ----------

def test_recorder_detects_the_real_pipeline_retrieved_block(checker):
    fake = _llm(card_text("Yes, with labeling on.", quote=LEAD))
    recorder = sc.RetrievalRecorder(fake)
    for quote_check in (False, True):
        recorder.blocks.clear()
        _run(_pipeline(recorder, checker, quote_check=quote_check,
                       prompts=load_prompts(PROMPTS)))
        assert len(recorder.blocks) == 1  # writer + critic share it
        assert LEAD in recorder.blocks[0] and RETRIEVED_HEADER in recorder.blocks[0]
        assert sc.retrieved_text(fake.calls[-1].system) == recorder.blocks[0]
        # the cached instruction blocks are not mistaken for it
        assert all(RETRIEVED_HEADER not in b["text"] for b in fake.calls[-1].system[:-1])


def test_run_without_retrieved_block_has_unknown_retrieval_hash(
        tmp_path: Path, frozen: Path, monkeypatch):  # noqa: F811
    for name in ("WRITER_MODEL", "CRITIC_MODEL", "WRITER_EFFORT", "CRITIC_EFFORT",
                 "MIN_CRITIC_SCORE", "JUDGE_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-SECRET-1")
    fake = FakeLlm(handler=lambda call: "{}" if "Card" in call.user else "NO_CARD")
    monkeypatch.setattr(sc, "AnthropicLlm", lambda key: fake)
    index = DocsIndex([Chunk(url=DIAR, title="Labels", text=LEAD, topic="STT")])

    async def fake_index(args, sources, status):
        return index

    class Boom:
        def search(self, *args: Any, **kwargs: Any):
            raise RuntimeError("retrieval failed")

    original = sc.Harness.retriever
    monkeypatch.setattr(sc.Harness, "retriever",
                        lambda self: (original(self)[0], Boom()))
    monkeypatch.setattr(cli, "load_index", fake_index)
    out_dir = tmp_path / "out"
    code = sc.main(["run", "--eval-dir", str(frozen), "--committed-dir",
                    str(_committed(tmp_path, "outside.jsonl")), "--sets", "outside",
                    "--runs", "1", "--concurrency", "1", "--out-dir", str(out_dir),
                    "--cache-dir", str(tmp_path / "nocache"), "--no-warmup",
                    "--quote-check"])
    assert code == sc.EXIT_OK
    (report_path,) = out_dir.glob("*.json")
    report = json.loads(report_path.read_text())
    assert report["meta"]["quote_check"] is True
    out = io.StringIO()
    sc.print_report(report, out=out)
    assert "quote check on" in out.getvalue()
    assert report["results"]
    for row in report["results"]:
        assert row["transcript_hash"] and row["retrieval_hash"] == ""


# ---------- retry 1: segments across chunk gaps, acronym hand-offs, token budget ----------

GAP_URL = "https://developers.deepgram.com/docs/diarization"
GAP_0 = "The labeling feature tags every word in the transcript with a speaker number."
GAP_1 = "Speaker numbers start at zero and follow the order in which voices first appear."
GAP_2 = "Results include a confidence score for each speaker label on every single word."


def _gap_chunks(*seqs: int) -> list[Chunk]:
    texts = {0: GAP_0, 1: GAP_1, 2: GAP_2}
    return [Chunk(url=GAP_URL, title="Speaker labels", text=texts[seq], seq=seq) for seq in seqs]


def _verify_quotable(quote: str, chunks: Sequence[Chunk]):
    from live_answer_assist.engine.answer import format_retrieved_quotable
    return _verify(quote, format_retrieved_quotable(chunks, 3500)[2])


def test_quote_cannot_stitch_headless_chunks_across_a_gap():
    """Page-lead pieces (no heading) seq 0 and 2 without seq 1: a quote spanning the gap is
    rejected; each piece alone and an ellipsis-joined pair still pass."""
    stitched = "speaker number. Results include a confidence score for each"  # 9 words, seam
    assert not _verify_quotable(stitched, _gap_chunks(0, 2)).ok
    assert not _verify_quotable(f"{GAP_0} {GAP_2}", _gap_chunks(0, 2)).ok
    assert _verify_quotable(GAP_2, _gap_chunks(0, 2)).ok
    assert _verify_quotable(f"{GAP_0} ... {GAP_2}", _gap_chunks(0, 2)).ok
    # The block the writer sees is unchanged (no marker sent to the model).
    from live_answer_assist.engine.answer import format_retrieved, format_retrieved_quotable
    from live_answer_assist.engine.quote import SEGMENT_BREAK
    text, urls, quotable = format_retrieved_quotable(_gap_chunks(0, 2), 3500)
    assert (text, urls) == format_retrieved(_gap_chunks(0, 2), 3500)
    assert SEGMENT_BREAK not in text and SEGMENT_BREAK in quotable


def test_quote_spanning_adjacent_headless_chunks_is_accepted():
    assert _verify_quotable("speaker number. Speaker numbers start at zero and follow",
                            _gap_chunks(0, 1)).ok
    assert _verify_quotable(f"{GAP_0} {GAP_1} {GAP_2}", _gap_chunks(0, 1, 2)).ok
    assert not _verify_quotable(f"{GAP_1} {GAP_2}", _gap_chunks(1)).ok  # GAP_2 not there


def test_extra_source_chunks_with_gap_are_separate_segments():
    url = "extra:https://developers.deepgram.com/docs/labels-extra"
    chunks = [Chunk(url=url, title="Extra", text=GAP_0, seq=0),
              Chunk(url=url, title="Extra", text=GAP_2, seq=3)]
    assert not _verify_quotable("speaker number. Results include a confidence score for",
                                chunks).ok
    assert _verify_quotable(GAP_0, chunks).ok


def test_pipeline_rejects_quote_stitched_across_a_chunk_gap(checker):
    quote = "speaker number. Results include a confidence score for each"
    llm = _llm(card_text("Each word gets a speaker number and a confidence score.", quote=quote))
    result = _run(_pipeline(llm, checker, retriever=FakeRetriever(_gap_chunks(0, 2))))
    assert is_redirect(result.card) and result.card.reason == "quote_not_found"
    ok = _llm(card_text("Speaker numbers start at zero.", quote=f"{GAP_0} {GAP_1}"))
    assert _run(_pipeline(ok, checker, retriever=FakeRetriever(_gap_chunks(0, 1)))).reason \
        == "card"


@pytest.mark.parametrize("say", [
    "Your account team can get you a BAA.",
    "I can't speak to pricing. Your account team can get you a BAA.",
    "I can't speak to pricing; your account team can sign a DPA with you.",
])
def test_acronym_offer_in_a_handoff_is_not_a_deflection(say):
    assert is_deflection(say) is False


def test_acronym_offer_without_quote_redirects(checker):
    say = "I can't speak to pricing. Your account team can get you a BAA."
    result = _run(_pipeline(_llm(card_text(say)), checker), "Can we sign a BAA?")
    assert is_redirect(result.card) and result.card.reason == "quote_not_found"


# A long docs sentence: QUOTE_PART_MAX_WORDS words of ordinary technical English.
_LONG_WORDS = ("speaker labels are attached to every recognized word in the response when the "
               "request enables the feature and they stay stable across interim and final "
               "results so that applications can group words by voice while audio keeps "
               "streaming over the same connection").split()


def _long_sentence(tag: str, words: int) -> str:
    body = (_LONG_WORDS * 3)[: words - 1]
    return f"{tag.capitalize()} " + " ".join(body) + "."


def _max_reply(parts: Sequence[str]) -> str:
    links = "\n".join(f"- {title} — {url}" for title, url in [
        ("Speaker diarization", DIAR),
        ("Supported audio formats", "https://developers.deepgram.com/docs/supported-audio-formats"),
        ("Deployment options", "https://developers.deepgram.com/docs/deployment-options"),
    ])
    return "\n".join([
        "QUESTION: Can the streaming API label which speaker said each word, and does that "
        "work the same way for interim results and final results on one connection?",
        "QUOTE: " + " ... ".join(parts),
        "SAY THIS: Yes, every word in the transcript gets a speaker number when labeling is "
        "on, and the labels stay stable from interim to final results. Numbers start at zero "
        "in the order voices first appear on the connection.",
        "LINKS:", links,
        "CONFIDENCE: High — check whether they need per-channel labels instead",
        "ASK: Product / Engineering",
    ])


def test_quote_token_budget_is_derived_and_a_max_reply_fits(checker):
    from live_answer_assist.engine import answer
    from live_answer_assist.engine.quote import MAX_PARTS
    assert answer.QUOTE_EXTRA_MAX_TOKENS == answer.QUOTE_LABEL_TOKENS + MAX_PARTS * (
        answer.QUOTE_PART_MAX_WORDS * answer.QUOTE_TOKENS_PER_WORD
        + answer.QUOTE_SEPARATOR_TOKENS)
    parts = [_long_sentence(tag, answer.QUOTE_PART_MAX_WORDS)
             for tag in ("first", "second", "third")[:MAX_PARTS]]
    reply = _max_reply(parts)
    pipe = _pipeline(_llm(reply), checker,
                     retriever=FakeRetriever([Chunk(url=DIAR, title="Speaker labels", text=p,
                                                    heading=f"H{i}", seq=i)
                                              for i, p in enumerate(parts)]))
    # Conservative estimate (3 chars per token; English averages ~4): the whole max-size reply
    # (QUESTION, 3-part QUOTE, 2-sentence SAY, 3 links, CONFIDENCE, ASK) fits the limit.
    estimate = lambda text: -(-len(text) // 3)  # noqa: E731
    quote_line = next(line for line in reply.splitlines() if line.startswith("QUOTE: "))
    assert len(quote_line.split()) - 1 == MAX_PARTS * (answer.QUOTE_PART_MAX_WORDS + 1) - 1
    assert estimate(reply) <= pipe.writer_max_tokens
    assert estimate(reply.replace(quote_line + "\n", "")) <= 400  # the card without the quote
    result = _run(pipe)
    assert result.reason == "card" and len(result.card.links) == 3
    assert result.debug is None or result.debug.quote


def test_truncated_quote_check_reply_shows_nothing(checker):
    from live_answer_assist.engine.llm import LlmResult
    parts = [_long_sentence("first", 60)]
    reply = _max_reply(parts)
    cut = reply[: reply.index("SAY THIS:") + 30]
    llm = FakeLlm(responses=[LlmResult(text=cut, stop_reason="max_tokens")])
    result = _run(_pipeline(llm, checker, debug=True))
    assert result.reason == "writer_truncated"
    assert result.card is None  # nothing, as for any writer_truncated reply
    assert len(llm.calls) == 1  # no critic call
    assert llm.calls[0].max_tokens == 400 + QUOTE_EXTRA_MAX_TOKENS
