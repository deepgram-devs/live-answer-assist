"""Sanitize once in the engine: checked text == shown text (no hidden-char joins on display)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from live_answer_assist.display.terminal import render_card
from live_answer_assist.engine.answer import CardPipeline, Prompts, redact_urls
from live_answer_assist.engine.guards import check_card, check_commitments, find_urls
from live_answer_assist.engine.sources import Allowlist, load_sources
from live_answer_assist.engine.text import sanitize_text
from tests.fakes import FakeLlm, LlmCall, critic_json, instructions_text

REPO = Path(__file__).resolve().parent.parent
ALLOWLIST = Allowlist(load_sources(REPO / "sources.csv"))
DIAR = "https://developers.deepgram.com/docs/diarization"
PASS_JSON = critic_json()

# Hidden separators that a display could drop, joining "evil" + ".com".
HIDDEN = ["\x00", "\x1b", "\x7f", "\x85", "͏", "​", "‮", "﻿"]
JOINERS = [f"evil{c}.com" for c in HIDDEN] + ["evil。com", "evil｡com", "evil﹒com"]


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("a\x00b\x1bc\x7fd\x9be", "abcde"),
        ("one\ttwo\nthree\r\nfour\x0bfive\x0csix", "one two three four five six"),
        ("a b c d\x85e", "a b c d e"),
        ("zero​width‮bidi͏cgj﻿", "zerowidthbidicgj"),
        ("evil。com evil｡com evil﹒com", "evil.com evil.com evil.com"),
        ("  lots    of   space  ", "lots of space"),
        ("ｆｕｌｌｗｉｄｔｈ", "fullwidth"),
    ],
)
def test_sanitize_text(raw, clean):
    assert sanitize_text(raw) == clean


@pytest.mark.parametrize("text", ["café", "naïve résumé", "Größe", "日本語のドキュメント", "¿Qué tal?"])
def test_sanitize_keeps_normal_text(text):
    assert sanitize_text(text) == text


def test_sanitize_composes_decomposed_accents():
    assert sanitize_text("café") == "café"


@pytest.mark.parametrize("token", JOINERS)
def test_question_token_with_hidden_char_is_redacted_or_split(token):
    redacted = redact_urls(f"Is {token} legit?")
    assert "evil.com" not in redacted
    if "\x85" not in token:  # NEL is whitespace: it becomes a real, visible space
        assert redacted == "Is [link] legit?"


@pytest.mark.parametrize("token", [t for t in JOINERS if "\x85" not in t])
def test_say_with_hidden_char_url_fails_check_card(token):
    check = check_card(f"See {token} for more.", [], ALLOWLIST)
    assert not check.ok
    assert any("evil.com" in reason for reason in check.reasons)


@pytest.mark.parametrize("hidden", HIDDEN)
def test_hidden_char_inside_promise_is_flagged(hidden):
    clean = "I can give you a discount of 20% if you sign today."
    sneaky = clean.replace("discount", f"dis{hidden}count")
    assert check_commitments(clean)
    if hidden == "\x85":  # becomes a visible space: "dis count" is not a promise on screen
        return
    assert check_commitments(sneaky) == check_commitments(clean)
    assert not check_card(sneaky, [], ALLOWLIST).ok


def _pipeline(writer: str) -> CardPipeline:
    def handler(call: LlmCall) -> str:
        return PASS_JSON if instructions_text(call.system) == "CRITIC" else writer

    return CardPipeline(
        FakeLlm(handler=handler),
        knowledge_text="[S1] Speaker Diarization\nURL: " + DIAR,
        prompts=Prompts(writer="WRITER", critic="CRITIC"),
        checker=lambda say, links: check_card(say, links, ALLOWLIST),
    )


def _assert_render_has_only_approved_hosts(card) -> None:
    rendered = render_card(card, color=False, width=80)
    for url in find_urls(rendered):
        assert ALLOWLIST.is_allowed(url), (url, rendered)


@pytest.mark.parametrize("token", JOINERS)
def test_pipeline_card_never_shows_unapproved_host(token):
    writer = (
        f"QUESTION: Is {token} legit?\n"
        f"SAY THIS: Set diarize=true. Also see {token} now.\n"
        f"LINKS:\n- Speaker Diarization — {DIAR}\nCONFIDENCE: High — none"
    )
    result = asyncio.run(_pipeline(writer).run("[Customer] q", f"Is {token} legit?"))
    if result.card is not None:
        assert "evil.com" not in result.card.question + result.card.say
        _assert_render_has_only_approved_hosts(result.card)
    else:
        assert result.reason.startswith("checks_failed")


@pytest.mark.parametrize("token", JOINERS)
def test_pipeline_redacts_question_and_keeps_card(token):
    writer = (
        f"QUESTION: Is {token} legit?\nSAY THIS: Set diarize=true on the request.\n"
        f"LINKS:\n- Speaker Diarization — {DIAR}\nCONFIDENCE: High — none"
    )
    result = asyncio.run(_pipeline(writer).run("[Customer] q", "q"))
    assert result.reason == "card"
    if "\x85" not in token:
        assert result.card.question == "Is [link] legit?"
    _assert_render_has_only_approved_hosts(result.card)


def test_card_fields_are_sanitized():
    writer = (
        "QUESTION: How\x1b[31m do labels​ work?\n"
        "SAY THIS: Set\x00 diarize=true‮ on the request.\n"
        f"LINKS:\n- Speaker Diarization — {DIAR}\nCONFIDENCE: High — none"
    )
    result = asyncio.run(_pipeline(writer).run("[Customer] q", "q"))
    assert result.reason == "card"
    assert result.card.question == "How[31m do labels work?"
    assert result.card.say == "Set diarize=true on the request."
    assert [link.title for link in result.card.links] == ["Speaker Diarization"]


# Default_Ignorable code points that render as nothing (one per listed range edge).
DEFAULT_IGNORABLE = [
    "ᅟ", "ᅠ", "឴", "឵", "᠋", "᠌", "᠍", "᠏",
    "ㅤ", "︀", "️", "ﾠ", "\U0001bca0", "\U0001bca3", "\U000e0100",
    "\U000e01ef",
]  # fmt: skip


@pytest.mark.parametrize("hidden", DEFAULT_IGNORABLE, ids=lambda c: f"U+{ord(c):04X}")
def test_sanitize_drops_default_ignorable(hidden):
    assert sanitize_text(f"evil{hidden}.com") == "evil.com"
    assert sanitize_text(f"dis{hidden}count") == "discount"


@pytest.mark.parametrize("hidden", DEFAULT_IGNORABLE, ids=lambda c: f"U+{ord(c):04X}")
def test_default_ignorable_url_join_fails_check_card(hidden):
    check = check_card(f"See evil{hidden}.com for more.", [], ALLOWLIST)
    assert not check.ok
    assert any("evil.com" in reason for reason in check.reasons)


@pytest.mark.parametrize("dot", ["⸳", "܁", "܂"], ids=lambda c: f"U+{ord(c):04X}")
def test_sanitize_maps_extra_dot_likes(dot):
    assert sanitize_text(f"evil{dot}com") == "evil.com"
    assert redact_urls(f"Is evil{dot}com legit?") == "Is [link] legit?"
    assert not check_card(f"See evil{dot}com now.", [], ALLOWLIST).ok
