"""T61: the confidence label. Cards carry the writer's level word and double-check note
(`confidence_level`, `confidence_note`, additive) and displays show "Medium · check PCI scope"
instead of the number. Mocked LLM, no network."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import pytest

from live_answer_assist.display.terminal import confidence_label, render_card, render_debug
from live_answer_assist.display.web.server import EventServer, WebDisplay
from live_answer_assist.engine.answer import (
    CONFIDENCE_NOTE_MAX_CHARS,
    card_note,
    confidence_level,
    parse_card,
)
from live_answer_assist.events import (
    CardEvent,
    DebugEvent,
    EventError,
    Link,
    confidence_level_for,
    parse_event,
)
from tests.fakes import critic_json
from tests.test_no_answer import DIAR, _llm, _pipeline, _run, checker  # noqa: F401

REPO = Path(__file__).resolve().parent.parent
APP_JS = REPO / "live_answer_assist" / "display" / "web" / "static" / "app.js"


def _writer(confidence: str, say: str = "Set diarize=true to label speakers.") -> str:
    return (f"QUESTION: Does Nova-3 support diarization?\nSAY THIS: {say}\n"
            f"LINKS:\n- Speaker Diarization — {DIAR}\nCONFIDENCE: {confidence}\n"
            "ASK: Research")


def _card(**kw: Any) -> CardEvent:
    base = dict(id="c1", question="Does Nova-3 support diarization?", say="Yes.",
                links=[Link("Speaker Diarization", DIAR)], confidence=0.6, latency_ms=1800.0)
    return CardEvent(**{**base, **kw})


# ---------- parsing and the note ----------

@pytest.mark.parametrize("line, level, note", [
    ("High — none", "high", ""),
    ("Medium — check PCI scope", "medium", "check PCI scope"),
    ("Low - confirm the region", "low", "confirm the region"),
    ("**Medium** — n/a", "medium", ""),
    ("Unsure — something", "low", "something"),
])
def test_parse_level_and_note(line: str, level: str, note: str) -> None:
    draft = parse_card(_writer(line))
    assert confidence_level(draft.confidence) == level
    assert card_note(draft.confidence_note) == note


def test_card_note_is_display_sanitized() -> None:
    assert card_note("check\x1b[31m the‮ docs") == "check[31m the docs"
    assert card_note("see https://evil.example.com/x first") == "see [link] first"
    assert card_note("None.") == ""
    long = card_note("check " + "word " * 60)
    assert len(long) == CONFIDENCE_NOTE_MAX_CHARS and long.endswith("…")


def test_card_note_that_promises_pricing_is_dropped() -> None:
    assert card_note("we can give you a 20% discount") == ""
    assert card_note("pricing goes through the account team") != ""


def test_pipeline_card_and_debug_carry_level_and_note(checker) -> None:  # noqa: F811
    llm = _llm(_writer("Medium — check PCI scope"), critic_json())
    result = _run(_pipeline(llm, checker, debug=True))
    card = result.card
    assert card.kind == "answer" and card.confidence == 0.6
    assert (card.confidence_level, card.confidence_note) == ("medium", "check PCI scope")
    assert (result.debug.confidence_level, result.debug.confidence_note) == (
        "medium", "check PCI scope")


def test_no_answer_card_has_no_confidence_but_debug_keeps_the_note(checker) -> None:  # noqa: F811
    llm = _llm(_writer("Low — check with the team"), critic_json(score=5, passes=False))
    result = _run(_pipeline(llm, checker, debug=True))
    assert result.card.kind == "no_answer"
    assert (result.card.confidence_level, result.card.confidence_note) == ("", "")
    assert result.debug.confidence_note == "check with the team"


def test_cached_card_keeps_note_and_old_entries_get_a_level(checker) -> None:  # noqa: F811
    class DictCache:
        def __init__(self) -> None:
            self.entries: dict[str, Any] = {}

        def get(self, scope: str, key: str):
            return self.entries.get(key)

        def put(self, scope: str, key: str, card: Any) -> None:
            self.entries[key] = dict(card)

    cache = DictCache()
    utterance = "Does Nova-3 support diarization?"
    first = _run(_pipeline(_llm(_writer("Medium — check PCI scope")), checker,
                           answer_cache=cache), utterance)
    [stored] = cache.entries.values()
    assert stored["confidence_level"] == "medium"
    assert stored["confidence_note"] == "check PCI scope"
    hit = _run(_pipeline(_llm("unused"), checker, answer_cache=cache), utterance)
    assert hit.card.cached and hit.card.confidence_note == "check PCI scope"
    assert first.card.confidence_level == "medium"
    # an entry stored before T61 has no level or note: the word comes from the number
    for entry in cache.entries.values():
        del entry["confidence_level"], entry["confidence_note"]
    old = _run(_pipeline(_llm("unused"), checker, answer_cache=cache), utterance)
    assert old.card.cached and old.card.confidence_level == "medium"
    assert old.card.confidence_note == ""


# ---------- events ----------

def test_old_card_json_gets_defaults_and_derived_word() -> None:
    old = {"type": "card", "v": 1, "id": "x", "question": "q", "say": "s",
           "links": [{"title": "T", "url": DIAR}], "confidence": 0.6, "latency_ms": 10.0,
           "utterance": "u"}
    card = CardEvent.from_json(json.dumps(old))
    assert (card.confidence_level, card.confidence_note) == ("", "")
    assert card.level() == "medium"
    assert json.loads(card.to_json()).keys() == {*old, "kind", "ask", "reason"}


def test_old_debug_json_gets_defaults() -> None:
    debug = DebugEvent.from_json(json.dumps({"type": "debug", "v": 1, "id": "x"}))
    assert (debug.confidence_level, debug.confidence_note) == ("", "")
    assert "confidence_level" not in debug.to_dict()


def test_new_fields_round_trip() -> None:
    card = _card(confidence_level="medium", confidence_note="check PCI scope")
    debug = DebugEvent(id="c1", outcome="card", confidence_level="low",
                       confidence_note="check region")
    for event in (card, debug):
        assert parse_event(event.to_json()) == event
    assert json.loads(card.to_json())["confidence_note"] == "check PCI scope"


def test_invalid_confidence_fields_are_rejected() -> None:
    with pytest.raises(EventError, match="confidence_note"):
        _card(confidence_level="low", confidence_note=3)
    with pytest.raises(EventError, match="no confidence"):
        CardEvent(id="n", question="q", kind="no_answer", confidence_note="draft text")


@pytest.mark.parametrize("level", ["very high", "High", 3, None])
def test_unknown_confidence_level_falls_back_to_the_number(level: Any) -> None:
    card = CardEvent.from_dict({"type": "card", "v": 1, "id": "c", "question": "q",
                                "say": "s", "confidence": 0.9, "confidence_level": level})
    assert card.confidence_level == "" and card.level() == "high"
    assert DebugEvent(id="d", confidence_level=level).confidence_level == ""


def test_parsed_word_is_used_not_float_equality() -> None:
    draft = parse_card(_writer("Medium — check"))
    assert draft.confidence_word == "medium" and draft.confidence == 0.6
    assert confidence_level(0.61) == "medium" and confidence_level(0.95) == "high"


@pytest.mark.parametrize("value, word", [
    (0.9, "high"), (0.75, "high"), (0.74, "medium"), (0.6, "medium"), (0.45, "medium"),
    (0.3, "low"), (0.0, "low"),
])
def test_confidence_level_for(value: float, word: str) -> None:
    assert confidence_level_for(value) == word


# ---------- terminal ----------

def test_terminal_footer_shows_word_and_note() -> None:
    card = _card(confidence_level="medium", confidence_note="check PCI scope")
    assert render_card(card).splitlines()[-1] == "Medium · check PCI scope · 1.8s"
    plain = _card(confidence=0.9, confidence_level="high")
    assert render_card(plain).splitlines()[-1] == "High · 1.8s"
    old = _card(confidence=0.3)  # an older event without a level
    assert render_card(old).splitlines()[-1] == "Low · 1.8s"
    assert "0.6" not in render_card(card) and "confidence" not in render_card(card)


def test_terminal_note_is_sanitized_and_never_clickable() -> None:
    card = _card(confidence_level="low",
                 confidence_note="see https://evil.example.com/x\x1b[2J\nnow")
    footer = render_card(card).splitlines()[-1]
    assert "\x1b" not in footer and "https://evil" not in footer
    assert "hxxps://evil[.]example[.]com/x" in footer
    assert confidence_label("", "note") == ""


def test_terminal_no_answer_shows_no_confidence() -> None:
    card = CardEvent(id="n", question="Why?", kind="no_answer", ask="Research",
                     confidence=0.9, latency_ms=1400.0)
    text = render_card(card)
    assert not re.search(r"High|Medium|Low", text)


def test_terminal_debug_block_shows_draft_confidence() -> None:
    debug = DebugEvent(id="d", question="q", outcome="no_answer", ask="Research",
                       confidence_level="low", confidence_note="check with the team")
    assert "Confidence: Low · check with the team" in render_debug(debug).splitlines()
    assert "Confidence:" not in render_debug(DebugEvent(id="d", outcome="no_card"))


# ---------- web page contract ----------

def test_web_push_carries_confidence_fields() -> None:
    server = EventServer()
    display = WebDisplay(server)
    display.show(_card(confidence_level="medium", confidence_note="check PCI scope"))
    display.show(CardEvent(id="n", question="Why?", kind="no_answer", ask="Research"))
    messages = [json.loads(m) for m in server._replay()]
    assert messages[0]["confidence_level"] == "medium"
    assert messages[0]["confidence_note"] == "check PCI scope"
    assert "confidence_level" not in messages[1] and "confidence_note" not in messages[1]


def test_page_js_renders_word_and_note_not_the_number() -> None:
    js = APP_JS.read_text(encoding="utf-8")
    assert '"confidence " + Number(card.confidence)' not in js
    assert 'defangText(confidenceLabel(confidenceLevel(card), card.confidence_note))' in js
    assert 'word + " · " + text' in js
    # the fallback for older events mirrors events.confidence_level_for
    assert 'value >= 0.75 ? "high" : (value >= 0.45 ? "medium" : "low")' in js
    # no_answer cards: the confidence span is only built in the answer branch
    answer_branch = js.split('if (card.kind === "no_answer") {', 1)[1].split("} else {", 1)
    assert "confidenceLabel" not in answer_branch[0]
    assert "confidenceLabel" in answer_branch[1].split("meta.append(el(\"span\", null, "
                                                       "seconds(card.latency_ms)))", 1)[0]
    # the debug panel shows the draft's confidence (debugLine defangs it)
    assert 'debugLine("Confidence",' in js
