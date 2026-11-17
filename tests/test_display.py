"""Tests for the terminal card display."""

from __future__ import annotations

import asyncio
import io

import pytest

from dg_link_helper.display.terminal import TerminalDisplay, render_card
from dg_link_helper.events import CardEvent, Link

LONG_URL = "https://developers.deepgram.com/docs/" + "very-long-path-segment-" * 6 + "end"


def make_card(**overrides) -> CardEvent:
    """A full card with question, say, 3 links, confidence and latency."""
    data = dict(
        id="c1",
        question="Does Deepgram support speaker diarization?",
        say="Yes, set diarize=true and each word gets a speaker label.",
        links=[
            Link("Diarization", "https://developers.deepgram.com/docs/diarization"),
            Link("Streaming", "https://developers.deepgram.com/docs/live-streaming-audio"),
            Link("Models", "https://developers.deepgram.com/docs/models-languages-overview"),
        ],
        confidence=0.9,
        latency_ms=1800,
        utterance="does it do diarization",
    )
    data.update(overrides)
    return CardEvent(**data)


def test_full_card_render() -> None:
    out = render_card(make_card())
    lines = out.splitlines()
    assert lines[0] == "─" * 80
    assert "Q: Does Deepgram support speaker diarization?" in lines
    assert "ANSWER: Yes, set diarize=true and each word gets a speaker label." in lines
    link_lines = [ln for ln in lines if ln.startswith("• ")]
    assert link_lines == [
        "• Diarization — https://developers.deepgram.com/docs/diarization",
        "• Streaming — https://developers.deepgram.com/docs/live-streaming-audio",
        "• Models — https://developers.deepgram.com/docs/models-languages-overview",
    ]
    assert lines[-1] == "confidence 0.9 · 1.8s"


def test_link_only_card_has_no_say_line() -> None:
    out = render_card(make_card(say=""))
    assert "ANSWER" not in out and "SAY THIS" not in out
    assert "• Diarization — https://developers.deepgram.com/docs/diarization" in out


def test_long_text_wraps_and_urls_stay_intact() -> None:
    long_say = " ".join(["Deepgram streams transcripts with low latency."] * 6)
    card = make_card(say=long_say, question="Where is the doc " + LONG_URL + " for that?",
                     links=[Link("Long doc", LONG_URL)])
    out = render_card(card, width=40)
    lines = out.splitlines()
    say_start = next(i for i, ln in enumerate(lines) if ln.startswith("ANSWER: "))
    assert lines[say_start + 1].startswith(" " * len("ANSWER: "))
    for ln in lines:
        if LONG_URL not in ln:
            assert len(ln) <= 40
    assert f"• Long doc — {LONG_URL}" in lines
    assert any(LONG_URL in ln and ln.startswith(("Q: ", "   ")) for ln in lines)
    rejoined = " ".join(ln.strip() for ln in lines[say_start:] if not ln.startswith("•"))
    assert long_say in rejoined


def test_no_color_has_no_escape_codes() -> None:
    assert "\x1b" not in render_card(make_card(), color=False)


def test_color_has_ansi_codes() -> None:
    out = render_card(make_card(), color=True)
    assert "\x1b[1mANSWER:" in out
    assert "\x1b[36mhttps://developers.deepgram.com/docs/diarization\x1b[0m" in out


def test_show_writes_card_and_blank_line() -> None:
    stream = io.StringIO()
    TerminalDisplay(stream=stream, width=80).show(make_card())
    text = stream.getvalue()
    assert text == render_card(make_card()) + "\n\n"


def test_run_shows_every_card() -> None:
    stream = io.StringIO()
    display = TerminalDisplay(stream=stream)

    async def cards():
        yield make_card(id="a", question="First question?")
        yield make_card(id="b", question="Second question?")

    asyncio.run(display.run(cards()))
    text = stream.getvalue()
    assert "Q: First question?" in text
    assert "Q: Second question?" in text
    assert text.count("confidence 0.9") == 2


def test_status_is_one_line() -> None:
    stream = io.StringIO()
    TerminalDisplay(stream=stream).status("listening…")
    assert stream.getvalue() == "listening…\n"


def test_auto_color_off_for_non_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    stream = io.StringIO()
    display = TerminalDisplay(stream=stream)
    assert display.color is False
    display.show(make_card())
    assert "\x1b" not in stream.getvalue()


class FakeTty(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_auto_color_on_for_tty_unless_no_color(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    assert TerminalDisplay(stream=FakeTty()).color is True
    monkeypatch.setenv("NO_COLOR", "1")
    assert TerminalDisplay(stream=FakeTty()).color is False


def test_control_and_escape_chars_are_stripped() -> None:
    card = make_card(
        question="Q\x1b[31mred\x1b[0m\x07 ok\x9b2J?",
        say="Line one\nline\ttwo\x00\x7f.",
        links=[Link("Dia\x1b]0;pwned\x07rization", "https://developers.deepgram.com/docs/diarization")],
    )
    out = render_card(card, color=False, width=80)
    for ch in ("\x1b", "\x07", "\x00", "\x7f", "\x9b"):
        assert ch not in out
    assert "Q: Q[31mred[0m ok2J?" in out
    assert "ANSWER: Line one line two." in out
    assert "• Dia]0;pwnedrization — https://developers.deepgram.com/docs/diarization" in out


def test_status_strips_control_chars() -> None:
    buf = io.StringIO()
    TerminalDisplay(stream=buf, color=False).status("hi\x1b[2Jthere\nnext")
    assert buf.getvalue() == "hi[2Jthere next\n"


def test_render_caps_links_at_three() -> None:
    card = make_card()
    card.links.append(Link("Fourth", "https://developers.deepgram.com/docs/keyterm"))
    out = render_card(card, color=False, width=80)
    assert out.count("• ") == 3
    assert "Fourth" not in out


# ---------- no_answer redirect cards ----------

def _no_answer(**overrides) -> CardEvent:
    data = dict(id="n1", question="Why is Japanese accuracy lower?", kind="no_answer",
                ask="Research", latency_ms=1400, utterance="why is japanese worse")
    data.update(overrides)
    return CardEvent(**data)


def test_no_answer_render_shows_question_and_team_only() -> None:
    lines = render_card(_no_answer()).splitlines()
    assert lines[1:] == [
        "Q: Why is Japanese accuracy lower?",
        "No approved answer — ask: Research",
        "1.4s",
    ]
    assert "ANSWER" not in "\n".join(lines) and "confidence" not in "\n".join(lines)


def test_no_answer_label_is_yellow_when_colored() -> None:
    out = render_card(_no_answer(), color=True)
    assert "\x1b[33mNo approved answer — ask:\x1b[0m Research" in out


def test_no_answer_text_is_sanitized() -> None:
    out = render_card(_no_answer(question="Q\x1b[31m?\nnext", ask="Sup\x1b]8;;x\x07port"))
    assert "\x1b" not in out and "\x07" not in out
    assert "Q: Q[31m? next" in out
