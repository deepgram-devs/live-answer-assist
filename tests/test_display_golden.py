"""Golden-output tests for render_card (color=False, width=80).

Regenerate intentionally with: UPDATE_GOLDEN=1 python -m pytest tests/test_display_golden.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from live_answer_assist.display.terminal import render_card
from live_answer_assist.events import CardEvent, Link

GOLDEN = Path(__file__).parent / "golden" / "display"

CARDS = {
    "full_card": CardEvent(
        id="c1",
        question="How do I tell speakers apart on a call?",
        say="Use multichannel when each speaker has their own channel; otherwise turn on diarization.",
        links=[
            Link("Speaker Diarization", "https://developers.deepgram.com/docs/diarization"),
            Link("Multichannel vs Diarization",
                 "https://developers.deepgram.com/docs/multichannel-vs-diarization"),
        ],
        confidence=0.9,
        latency_ms=1800,
        utterance="how do we tell who is speaking",
    ),
    "link_only_card": CardEvent(
        id="c2",
        question="Can you send me the diarization docs?",
        links=[Link("Speaker Diarization", "https://developers.deepgram.com/docs/diarization")],
        confidence=0.95,
        latency_ms=1200,
    ),
    "long_text_card": CardEvent(
        id="c3",
        question=("We have a contact center with thousands of concurrent calls recorded in stereo "
                  "and we want to separate agent and customer reliably, what do you recommend?"),
        say=("Because agent and customer are already on separate stereo channels, send the audio "
             "with multichannel enabled so each channel is transcribed independently, which is "
             "more reliable than diarization for this layout. Diarization is the fallback for "
             "mono recordings where several people share one channel."),
        links=[
            Link("Multichannel vs Diarization",
                 "https://developers.deepgram.com/docs/multichannel-vs-diarization"),
            Link("Speaker Diarization", "https://developers.deepgram.com/docs/diarization"),
            Link("Speaker Diarization again", "https://developers.deepgram.com/docs/diarization"),
        ],
        confidence=0.72,
        latency_ms=2950,
    ),
    "no_answer_card": CardEvent(
        id="c4",
        question="Why does Nova-3 sometimes drop filler words in Japanese transcripts?",
        kind="no_answer",
        ask="Research",
        latency_ms=1400,
        utterance="why does nova three drop the filler words in japanese",
    ),
}


@pytest.mark.parametrize("name", sorted(CARDS))
def test_render_matches_golden(name: str) -> None:
    out = render_card(CARDS[name], color=False, width=80)
    path = GOLDEN / f"{name}.txt"
    if os.environ.get("UPDATE_GOLDEN"):
        path.write_text(out + "\n", encoding="utf-8")
    assert out + "\n" == path.read_text(encoding="utf-8")
