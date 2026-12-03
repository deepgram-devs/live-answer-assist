"""Odd/interleaved Deepgram message orders for the TranscriptAssembler."""

from live_answer_assist.engine.stt import STEREO_SPEAKERS, TranscriptAssembler
from tests.test_stt import results, utterance_end


def feed(messages):
    asm = TranscriptAssembler(STEREO_SPEAKERS)
    out = []
    for m in messages:
        out.extend(asm.handle(m))
    out.extend(asm.flush())
    return [e for e in out if e.utterance_end]


def test_ch1_utterance_end_between_ch0_finals():
    ends = feed([
        results("So how", channel=0, start=0, is_final=True),
        results("Does it diarize?", channel=1, start=0.5, is_final=True),
        utterance_end(channel=1),
        results("does that work.", channel=0, start=1, is_final=True, speech_final=True),
    ])
    assert [(e.speaker, e.text) for e in ends] == [
        ("customer", "Does it diarize?"),
        ("rep", "So how does that work."),
    ]


def test_speech_final_on_both_channels_back_to_back():
    ends = feed([
        results("Hi there.", channel=0, is_final=True, speech_final=True),
        results("What languages?", channel=1, is_final=True, speech_final=True),
        utterance_end(channel=0),
        utterance_end(channel=1),
    ])
    assert [(e.speaker, e.text) for e in ends] == [
        ("rep", "Hi there."),
        ("customer", "What languages?"),
    ]


def test_final_after_speech_final_starts_new_utterance():
    ends = feed([
        results("Thanks.", channel=1, start=0, duration=1, is_final=True, speech_final=True),
        results("Also, do you", channel=1, start=2, duration=1, is_final=True),
        results("support Spanish?", channel=1, start=3, duration=1, is_final=True),
        utterance_end(channel=1),
        utterance_end(channel=1),
    ])
    assert [(e.text, e.start, e.end) for e in ends] == [
        ("Thanks.", 0, 1),
        ("Also, do you support Spanish?", 2, 4),
    ]


def test_empty_speech_final_closes_pending_and_interims_not_accumulated():
    ends = feed([
        results("Can I", channel=1, is_final=False),
        results("Can I get the docs?", channel=1, start=0, is_final=True),
        results("", channel=1, start=1, is_final=True, speech_final=True),
        utterance_end(channel=1),
    ])
    assert [e.text for e in ends] == ["Can I get the docs?"]
    assert all(e.is_final and e.speaker == "customer" for e in ends)
