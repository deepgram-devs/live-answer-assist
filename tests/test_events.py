"""Tests for the shared event interfaces: JSON round-trip, validation, dispatch."""

import json

import pytest

from live_answer_assist.events import (
    CardEvent,
    EventError,
    Link,
    TranscriptEvent,
    parse_event,
)


def _transcript() -> TranscriptEvent:
    return TranscriptEvent(
        speaker="customer",
        text="Do you support diarization?",
        is_final=True,
        utterance_end=True,
        start=1.5,
        end=3.25,
    )


DIARIZATION_URL = "https://developers.deepgram.com/docs/diarization"


def _card(links: list | None = None) -> CardEvent:
    return CardEvent(
        id="card-1",
        question="Do you support diarization?",
        say="Yes, diarization is available on streaming and pre-recorded audio.",
        links=links if links is not None else [Link("Diarization", DIARIZATION_URL)],
        confidence=0.9,
        latency_ms=1840,
        utterance="Do you support diarization?",
    )


def test_transcript_round_trip() -> None:
    event = _transcript()
    data = json.loads(event.to_json())
    assert data == {
        "speaker": "customer",
        "text": "Do you support diarization?",
        "is_final": True,
        "utterance_end": True,
        "start": 1.5,
        "end": 3.25,
        "type": "transcript",
        "v": 1,
    }
    assert TranscriptEvent.from_json(event.to_json()) == event


def test_card_round_trip() -> None:
    event = _card()
    data = json.loads(event.to_json())
    assert data["type"] == "card"
    assert data["v"] == 1
    assert data["links"] == [
        {"title": "Diarization", "url": "https://developers.deepgram.com/docs/diarization"}
    ]
    assert CardEvent.from_json(event.to_json()) == event


def test_card_link_only_and_dict_links() -> None:
    event = CardEvent(
        id="c2",
        question="Can you send the docs?",
        links=[{"title": "Docs", "url": "https://developers.deepgram.com/"}],
    )
    assert event.say == ""
    assert event.links == [Link("Docs", "https://developers.deepgram.com/")]
    assert CardEvent.from_json(event.to_json()) == event


def test_bad_speaker_rejected() -> None:
    with pytest.raises(EventError):
        TranscriptEvent(speaker="agent", text="hi")


def test_too_many_links_rejected() -> None:
    links = [Link(f"t{i}", f"https://example.com/{i}") for i in range(4)]
    with pytest.raises(EventError):
        _card(links)


@pytest.mark.parametrize("bad", [{"title": "x"}, {"url": "https://x"}, {"title": "", "url": "u"}, "u"])
def test_bad_link_rejected(bad: object) -> None:
    with pytest.raises(EventError):
        _card([bad])


def test_wrong_type_rejected() -> None:
    data = _transcript().to_dict()
    data["type"] = "card"
    with pytest.raises(EventError):
        TranscriptEvent.from_dict(data)
    card = _card().to_dict()
    card["type"] = "transcript"
    with pytest.raises(EventError):
        CardEvent.from_json(json.dumps(card))


@pytest.mark.parametrize("event", [_transcript(), _card()])
def test_unsupported_version_rejected(event) -> None:
    data = event.to_dict()
    data["v"] = 2
    with pytest.raises(EventError):
        type(event).from_json(json.dumps(data))


def test_unknown_keys_ignored() -> None:
    data = _transcript().to_dict()
    data["channel"] = 1
    assert TranscriptEvent.from_json(json.dumps(data)) == _transcript()
    card = _card().to_dict()
    card["sources"] = ["x"]
    assert CardEvent.from_dict(card) == _card()


def test_missing_required_field_rejected() -> None:
    with pytest.raises(EventError):
        TranscriptEvent.from_json(json.dumps({"type": "transcript", "v": 1, "text": "hi"}))


def test_parse_event_dispatch() -> None:
    assert parse_event(_transcript().to_json()) == _transcript()
    assert parse_event(_card().to_json()) == _card()


@pytest.mark.parametrize("raw", ['{"type": "status", "v": 1}', "[1, 2]", "not json", "{}"])
def test_parse_event_rejects_unknown_or_invalid(raw: str) -> None:
    with pytest.raises(EventError):
        parse_event(raw)


@pytest.mark.parametrize("field_name", ["is_final", "utterance_end"])
@pytest.mark.parametrize("bad", ["true", 1, None])
def test_non_bool_flags_rejected(field_name: str, bad: object) -> None:
    with pytest.raises(EventError):
        TranscriptEvent(speaker="customer", text="hi", **{field_name: bad})


def test_exactly_three_links_accepted() -> None:
    links = [Link(f"L{i}", f"https://example.com/{i}") for i in range(3)]
    card = CardEvent.from_json(_card(links).to_json())
    assert len(card.links) == 3


def test_transcript_schema_keys() -> None:
    assert set(_transcript().to_dict()) == {
        "type", "v", "speaker", "text", "is_final", "utterance_end", "start", "end",
    }


def test_card_schema_keys() -> None:
    data = _card().to_dict()
    assert set(data) == {
        "type", "v", "id", "question", "say", "links", "confidence", "latency_ms", "utterance",
        "kind", "ask", "reason",
    }
    assert set(data["links"][0]) == {"title", "url"}


@pytest.mark.parametrize("field_name", ["start", "end"])
@pytest.mark.parametrize("bad", ["abc", None, [1], True])
def test_transcript_bad_float_raises_event_error(field_name: str, bad: object) -> None:
    data = _transcript().to_dict()
    data[field_name] = bad
    with pytest.raises(EventError):
        TranscriptEvent.from_dict(data)


@pytest.mark.parametrize("field_name", ["confidence", "latency_ms"])
@pytest.mark.parametrize("bad", ["abc", None, {"x": 1}, False])
def test_card_bad_float_raises_event_error(field_name: str, bad: object) -> None:
    data = _card().to_dict()
    data[field_name] = bad
    with pytest.raises(EventError):
        CardEvent.from_dict(data)


def test_numeric_strings_and_ints_coerced_to_float() -> None:
    card = _card()
    assert isinstance(card.latency_ms, float) and card.latency_ms == 1840.0
    data = _transcript().to_dict()
    data["start"] = "2"
    assert TranscriptEvent.from_dict(data).start == 2.0


@pytest.mark.parametrize("field_name", ["question", "say", "utterance"])
@pytest.mark.parametrize("bad", [None, 3, ["x"]])
def test_card_text_fields_must_be_str(field_name: str, bad: object) -> None:
    data = _card().to_dict()
    data[field_name] = bad
    with pytest.raises(EventError):
        CardEvent.from_dict(data)
