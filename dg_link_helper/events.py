"""Shared event interfaces (TranscriptEvent, CardEvent). The only module all components share.

Stdlib only; must not import anything from the package. Every event round-trips through JSON so
the in-process transport can later be replaced by a WebSocket without changing the engine.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any, ClassVar, Union

SCHEMA_VERSION = 1
SPEAKERS = ("rep", "customer")
MAX_LINKS = 3
CARD_ANSWER = "answer"
CARD_NO_ANSWER = "no_answer"
CARD_KINDS = (CARD_ANSWER, CARD_NO_ANSWER)


class EventError(ValueError):
    """Raised when an event is malformed or cannot be decoded."""


def _known_kwargs(cls: type, data: dict[str, Any]) -> dict[str, Any]:
    """Keep only keys that are dataclass fields of ``cls`` (forward-compatible decoding)."""
    names = {f.name for f in fields(cls)}
    return {k: v for k, v in data.items() if k in names}


def _check_header(obj: Any, expected_type: str) -> None:
    """Validate the ``type`` and ``v`` fields shared by all events."""
    if obj.type != expected_type:
        raise EventError(f"expected type={expected_type!r}, got {obj.type!r}")
    if obj.v != SCHEMA_VERSION:
        raise EventError(f"unsupported schema version v={obj.v!r} (supported: {SCHEMA_VERSION})")


def _to_float(value: Any, name: str) -> float:
    """Convert ``value`` to float, raising EventError (not ValueError/TypeError) on failure."""
    if isinstance(value, bool):
        raise EventError(f"{name} must be a number, got {value!r}")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise EventError(f"{name} must be a number, got {value!r}") from exc


def _loads_object(json_str: str) -> dict[str, Any]:
    """Parse a JSON string that must contain an object."""
    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as exc:
        raise EventError(f"invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise EventError("event JSON must be an object")
    return data


@dataclass
class TranscriptEvent:
    """A speaker-labeled piece of transcript from the STT adapter."""

    speaker: str
    text: str
    is_final: bool = False
    utterance_end: bool = False
    start: float = 0.0
    end: float = 0.0
    type: str = "transcript"
    v: int = SCHEMA_VERSION

    TYPE: ClassVar[str] = "transcript"

    def __post_init__(self) -> None:
        _check_header(self, self.TYPE)
        if self.speaker not in SPEAKERS:
            raise EventError(f"speaker must be one of {SPEAKERS}, got {self.speaker!r}")
        if not isinstance(self.text, str):
            raise EventError("text must be a string")
        if not isinstance(self.is_final, bool) or not isinstance(self.utterance_end, bool):
            raise EventError("is_final and utterance_end must be booleans")
        self.start = _to_float(self.start, "start")
        self.end = _to_float(self.end, "end")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TranscriptEvent:
        try:
            return cls(**_known_kwargs(cls, data))
        except TypeError as exc:
            raise EventError(f"invalid transcript event: {exc}") from exc

    @classmethod
    def from_json(cls, json_str: str) -> TranscriptEvent:
        return cls.from_dict(_loads_object(json_str))


@dataclass
class Link:
    """An allowlisted link shown on a card. Serializes to ``{"title", "url"}``."""

    title: str
    url: str

    def __post_init__(self) -> None:
        if not isinstance(self.title, str) or not self.title:
            raise EventError("link title must be a non-empty string")
        if not isinstance(self.url, str) or not self.url:
            raise EventError("link url must be a non-empty string")

    def to_dict(self) -> dict[str, str]:
        return {"title": self.title, "url": self.url}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Link:
        if not isinstance(data, dict):
            raise EventError("link must be an object with title and url")
        if "title" not in data or "url" not in data:
            raise EventError("link requires title and url")
        return cls(title=data["title"], url=data["url"])


@dataclass
class CardEvent:
    """A card for the rep: what to say and/or allowlisted links.

    Only ``question``, ``say`` and ``links`` are sanitized and safety-checked by the engine;
    ``ask`` is always a name from the configured team list.
    ``utterance`` is the raw customer transcript that triggered the card; it is NOT
    display-safe (it may contain control characters or unapproved URLs), so displays must not
    render it as-is.
    """

    id: str
    question: str
    say: str = ""
    links: list[Link] = field(default_factory=list)
    confidence: float = 0.0
    latency_ms: float = 0.0
    utterance: str = ""
    # "answer" (default) or "no_answer": a real question with no safe card, shown as
    # "No approved answer — ask: <ask>". A no_answer card never has say or links.
    kind: str = CARD_ANSWER
    # Team to ask (validated against the profile's list); set on no_answer cards.
    ask: str = ""
    type: str = "card"
    v: int = SCHEMA_VERSION

    TYPE: ClassVar[str] = "card"

    def __post_init__(self) -> None:
        _check_header(self, self.TYPE)
        if not isinstance(self.id, str) or not self.id:
            raise EventError("card id must be a non-empty string")
        for name in ("question", "say", "utterance", "ask"):
            if not isinstance(getattr(self, name), str):
                raise EventError(f"{name} must be a string")
        if self.kind not in CARD_KINDS:
            raise EventError(f"kind must be one of {CARD_KINDS}, got {self.kind!r}")
        if not isinstance(self.links, list):
            raise EventError("links must be a list")
        self.links = [x if isinstance(x, Link) else Link.from_dict(x) for x in self.links]
        if len(self.links) > MAX_LINKS:
            raise EventError(f"at most {MAX_LINKS} links allowed, got {len(self.links)}")
        if self.kind == CARD_NO_ANSWER and (self.say or self.links):
            raise EventError("a no_answer card must have empty say and no links")
        self.confidence = _to_float(self.confidence, "confidence")
        self.latency_ms = _to_float(self.latency_ms, "latency_ms")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["links"] = [link.to_dict() for link in self.links]
        return data

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CardEvent:
        try:
            return cls(**_known_kwargs(cls, data))
        except TypeError as exc:
            raise EventError(f"invalid card event: {exc}") from exc

    @classmethod
    def from_json(cls, json_str: str) -> CardEvent:
        return cls.from_dict(_loads_object(json_str))


Event = Union[TranscriptEvent, CardEvent]

EVENT_TYPES: dict[str, type] = {
    TranscriptEvent.TYPE: TranscriptEvent,
    CardEvent.TYPE: CardEvent,
}


def parse_event(json_str: str) -> Event:
    """Decode any event from JSON, dispatching on its ``type`` field."""
    data = _loads_object(json_str)
    cls = EVENT_TYPES.get(data.get("type"))
    if cls is None:
        raise EventError(f"unknown event type {data.get('type')!r}")
    return cls.from_dict(data)
