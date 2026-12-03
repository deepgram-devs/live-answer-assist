"""Shared event interfaces (TranscriptEvent, CardEvent, DebugEvent, StatusEvent). The only
module all components share.

Stdlib only; must not import anything from the package. Every event round-trips through JSON so
the in-process transport can later be replaced by a WebSocket without changing the engine.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field, fields
from typing import Any, ClassVar, Union

SCHEMA_VERSION = 1
SPEAKERS = ("rep", "customer")
MAX_LINKS = 3
CARD_ANSWER = "answer"
CARD_NO_ANSWER = "no_answer"
CARD_KINDS = (CARD_ANSWER, CARD_NO_ANSWER)
# DebugEvent outcomes: an answer card, a no_answer redirect, NO_CARD from the writer, or an
# error/timeout before a usable draft.
DEBUG_OUTCOMES = ("card", "no_answer", "no_card", "error")
MIN_SCORE, MAX_SCORE = 1, 10
# StatusEvent states: a plain progress line, listening (capture running), stopping, stopped,
# or an error line.
STATUS_STATES = ("info", "listening", "stopping", "stopped", "error")
# CardEvent.reason: a short code (e.g. "critic_rejected", "timeout"), never draft text.
REASON_CODE_RE = re.compile(r"[a-z0-9_]*")
# TranscriptEvent.turn: turn-detection signal from STTs that report it (Flux). "" = none (Nova),
# "eager" = the speaker has probably finished (a draft may start), "resumed" = they kept
# talking after an eager signal, "end" = the turn is committed (on the utterance_end event).
TURN_NONE, TURN_EAGER, TURN_RESUMED, TURN_END = "", "eager", "resumed", "end"
TURN_STATES = (TURN_NONE, TURN_EAGER, TURN_RESUMED, TURN_END)
# The writer's confidence word (CONFIDENCE: <High|Medium|Low> — <note>), lower case. "" = not
# given (an older event): displays then derive the word from the numeric `confidence`.
CONFIDENCE_LEVELS = ("high", "medium", "low")
# Numeric `confidence` -> word, for events without `confidence_level` (the engine maps
# high/medium/low to 0.9/0.6/0.3).
_LEVEL_FLOORS = (("high", 0.75), ("medium", 0.45))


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


def confidence_level_for(confidence: float) -> str:
    """The confidence word for a numeric confidence: >= 0.75 high, >= 0.45 medium, else low."""
    for level, floor in _LEVEL_FLOORS:
        if confidence >= floor:
            return level
    return "low"


def _check_confidence_fields(event: Any) -> None:
    """Check ``confidence_note`` (a str); an unknown ``confidence_level`` (e.g. from a newer
    writer) becomes "" so readers fall back to the numeric ``confidence``."""
    if event.confidence_level not in CONFIDENCE_LEVELS:
        event.confidence_level = ""
    if not isinstance(event.confidence_note, str):
        raise EventError("confidence_note must be a string")


def _drop_empty(data: dict[str, Any], *names: str) -> None:
    """Remove additive fields still at their empty default, so older output is unchanged."""
    for name in names:
        if not data[name]:
            del data[name]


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
    turn: str = TURN_NONE  # additive; omitted from JSON when "" so Nova output is unchanged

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
        if self.turn not in TURN_STATES:
            raise EventError(f"turn must be one of {TURN_STATES}, got {self.turn!r}")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if not self.turn:
            del data["turn"]
        return data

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
    # Why a no_answer card has no approved answer, as a short code only (e.g. "not_covered",
    # "critic_rejected", "checks_failed", "timeout"); never draft text. "" on answer cards.
    reason: str = ""
    # True if this approved answer card was reused from the answer cache (no new writer or
    # critic call). Additive: omitted from JSON when false, so older output is unchanged.
    cached: bool = False
    # The writer's confidence word ("high"|"medium"|"low") and its double-check note (e.g.
    # "check PCI scope"; display-sanitized by the engine, may be ""). Additive: omitted from
    # JSON when empty; `confidence` stays for older readers. Empty on no_answer cards.
    confidence_level: str = ""
    confidence_note: str = ""
    type: str = "card"
    v: int = SCHEMA_VERSION

    TYPE: ClassVar[str] = "card"

    def __post_init__(self) -> None:
        _check_header(self, self.TYPE)
        if not isinstance(self.id, str) or not self.id:
            raise EventError("card id must be a non-empty string")
        for name in ("question", "say", "utterance", "ask", "reason"):
            if not isinstance(getattr(self, name), str):
                raise EventError(f"{name} must be a string")
        if not REASON_CODE_RE.fullmatch(self.reason):
            raise EventError("reason must be a short code (a-z, 0-9, _)")
        if self.kind not in CARD_KINDS:
            raise EventError(f"kind must be one of {CARD_KINDS}, got {self.kind!r}")
        if not isinstance(self.links, list):
            raise EventError("links must be a list")
        self.links = [x if isinstance(x, Link) else Link.from_dict(x) for x in self.links]
        if len(self.links) > MAX_LINKS:
            raise EventError(f"at most {MAX_LINKS} links allowed, got {len(self.links)}")
        if self.kind == CARD_NO_ANSWER and (self.say or self.links):
            raise EventError("a no_answer card must have empty say and no links")
        _check_confidence_fields(self)
        if self.kind == CARD_NO_ANSWER and (self.confidence_level or self.confidence_note):
            raise EventError("a no_answer card has no confidence level or note")
        if not isinstance(self.cached, bool):
            raise EventError("cached must be a boolean")
        if self.cached and self.kind != CARD_ANSWER:
            raise EventError("only answer cards can be cached")
        self.confidence = _to_float(self.confidence, "confidence")
        self.latency_ms = _to_float(self.latency_ms, "latency_ms")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["links"] = [link.to_dict() for link in self.links]
        _drop_empty(data, "cached", "confidence_level", "confidence_note")
        return data

    def level(self) -> str:
        """The confidence word to show: `confidence_level`, else derived from `confidence`."""
        return self.confidence_level or confidence_level_for(self.confidence)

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


@dataclass
class DraftLink:
    """A link the writer drafted, shown only in debug mode as plain text (never clickable).

    ``allowlisted`` is False for a URL that is not in the approved sources.
    """

    title: str
    url: str
    allowlisted: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.title, str) or not isinstance(self.url, str):
            raise EventError("draft link title and url must be strings")
        if not isinstance(self.allowlisted, bool):
            raise EventError("draft link allowlisted must be a boolean")

    def to_dict(self) -> dict[str, Any]:
        return {"title": self.title, "url": self.url, "allowlisted": self.allowlisted}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DraftLink:
        if not isinstance(data, dict) or "url" not in data:
            raise EventError("draft link must be an object with a url")
        return cls(title=data.get("title", ""), url=data["url"],
                   allowlisted=data.get("allowlisted", False))


def _str_list(value: Any, name: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise EventError(f"{name} must be a list of strings")
    return list(value)


def _optional_score(value: Any) -> int | float | None:
    """None, or a finite number (integral floats become int)."""
    if value is None:
        return None
    number = _to_float(value, "critic_score")
    if not math.isfinite(number):
        raise EventError("critic_score must be finite")
    return int(number) if number.is_integer() else number


@dataclass
class DebugEvent:
    """Debug mode only (``--debug``): what the engine drafted for one customer utterance and
    why it was or wasn't shown. Never built unless the engine runs with debug on.

    ``id`` equals the id of the CardEvent emitted for the same utterance (answer or no_answer),
    so a display can pair them. ``question``, ``draft_say``, ``quote``, draft link titles/urls,
    ``guard_reasons`` and ``reason`` are display-sanitized by the engine; ``utterance`` is the
    raw customer text and, like ``CardEvent.utterance``, is NOT display-safe.
    """

    id: str
    question: str = ""
    utterance: str = ""
    draft_say: str = ""
    draft_links: list[DraftLink] = field(default_factory=list)
    ask: str = ""
    critic_score: int | float | None = None
    threshold: int = 8
    critic_passes: bool | None = None
    failed_checks: list[str] = field(default_factory=list)
    guard_reasons: list[str] = field(default_factory=list)
    outcome: str = "error"
    reason: str = ""
    timings: dict[str, float] = field(default_factory=dict)
    # The writer's QUOTE line (T50 quote check), display-sanitized; never on a CardEvent.
    quote: str = ""
    # True if the card came from the answer cache (T51): no draft or critic call this time.
    # Additive: omitted from JSON when false.
    cached: bool = False
    # The draft's confidence word and double-check note (as on CardEvent). Additive: omitted
    # from JSON when empty.
    confidence_level: str = ""
    confidence_note: str = ""
    type: str = "debug"
    v: int = SCHEMA_VERSION

    TYPE: ClassVar[str] = "debug"

    def __post_init__(self) -> None:
        _check_header(self, self.TYPE)
        if not isinstance(self.id, str) or not self.id:
            raise EventError("debug id must be a non-empty string")
        for name in ("question", "utterance", "draft_say", "ask", "reason", "quote"):
            if not isinstance(getattr(self, name), str):
                raise EventError(f"{name} must be a string")
        if self.outcome not in DEBUG_OUTCOMES:
            raise EventError(f"outcome must be one of {DEBUG_OUTCOMES}, got {self.outcome!r}")
        if isinstance(self.threshold, bool) or not isinstance(self.threshold, int) \
                or not MIN_SCORE <= self.threshold <= MAX_SCORE:
            raise EventError(f"threshold must be an integer from {MIN_SCORE} to {MAX_SCORE}")
        if self.critic_passes is not None and not isinstance(self.critic_passes, bool):
            raise EventError("critic_passes must be a boolean or null")
        if not isinstance(self.cached, bool):
            raise EventError("cached must be a boolean")
        _check_confidence_fields(self)
        self.critic_score = _optional_score(self.critic_score)
        if not isinstance(self.draft_links, list):
            raise EventError("draft_links must be a list")
        self.draft_links = [x if isinstance(x, DraftLink) else DraftLink.from_dict(x)
                            for x in self.draft_links]
        self.failed_checks = _str_list(self.failed_checks, "failed_checks")
        self.guard_reasons = _str_list(self.guard_reasons, "guard_reasons")
        if not isinstance(self.timings, dict) or not all(isinstance(k, str) for k in self.timings):
            raise EventError("timings must be an object of name -> milliseconds")
        self.timings = {k: _to_float(v, f"timings.{k}") for k, v in self.timings.items()}

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["draft_links"] = [link.to_dict() for link in self.draft_links]
        _drop_empty(data, "cached", "confidence_level", "confidence_note")
        return data

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DebugEvent:
        try:
            return cls(**_known_kwargs(cls, data))
        except TypeError as exc:
            raise EventError(f"invalid debug event: {exc}") from exc

    @classmethod
    def from_json(cls, json_str: str) -> DebugEvent:
        return cls.from_dict(_loads_object(json_str))


@dataclass
class StatusEvent:
    """A one-line app status for displays (e.g. "loading sources…", "listening")."""

    message: str
    state: str = "info"
    type: str = "status"
    v: int = SCHEMA_VERSION

    TYPE: ClassVar[str] = "status"

    def __post_init__(self) -> None:
        _check_header(self, self.TYPE)
        if not isinstance(self.message, str):
            raise EventError("message must be a string")
        if self.state not in STATUS_STATES:
            raise EventError(f"state must be one of {STATUS_STATES}, got {self.state!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StatusEvent:
        try:
            return cls(**_known_kwargs(cls, data))
        except TypeError as exc:
            raise EventError(f"invalid status event: {exc}") from exc

    @classmethod
    def from_json(cls, json_str: str) -> StatusEvent:
        return cls.from_dict(_loads_object(json_str))


Event = Union[TranscriptEvent, CardEvent, DebugEvent, StatusEvent]

EVENT_TYPES: dict[str, type] = {
    TranscriptEvent.TYPE: TranscriptEvent,
    CardEvent.TYPE: CardEvent,
    DebugEvent.TYPE: DebugEvent,
    StatusEvent.TYPE: StatusEvent,
}


def parse_event(json_str: str) -> Event:
    """Decode any event from JSON, dispatching on its ``type`` field."""
    data = _loads_object(json_str)
    cls = EVENT_TYPES.get(data.get("type"))
    if cls is None:
        raise EventError(f"unknown event type {data.get('type')!r}")
    return cls.from_dict(data)
