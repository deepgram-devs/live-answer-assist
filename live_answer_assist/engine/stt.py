"""Deepgram streaming STT adapter: audio chunks in, speaker-labeled ``TranscriptEvent``s out.

Audio is interleaved PCM with one channel per speaker, sent over a single Deepgram live
connection with ``multichannel=true``. Channel 0 is the rep (mic), channel 1 the customer
(system audio). With ``channels=1`` the single channel is treated as the customer.

Event semantics (what the core can rely on):

- ``is_final=False``: an interim hypothesis for the current segment (text = that segment only).
  Empty interims are dropped.
- ``is_final=True, utterance_end=False``: a finalized segment (text = that segment only). More
  segments may follow before the speaker's turn ends.
- ``utterance_end=True`` (always ``is_final=True``): the speaker finished a turn. ``text`` is the
  **full utterance**: every finalized segment since the previous utterance end on that channel.
  ``start``/``end`` span the whole utterance. Exactly one is emitted per utterance, whether the
  turn was closed by ``speech_final`` (endpointing), by a later ``UtteranceEnd`` message, or by
  end of stream; a duplicate close (e.g. ``UtteranceEnd`` after ``speech_final``) emits nothing.

The core should act on ``utterance_end=True`` events with ``speaker="customer"`` and build its
conversation context from ``utterance_end=True`` events of both speakers.

Transport is behind the ``SttConnection`` protocol so tests inject a fake. The API key and all
options come in through constructor args; this module never reads the environment.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from deepgram import AsyncDeepgramClient

from live_answer_assist.events import TranscriptEvent

log = logging.getLogger(__name__)

DEFAULT_MODEL = "nova-3"
# Speech-to-text engines the app can use: Nova (this module, default) or Flux (engine/flux.py).
STT_ENGINES = ("nova", "flux")
DEFAULT_STT = "nova"
DEFAULT_ENCODING = "linear16"
DEFAULT_KEEPALIVE_S = 5.0
STEREO_SPEAKERS = {0: "rep", 1: "customer"}
MONO_SPEAKERS = {0: "customer"}
# Keyterm prompting (Nova-3 here; Flux too, see engine.flux): a short list of product terms the
# customer is likely to say.
# Deepgram accepts more, but a short list keeps the request small and the boost focused.
MAX_KEYTERMS = 50
MAX_KEYTERM_CHARS = 60
KEYTERM_MODEL_PREFIX = "nova-3"


class SttError(RuntimeError):
    """Raised when the STT connection reports an error or closes unexpectedly."""


class SttConnection(Protocol):
    """Thin transport to a streaming STT service (real: Deepgram websocket; tests: a fake)."""

    async def open(self) -> None: ...

    async def send(self, audio: bytes) -> None: ...

    async def keep_alive(self) -> None: ...

    async def finish(self) -> None:
        """Signal end of audio; the server flushes remaining results and then closes."""

    def messages(self) -> AsyncIterator[dict[str, Any]]:
        """Yield raw result messages as dicts until the connection closes."""

    async def close(self) -> None: ...


def normalize_keyterms(keyterms: Sequence[str]) -> list[str]:
    """Stripped, de-duplicated (case-insensitive) keyterms; ValueError if invalid or too many."""
    if isinstance(keyterms, str):
        raise ValueError("keyterms must be a list of strings, not one string")
    out: list[str] = []
    seen: set[str] = set()
    for term in keyterms:
        if not isinstance(term, str) or not term.strip():
            raise ValueError("each keyterm must be a non-empty string")
        term = " ".join(term.split())
        if len(term) > MAX_KEYTERM_CHARS:
            raise ValueError(f"keyterm too long (max {MAX_KEYTERM_CHARS} characters): {term!r}")
        if term.lower() not in seen:
            seen.add(term.lower())
            out.append(term)
    if len(out) > MAX_KEYTERMS:
        raise ValueError(f"too many keyterms: {len(out)} (max {MAX_KEYTERMS})")
    return out


def build_connect_options(
    *,
    sample_rate: int,
    channels: int = 2,
    encoding: str = DEFAULT_ENCODING,
    model: str = DEFAULT_MODEL,
    keyterms: Sequence[str] = (),
) -> dict[str, Any]:
    """Keyword args for ``AsyncDeepgramClient().listen.v1.connect`` (no network).

    `keyterms` become the ``keyterm`` option: a list, which the SDK sends as one repeated
    ``keyterm=`` query parameter per term. Keyterm prompting is Nova-3 only, so with another
    model the terms are dropped (with a warning) instead of failing the connection.
    ``mip_opt_out`` is always set: live call audio is excluded from Deepgram's Model
    Improvement Program (the SDK sends the bool as ``mip_opt_out=true``).
    """
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if channels not in (1, 2):
        raise ValueError("channels must be 1 or 2")
    terms = normalize_keyterms(keyterms)
    if terms and not model.startswith(KEYTERM_MODEL_PREFIX):
        log.warning("keyterms need a %s model; ignoring %d keyterm(s) for model %s",
                    KEYTERM_MODEL_PREFIX, len(terms), model)
        terms = []
    options: dict[str, Any] = {
        "model": model,
        "encoding": encoding,
        "sample_rate": int(sample_rate),
        "channels": channels,
        "multichannel": channels > 1,
        "interim_results": True,
        "endpointing": 300,
        "utterance_end_ms": 1000,
        "vad_events": True,
        "smart_format": True,
        "punctuate": True,
        "mip_opt_out": True,
    }
    if terms:
        options["keyterm"] = terms
    return options


def _message_to_dict(message: Any) -> dict[str, Any] | None:
    """Normalize an SDK message (pydantic model, JSON str or dict) to a dict; None for audio bytes."""
    if isinstance(message, (bytes, bytearray)):
        return None
    if isinstance(message, dict):
        return message
    if isinstance(message, str):
        return json.loads(message)
    if hasattr(message, "dict"):
        return message.dict()
    raise TypeError(f"unexpected STT message type {type(message).__name__}")


class DeepgramConnection:
    """``SttConnection`` over the deepgram-sdk 7.x async live (listen v1) websocket."""

    def __init__(self, api_key: str, options: dict[str, Any]) -> None:
        if not api_key:
            raise ValueError("Deepgram api_key is required")
        self._api_key = api_key
        self._options = options
        self._stack: contextlib.AsyncExitStack | None = None
        self._socket: Any = None

    async def open(self) -> None:
        client = AsyncDeepgramClient(api_key=self._api_key)
        self._stack = contextlib.AsyncExitStack()
        self._socket = await self._stack.enter_async_context(client.listen.v1.connect(**self._options))

    async def send(self, audio: bytes) -> None:
        await self._socket.send_media(audio)

    async def keep_alive(self) -> None:
        await self._socket.send_keep_alive()

    async def finish(self) -> None:
        await self._socket.send_finalize()
        await self._socket.send_close_stream()

    async def messages(self) -> AsyncIterator[dict[str, Any]]:
        async for message in self._socket:
            data = _message_to_dict(message)
            if data is not None:
                yield data

    async def close(self) -> None:
        if self._stack is not None:
            stack, self._stack = self._stack, None
            await stack.aclose()


@dataclass
class _Pending:
    """Finalized segments of the current (not yet closed) utterance on one channel."""

    texts: list[str]
    start: float = 0.0
    end: float = 0.0


class TranscriptAssembler:
    """Turns raw Deepgram messages into ``TranscriptEvent``s (pure, no I/O)."""

    def __init__(self, speakers: dict[int, str]) -> None:
        self._speakers = speakers
        self._pending: dict[int, _Pending] = {}

    def handle(self, message: dict[str, Any]) -> list[TranscriptEvent]:
        """Process one message; return the events it produces (possibly none)."""
        kind = message.get("type")
        if kind == "Results":
            return self._on_results(message)
        if kind == "UtteranceEnd":
            channel = (message.get("channel") or [0])[0]
            return self._close(channel)
        if kind == "Error":
            detail = message.get("description") or message.get("message") or "unknown error"
            raise SttError(f"Deepgram error ({message.get('variant', 'Error')}): {detail}")
        return []

    def flush(self) -> list[TranscriptEvent]:
        """Close every open utterance (end of stream)."""
        events: list[TranscriptEvent] = []
        for channel in sorted(self._pending):
            events.extend(self._close(channel))
        return events

    def _on_results(self, message: dict[str, Any]) -> list[TranscriptEvent]:
        channel = (message.get("channel_index") or [0])[0]
        speaker = self._speakers.get(channel)
        if speaker is None:
            return []
        alternatives = (message.get("channel") or {}).get("alternatives") or [{}]
        text = (alternatives[0].get("transcript") or "").strip()
        start = float(message.get("start") or 0.0)
        end = start + float(message.get("duration") or 0.0)
        if not message.get("is_final"):
            if not text:
                return []
            return [TranscriptEvent(speaker=speaker, text=text, start=start, end=end)]
        if text:
            pending = self._pending.get(channel)
            if pending is None:
                self._pending[channel] = _Pending(texts=[text], start=start, end=end)
            else:
                pending.texts.append(text)
                pending.end = end
        if message.get("speech_final"):
            return self._close(channel)
        if not text:
            return []
        return [TranscriptEvent(speaker=speaker, text=text, is_final=True, start=start, end=end)]

    def _close(self, channel: int) -> list[TranscriptEvent]:
        pending = self._pending.pop(channel, None)
        speaker = self._speakers.get(channel)
        if pending is None or speaker is None:
            return []
        return [
            TranscriptEvent(
                speaker=speaker,
                text=" ".join(pending.texts),
                is_final=True,
                utterance_end=True,
                start=pending.start,
                end=pending.end,
            )
        ]


ConnectionFactory = Callable[[dict[str, Any]], SttConnection]


class DeepgramStt:
    """STT adapter: ``stream(audio_chunks)`` yields ``TranscriptEvent``s while pumping audio."""

    def __init__(
        self,
        *,
        api_key: str,
        sample_rate: int,
        channels: int = 2,
        encoding: str = DEFAULT_ENCODING,
        model: str = DEFAULT_MODEL,
        keyterms: Sequence[str] = (),
        keepalive_s: float = DEFAULT_KEEPALIVE_S,
        connection_factory: ConnectionFactory | None = None,
    ) -> None:
        self.options = build_connect_options(
            sample_rate=sample_rate, channels=channels, encoding=encoding, model=model,
            keyterms=keyterms,
        )
        self._speakers = STEREO_SPEAKERS if channels == 2 else MONO_SPEAKERS
        self._keepalive_s = keepalive_s
        if connection_factory is None:
            if not api_key:
                raise ValueError("Deepgram api_key is required")
            connection_factory = lambda options: DeepgramConnection(api_key, options)  # noqa: E731
        self._factory = connection_factory

    async def stream(self, audio_chunks: AsyncIterator[bytes]) -> AsyncIterator[TranscriptEvent]:
        """Send audio concurrently and yield events until the server has drained all results."""
        conn = self._factory(self.options)
        assembler = TranscriptAssembler(self._speakers)
        await conn.open()
        last_send = [time.monotonic()]
        pump = asyncio.create_task(self._pump(conn, audio_chunks, last_send))
        keepalive = asyncio.create_task(self._keepalive(conn, pump, last_send))
        try:
            async for message in conn.messages():
                for event in assembler.handle(message):
                    yield event
            if not pump.done():
                raise SttError("STT connection closed before audio finished")
            await pump  # re-raise an audio-source/send error, if any
            for event in assembler.flush():
                yield event
        finally:
            for task in (keepalive, pump):
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
            aclose = getattr(audio_chunks, "aclose", None)
            if aclose is not None:
                with contextlib.suppress(Exception):
                    await aclose()
            await conn.close()

    async def _pump(
        self, conn: SttConnection, audio_chunks: AsyncIterator[bytes], last_send: list[float]
    ) -> None:
        """Send every chunk, then signal end of audio. On error, close so the reader stops."""
        try:
            async for chunk in audio_chunks:
                if chunk:
                    await conn.send(chunk)
                    last_send[0] = time.monotonic()
            await conn.finish()
        except Exception:
            await conn.close()
            raise

    async def _keepalive(
        self, conn: SttConnection, pump: asyncio.Task, last_send: list[float]
    ) -> None:
        """Send KeepAlive when audio pauses, so Deepgram doesn't time out the connection."""
        if self._keepalive_s <= 0:
            return
        while not pump.done():
            await asyncio.sleep(self._keepalive_s / 2)
            if not pump.done() and time.monotonic() - last_send[0] >= self._keepalive_s:
                await conn.keep_alive()
                last_send[0] = time.monotonic()
