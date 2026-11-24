"""Deepgram Flux streaming STT adapter (opt-in): audio chunks in, ``TranscriptEvent``s out.

Flux (listen v2) is mono and has no multichannel option, so the interleaved 16-bit PCM the
capture produces is split into one mono stream per channel, each on its own Flux connection
(ch0 = rep, ch1 = customer; with ``channels=1`` the single channel is the customer).

Flux reports turns, not segments (``TurnInfo`` messages, text = the whole turn so far):

- ``Update`` / ``StartOfTurn`` -> interim event (``is_final=False``), the turn so far. Repeated
  identical text is skipped.
- ``EagerEndOfTurn`` -> ``is_final=False, turn="eager"`` (the speaker has probably finished).
- ``TurnResumed`` -> ``is_final=False, turn="resumed"`` (they kept talking after an eager signal).
- ``EndOfTurn`` -> ``is_final=True, utterance_end=True, turn="end"``: the full turn, once.
  End of stream closes a turn that never got its ``EndOfTurn`` the same way.

``start``/``end`` come from word timings (``audio_window_start`` includes leading silence), with
the audio window as a fallback when a message has no timed words.

Transport is behind the same ``SttConnection`` protocol as the Nova adapter, so tests inject
fakes. The API key and all options come in through constructor args; no environment reads.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from deepgram import AsyncDeepgramClient

from dg_link_helper.engine.stt import (
    DEFAULT_ENCODING,
    DEFAULT_KEEPALIVE_S,
    MONO_SPEAKERS,
    STEREO_SPEAKERS,
    ConnectionFactory,
    SttConnection,
    SttError,
    _message_to_dict,
    normalize_keyterms,
)
from dg_link_helper.events import TURN_EAGER, TURN_END, TURN_RESUMED, TranscriptEvent

log = logging.getLogger(__name__)

# From the installed SDK (deepgram/types/listen_v2model.py): "flux-general-en" | "flux-general-multi".
FLUX_MODEL = "flux-general-en"
FLUX_MODEL_PREFIX = "flux"
# Enables EagerEndOfTurn / TurnResumed (valid 0.3-0.9, per the SDK docstring). A speculative
# Core (T46) starts the card on EagerEndOfTurn and cancels it on TurnResumed.
DEFAULT_EAGER_EOT_THRESHOLD = 0.5
EAGER_EOT_RANGE = (0.3, 0.9)
EOT_THRESHOLD_RANGE = (0.5, 1.0)
EOT_TIMEOUT_MS_RANGE = (500, 60000)
SAMPLE_WIDTH = 2  # bytes per 16-bit sample
# listen v2 has no KeepAlive message (the SDK socket has no send_keep_alive), so a pause in
# the audio is bridged with this much silence.
KEEPALIVE_SILENCE_MS = 100


def _in_range(value: float | None, bounds: tuple[float, float], name: str) -> None:
    if value is not None and not bounds[0] <= value <= bounds[1]:
        raise ValueError(f"{name} must be between {bounds[0]:g} and {bounds[1]:g}, got {value!r}")


def build_flux_options(
    *,
    sample_rate: int,
    encoding: str = DEFAULT_ENCODING,
    model: str = FLUX_MODEL,
    keyterms: Sequence[str] = (),
    eager_eot_threshold: float | None = DEFAULT_EAGER_EOT_THRESHOLD,
    eot_threshold: float | None = None,
    eot_timeout_ms: int | None = None,
) -> dict[str, Any]:
    """Keyword args for ``AsyncDeepgramClient().listen.v2.connect`` (no network).

    One mono stream per connection. ``mip_opt_out`` is always set (T41). Flux supports keyterm
    prompting (``keyterm``, one query parameter per term), so keyterms are passed as for Nova-3.
    ``None`` thresholds are left to Deepgram's defaults.
    """
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if not model.startswith(FLUX_MODEL_PREFIX):
        raise ValueError(f"not a Flux model: {model!r} (e.g. {FLUX_MODEL})")
    _in_range(eager_eot_threshold, EAGER_EOT_RANGE, "eager_eot_threshold")
    _in_range(eot_threshold, EOT_THRESHOLD_RANGE, "eot_threshold")
    _in_range(eot_timeout_ms, EOT_TIMEOUT_MS_RANGE, "eot_timeout_ms")
    options: dict[str, Any] = {
        "model": model,
        "encoding": encoding,
        "sample_rate": int(sample_rate),
        "mip_opt_out": True,
    }
    if eager_eot_threshold is not None:
        options["eager_eot_threshold"] = eager_eot_threshold
    if eot_threshold is not None:
        options["eot_threshold"] = eot_threshold
    if eot_timeout_ms is not None:
        options["eot_timeout_ms"] = int(eot_timeout_ms)
    terms = normalize_keyterms(keyterms)
    if terms:
        options["keyterm"] = terms
    return options


def split_channels(data: bytes, channels: int) -> list[bytes]:
    """Split interleaved 16-bit PCM (whole frames) into one mono buffer per channel."""
    if channels == 1:
        return [bytes(data)]
    frame = SAMPLE_WIDTH * channels
    if len(data) % frame:
        raise ValueError("audio is not a whole number of frames")
    out: list[bytes] = []
    for channel in range(channels):
        mono = bytearray(len(data) // channels)
        offset = channel * SAMPLE_WIDTH
        mono[0::2] = data[offset::frame]
        mono[1::2] = data[offset + 1::frame]
        out.append(bytes(mono))
    return out


class ChannelSplitter:
    """``split_channels`` over a chunked stream: a partial trailing frame waits for the next chunk."""

    def __init__(self, channels: int) -> None:
        self.channels = channels
        self._rest = b""

    def split(self, chunk: bytes) -> list[bytes]:
        data = self._rest + chunk
        usable = len(data) - len(data) % (SAMPLE_WIDTH * self.channels)
        self._rest = data[usable:]
        return split_channels(data[:usable], self.channels)


class FluxConnection:
    """``SttConnection`` over the deepgram-sdk 7.x async Flux (listen v2) websocket."""

    def __init__(self, api_key: str, options: dict[str, Any]) -> None:
        if not api_key:
            raise ValueError("Deepgram api_key is required")
        self._api_key = api_key
        self._options = options
        self._silence = bytes(
            int(options.get("sample_rate", 16000)) * SAMPLE_WIDTH * KEEPALIVE_SILENCE_MS // 1000
        )
        self._stack: contextlib.AsyncExitStack | None = None
        self._socket: Any = None

    async def open(self) -> None:
        client = AsyncDeepgramClient(api_key=self._api_key)
        self._stack = contextlib.AsyncExitStack()
        self._socket = await self._stack.enter_async_context(client.listen.v2.connect(**self._options))

    async def send(self, audio: bytes) -> None:
        await self._socket.send_media(audio)

    async def keep_alive(self) -> None:
        await self._socket.send_media(self._silence)

    async def finish(self) -> None:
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


def _span(message: dict[str, Any]) -> tuple[float, float]:
    """(start, end) of the turn from its word timings; the audio window if no word is timed."""
    words = [w for w in message.get("words") or [] if isinstance(w, dict)]
    starts = [w["start"] for w in words if w.get("start") is not None]
    ends = [w["end"] for w in words if w.get("end") is not None]
    start = float(starts[0]) if starts else float(message.get("audio_window_start") or 0.0)
    end = float(ends[-1]) if ends else float(message.get("audio_window_end") or 0.0)
    return start, max(start, end)


class FluxTurnAssembler:
    """Turns one Flux connection's messages into ``TranscriptEvent``s for one speaker (pure)."""

    def __init__(self, speaker: str) -> None:
        self.speaker = speaker
        self._open: tuple[str, float, float] | None = None  # the current turn, if any text
        self._last_interim = ""

    def handle(self, message: dict[str, Any]) -> list[TranscriptEvent]:
        """Process one message; return the events it produces (possibly none)."""
        kind = message.get("type")
        if kind == "TurnInfo":
            return self._on_turn(message)
        if kind == "Error":
            detail = message.get("description") or "unknown error"
            raise SttError(f"Deepgram Flux error ({message.get('code', 'Error')}): {detail}")
        if kind == "Warning":
            log.warning("Deepgram Flux warning (%s): %s", message.get("code"),
                        message.get("description"))
        return []

    def flush(self) -> list[TranscriptEvent]:
        """Close a turn the stream ended in the middle of."""
        if self._open is None:
            return []
        text, start, end = self._open
        return [self._end(text, start, end)]

    def _event(self, text: str, start: float, end: float, turn: str = "") -> TranscriptEvent:
        return TranscriptEvent(speaker=self.speaker, text=text, start=start, end=end, turn=turn)

    def _end(self, text: str, start: float, end: float) -> TranscriptEvent:
        self._open, self._last_interim = None, ""
        return TranscriptEvent(speaker=self.speaker, text=text, is_final=True,
                               utterance_end=True, start=start, end=end, turn=TURN_END)

    def _on_turn(self, message: dict[str, Any]) -> list[TranscriptEvent]:
        event = message.get("event")
        text = " ".join(str(message.get("transcript") or "").split())
        start, end = _span(message)
        if event == "EndOfTurn":
            if not text:  # keep the turn's last known text (from an Update), if any
                events = self.flush()
                self._open, self._last_interim = None, ""
                return events
            return [self._end(text, start, end)]
        if event == "TurnResumed":
            return [self._event(text, start, end, TURN_RESUMED)]
        if not text:
            return []
        self._open = (text, start, end)
        if event == "EagerEndOfTurn":
            return [self._event(text, start, end, TURN_EAGER)]
        if event in ("Update", "StartOfTurn") and text != self._last_interim:
            self._last_interim = text
            return [self._event(text, start, end)]
        return []


@dataclass
class _Lane:
    """One channel: its speaker, Flux connection and turn assembler."""

    channel: int
    speaker: str
    conn: SttConnection
    assembler: FluxTurnAssembler
    last_send: float = field(default_factory=time.monotonic)
    finishing: bool = False


class FluxStt:
    """Flux STT adapter: ``stream(audio_chunks)`` yields ``TranscriptEvent``s while pumping audio.

    Same interface as ``DeepgramStt``; one Flux connection per channel.
    """

    def __init__(
        self,
        *,
        api_key: str,
        sample_rate: int,
        channels: int = 2,
        encoding: str = DEFAULT_ENCODING,
        model: str = FLUX_MODEL,
        keyterms: Sequence[str] = (),
        eager_eot_threshold: float | None = DEFAULT_EAGER_EOT_THRESHOLD,
        keepalive_s: float = DEFAULT_KEEPALIVE_S,
        connection_factory: ConnectionFactory | None = None,
    ) -> None:
        if channels not in (1, 2):
            raise ValueError("channels must be 1 or 2")
        if encoding != DEFAULT_ENCODING:
            raise ValueError(f"Flux channel split needs {DEFAULT_ENCODING} audio, got {encoding}")
        self.options = build_flux_options(
            sample_rate=sample_rate, encoding=encoding, model=model, keyterms=keyterms,
            eager_eot_threshold=eager_eot_threshold,
        )
        self.channels = channels
        self._speakers = STEREO_SPEAKERS if channels == 2 else MONO_SPEAKERS
        self._keepalive_s = keepalive_s
        if connection_factory is None:
            if not api_key:
                raise ValueError("Deepgram api_key is required")
            connection_factory = lambda options: FluxConnection(api_key, options)  # noqa: E731
        self._factory = connection_factory

    async def stream(self, audio_chunks: AsyncIterator[bytes]) -> AsyncIterator[TranscriptEvent]:
        """Send audio concurrently and yield events until every connection has drained."""
        lanes = [
            _Lane(channel, speaker, self._factory(dict(self.options)), FluxTurnAssembler(speaker))
            for channel, speaker in sorted(self._speakers.items())
        ]
        queue: asyncio.Queue[TranscriptEvent | BaseException | None] = asyncio.Queue()
        pump_errors: list[BaseException] = []
        tasks: list[asyncio.Task[Any]] = []
        try:
            await self._open_all(lanes)
            pump = asyncio.create_task(self._pump(lanes, audio_chunks, pump_errors))
            tasks.append(pump)
            for lane in lanes:
                tasks.append(asyncio.create_task(self._read(lane, queue)))
                tasks.append(asyncio.create_task(self._keepalive(lane, pump)))
            remaining = len(lanes)
            while remaining:
                item = await queue.get()
                if item is None:
                    remaining -= 1
                elif isinstance(item, BaseException):
                    if pump_errors:  # the audio source/send failed first: report that
                        raise pump_errors[0]
                    raise item
                else:
                    yield item
            await pump  # re-raise an audio-source/send error, if any
        finally:
            for task in tasks:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
            aclose = getattr(audio_chunks, "aclose", None)
            if aclose is not None:
                with contextlib.suppress(Exception):
                    await aclose()
            for lane in lanes:
                try:
                    await lane.conn.close()
                except Exception as exc:  # closing one never skips the other
                    log.warning("closing Flux %s connection: %s", lane.speaker,
                                type(exc).__name__)

    async def _open_all(self, lanes: list[_Lane]) -> None:
        """Open every connection concurrently; SttError naming the first one that failed."""
        results = await asyncio.gather(*(lane.conn.open() for lane in lanes),
                                       return_exceptions=True)
        for lane, result in zip(lanes, results):
            if isinstance(result, BaseException):
                status = getattr(result, "status_code", None)
                detail = type(result).__name__ + (f", status {status}" if status else "")
                raise SttError(
                    f"could not open the Flux {lane.speaker} connection ({detail})"
                ) from result

    async def _read(self, lane: _Lane, queue: asyncio.Queue) -> None:
        """Queue one connection's events, then None; an error (or an early close) instead."""
        try:
            async for message in lane.conn.messages():
                for event in lane.assembler.handle(message):
                    queue.put_nowait(event)
            if not lane.finishing:
                raise SttError(f"Flux {lane.speaker} connection closed before audio finished")
            for event in lane.assembler.flush():
                queue.put_nowait(event)
            queue.put_nowait(None)
        except SttError as exc:
            queue.put_nowait(exc)
        except Exception as exc:
            error = SttError(f"Flux {lane.speaker} connection failed ({type(exc).__name__})")
            error.__cause__ = exc
            queue.put_nowait(error)

    async def _pump(
        self, lanes: list[_Lane], audio_chunks: AsyncIterator[bytes], errors: list[BaseException]
    ) -> None:
        """Split and send every chunk, then signal end of audio on each connection. On error,
        record it and close every connection so the readers stop."""
        splitter = ChannelSplitter(self.channels)
        try:
            async for chunk in audio_chunks:
                if not chunk:
                    continue
                parts = splitter.split(chunk)
                for lane in lanes:
                    if parts[lane.channel]:
                        await lane.conn.send(parts[lane.channel])
                        lane.last_send = time.monotonic()
            for lane in lanes:
                lane.finishing = True
                await lane.conn.finish()
        except Exception as exc:
            errors.append(exc)
            for lane in lanes:
                with contextlib.suppress(Exception):
                    await lane.conn.close()
            raise

    async def _keepalive(self, lane: _Lane, pump: asyncio.Task) -> None:
        """Bridge audio pauses on one connection so Deepgram doesn't time it out."""
        if self._keepalive_s <= 0:
            return
        try:
            while not pump.done():
                await asyncio.sleep(self._keepalive_s / 2)
                if not pump.done() and time.monotonic() - lane.last_send >= self._keepalive_s:
                    await lane.conn.keep_alive()
                    lane.last_send = time.monotonic()
        except Exception as exc:  # not fatal by itself, but never silent (type only)
            log.warning("Flux %s keep-alive failed: %s", lane.speaker, type(exc).__name__)
