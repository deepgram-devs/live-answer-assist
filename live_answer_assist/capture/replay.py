"""Replay capture: streams a WAV file as stereo PCM (ch0 = rep, ch1 = customer) at real-time pace.

A stereo WAV is passed through unchanged. A mono WAV is treated as customer-only: the rep channel
is filled with silence.
"""

from __future__ import annotations

import asyncio
import time
import wave
from pathlib import Path
from typing import AsyncIterator, Awaitable, Callable

SAMPLE_WIDTH = 2  # bytes per sample (16-bit)
OUT_CHANNELS = 2


def mono_to_stereo(mono: bytes) -> bytes:
    """Interleave 16-bit mono PCM as stereo with a silent rep channel (ch0) and customer on ch1."""
    out = bytearray(len(mono) * 2)
    out[2::4] = mono[0::2]
    out[3::4] = mono[1::2]
    return bytes(out)


class ReplayCapture:
    """Audio source that replays a 16-bit mono or stereo WAV file with real-time pacing."""

    encoding = "linear16"
    channels = OUT_CHANNELS

    def __init__(
        self,
        path: str | Path,
        chunk_ms: int = 100,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
    ) -> None:
        if chunk_ms <= 0:
            raise ValueError(f"chunk_ms must be positive, got {chunk_ms}")
        self.path = Path(path)
        self.chunk_ms = chunk_ms
        self._clock = clock
        self._sleep = sleep
        self.sample_rate, self._in_channels = self._read_header()
        self.frames_per_chunk = max(1, self.sample_rate * chunk_ms // 1000)
        self._closed = False

    def _read_header(self) -> tuple[int, int]:
        """Validate the WAV header and return (sample_rate, channels)."""
        if not self.path.is_file():
            raise FileNotFoundError(f"replay file not found: {self.path}")
        try:
            with wave.open(str(self.path), "rb") as wav:
                channels = wav.getnchannels()
                width = wav.getsampwidth()
                rate = wav.getframerate()
        except (wave.Error, EOFError) as exc:
            raise ValueError(f"{self.path}: not a readable PCM WAV file ({exc})") from exc
        if channels not in (1, 2):
            raise ValueError(
                f"{self.path}: unsupported channel count {channels} "
                "(expected 1 = customer-only or 2 = rep/customer)"
            )
        if width != SAMPLE_WIDTH:
            raise ValueError(
                f"{self.path}: unsupported sample width {width * 8}-bit (expected 16-bit PCM)"
            )
        return rate, channels

    @property
    def chunk_duration(self) -> float:
        """Duration of one full chunk in seconds."""
        return self.frames_per_chunk / self.sample_rate

    async def chunks(self) -> AsyncIterator[bytes]:
        """Yield stereo PCM chunks; chunk N is yielded no earlier than start + N * chunk_duration."""
        start = self._clock()
        with wave.open(str(self.path), "rb") as wav:
            index = 0
            while not self._closed:
                data = wav.readframes(self.frames_per_chunk)
                if not data:
                    return
                delay = start + index * self.chunk_duration - self._clock()
                if delay > 0:
                    await self._sleep(delay)
                if self._in_channels == 1:
                    data = mono_to_stereo(data)
                yield data
                index += 1

    def close(self) -> None:
        """Stop any in-progress replay after the current chunk."""
        self._closed = True
