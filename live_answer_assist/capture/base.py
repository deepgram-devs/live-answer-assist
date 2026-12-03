"""Shared shape for audio sources (replay, live). Capture implementations only depend on this."""

from __future__ import annotations

from typing import AsyncIterator, Protocol, runtime_checkable

REP_CHANNEL = 0
CUSTOMER_CHANNEL = 1


@runtime_checkable
class AudioSource(Protocol):
    """Yields interleaved 16-bit little-endian stereo PCM: ch0 = rep, ch1 = customer."""

    sample_rate: int
    channels: int
    encoding: str

    def chunks(self) -> AsyncIterator[bytes]:
        """Async iterator over raw PCM chunks."""
        ...

    def close(self) -> None:
        """Release resources (no-op if nothing to release)."""
        ...
