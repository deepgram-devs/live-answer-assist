"""Nova vs Flux turn-finalization latency on a replayed WAV (opt-in, real Deepgram calls; never
part of pytest).

Usage:
    .venv/bin/python scripts/stt_latency.py CALL.wav [--stt nova|flux|both] [--chunk-ms 100]

The WAV is replayed at real-time pace (like `--replay`). For every finished customer turn it
reports: audio time of the turn's last word end -> wall-clock arrival of the final
(utterance_end) event, then p50/p95 per engine. Nova's last word end comes from the raw
Results words (its event `end` is the segment window, which includes endpointing silence);
Flux's comes from the event (word timings).

Replay sends chunk N at start + N * chunk, i.e. up to one chunk earlier than a live microphone
would, so both engines' numbers are understated by up to `--chunk-ms` equally.

Reads DEEPGRAM_API_KEY from the environment (never printed). Each run streams the WAV once per
engine (Flux: two connections, rep + customer), billed as normal streaming audio.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import statistics
import sys
import time
import warnings
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"websockets\..*")

from dg_link_helper.capture.replay import ReplayCapture  # noqa: E402
from dg_link_helper.engine.flux import FluxStt  # noqa: E402
from dg_link_helper.engine.stt import DeepgramConnection, DeepgramStt  # noqa: E402

CUSTOMER_CHANNEL = 1


class WordEndTap:
    """Wraps a Nova connection; remembers the last finalized word end per channel."""

    def __init__(self, conn: Any, last_word_end: dict[int, float]) -> None:
        self._conn = conn
        self._ends = last_word_end

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    async def messages(self) -> AsyncIterator[dict[str, Any]]:
        async for message in self._conn.messages():
            if message.get("type") == "Results" and message.get("is_final"):
                channel = (message.get("channel_index") or [0])[0]
                alts = (message.get("channel") or {}).get("alternatives") or [{}]
                ends = [w.get("end") for w in alts[0].get("words") or [] if w.get("end")]
                if ends:
                    self._ends[channel] = float(ends[-1])
            yield message


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile of a non-empty list."""
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * pct // 100))
    return ordered[int(rank) - 1]


async def timed(chunks: AsyncIterator[bytes], t0: list[float]) -> AsyncIterator[bytes]:
    """Pass chunks through; record the wall clock at the first one (audio time 0)."""
    async for chunk in chunks:
        if not t0:
            t0.append(time.monotonic())
        yield chunk


def make_adapter(engine: str, key: str, capture: ReplayCapture,
                 last_word_end: dict[int, float]) -> Any:
    if engine == "flux":
        return FluxStt(api_key=key, sample_rate=capture.sample_rate, channels=capture.channels)
    factory: Callable[[dict[str, Any]], Any] = (
        lambda options: WordEndTap(DeepgramConnection(key, options), last_word_end)
    )
    return DeepgramStt(api_key=key, sample_rate=capture.sample_rate, channels=capture.channels,
                       connection_factory=factory)


async def measure(engine: str, wav: Path, key: str, chunk_ms: int) -> list[float]:
    """Latencies (ms) of every customer turn of one replay through `engine`."""
    capture = ReplayCapture(wav, chunk_ms=chunk_ms)
    last_word_end: dict[int, float] = {}
    adapter = make_adapter(engine, key, capture, last_word_end)
    t0: list[float] = []
    out: list[float] = []
    print(f"\n{engine}: replaying {wav.name} at real-time pace…")
    async for event in adapter.stream(timed(capture.chunks(), t0)):
        if event.speaker != "customer" or not event.utterance_end or not t0:
            continue
        arrived = time.monotonic() - t0[0]
        word_end = event.end if engine == "flux" else last_word_end.get(CUSTOMER_CHANNEL, event.end)
        latency_ms = (arrived - word_end) * 1000
        out.append(latency_ms)
        print(f"  turn ends {word_end:7.2f}s  final +{latency_ms:6.0f} ms  "
              f"({len(event.text.split())} words)")
    return out


def summary(engine: str, values: list[float]) -> str:
    if not values:
        return f"{engine:5}  no customer turns"
    return (f"{engine:5}  turns {len(values):3}  p50 {percentile(values, 50):6.0f} ms  "
            f"p95 {percentile(values, 95):6.0f} ms  mean {statistics.fmean(values):6.0f} ms")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("wav", type=Path, help="16-bit mono (customer) or stereo (rep, customer)")
    parser.add_argument("--stt", choices=("nova", "flux", "both"), default="both")
    parser.add_argument("--chunk-ms", type=int, default=100)
    args = parser.parse_args(argv)
    key = os.environ.get("DEEPGRAM_API_KEY", "").strip()
    if not key:
        print("error: set DEEPGRAM_API_KEY", file=sys.stderr)
        return 2
    engines = ["nova", "flux"] if args.stt == "both" else [args.stt]
    results = {engine: asyncio.run(measure(engine, args.wav, key, args.chunk_ms))
               for engine in engines}
    print("\ncustomer stops talking -> final event (wall clock):")
    for engine, values in results.items():
        print("  " + summary(engine, values))
    return 0


if __name__ == "__main__":
    sys.exit(main())
