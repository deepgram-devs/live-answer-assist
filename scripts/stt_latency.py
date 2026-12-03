"""Nova vs Flux turn-finalization latency on a replayed WAV (opt-in, real Deepgram calls; never
part of pytest).

Usage:
    .venv/bin/python scripts/stt_latency.py CALL.wav [--stt nova|flux|both] [--chunk-ms 100]

The WAV is replayed at real-time pace (like `--replay`). For every finished customer turn it
reports: audio time of the turn's last word end -> wall-clock arrival of the final
(utterance_end) event, then p50/p95 per engine. The last word end always comes from the raw
messages' word timings (Nova: the last final Results; Flux: the EndOfTurn, or the turn's last
Update when the EndOfTurn has no words). A turn with no timed word would fall back to the
event's window end (which includes silence): such turns are counted and listed as
"fallback", and left out of the percentiles.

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
from collections import deque
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"websockets\..*")

from live_answer_assist.capture.replay import ReplayCapture  # noqa: E402
from live_answer_assist.engine.flux import FluxConnection, FluxStt  # noqa: E402
from live_answer_assist.engine.stt import DeepgramConnection, DeepgramStt  # noqa: E402

CUSTOMER_CHANNEL = 1


def _last_word_end(words: Any) -> float | None:
    ends = [w.get("end") for w in words or [] if isinstance(w, dict) and w.get("end") is not None]
    return float(ends[-1]) if ends else None


class WordEndTap:
    """Wraps a Nova connection; remembers the newest finalized word end per channel, until a
    turn's final event uses it."""

    def __init__(self, conn: Any, last_word_end: dict[int, float | None]) -> None:
        self._conn = conn
        self._ends = last_word_end

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    async def messages(self) -> AsyncIterator[dict[str, Any]]:
        async for message in self._conn.messages():
            if message.get("type") == "Results" and message.get("is_final"):
                channel = (message.get("channel_index") or [0])[0]
                alts = (message.get("channel") or {}).get("alternatives") or [{}]
                end = _last_word_end(alts[0].get("words"))
                if end is not None:
                    self._ends[channel] = end
            yield message


class FluxWordEndTap:
    """Wraps one Flux connection; queues each emitted turn's last timed word end (None if the
    turn has none), mirroring when FluxTurnAssembler emits a final."""

    def __init__(self, conn: Any, ends: deque[float | None]) -> None:
        self._conn = conn
        self._ends = ends
        self._open = False  # the turn has text (an EndOfTurn will emit a final)
        self._update_end: float | None = None  # last timed word end of this turn's Updates

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    async def messages(self) -> AsyncIterator[dict[str, Any]]:
        async for message in self._conn.messages():
            if message.get("type") == "TurnInfo":
                self._note(message)
            yield message

    def _note(self, message: dict[str, Any]) -> None:
        text = str(message.get("transcript") or "").strip()
        end = _last_word_end(message.get("words"))
        if message.get("event") == "EndOfTurn":
            if text:
                self._ends.append(end)
            elif self._open:  # empty EndOfTurn: the assembler commits the last Update
                self._ends.append(self._update_end)
            self._open, self._update_end = False, None
        elif text and message.get("event") != "TurnResumed":
            self._open = True
            if end is not None:
                self._update_end = end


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
                 last_word_end: dict[int, float | None], flux_ends: deque[float | None]) -> Any:
    if engine == "flux":
        lanes: list[int] = []  # FluxStt opens one connection per channel, in channel order
        customer_lane = CUSTOMER_CHANNEL if capture.channels == 2 else 0

        def flux_factory(options: dict[str, Any]) -> Any:
            conn = FluxConnection(key, options)
            lanes.append(len(lanes))
            return FluxWordEndTap(conn, flux_ends) if lanes[-1] == customer_lane else conn

        return FluxStt(api_key=key, sample_rate=capture.sample_rate, channels=capture.channels,
                       connection_factory=flux_factory)
    factory: Callable[[dict[str, Any]], Any] = (
        lambda options: WordEndTap(DeepgramConnection(key, options), last_word_end)
    )
    return DeepgramStt(api_key=key, sample_rate=capture.sample_rate, channels=capture.channels,
                       connection_factory=factory)


def turn_word_end(engine: str, channel: int, last_word_end: dict[int, float | None],
                  flux_ends: deque[float | None]) -> float | None:
    """The finished turn's last timed word end (consumed), or None if it had none."""
    if engine == "flux":
        return flux_ends.popleft() if flux_ends else None
    return last_word_end.pop(channel, None)


async def measure(engine: str, wav: Path, key: str, chunk_ms: int) -> tuple[list[float], int]:
    """Latencies (ms) of the customer turns of one replay through `engine` that have word
    timings, and the number of turns without (fallback: not measured)."""
    capture = ReplayCapture(wav, chunk_ms=chunk_ms)
    last_word_end: dict[int, float | None] = {}
    flux_ends: deque[float | None] = deque()
    adapter = make_adapter(engine, key, capture, last_word_end, flux_ends)
    channel = CUSTOMER_CHANNEL if capture.channels == 2 else 0
    t0: list[float] = []
    out: list[float] = []
    fallback = 0
    print(f"\n{engine}: replaying {wav.name} at real-time pace…")
    async for event in adapter.stream(timed(capture.chunks(), t0)):
        if event.speaker != "customer" or not event.utterance_end or not t0:
            continue
        arrived = time.monotonic() - t0[0]
        word_end = turn_word_end(engine, channel, last_word_end, flux_ends)
        words = len(event.text.split())
        if word_end is None:
            fallback += 1
            print(f"  turn ends ~{event.end:6.2f}s  fallback (no word timings, not measured)  "
                  f"({words} words)")
            continue
        latency_ms = (arrived - word_end) * 1000
        out.append(latency_ms)
        print(f"  turn ends {word_end:7.2f}s  final +{latency_ms:6.0f} ms  ({words} words)")
    return out, fallback


def summary(engine: str, values: list[float], fallback: int = 0) -> str:
    skipped = f"  fallback {fallback} (not measured)"
    if not values:
        return f"{engine:5}  no measured customer turns{skipped}"
    return (f"{engine:5}  turns {len(values):3}  p50 {percentile(values, 50):6.0f} ms  "
            f"p95 {percentile(values, 95):6.0f} ms  mean {statistics.fmean(values):6.0f} ms"
            f"{skipped}")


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
    print("\ncustomer's last word end -> final event (wall clock):")
    for engine, (values, fallback) in results.items():
        print("  " + summary(engine, values, fallback))
    return 0


if __name__ == "__main__":
    sys.exit(main())
