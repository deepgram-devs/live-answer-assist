"""Latency budget through the real wiring, with no network.

ReplayCapture (real-time pacing) -> DeepgramStt with a fake connection -> Core -> CardPipeline
(real parsing + real allowlist/commitment guards) with a FakeLlm that sleeps like a fast model.
The engine's own overhead (card latency minus simulated LLM time) must stay small, so the ~3 s
DoD budget is spent on Deepgram and the LLM, not on our code.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import wave
from pathlib import Path
from typing import Any

import pytest

from live_answer_assist.capture.replay import ReplayCapture
from live_answer_assist.engine.answer import CardPipeline, Prompts, parse_card
from live_answer_assist.engine.core import Core
from live_answer_assist.engine.guards import check_card
from live_answer_assist.engine.sources import Allowlist, load_sources
from live_answer_assist.engine.stt import DeepgramStt
from live_answer_assist.events import CardEvent
from tests.fakes import critic_json, instructions_text

REPO = Path(__file__).resolve().parent.parent
KEYTERM = "https://developers.deepgram.com/docs/keyterm"
WRITER_SYS = "WRITER"
CRITIC_SYS = "CRITIC"
WRITER_OUT = (
    "QUESTION: Are keyword boosts still right on Nova-3?\n"
    "SAY THIS: On Nova-3, use Keyterm Prompting instead of keyword boosts; pass your product "
    "names as keyterms.\n"
    f"LINKS:\n- Keyterm Prompting — {KEYTERM}\nCONFIDENCE: High — none"
)
CRITIC_OUT = critic_json()

RATE = 16000
AUDIO_S = 1.5
CHUNK_MS = 20
WRITER_S = 0.3
CRITIC_S = 0.2
LLM_S = WRITER_S + CRITIC_S
STT_LAG_S = 0.05  # simulated Deepgram delay after the audio of the utterance has been sent
# (channel, text, audio end time in seconds)
UTTERANCES = [
    (0, "Any questions so far?", 0.2),
    (1, "Should we still use keyword boosts on Nova-3?", 0.5),
]
MAX_OVERHEAD_MS = 150.0
MAX_CHECKS_MS = 20.0


def _write_silence_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(b"\x00\x00" * 2 * int(RATE * AUDIO_S))


def _results(channel: int, text: str, end: float) -> dict[str, Any]:
    return {
        "type": "Results",
        "channel_index": [channel, 2],
        "start": max(0.0, end - 1.0),
        "duration": min(1.0, end),
        "is_final": True,
        "speech_final": True,
        "channel": {"alternatives": [{"transcript": text}]},
    }


class TimedConnection:
    """Fake ``SttConnection``: emits each scripted utterance once its audio has been sent.

    Audio time is derived from the bytes actually sent, so replay pacing drives the timing.
    """

    def __init__(self, sample_rate: int, channels: int) -> None:
        self._bytes_per_s = sample_rate * channels * 2
        self._script = list(UTTERANCES)
        self._queue: asyncio.Queue = asyncio.Queue()
        self._sent = 0
        self._timers: list[asyncio.TimerHandle] = []
        self.opened = self.finished = 0.0
        self.emitted: dict[str, float] = {}

    async def open(self) -> None:
        self.opened = time.monotonic()

    async def send(self, audio: bytes) -> None:
        self._sent += len(audio)
        audio_s = self._sent / self._bytes_per_s
        loop = asyncio.get_running_loop()
        while self._script and self._script[0][2] <= audio_s:
            channel, text, end = self._script.pop(0)
            self._timers.append(loop.call_later(STT_LAG_S, self._emit, channel, text, end))

    def _emit(self, channel: int, text: str, end: float) -> None:
        self.emitted[text] = time.monotonic()
        self._queue.put_nowait(_results(channel, text, end))

    async def keep_alive(self) -> None:
        pass

    async def finish(self) -> None:
        self.finished = time.monotonic()
        loop = asyncio.get_running_loop()
        loop.call_later(STT_LAG_S * 2, self._queue.put_nowait, None)

    async def messages(self):
        while (message := await self._queue.get()) is not None:
            yield message

    async def close(self) -> None:
        for timer in self._timers:
            timer.cancel()
        self._queue.put_nowait(None)


class SleepyLlm:
    """FakeLlm-style client that sleeps like a fast model and records the time spent."""

    def __init__(self) -> None:
        self.slept_s = 0.0

    async def complete(
        self, *, model: str, system: Any, user: str, max_tokens: int, **_opts: Any
    ) -> str:
        is_writer = instructions_text(system) == WRITER_SYS
        delay = WRITER_S if is_writer else CRITIC_S
        await asyncio.sleep(delay)
        self.slept_s += delay
        if not is_writer:
            return CRITIC_OUT
        return WRITER_OUT if "keyword boosts" in user else "NO_CARD"


class TimedPipeline:
    """Delegates to the real pipeline and keeps each run's timings."""

    def __init__(self, inner: CardPipeline) -> None:
        self._inner = inner
        self.timings: list[dict[str, float]] = []

    async def run(self, conversation: str, utterance: str, answered=None):
        result = await self._inner.run(conversation, utterance, answered)
        self.timings.append(dict(result.timings))
        return result


@pytest.fixture(scope="module")
def run_result(tmp_path_factory):
    wav = tmp_path_factory.mktemp("latency") / "call.wav"
    _write_silence_wav(wav)
    allowlist = Allowlist(load_sources(REPO / "sources.csv"))
    llm = SleepyLlm()
    pipeline = TimedPipeline(
        CardPipeline(
            llm,
            knowledge_text="[S1] knowledge",
            prompts=Prompts(writer=WRITER_SYS, critic=CRITIC_SYS),
            checker=lambda say, links: check_card(say, links, allowlist),
        )
    )
    capture = ReplayCapture(wav, chunk_ms=CHUNK_MS)
    conns: list[TimedConnection] = []

    def factory(options: dict[str, Any]) -> TimedConnection:
        conns.append(TimedConnection(options["sample_rate"], options["channels"]))
        return conns[0]

    stt = DeepgramStt(
        api_key="", sample_rate=capture.sample_rate, channels=capture.channels,
        connection_factory=factory,
    )

    async def main() -> list[tuple[CardEvent, float]]:
        shown: list[tuple[CardEvent, float]] = []
        async with contextlib.aclosing(stt.stream(capture.chunks())) as transcripts:
            async with contextlib.aclosing(Core(pipeline).run(transcripts)) as cards:
                async for card in cards:
                    shown.append((card, time.monotonic()))
        return shown

    started = time.monotonic()
    shown = asyncio.run(asyncio.wait_for(main(), timeout=5))
    wall_s = time.monotonic() - started
    return {"shown": shown, "conn": conns[0], "llm": llm, "pipeline": pipeline, "wall_s": wall_s}


def test_one_card_for_the_customer_question(run_result):
    shown = run_result["shown"]
    assert len(shown) == 1
    card = shown[0][0]
    assert [link.url for link in card.links] == [KEYTERM]
    assert run_result["llm"].slept_s == pytest.approx(LLM_S)


def test_card_latency_is_llm_time_plus_small_overhead(run_result):
    card, shown_at = run_result["shown"][0]
    llm_ms = LLM_S * 1000.0
    assert llm_ms <= card.latency_ms < llm_ms + MAX_OVERHEAD_MS
    # End to end: STT message emitted -> card handed to the display.
    emitted = run_result["conn"].emitted[UTTERANCES[1][1]]
    end_to_end_ms = (shown_at - emitted) * 1000.0
    assert end_to_end_ms - llm_ms < MAX_OVERHEAD_MS


def test_pipeline_overhead_checks_and_parsing_are_fast(run_result):
    timings = run_result["pipeline"].timings
    card_runs = [t for t in timings if "critic_ms" in t]
    assert len(card_runs) == 1
    t = card_runs[0]
    assert t["checks_ms"] < MAX_CHECKS_MS
    assert t["total_ms"] - LLM_S * 1000.0 < MAX_OVERHEAD_MS
    started = time.perf_counter()
    assert parse_card(WRITER_OUT) is not None
    assert (time.perf_counter() - started) * 1000.0 < MAX_CHECKS_MS


def test_replay_pacing_matches_audio_duration(run_result):
    conn = run_result["conn"]
    # The last chunk is released one chunk before the end of the audio.
    paced_s = conn.finished - conn.opened + CHUNK_MS / 1000.0
    assert paced_s == pytest.approx(AUDIO_S, abs=0.1)
    assert run_result["wall_s"] < AUDIO_S + 0.5
