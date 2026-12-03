"""Tests for ReplayCapture: WAV -> interleaved stereo PCM chunks with real-time pacing."""

from __future__ import annotations

import asyncio
import struct
import wave
from pathlib import Path

import pytest

from live_answer_assist.capture.base import AudioSource
from live_answer_assist.capture.replay import ReplayCapture, mono_to_stereo

RATE = 16000


def write_wav(path: Path, samples: list[int], channels: int, width: int = 2) -> Path:
    """Write interleaved integer samples to a WAV file."""
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(RATE)
        if width == 2:
            wav.writeframes(struct.pack(f"<{len(samples)}h", *samples))
        else:
            wav.writeframes(bytes(samples))
    return path


class FakeClock:
    """Monotonic clock that only advances when sleep() is awaited (plus optional work time)."""

    def __init__(self, work_per_read: float = 0.0) -> None:
        self.now = 100.0
        self.work_per_read = work_per_read
        self.sleeps: list[float] = []
        self.wake_times: list[float] = []

    def clock(self) -> float:
        self.now += self.work_per_read  # simulated work done since the previous read
        return self.now

    async def sleep(self, delay: float) -> None:
        self.sleeps.append(delay)
        self.now += delay
        self.wake_times.append(self.now)


def collect(capture: ReplayCapture) -> list[bytes]:
    async def run() -> list[bytes]:
        return [chunk async for chunk in capture.chunks()]

    return asyncio.run(run())


def unpack(data: bytes) -> tuple[int, ...]:
    return struct.unpack(f"<{len(data) // 2}h", data)


def make_capture(path: Path, fake: FakeClock | None = None, chunk_ms: int = 100) -> ReplayCapture:
    fake = fake or FakeClock()
    return ReplayCapture(path, chunk_ms=chunk_ms, clock=fake.clock, sleep=fake.sleep)


def test_stereo_passthrough_interleaving(tmp_path: Path) -> None:
    frames = 2500  # 1.5625 chunks of 1600 frames
    samples = []
    for i in range(frames):
        samples += [i % 1000, -(i % 1000) - 1]  # ch0 = rep, ch1 = customer
    path = write_wav(tmp_path / "stereo.wav", samples, channels=2)

    capture = make_capture(path)
    chunks = collect(capture)

    assert capture.sample_rate == RATE
    assert capture.channels == 2
    assert capture.encoding == "linear16"
    assert isinstance(capture, AudioSource)
    data = b"".join(chunks)
    assert data == struct.pack(f"<{len(samples)}h", *samples)
    values = unpack(data)
    assert values[0::2][:3] == (0, 1, 2)
    assert values[1::2][:3] == (-1, -2, -3)


def test_mono_becomes_customer_only(tmp_path: Path) -> None:
    samples = [1000, -2000, 3000, 32767, -32768]
    path = write_wav(tmp_path / "mono.wav", samples, channels=1)

    data = b"".join(collect(make_capture(path)))

    values = unpack(data)
    assert values[0::2] == (0, 0, 0, 0, 0)  # rep silent
    assert values[1::2] == tuple(samples)  # customer = mono


def test_mono_to_stereo_byte_layout() -> None:
    mono = struct.pack("<2h", 0x0102, 0x0304)
    assert mono_to_stereo(mono) == b"\x00\x00\x02\x01\x00\x00\x04\x03"


def test_chunk_count_and_sizes_with_partial_last(tmp_path: Path) -> None:
    frames = 1600 * 3 + 400  # 3 full 100 ms chunks + 25 ms partial
    path = write_wav(tmp_path / "s.wav", [0] * frames * 2, channels=2)

    chunks = collect(make_capture(path))

    assert [len(c) for c in chunks] == [6400, 6400, 6400, 1600]


def test_mono_chunk_sizes_are_stereo(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "m.wav", [0] * 2000, channels=1)

    chunks = collect(make_capture(path))

    assert [len(c) for c in chunks] == [6400, 1600]


def test_pacing_schedules_against_clock(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "s.wav", [0] * (1600 * 4 + 10) * 2, channels=2)
    fake = FakeClock()

    chunks = collect(make_capture(path, fake))

    assert len(chunks) == 5
    # chunk 0 is immediate; chunk N waits until start + N * 0.1
    assert fake.wake_times == pytest.approx([100.1, 100.2, 100.3, 100.4])


def test_pacing_does_not_accumulate_drift(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "s.wav", [0] * (1600 * 4) * 2, channels=2)
    fake = FakeClock(work_per_read=0.01)  # each clock read costs 10 ms

    collect(make_capture(path, fake))

    # sleeps shrink to absorb processing time, so wake-ups stay on the start + N * 0.1 grid
    start = 100.01  # first clock read
    assert fake.wake_times == pytest.approx([start + 0.1, start + 0.2, start + 0.3])
    assert all(s < 0.1 for s in fake.sleeps)


def test_no_sleep_when_behind_schedule(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "s.wav", [0] * (1600 * 3) * 2, channels=2)
    fake = FakeClock(work_per_read=0.5)  # slower than real time

    chunks = collect(make_capture(path, fake))

    assert len(chunks) == 3
    assert fake.sleeps == []


def test_close_stops_replay(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "s.wav", [0] * (1600 * 5) * 2, channels=2)
    capture = make_capture(path)

    async def run() -> int:
        count = 0
        async for _ in capture.chunks():
            count += 1
            if count == 2:
                capture.close()
        return count

    assert asyncio.run(run()) == 2


def test_rejects_8bit_wav(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "eight.wav", [128] * 100, channels=1, width=1)

    with pytest.raises(ValueError, match=r"eight\.wav.*8-bit"):
        ReplayCapture(path)


def test_rejects_three_channels(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "three.wav", [0] * 300, channels=3)

    with pytest.raises(ValueError, match=r"three\.wav.*channel count 3"):
        ReplayCapture(path)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="nope.wav"):
        ReplayCapture(tmp_path / "nope.wav")


def test_not_a_wav(tmp_path: Path) -> None:
    path = tmp_path / "junk.wav"
    path.write_bytes(b"not a wav file at all")

    with pytest.raises(ValueError, match="junk.wav"):
        ReplayCapture(path)
