"""Tests for LiveCapture with a fake sounddevice module (no real audio devices)."""

from __future__ import annotations

import asyncio
import struct
import threading
from typing import Any

import pytest

from live_answer_assist.capture.base import AudioSource
from live_answer_assist.capture.live import (
    LiveCapture,
    downmix_stereo,
    interleave,
    list_input_devices,
)

RATE = 16000
CHUNK_MS = 10  # 160 frames per chunk keeps tests small
FRAMES = RATE * CHUNK_MS // 1000

DEVICES = [
    {"name": "MacBook Pro Microphone", "max_input_channels": 1},
    {"name": "MacBook Pro Speakers", "max_input_channels": 0},
    {"name": "BlackHole 2ch", "max_input_channels": 2},
    {"name": "USB Headset Mic", "max_input_channels": 1},
]


class FakeStream:
    """Records constructor args; tests call ``feed`` to simulate PortAudio callbacks."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.started = False
        self.stopped = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True

    def feed(self, samples: list[int]) -> None:
        """Invoke the callback with int16 samples (interleaved if multi-channel)."""
        data = struct.pack(f"<{len(samples)}h", *samples)
        frames = len(samples) // self.kwargs["channels"]
        self.kwargs["callback"](data, frames, None, None)


class FakeSoundDevice:
    """Minimal stand-in for the sounddevice module."""

    def __init__(self, devices: list[dict[str, Any]] | None = None) -> None:
        self.devices = DEVICES if devices is None else devices
        self.streams: list[FakeStream] = []

    def query_devices(self) -> list[dict[str, Any]]:
        return self.devices

    def RawInputStream(self, **kwargs: Any) -> FakeStream:  # noqa: N802 (mirrors sounddevice)
        stream = FakeStream(**kwargs)
        self.streams.append(stream)
        return stream


def unpack(data: bytes) -> tuple[int, ...]:
    return struct.unpack(f"<{len(data) // 2}h", data)


def make_capture(fake: FakeSoundDevice, **kwargs: Any) -> LiveCapture:
    return LiveCapture(sample_rate=RATE, chunk_ms=CHUNK_MS, sd_module=fake, **kwargs)


async def start(capture: LiveCapture) -> tuple[Any, FakeStream, FakeStream]:
    """Start chunks() and return (iterator, mic stream, system stream) once streams are open."""
    agen = capture.chunks()
    first = asyncio.ensure_future(agen.__anext__())
    for _ in range(5):
        await asyncio.sleep(0)
    mic, system = capture._sd.streams  # opened in order: mic, system
    return (agen, first), mic, system


async def next_chunk(pending: asyncio.Future) -> bytes:
    return await asyncio.wait_for(pending, timeout=1.0)


def test_satisfies_audio_source_protocol() -> None:
    capture = make_capture(FakeSoundDevice())
    assert isinstance(capture, AudioSource)
    assert capture.channels == 2
    assert capture.encoding == "linear16"
    assert capture.sample_rate == RATE


def test_interleaves_mic_on_ch0_and_system_on_ch1() -> None:
    async def run() -> tuple[bytes, FakeStream, FakeStream]:
        capture = make_capture(FakeSoundDevice(), system_device="BlackHole")
        (agen, first), mic, system = await start(capture)
        assert mic.kwargs["channels"] == 1 and mic.kwargs["device"] is None
        assert mic.kwargs["dtype"] == "int16" and mic.kwargs["samplerate"] == RATE
        system.feed([r * 2 for r in range(FRAMES) for _ in (0, 1)])  # stereo L == R
        # Feed the mic from a real thread, like PortAudio would.
        thread = threading.Thread(target=mic.feed, args=([-(i + 1) for i in range(FRAMES)],))
        thread.start()
        thread.join()
        chunk = await next_chunk(first)
        capture.close()
        await agen.aclose()
        return chunk, mic, system

    chunk, mic, system = asyncio.run(run())
    samples = unpack(chunk)
    assert len(samples) == FRAMES * 2
    assert samples[0::2] == tuple(-(i + 1) for i in range(FRAMES))
    assert samples[1::2] == tuple(i * 2 for i in range(FRAMES))
    assert mic.stopped and mic.closed and system.stopped and system.closed


def test_stereo_system_device_is_downmixed_by_averaging() -> None:
    async def run() -> bytes:
        capture = make_capture(FakeSoundDevice())
        (agen, first), mic, system = await start(capture)
        assert system.kwargs["channels"] == 2
        mic.feed([0] * FRAMES)
        system.feed([100, 300] * FRAMES)
        chunk = await next_chunk(first)
        capture.close()
        await agen.aclose()
        return chunk

    samples = unpack(asyncio.run(run()))
    assert set(samples[1::2]) == {200}
    assert set(samples[0::2]) == {0}


def test_mono_system_device_is_passed_through() -> None:
    devices = [
        {"name": "Mic", "max_input_channels": 1},
        {"name": "Loopback Mono", "max_input_channels": 1},
    ]

    async def run() -> bytes:
        capture = make_capture(FakeSoundDevice(devices), system_device="loopback")
        (agen, first), mic, system = await start(capture)
        assert system.kwargs["channels"] == 1
        mic.feed([1] * FRAMES)
        system.feed([7] * FRAMES)
        chunk = await next_chunk(first)
        capture.close()
        await agen.aclose()
        return chunk

    samples = unpack(asyncio.run(run()))
    assert set(samples[0::2]) == {1} and set(samples[1::2]) == {7}


def test_waits_for_both_sides_within_lag_window() -> None:
    async def run() -> bool:
        capture = make_capture(FakeSoundDevice(), max_lag_ms=50)
        (agen, first), mic, system = await start(capture)
        mic.feed([5] * FRAMES * 3)  # 30 ms ahead: still within the 50 ms window
        for _ in range(5):
            await asyncio.sleep(0)
        waiting = not first.done()
        capture.close()
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(first, 1.0)
        return waiting

    assert asyncio.run(run())


def test_pads_lagging_customer_side_with_silence() -> None:
    async def run() -> list[bytes]:
        capture = make_capture(FakeSoundDevice(), max_lag_ms=20)
        (agen, first), mic, system = await start(capture)
        mic.feed([9] * FRAMES * 4)  # 40 ms of rep audio, no customer audio at all
        chunks = [await next_chunk(first)]
        chunks.append(await asyncio.wait_for(agen.__anext__(), 1.0))
        capture.close()
        await agen.aclose()
        return chunks

    for chunk in asyncio.run(run()):
        samples = unpack(chunk)
        assert set(samples[0::2]) == {9}
        assert set(samples[1::2]) == {0}


def test_pads_lagging_rep_side_with_partial_data_then_silence() -> None:
    async def run() -> bytes:
        devices = [
            {"name": "Mic", "max_input_channels": 1},
            {"name": "BlackHole 1ch", "max_input_channels": 1},
        ]
        capture = make_capture(FakeSoundDevice(devices), max_lag_ms=20)
        (agen, first), mic, system = await start(capture)
        mic.feed([3] * (FRAMES // 2))  # half a chunk of rep audio
        system.feed([4] * FRAMES * 3)  # customer runs 30 ms ahead
        chunk = await next_chunk(first)
        capture.close()
        await agen.aclose()
        return chunk

    samples = unpack(asyncio.run(run()))
    rep = samples[0::2]
    assert rep[: FRAMES // 2] == (3,) * (FRAMES // 2)
    assert rep[FRAMES // 2 :] == (0,) * (FRAMES - FRAMES // 2)
    assert set(samples[1::2]) == {4}


def test_close_ends_iteration_and_stops_streams() -> None:
    async def run() -> tuple[FakeStream, FakeStream]:
        capture = make_capture(FakeSoundDevice())
        (agen, first), mic, system = await start(capture)
        capture.close()
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(first, 1.0)
        capture.close()  # idempotent
        return mic, system

    mic, system = asyncio.run(run())
    for stream in (mic, system):
        assert stream.started and stream.stopped and stream.closed


def test_data_after_close_is_ignored() -> None:
    async def run() -> None:
        capture = make_capture(FakeSoundDevice())
        (agen, first), mic, system = await start(capture)
        capture.close()
        mic.feed([1] * FRAMES)  # late PortAudio callback must not raise
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(first, 1.0)

    asyncio.run(run())


def test_device_lookup_by_name_and_index() -> None:
    fake = FakeSoundDevice()
    capture = make_capture(fake, mic_device="usb headset", system_device=2)
    assert capture.mic_device == (3, "USB Headset Mic", 1)
    assert capture.system_device == (2, "BlackHole 2ch", 2)

    capture = make_capture(fake, mic_device=0)
    assert capture.mic_device == (0, "MacBook Pro Microphone", 1)
    assert capture.system_device[1] == "BlackHole 2ch"


def test_mic_device_index_and_name_passed_to_stream() -> None:
    async def run() -> tuple[FakeStream, FakeStream]:
        capture = make_capture(FakeSoundDevice(), mic_device="USB")
        (agen, first), mic, system = await start(capture)
        capture.close()
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(first, 1.0)
        return mic, system

    mic, system = asyncio.run(run())
    assert mic.kwargs["device"] == 3
    assert system.kwargs["device"] == 2
    assert mic.kwargs["blocksize"] == FRAMES


def test_missing_blackhole_error_mentions_blackhole_and_list_devices() -> None:
    fake = FakeSoundDevice([{"name": "MacBook Pro Microphone", "max_input_channels": 1}])
    with pytest.raises(ValueError) as exc:
        make_capture(fake)
    message = str(exc.value)
    assert "BlackHole" in message
    assert "--list-devices" in message


def test_unknown_mic_and_output_only_index_rejected() -> None:
    fake = FakeSoundDevice()
    with pytest.raises(ValueError, match="--list-devices"):
        make_capture(fake, mic_device="nonexistent")
    with pytest.raises(ValueError, match="index 1"):
        make_capture(fake, mic_device=1)  # speakers: no inputs


def test_list_input_devices_skips_output_only() -> None:
    assert list_input_devices(FakeSoundDevice()) == [
        (0, "MacBook Pro Microphone", 1),
        (2, "BlackHole 2ch", 2),
        (3, "USB Headset Mic", 1),
    ]


async def start_solo(capture: LiveCapture) -> tuple[Any, asyncio.Future, FakeStream]:
    """Start chunks() in solo mode and return (iterator, first chunk future, the mic stream)."""
    agen = capture.chunks()
    first = asyncio.ensure_future(agen.__anext__())
    for _ in range(5):
        await asyncio.sleep(0)
    (mic,) = capture._sd.streams
    return agen, first, mic


def test_mic_as_customer_needs_no_system_device() -> None:
    fake = FakeSoundDevice([{"name": "MacBook Pro Microphone", "max_input_channels": 1}])
    capture = make_capture(fake, mic_as_customer=True)
    assert capture.system_device is None
    assert capture.channels == 2


def test_mic_as_customer_rejects_system_device() -> None:
    with pytest.raises(ValueError, match="system device"):
        make_capture(FakeSoundDevice(), mic_as_customer=True, system_device="BlackHole")


def test_mic_as_customer_routes_mic_to_customer_channel() -> None:
    async def run() -> tuple[list[bytes], FakeStream]:
        capture = make_capture(FakeSoundDevice(), mic_as_customer=True, mic_device="USB")
        agen, first, mic = await start_solo(capture)
        assert mic.kwargs["device"] == 3 and mic.kwargs["channels"] == 1
        assert mic.kwargs["blocksize"] == FRAMES
        mic.feed([i + 1 for i in range(FRAMES)])
        chunks = [await next_chunk(first)]
        mic.feed([7] * FRAMES)
        chunks.append(await asyncio.wait_for(agen.__anext__(), 1.0))
        capture.close()
        await agen.aclose()
        return chunks, mic

    chunks, mic = asyncio.run(run())
    first = unpack(chunks[0])
    assert len(first) == FRAMES * 2
    assert set(first[0::2]) == {0}  # rep channel is silence
    assert first[1::2] == tuple(i + 1 for i in range(FRAMES))
    assert set(unpack(chunks[1])[1::2]) == {7}
    assert mic.started and mic.stopped and mic.closed


def test_mic_as_customer_default_mic_and_no_runaway_silence() -> None:
    async def run() -> tuple[int, bool, bool]:
        capture = make_capture(FakeSoundDevice(), mic_as_customer=True, max_lag_ms=0)
        agen, first, mic = await start_solo(capture)
        assert mic.kwargs["device"] is None
        for _ in range(5):
            await asyncio.sleep(0)
        idle = not first.done()  # no mic data: nothing is emitted
        mic.feed([5] * FRAMES * 3)
        count = 0
        await next_chunk(first)
        count += 1
        while True:
            try:
                await asyncio.wait_for(agen.__anext__(), 0.05)
            except asyncio.TimeoutError:
                break
            count += 1
        capture.close()
        await agen.aclose()
        return count, idle, mic.closed

    count, idle, closed = asyncio.run(run())
    assert idle
    assert count == 3  # exactly the chunks the mic delivered
    assert closed


def test_helpers() -> None:
    stereo = struct.pack("<4h", -100, 100, 32767, 32767)
    assert unpack(downmix_stereo(stereo)) == (0, 32767)
    rep = struct.pack("<2h", 1, 2)
    cust = struct.pack("<2h", 3, 4)
    assert unpack(interleave(rep, cust)) == (1, 3, 2, 4)


def test_invalid_chunk_ms() -> None:
    with pytest.raises(ValueError):
        LiveCapture(chunk_ms=0, sd_module=FakeSoundDevice())
