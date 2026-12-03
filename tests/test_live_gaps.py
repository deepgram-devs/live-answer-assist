"""Extra LiveCapture gap tests: open failure cleanup, burst delivery (slow loop), odd downmix."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from live_answer_assist.capture.live import downmix_stereo
from tests.test_live import FRAMES, FakeSoundDevice, FakeStream, make_capture, unpack


class FailingSecondOpen(FakeSoundDevice):
    """Simulates PortAudio rejecting the system device (e.g. unsupported sample rate)."""

    def RawInputStream(self, **kwargs: Any) -> FakeStream:  # noqa: N802
        if self.streams:
            raise RuntimeError("Invalid sample rate")
        return super().RawInputStream(**kwargs)


def test_open_failure_on_system_stream_closes_mic_stream() -> None:
    fake = FailingSecondOpen()
    capture = make_capture(fake)

    async def run() -> None:
        with pytest.raises(RuntimeError, match="sample rate"):
            async for _ in capture.chunks():
                pass

    asyncio.run(run())
    (mic,) = fake.streams
    assert mic.started and mic.stopped and mic.closed


def test_burst_of_callbacks_before_loop_runs_yields_all_chunks_in_order() -> None:
    fake = FakeSoundDevice()
    capture = make_capture(fake)

    async def run() -> list[bytes]:
        agen = capture.chunks()
        first = asyncio.ensure_future(agen.__anext__())
        for _ in range(5):
            await asyncio.sleep(0)
        mic, system = fake.streams
        for i in range(5):  # loop stalls: 5 chunks queue up per side
            mic.feed([i + 1] * FRAMES)
            system.feed([-(i + 1)] * FRAMES * 2)
        out = [await asyncio.wait_for(first, 1.0)]
        for _ in range(4):
            out.append(await asyncio.wait_for(agen.__anext__(), 1.0))
        capture.close()
        await agen.aclose()
        return out

    chunks = asyncio.run(run())
    for i, chunk in enumerate(chunks):
        samples = unpack(chunk)
        assert samples[0::2] == (i + 1,) * FRAMES
        assert samples[1::2] == (-(i + 1),) * FRAMES


def test_downmix_ignores_trailing_partial_frame() -> None:
    import struct

    data = struct.pack("<5h", 10, 20, -4, -6, 99) + b"\x01"
    assert unpack(downmix_stereo(data)) == (15, -5)
