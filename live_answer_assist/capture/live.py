"""Live capture: mic (rep) + system audio (customer, e.g. BlackHole 2ch) as interleaved stereo PCM.

Two independent sounddevice input streams are opened, each producing mono int16 at the same sample
rate. A stereo system device is downmixed to mono by averaging both channels, so the customer is
heard even if a meeting app pans audio to one side. PortAudio callbacks only copy bytes and hand
them to the asyncio loop with ``call_soon_threadsafe``; pairing and interleaving happen on the loop.

If one side lags the other by more than ``max_lag_ms`` (clock drift, underrun, dead device), the
lagging side is padded with silence so neither speaker's channel ever blocks the other.

Solo test mode (``mic_as_customer=True``) opens only the mic, routed to the customer channel; the
rep channel is silence and customer audio alone paces the output. No system device is needed.
"""

from __future__ import annotations

import asyncio
from array import array
from typing import Any, AsyncIterator

from live_answer_assist.capture.base import CUSTOMER_CHANNEL, REP_CHANNEL

SAMPLE_WIDTH = 2  # bytes per sample (16-bit)
OUT_CHANNELS = 2
SYSTEM_DEVICE_HINT = "BlackHole"

DeviceSpec = int | str | None


def _load_sounddevice() -> Any:
    """Import sounddevice lazily so tests and non-live runs never touch PortAudio."""
    import sounddevice

    return sounddevice


def list_input_devices(sd_module: Any = None) -> list[tuple[int, str, int]]:
    """Return (index, name, max_input_channels) for every device that has inputs."""
    sd = sd_module if sd_module is not None else _load_sounddevice()
    return [
        (index, str(info["name"]), int(info["max_input_channels"]))
        for index, info in enumerate(sd.query_devices())
        if int(info["max_input_channels"]) > 0
    ]


def _resolve_device(
    devices: list[tuple[int, str, int]], spec: int | str, role: str
) -> tuple[int, str, int]:
    """Find an input device by index or case-insensitive name substring."""
    if isinstance(spec, int):
        for device in devices:
            if device[0] == spec:
                return device
        raise ValueError(
            f"{role} device index {spec} is not an input device. "
            "Run with --list-devices to see available inputs."
        )
    needle = spec.lower()
    for device in devices:
        if needle in device[1].lower():
            return device
    raise ValueError(
        f"no {role} input device matching {spec!r}. "
        "Run with --list-devices to see available inputs."
    )


def downmix_stereo(data: bytes) -> bytes:
    """Average interleaved int16 stereo frames into int16 mono."""
    samples = array("h")
    samples.frombytes(data[: len(data) - len(data) % (2 * SAMPLE_WIDTH)])
    left = samples[0::2]
    right = samples[1::2]
    return array("h", [(a + b) // 2 for a, b in zip(left, right)]).tobytes()


def interleave(rep: bytes, customer: bytes) -> bytes:
    """Interleave two equal-length int16 mono buffers into stereo (ch0 = rep, ch1 = customer)."""
    out = bytearray(len(rep) * 2)
    rep_off = REP_CHANNEL * SAMPLE_WIDTH
    cust_off = CUSTOMER_CHANNEL * SAMPLE_WIDTH
    out[rep_off::4] = rep[0::2]
    out[rep_off + 1 :: 4] = rep[1::2]
    out[cust_off::4] = customer[0::2]
    out[cust_off + 1 :: 4] = customer[1::2]
    return bytes(out)


class LiveCapture:
    """Audio source that records the mic (rep) and a system-audio device (customer) in real time."""

    encoding = "linear16"
    channels = OUT_CHANNELS

    def __init__(
        self,
        mic_device: DeviceSpec = None,
        system_device: DeviceSpec = None,
        sample_rate: int = 16000,
        chunk_ms: int = 100,
        max_lag_ms: int = 200,
        sd_module: Any = None,
        mic_as_customer: bool = False,
    ) -> None:
        if chunk_ms <= 0:
            raise ValueError(f"chunk_ms must be positive, got {chunk_ms}")
        if mic_as_customer and system_device is not None:
            raise ValueError("mic_as_customer does not use a system device")
        self.mic_as_customer = mic_as_customer
        self._sd = sd_module if sd_module is not None else _load_sounddevice()
        self.sample_rate = sample_rate
        self.chunk_ms = chunk_ms
        self.frames_per_chunk = max(1, sample_rate * chunk_ms // 1000)
        self._chunk_bytes = self.frames_per_chunk * SAMPLE_WIDTH
        self._lag_bytes = max(0, sample_rate * max_lag_ms // 1000) * SAMPLE_WIDTH
        devices = list_input_devices(self._sd)
        self.mic_device = (
            None if mic_device is None else _resolve_device(devices, mic_device, "mic")
        )
        self.system_device: tuple[int, str, int] | None = None
        self._system_channels = 1
        if not mic_as_customer:
            self.system_device = self._resolve_system(devices, system_device)
            self._system_channels = min(2, self.system_device[2])
        self._buffers = {REP_CHANNEL: bytearray(), CUSTOMER_CHANNEL: bytearray()}
        self._streams: list[Any] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wakeup: asyncio.Event | None = None
        self._closed = False

    @staticmethod
    def _resolve_system(
        devices: list[tuple[int, str, int]], spec: DeviceSpec
    ) -> tuple[int, str, int]:
        """Resolve the system-audio device; default to the first BlackHole input."""
        try:
            target = spec if spec is not None else SYSTEM_DEVICE_HINT
            return _resolve_device(devices, target, "system-audio")
        except ValueError as exc:
            raise ValueError(
                f"{exc} System audio needs a loopback device such as 'BlackHole 2ch' "
                "(see README); pick another with --system-device."
            ) from None

    def _make_callback(self, channel: int) -> Any:
        """Build a PortAudio callback that copies bytes and hands them to the loop."""
        loop = self._loop
        assert loop is not None

        def callback(indata: Any, frames: int, time: Any, status: Any) -> None:
            if self._closed:
                return
            try:
                loop.call_soon_threadsafe(self._on_data, channel, bytes(indata))
            except RuntimeError:  # loop already closed
                pass

        return callback

    def _on_data(self, channel: int, data: bytes) -> None:
        """Runs on the event loop: buffer incoming mono audio and wake the consumer."""
        if channel == CUSTOMER_CHANNEL and self._system_channels == 2:
            data = downmix_stereo(data)
        self._buffers[channel].extend(data)
        if self._wakeup is not None:
            self._wakeup.set()

    def _open_streams(self) -> None:
        """Open and start the input streams (mic + system audio, or only the mic in solo mode)."""
        mic = None if self.mic_device is None else self.mic_device[0]
        if self.system_device is None:
            specs = [(CUSTOMER_CHANNEL, mic, 1)]
        else:
            specs = [
                (REP_CHANNEL, mic, 1),
                (CUSTOMER_CHANNEL, self.system_device[0], self._system_channels),
            ]
        for channel, device, n_channels in specs:
            stream = self._sd.RawInputStream(
                samplerate=self.sample_rate,
                blocksize=self.frames_per_chunk,
                device=device,
                channels=n_channels,
                dtype="int16",
                callback=self._make_callback(channel),
            )
            self._streams.append(stream)
            stream.start()

    def _take(self, channel: int) -> bytes:
        """Pop up to one chunk from a buffer, padding with silence if short."""
        buf = self._buffers[channel]
        data = bytes(buf[: self._chunk_bytes])
        del buf[: self._chunk_bytes]
        return data + bytes(self._chunk_bytes - len(data))

    def _next_chunk(self) -> bytes | None:
        """Return the next stereo chunk if both sides are ready or one side lags too far."""
        rep = len(self._buffers[REP_CHANNEL])
        cust = len(self._buffers[CUSTOMER_CHANNEL])
        if self.mic_as_customer:  # only the customer side is live; the rep side is silence
            ready = cust >= self._chunk_bytes
        else:
            ready = rep >= self._chunk_bytes and cust >= self._chunk_bytes
        lagging = max(rep, cust) >= self._chunk_bytes + self._lag_bytes
        if not (ready or lagging):
            return None
        return interleave(self._take(REP_CHANNEL), self._take(CUSTOMER_CHANNEL))

    async def chunks(self) -> AsyncIterator[bytes]:
        """Yield interleaved stereo chunks of ``chunk_ms`` until close() is called."""
        self._loop = asyncio.get_running_loop()
        self._wakeup = asyncio.Event()
        try:
            self._open_streams()
            while not self._closed:
                chunk = self._next_chunk()
                if chunk is not None:
                    yield chunk
                    continue
                self._wakeup.clear()
                await self._wakeup.wait()
        finally:
            self._stop_streams()

    def _stop_streams(self) -> None:
        """Stop and close all open streams (idempotent)."""
        streams, self._streams = self._streams, []
        for stream in streams:
            try:
                stream.stop()
            finally:
                stream.close()

    def close(self) -> None:
        """Stop capture: close streams and end the chunks() iterator."""
        self._closed = True
        self._stop_streams()
        if self._loop is not None and self._wakeup is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._wakeup.set)
