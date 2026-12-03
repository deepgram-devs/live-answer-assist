"""Tests for the Deepgram STT adapter, driven by a fake connection (no network, no keys)."""

import asyncio
import contextlib
from pathlib import Path
from typing import Any

import pytest

from live_answer_assist.engine import stt
from live_answer_assist.engine.stt import (
    DeepgramConnection,
    DeepgramStt,
    SttError,
    TranscriptAssembler,
    build_connect_options,
)
from live_answer_assist.events import TranscriptEvent


def results(
    text: str,
    channel: int = 1,
    start: float = 0.0,
    duration: float = 1.0,
    is_final: bool = False,
    speech_final: bool = False,
) -> dict[str, Any]:
    """A Deepgram listen v1 ``Results`` message, shaped like ``ListenV1Results.dict()``."""
    return {
        "type": "Results",
        "channel_index": [channel, 2],
        "duration": duration,
        "start": start,
        "is_final": is_final,
        "speech_final": speech_final,
        "from_finalize": False,
        "channel": {
            "alternatives": [
                {
                    "transcript": text,
                    "confidence": 0.98,
                    "words": [
                        {"word": w.lower(), "start": start, "end": start + duration, "confidence": 0.98}
                        for w in text.split()
                    ],
                }
            ]
        },
        "metadata": {
            "request_id": "req-1",
            "model_info": {"name": "general-nova-3", "version": "1", "arch": "nova-3"},
            "model_uuid": "uuid-1",
        },
    }


def utterance_end(channel: int = 1, last_word_end: float = 0.0) -> dict[str, Any]:
    """A Deepgram ``UtteranceEnd`` message (``channel`` is ``[index, total]``)."""
    return {"type": "UtteranceEnd", "channel": [channel, 2], "last_word_end": last_word_end}


class FakeConnection:
    """In-memory ``SttConnection``: records sends, replays scripted messages after ``finish``."""

    def __init__(self, scripted: list[dict[str, Any]], wait_for_finish: bool = True) -> None:
        self.scripted = scripted
        self.wait_for_finish = wait_for_finish
        self.sent: list[bytes] = []
        self.calls: list[str] = []
        self._finished = asyncio.Event()
        self._closed = asyncio.Event()

    async def open(self) -> None:
        self.calls.append("open")

    async def send(self, audio: bytes) -> None:
        self.sent.append(audio)
        self.calls.append("send")

    async def keep_alive(self) -> None:
        self.calls.append("keep_alive")

    async def finish(self) -> None:
        self.calls.append("finish")
        self._finished.set()

    async def messages(self):
        for message in self.scripted:
            yield message
        if self.wait_for_finish:
            done = asyncio.ensure_future(self._finished.wait())
            closed = asyncio.ensure_future(self._closed.wait())
            await asyncio.wait({done, closed}, return_when=asyncio.FIRST_COMPLETED)
            done.cancel()
            closed.cancel()

    async def close(self) -> None:
        self.calls.append("close")
        self._closed.set()


async def chunks(*parts: bytes):
    for part in parts:
        await asyncio.sleep(0)
        yield part


def run_stt(
    scripted: list[dict[str, Any]],
    audio: tuple[bytes, ...] = (b"\x00\x01",),
    **kwargs: Any,
) -> tuple[list[TranscriptEvent], FakeConnection, dict[str, Any]]:
    conn = FakeConnection(scripted)
    seen_options: dict[str, Any] = {}

    def factory(options: dict[str, Any]) -> FakeConnection:
        seen_options.update(options)
        return conn

    adapter = DeepgramStt(api_key="", sample_rate=48000, connection_factory=factory, **kwargs)

    async def collect() -> list[TranscriptEvent]:
        return [event async for event in adapter.stream(chunks(*audio))]

    return asyncio.run(collect()), conn, seen_options


def ends(events: list[TranscriptEvent]) -> list[TranscriptEvent]:
    return [e for e in events if e.utterance_end]


def test_channel_mapping_rep_and_customer():
    events, _, _ = run_stt(
        [
            results("Hi, thanks for joining.", channel=0, is_final=True, speech_final=True),
            results("Happy to be here.", channel=1, start=2.0, is_final=True, speech_final=True),
        ]
    )
    assert [(e.speaker, e.text) for e in events] == [
        ("rep", "Hi, thanks for joining."),
        ("customer", "Happy to be here."),
    ]


def test_interim_final_speech_final_accumulate_into_one_utterance():
    events, _, _ = run_stt(
        [
            results("Do you", start=1.0, duration=0.5),
            results("Do you support", start=1.0, duration=0.8, is_final=True),
            results("diarization", start=1.8, duration=0.4),
            results("diarization in streaming?", start=1.8, duration=1.2, is_final=True, speech_final=True),
        ]
    )
    assert [(e.text, e.is_final, e.utterance_end) for e in events] == [
        ("Do you", False, False),
        ("Do you support", True, False),
        ("diarization", False, False),
        ("Do you support diarization in streaming?", True, True),
    ]
    final = events[-1]
    assert final.speaker == "customer"
    assert final.start == pytest.approx(1.0)
    assert final.end == pytest.approx(3.0)


def test_utterance_end_after_speech_final_does_not_double_emit():
    events, _, _ = run_stt(
        [
            results("What languages do you support?", is_final=True, speech_final=True),
            utterance_end(channel=1, last_word_end=1.0),
        ]
    )
    assert len(ends(events)) == 1
    assert ends(events)[0].text == "What languages do you support?"


def test_utterance_end_without_speech_final_closes_utterance():
    events, _, _ = run_stt(
        [
            results("Can you send me", is_final=True),
            results("the docs link?", start=1.0, is_final=True),
            utterance_end(channel=1, last_word_end=2.0),
        ]
    )
    closed = ends(events)
    assert len(closed) == 1
    assert closed[0].text == "Can you send me the docs link?"
    assert closed[0].speaker == "customer"


def test_utterance_end_only_closes_its_own_channel():
    events, _, _ = run_stt(
        [
            results("Let me check.", channel=0, is_final=True),
            results("Sure.", channel=1, is_final=True),
            utterance_end(channel=1),
        ]
    )
    closed = ends(events)
    # Customer closed by UtteranceEnd; rep closed only by end-of-stream flush.
    assert [(e.speaker, e.text) for e in closed] == [("customer", "Sure."), ("rep", "Let me check.")]


def test_empty_interims_and_empty_finals_are_skipped():
    events, _, _ = run_stt(
        [
            results(""),
            results("  "),
            results("", is_final=True),
            results("", is_final=True, speech_final=True),
        ]
    )
    assert events == []


def test_end_of_stream_flushes_open_utterance():
    events, _, _ = run_stt([results("Is there an SLA?", is_final=True)])
    assert [(e.text, e.utterance_end) for e in events] == [
        ("Is there an SLA?", False),
        ("Is there an SLA?", True),
    ]


def test_audio_pump_sends_all_chunks_then_finish_then_close():
    audio = (b"a" * 4, b"", b"b" * 4, b"c" * 4)
    _, conn, _ = run_stt([], audio=audio)
    assert conn.sent == [b"aaaa", b"bbbb", b"cccc"]  # empty chunks are not sent
    assert conn.calls[0] == "open"
    assert conn.calls.index("finish") > max(i for i, c in enumerate(conn.calls) if c == "send")
    assert conn.calls[-1] == "close"


def test_deepgram_error_message_raises():
    with pytest.raises(SttError, match="bad audio"):
        run_stt([{"type": "Error", "variant": "DataError", "description": "bad audio"}])


def test_audio_source_error_surfaces_and_closes_connection():
    conn = FakeConnection([])

    async def broken_audio():
        yield b"abcd"
        raise OSError("device lost")

    adapter = DeepgramStt(api_key="", sample_rate=16000, connection_factory=lambda _: conn)

    async def collect() -> None:
        async for _ in adapter.stream(broken_audio()):
            pass

    with pytest.raises(OSError, match="device lost"):
        asyncio.run(collect())
    assert "close" in conn.calls
    assert "finish" not in conn.calls


def test_connection_closing_early_raises():
    conn = FakeConnection([], wait_for_finish=False)

    async def endless_audio():
        while True:
            await asyncio.sleep(0.01)
            yield b"abcd"

    adapter = DeepgramStt(api_key="", sample_rate=16000, connection_factory=lambda _: conn)

    async def collect() -> None:
        async for _ in adapter.stream(endless_audio()):
            pass

    with pytest.raises(SttError, match="closed before audio finished"):
        asyncio.run(collect())


class ClosableAudio:
    """Async iterator (not a generator) that blocks forever and records aclose()."""

    def __init__(self, fail_close: bool = False) -> None:
        self.closed = False
        self.fail_close = fail_close

    def __aiter__(self):
        return self

    async def __anext__(self) -> bytes:
        await asyncio.Event().wait()
        raise StopAsyncIteration

    async def aclose(self) -> None:
        self.closed = True
        if self.fail_close:
            raise RuntimeError("close failed")


@pytest.mark.parametrize("fail_close", [False, True])
def test_stream_closes_audio_iterator_on_exit(fail_close):
    conn = FakeConnection([{"type": "Error", "description": "bad"}])
    adapter = DeepgramStt(api_key="", sample_rate=16000, connection_factory=lambda _: conn)
    audio = ClosableAudio(fail_close=fail_close)

    async def collect() -> None:
        async for _ in adapter.stream(audio):
            pass

    with pytest.raises(SttError, match="bad"):
        asyncio.run(asyncio.wait_for(collect(), timeout=2))
    assert audio.closed
    assert "close" in conn.calls


def test_keepalive_sent_when_audio_pauses():
    async def paused_audio():
        yield b"abcd"
        await asyncio.sleep(0.1)
        yield b"efgh"

    conn = FakeConnection([])
    adapter = DeepgramStt(
        api_key="", sample_rate=16000, keepalive_s=0.02, connection_factory=lambda _: conn
    )

    async def collect() -> None:
        async for _ in adapter.stream(paused_audio()):
            pass

    asyncio.run(collect())
    assert "keep_alive" in conn.calls


def test_connect_options_from_args():
    _, _, options = run_stt([])
    assert options["sample_rate"] == 48000
    assert options["channels"] == 2
    assert options["multichannel"] is True
    assert options["model"] == "nova-3"
    assert options["encoding"] == "linear16"
    assert options["interim_results"] is True
    assert options["endpointing"] == 300
    assert options["utterance_end_ms"] == 1000
    assert options["vad_events"] is True
    assert options["smart_format"] is True
    assert options["punctuate"] is True
    assert options["mip_opt_out"] is True


def test_build_connect_options_validates_and_supports_mono():
    mono = build_connect_options(sample_rate=44100, channels=1, model="nova-2")
    assert mono["sample_rate"] == 44100
    assert mono["channels"] == 1
    assert mono["multichannel"] is False
    assert mono["model"] == "nova-2"
    with pytest.raises(ValueError):
        build_connect_options(sample_rate=0)
    with pytest.raises(ValueError):
        build_connect_options(sample_rate=16000, channels=3)


def test_mono_channel_is_customer():
    assembler = TranscriptAssembler(stt.MONO_SPEAKERS)
    events = assembler.handle(results("Hello?", channel=0, is_final=True, speech_final=True))
    assert [(e.speaker, e.utterance_end) for e in events] == [("customer", True)]


def test_assembler_accepts_sdk_message_objects():
    """Messages built by the SDK's own parser normalize to the same dicts the assembler reads."""
    from deepgram.core.unchecked_base_model import construct_type
    from deepgram.listen.v1.socket_client import V1SocketClientResponse

    model = construct_type(
        type_=V1SocketClientResponse,
        object_=results("How fast is it?", is_final=True, speech_final=True),
    )
    data = stt._message_to_dict(model)
    events = TranscriptAssembler(stt.STEREO_SPEAKERS).handle(data)
    assert [(e.speaker, e.text, e.utterance_end) for e in events] == [
        ("customer", "How fast is it?", True)
    ]
    assert stt._message_to_dict(b"\x00") is None


def test_deepgram_connection_passes_key_and_options(monkeypatch):
    """DeepgramConnection wires the SDK without network: explicit api_key, options to connect()."""
    recorded: dict[str, Any] = {}

    class FakeSocket:
        def __init__(self) -> None:
            self.sent: list[Any] = []

        async def send_media(self, data: bytes) -> None:
            self.sent.append(("media", data))

        async def send_keep_alive(self) -> None:
            self.sent.append("keep_alive")

        async def send_finalize(self) -> None:
            self.sent.append("finalize")

        async def send_close_stream(self) -> None:
            self.sent.append("close_stream")

        async def __aiter__(self):
            yield b"binary"
            yield results("Hi", is_final=True)

    socket = FakeSocket()

    class FakeV1:
        @contextlib.asynccontextmanager
        async def connect(self, **options: Any):
            recorded["options"] = options
            yield socket
            recorded["exited"] = True

    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            recorded["client_kwargs"] = kwargs
            self.listen = type("L", (), {"v1": FakeV1()})()

    monkeypatch.setattr(stt, "AsyncDeepgramClient", FakeClient)
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    options = build_connect_options(sample_rate=48000)

    async def scenario() -> list[dict[str, Any]]:
        conn = DeepgramConnection("test-key", options)
        await conn.open()
        await conn.send(b"pcm")
        await conn.keep_alive()
        await conn.finish()
        messages = [m async for m in conn.messages()]
        await conn.close()
        await conn.close()  # idempotent
        return messages

    messages = asyncio.run(scenario())
    assert recorded["client_kwargs"] == {"api_key": "test-key"}
    assert recorded["options"] == options
    assert recorded["exited"] is True
    assert socket.sent == [("media", b"pcm"), "keep_alive", "finalize", "close_stream"]
    assert [m["type"] for m in messages] == ["Results"]


def test_missing_api_key_rejected():
    with pytest.raises(ValueError):
        DeepgramConnection("", {})
    with pytest.raises(ValueError):
        DeepgramStt(api_key="", sample_rate=16000)


def test_stt_module_never_reads_environment():
    source = Path(stt.__file__).read_text()
    assert "os.environ" not in source
    assert "getenv" not in source
    assert "import os" not in source


# ---------- T24c: keyterm prompting ----------

APPENG_TERMS = ["async", "SDK", "WebSocket", "smart format", "Nova-3"]


def test_keyterms_are_passed_as_keyterm_list():
    _, _, options = run_stt([], keyterms=APPENG_TERMS)
    assert options["keyterm"] == APPENG_TERMS
    _, _, default = run_stt([])
    assert "keyterm" not in default  # no keyterms: the option is omitted


def test_keyterms_are_normalized_and_capped():
    assert stt.normalize_keyterms(["  smart   format ", "SDK", "sdk", "Nova-3"]) == [
        "smart format", "SDK", "Nova-3"
    ]
    assert stt.normalize_keyterms(()) == []
    for bad in (["ok", ""], ["ok", 3], "async"):
        with pytest.raises(ValueError):
            stt.normalize_keyterms(bad)
    with pytest.raises(ValueError, match="too long"):
        stt.normalize_keyterms(["x" * (stt.MAX_KEYTERM_CHARS + 1)])
    with pytest.raises(ValueError, match="too many"):
        DeepgramStt(api_key="", sample_rate=16000, connection_factory=lambda _: None,
                    keyterms=[f"term{i}" for i in range(stt.MAX_KEYTERMS + 1)])


def test_keyterms_dropped_for_non_nova3_model(caplog):
    with caplog.at_level("WARNING", logger="live_answer_assist.engine.stt"):
        options = build_connect_options(sample_rate=16000, model="nova-2", keyterms=["SDK"])
    assert "keyterm" not in options
    assert "ignoring 1 keyterm" in caplog.text
    assert build_connect_options(sample_rate=16000, model="nova-3-general",
                                 keyterms=["SDK"])["keyterm"] == ["SDK"]


def test_sdk_sends_one_keyterm_query_param_per_term(monkeypatch):
    """The installed SDK accepts `keyterm` as a list and repeats the query parameter (the shape
    Deepgram documents); the websocket connect is faked, so there is no network."""
    import urllib.parse

    from deepgram import AsyncDeepgramClient
    from deepgram.listen.v1 import client as listen_client

    seen: dict[str, Any] = {}

    class Stop(Exception):
        pass

    @contextlib.asynccontextmanager
    async def fake_connect(url: str, **kwargs: Any):
        seen["url"] = url
        raise Stop
        yield  # pragma: no cover

    monkeypatch.setattr(listen_client, "websockets_client_connect", fake_connect)
    options = build_connect_options(sample_rate=16000, keyterms=APPENG_TERMS)

    async def go() -> None:
        async with AsyncDeepgramClient(api_key="test-key").listen.v1.connect(**options):
            pass  # pragma: no cover

    with pytest.raises(Stop):
        asyncio.run(go())
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(seen["url"]).query)
    assert query["keyterm"] == APPENG_TERMS
    assert query["model"] == ["nova-3"]
    assert query["mip_opt_out"] == ["true"]
    assert "test-key" not in seen["url"]


def test_mip_opt_out_always_on():
    """Live customer audio is always excluded from Deepgram's Model Improvement Program."""
    for kwargs in ({}, {"channels": 1, "model": "nova-2"}, {"keyterms": APPENG_TERMS}):
        assert build_connect_options(sample_rate=16000, **kwargs)["mip_opt_out"] is True
