"""T45: Flux STT adapter (opt-in), driven by fake connections (no network, no keys)."""

import asyncio
import contextlib
import importlib.util
import json
import logging
import urllib.parse
from pathlib import Path
from typing import Any

import pytest

from live_answer_assist import cli
from live_answer_assist.engine import flux
from live_answer_assist.engine.core import Core
from live_answer_assist.engine.flux import (
    FLUX_MODEL,
    ChannelSplitter,
    FluxConnection,
    FluxStt,
    FluxTurnAssembler,
    build_flux_options,
    split_channels,
)
from live_answer_assist.engine.stt import SttError
from live_answer_assist.events import EventError, TranscriptEvent, parse_event
from live_answer_assist.profiles import ProfileError, parse_profile
from tests.test_core import RecordingPipeline

REPO = Path(__file__).resolve().parent.parent
TERMS = ["async", "SDK", "smart format", "Nova-3"]


def turn(event: str, text: str, words: list[tuple[str, float, float]] | None = None,
         window: tuple[float, float] = (0.0, 0.0), index: int = 0) -> dict[str, Any]:
    """A Flux ``TurnInfo`` message, shaped like ``ListenV2TurnInfo.dict()``."""
    if words is None:
        words = []
    return {
        "type": "TurnInfo", "request_id": "r", "sequence_id": 1, "event": event,
        "turn_index": index, "audio_window_start": window[0], "audio_window_end": window[1],
        "transcript": text,
        "words": [{"word": w, "confidence": 0.9, "start": s, "end": e} for w, s, e in words],
        "end_of_turn_confidence": 0.8,
        **({"trigger": "model"} if event == "EndOfTurn" else {}),
    }


QUESTION_WORDS = [("Does", 2.5, 2.7), ("Nova-3", 2.7, 3.1), ("diarize?", 3.1, 3.6)]


def question_turn(event: str = "EndOfTurn") -> dict[str, Any]:
    return turn(event, "Does Nova-3 diarize?", QUESTION_WORDS, window=(0.0, 3.9))


# ---------- options ----------

def test_flux_options_mono_mip_opt_out_and_keyterms():
    options = build_flux_options(sample_rate=16000, keyterms=TERMS)
    assert options == {
        "model": FLUX_MODEL, "encoding": "linear16", "sample_rate": 16000,
        "mip_opt_out": True, "eager_eot_threshold": 0.5, "keyterm": TERMS,
    }
    assert "channels" not in options and "multichannel" not in options
    assert build_flux_options(sample_rate=8000, eager_eot_threshold=None)["mip_opt_out"] is True
    assert "eager_eot_threshold" not in build_flux_options(sample_rate=8000,
                                                           eager_eot_threshold=None)
    assert build_flux_options(sample_rate=8000, eager_eot_threshold=0.3)[
        "eager_eot_threshold"] == 0.3
    tuned = build_flux_options(sample_rate=8000)
    assert "eot_threshold" not in tuned and "eot_timeout_ms" not in tuned  # Deepgram defaults


def test_flux_options_have_no_unreachable_eot_params():
    """T46b: eot_threshold / eot_timeout_ms are not exposed (Deepgram's defaults apply)."""
    with pytest.raises(TypeError):
        build_flux_options(sample_rate=8000, eot_threshold=0.8)  # type: ignore[call-arg]


@pytest.mark.parametrize("kwargs", [
    {"sample_rate": 0}, {"sample_rate": 16000, "model": "nova-3"},
    {"sample_rate": 16000, "eager_eot_threshold": 0.95},
    {"sample_rate": 16000, "eager_eot_threshold": 0.29},
    {"sample_rate": 16000, "keyterms": "one string"},
])
def test_flux_options_validate(kwargs):
    with pytest.raises(ValueError):
        build_flux_options(**kwargs)


def test_sdk_builds_flux_url_with_mip_opt_out_and_keyterms(monkeypatch):
    """The installed SDK's listen v2 connect puts every option in the query (no network)."""
    from deepgram import AsyncDeepgramClient
    from deepgram.listen.v2 import client as v2_client

    seen: dict[str, Any] = {}

    class Stop(Exception):
        pass

    @contextlib.asynccontextmanager
    async def fake_connect(url: str, **kwargs: Any):
        seen["url"] = url
        raise Stop
        yield  # pragma: no cover

    monkeypatch.setattr(v2_client, "websockets_client_connect", fake_connect)
    options = build_flux_options(sample_rate=16000, keyterms=TERMS)

    async def go() -> None:
        async with AsyncDeepgramClient(api_key="test-key").listen.v2.connect(**options):
            pass  # pragma: no cover

    with pytest.raises(Stop):
        asyncio.run(go())
    parts = urllib.parse.urlsplit(seen["url"])
    query = urllib.parse.parse_qs(parts.query)
    assert parts.path.endswith("/v2/listen")
    assert query["model"] == [FLUX_MODEL]
    assert query["mip_opt_out"] == ["true"]
    assert query["keyterm"] == TERMS
    assert query["eager_eot_threshold"] == ["0.5"]
    assert "multichannel" not in query and "channels" not in query
    assert "test-key" not in seen["url"]


# ---------- channel split ----------

def _stereo(rep: list[int], customer: list[int]) -> bytes:
    out = bytearray()
    for r, c in zip(rep, customer):
        out += r.to_bytes(2, "little", signed=True) + c.to_bytes(2, "little", signed=True)
    return bytes(out)


def _mono(samples: list[int]) -> bytes:
    return b"".join(s.to_bytes(2, "little", signed=True) for s in samples)


def test_split_channels_stereo_and_mono():
    data = _stereo([1, -2, 300], [-4000, 5, 32767])
    assert split_channels(data, 2) == [_mono([1, -2, 300]), _mono([-4000, 5, 32767])]
    assert split_channels(b"\x01\x02", 1) == [b"\x01\x02"]
    with pytest.raises(ValueError):
        split_channels(b"\x00\x00\x00", 2)


def test_channel_splitter_carries_partial_frames():
    data = _stereo([1, 2, 3], [7, 8, 9])
    splitter = ChannelSplitter(2)
    first = splitter.split(data[:5])  # one whole frame + 1 byte
    second = splitter.split(data[5:])
    assert first == [_mono([1]), _mono([7])]
    assert second == [_mono([2, 3]), _mono([8, 9])]


# ---------- turn mapping ----------

def test_update_eager_resumed_end_mapping():
    asm = FluxTurnAssembler("customer")
    events = []
    for message in [
        turn("StartOfTurn", "Does", QUESTION_WORDS[:1], window=(0.0, 2.8)),
        turn("Update", "Does Nova-3", QUESTION_WORDS[:2], window=(0.0, 3.2)),
        turn("Update", "Does Nova-3", QUESTION_WORDS[:2], window=(0.0, 3.4)),  # repeat: skipped
        question_turn("EagerEndOfTurn"),
        turn("TurnResumed", "Does Nova-3 diarize?", QUESTION_WORDS, window=(0.0, 4.0)),
        question_turn("EndOfTurn"),
    ]:
        events += asm.handle(message)
    assert [(e.text, e.is_final, e.utterance_end, e.turn) for e in events] == [
        ("Does", False, False, ""),
        ("Does Nova-3", False, False, ""),
        ("Does Nova-3 diarize?", False, False, "eager"),
        ("Does Nova-3 diarize?", False, False, "resumed"),
        ("Does Nova-3 diarize?", True, True, "end"),
    ]
    assert {e.speaker for e in events} == {"customer"}
    assert asm.flush() == []  # the turn was committed


def test_start_end_come_from_word_timings_not_audio_window():
    [final] = FluxTurnAssembler("rep").handle(question_turn())
    assert (final.start, final.end) == (2.5, 3.6)  # window starts at 0.0 (leading silence)
    assert final.speaker == "rep"
    untimed = turn("EndOfTurn", "Hello", [], window=(1.0, 2.0))
    assert [(e.start, e.end) for e in FluxTurnAssembler("rep").handle(untimed)] == [(1.0, 2.0)]


def test_empty_turns_emit_nothing_and_flush_closes_an_open_turn():
    asm = FluxTurnAssembler("customer")
    assert asm.handle(turn("Update", "  ")) == []
    assert asm.handle(turn("EndOfTurn", "")) == []
    asm.handle(turn("Update", "So how do I", [("So", 1.0, 1.2), ("I", 1.5, 1.7)]))
    [closed] = asm.flush()
    assert (closed.text, closed.utterance_end, closed.turn, closed.end) == (
        "So how do I", True, "end", 1.7)
    assert asm.flush() == []


def test_error_raises_and_warning_logs(caplog):
    asm = FluxTurnAssembler("customer")
    with caplog.at_level(logging.WARNING):
        assert asm.handle({"type": "Warning", "code": "W1", "description": "slow"}) == []
        assert asm.handle({"type": "Connected", "request_id": "r"}) == []
    assert "W1" in caplog.text
    with pytest.raises(SttError, match="BAD_AUDIO"):
        asm.handle({"type": "Error", "code": "BAD_AUDIO", "description": "nope"})


def test_assembler_accepts_sdk_message_objects():
    """Messages as the SDK yields them (pydantic models) normalize like dicts."""
    from deepgram.core.unchecked_base_model import construct_type
    from deepgram.listen.v2.socket_client import V2SocketClientResponse

    from live_answer_assist.engine.stt import _message_to_dict

    model = construct_type(type_=V2SocketClientResponse, object_=question_turn())
    [final] = FluxTurnAssembler("customer").handle(_message_to_dict(model))
    assert (final.text, final.start, final.turn) == ("Does Nova-3 diarize?", 2.5, "end")


# ---------- streaming with fake connections ----------

class FakeFlux:
    """In-memory Flux ``SttConnection``: records sends; replays scripted messages, then waits
    for ``finish`` (or ``close``) like the server does."""

    def __init__(self, scripted: list[dict[str, Any]], *, early_close: bool = False,
                 fail_open: bool = False) -> None:
        self.scripted = scripted
        self.early_close = early_close
        self.fail_open = fail_open
        self.sent: list[bytes] = []
        self.calls: list[str] = []
        self.options: dict[str, Any] = {}
        self._finished = asyncio.Event()
        self._closed = asyncio.Event()

    async def open(self) -> None:
        self.calls.append("open")
        if self.fail_open:
            raise ConnectionError("refused")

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
            await asyncio.sleep(0)
            yield message
        if self.early_close:
            return
        done = asyncio.ensure_future(self._finished.wait())
        closed = asyncio.ensure_future(self._closed.wait())
        await asyncio.wait({done, closed}, return_when=asyncio.FIRST_COMPLETED)
        done.cancel()
        closed.cancel()

    async def close(self) -> None:
        self.calls.append("close")
        self._closed.set()


async def chunks(*parts: bytes, pause: float = 0.0):
    for part in parts:
        await asyncio.sleep(pause)
        yield part


def run_flux(conns: list[FakeFlux], audio: tuple[bytes, ...], channels: int = 2,
             timeout: float = 5.0, **kwargs: Any) -> list[TranscriptEvent]:
    pending = list(conns)

    def factory(options: dict[str, Any]) -> FakeFlux:
        conn = pending.pop(0)
        conn.options = options
        return conn

    adapter = FluxStt(api_key="", sample_rate=16000, channels=channels,
                      connection_factory=factory, **kwargs)

    async def collect() -> list[TranscriptEvent]:
        return [e async for e in adapter.stream(chunks(*audio))]

    async def bounded() -> list[TranscriptEvent]:
        return await asyncio.wait_for(collect(), timeout)  # never hang

    return asyncio.run(bounded())


def test_two_connections_one_per_channel_with_split_audio():
    rep = FakeFlux([turn("EndOfTurn", "Hi there.", [("Hi", 0.2, 0.4), ("there.", 0.4, 0.7)])])
    customer = FakeFlux([turn("Update", "Does Nova-3", QUESTION_WORDS[:2]),
                         question_turn("EagerEndOfTurn"), question_turn()])
    audio = (_stereo([1, 2], [3, 4]), _stereo([5], [6]))
    events = run_flux([rep, customer], audio, keyterms=TERMS)
    assert rep.sent == [_mono([1, 2]), _mono([5])]
    assert customer.sent == [_mono([3, 4]), _mono([6])]
    for conn in (rep, customer):
        assert conn.calls[0] == "open" and conn.calls[-2:] == ["finish", "close"]
        assert conn.options["mip_opt_out"] is True and conn.options["keyterm"] == TERMS
        assert "multichannel" not in conn.options
    finals = [(e.speaker, e.text, e.turn) for e in events if e.utterance_end]
    assert sorted(finals) == [("customer", "Does Nova-3 diarize?", "end"),
                              ("rep", "Hi there.", "end")]
    customer_events = [(e.is_final, e.turn) for e in events if e.speaker == "customer"]
    assert customer_events == [(False, ""), (False, "eager"), (True, "end")]


def test_mono_audio_is_one_customer_connection():
    customer = FakeFlux([question_turn()])
    events = run_flux([customer], (_mono([1, 2, 3]),), channels=1)
    assert customer.sent == [_mono([1, 2, 3])]
    assert [(e.speaker, e.utterance_end) for e in events] == [("customer", True)]


def test_end_of_stream_flushes_an_open_turn_per_connection():
    rep = FakeFlux([])
    customer = FakeFlux([turn("Update", "And the price", [("And", 5.0, 5.2), ("price", 5.4, 5.8)])])
    events = run_flux([rep, customer], (_stereo([0], [0]),))
    assert [(e.text, e.utterance_end, e.end) for e in events if e.is_final] == [
        ("And the price", True, 5.8)]


def test_one_connection_closing_early_raises_and_closes_both():
    rep = FakeFlux([], early_close=True)
    customer = FakeFlux([])
    with pytest.raises(SttError, match="rep connection closed before audio finished"):
        run_flux([rep, customer], tuple(_stereo([0], [0]) for _ in range(50)))
    assert "close" in rep.calls and "close" in customer.calls


def test_error_message_on_one_connection_raises():
    rep = FakeFlux([])
    customer = FakeFlux([{"type": "Error", "sequence_id": 1, "code": "X", "description": "boom"}])
    with pytest.raises(SttError, match="boom"):
        run_flux([rep, customer], (_stereo([0], [0]),))
    assert "close" in rep.calls and "close" in customer.calls


def test_open_failure_names_the_connection_and_closes_both():
    rep = FakeFlux([])
    customer = FakeFlux([], fail_open=True)
    with pytest.raises(SttError, match="customer connection"):
        run_flux([rep, customer], (_stereo([0], [0]),))
    assert "close" in rep.calls and "close" in customer.calls
    assert "send" not in rep.calls


def test_audio_source_error_surfaces_and_closes_connections():
    rep, customer = FakeFlux([]), FakeFlux([])
    pending = [rep, customer]

    async def broken():
        yield _stereo([0], [0])
        raise OSError("device gone")

    adapter = FluxStt(api_key="", sample_rate=16000,
                      connection_factory=lambda o: pending.pop(0))

    async def collect() -> None:
        async for _ in adapter.stream(broken()):
            pass

    with pytest.raises(OSError, match="device gone"):
        asyncio.run(asyncio.wait_for(collect(), 5))
    assert "close" in rep.calls and "close" in customer.calls


def test_keepalive_per_connection_when_audio_pauses():
    rep, customer = FakeFlux([]), FakeFlux([])
    pending = [rep, customer]
    adapter = FluxStt(api_key="", sample_rate=16000, keepalive_s=0.02,
                      connection_factory=lambda o: pending.pop(0))

    async def collect() -> None:
        async for _ in adapter.stream(chunks(_stereo([0], [0]), _stereo([0], [0]),
                                             pause=0.08)):
            pass

    asyncio.run(asyncio.wait_for(collect(), 5))
    assert "keep_alive" in rep.calls and "keep_alive" in customer.calls


def test_flux_stt_rejects_bad_setup():
    with pytest.raises(ValueError):
        FluxStt(api_key="", sample_rate=16000)  # no key and no fake factory
    with pytest.raises(ValueError):
        FluxStt(api_key="k", sample_rate=16000, channels=3)
    with pytest.raises(ValueError):
        FluxStt(api_key="k", sample_rate=16000, encoding="mulaw")


def test_flux_connection_wires_sdk_v2_without_network(monkeypatch):
    recorded: dict[str, Any] = {}

    class FakeSocket:
        def __init__(self) -> None:
            self.sent: list[Any] = []

        async def send_media(self, data: bytes) -> None:
            self.sent.append(("media", len(data), set(data)))

        async def send_close_stream(self) -> None:
            self.sent.append("close_stream")

        async def __aiter__(self):
            yield b"binary"
            yield question_turn()

    socket = FakeSocket()

    class FakeV2:
        @contextlib.asynccontextmanager
        async def connect(self, **options: Any):
            recorded["options"] = options
            yield socket
            recorded["exited"] = True

    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            recorded["client_kwargs"] = kwargs
            self.listen = type("L", (), {"v2": FakeV2()})()

    monkeypatch.setattr(flux, "AsyncDeepgramClient", FakeClient)
    options = build_flux_options(sample_rate=16000)

    async def scenario() -> list[dict[str, Any]]:
        conn = FluxConnection("test-key", options)
        await conn.open()
        await conn.send(b"\x01\x00")
        await conn.keep_alive()
        await conn.finish()
        messages = [m async for m in conn.messages()]
        await conn.close()
        await conn.close()  # idempotent
        return messages

    messages = asyncio.run(scenario())
    assert recorded["client_kwargs"] == {"api_key": "test-key"}
    assert recorded["options"] == options and recorded["exited"] is True
    # keep-alive = 100 ms of silence (16 kHz, 16-bit mono): listen v2 has no KeepAlive message
    assert socket.sent == [("media", 2, {0, 1}), ("media", 3200, {0}), "close_stream"]
    assert [m["event"] for m in messages] == ["EndOfTurn"]
    with pytest.raises(ValueError):
        FluxConnection("", options)


def test_flux_module_never_reads_environment():
    source = Path(flux.__file__).read_text()
    assert "os.environ" not in source and "getenv" not in source and "import os" not in source


# ---------- events ----------

def test_turn_field_round_trips_and_is_omitted_when_empty():
    nova = TranscriptEvent(speaker="customer", text="Hi", is_final=True, utterance_end=True)
    assert "turn" not in json.loads(nova.to_json())  # Nova JSON unchanged
    for value in ("eager", "resumed", "end"):
        event = TranscriptEvent(speaker="customer", text="Hi", turn=value)
        data = json.loads(event.to_json())
        assert data["turn"] == value
        assert TranscriptEvent.from_json(event.to_json()) == event
        assert parse_event(event.to_json()) == event
    with pytest.raises(EventError):
        TranscriptEvent(speaker="customer", text="Hi", turn="maybe")


def test_reader_without_turn_field_ignores_it():
    """An old reader (fields without `turn`) decodes Flux events by ignoring the new key."""
    data = TranscriptEvent(speaker="rep", text="Yes.", is_final=True, utterance_end=True,
                           turn="end").to_dict()
    old_keys = {"type", "v", "speaker", "text", "is_final", "utterance_end", "start", "end"}
    old = {k: v for k, v in data.items() if k in old_keys}
    assert set(data) - old_keys == {"turn"}
    assert TranscriptEvent.from_dict(old).text == "Yes."


# ---------- core ----------

def _core_cards(events: list[TranscriptEvent]) -> tuple[list, RecordingPipeline]:
    pipeline = RecordingPipeline()
    core = Core(pipeline, **cli.stt_core_options("flux"))

    async def go() -> list:
        async def source():
            for event in events:
                yield event
        return [c async for c in core.run(source())]

    return asyncio.run(go()), pipeline


def test_core_eager_and_resumed_never_show_a_card_alone():
    q = "Does Nova-3 support diarization"
    cards, pipeline = _core_cards([
        TranscriptEvent(speaker="customer", text=q, turn="eager"),
        TranscriptEvent(speaker="customer", text=q, turn="resumed"),
    ])
    assert cards == []  # a speculative run may start, but nothing is shown without a commit
    cards, pipeline = _core_cards([
        TranscriptEvent(speaker="customer", text=q, turn="eager"),
        TranscriptEvent(speaker="customer", text=q, is_final=True, utterance_end=True,
                        start=1.0, end=2.0, turn="end"),
    ])
    assert [u for _, u in pipeline.calls] == [q] and len(cards) == 1


def _observed(speculative: bool) -> tuple[list[TranscriptEvent], list]:
    seen: list[TranscriptEvent] = []
    pipeline = RecordingPipeline()
    core = Core(pipeline, observer=seen.append, speculative=speculative)
    q = "Does Nova-3 support diarization"
    events = [
        TranscriptEvent(speaker="customer", text=q, turn="eager"),
        TranscriptEvent(speaker="customer", text=q, turn="resumed"),
        TranscriptEvent(speaker="rep", text="Sure", turn="eager"),
        TranscriptEvent(speaker="customer", text=q + "?", is_final=True, utterance_end=True,
                        start=1.0, end=2.0, turn="end"),
    ]

    async def go() -> list:
        async def source():
            for event in events:
                yield event
        return [c async for c in core.run(source())]

    return seen, asyncio.run(go())


def test_core_eager_resumed_reach_observer_only_when_speculative():
    """Observer spy: without speculation the core skips eager/resumed entirely (T45); with it
    they reach the observer (as interims, so the docs search sees the newest text)."""
    seen, cards = _observed(speculative=False)
    assert [e.turn for e in seen] == ["end"] and len(cards) == 1
    seen, cards = _observed(speculative=True)
    assert [e.turn for e in seen] == ["eager", "resumed", "eager", "end"] and len(cards) == 1


def test_flux_core_options_drop_hold_keep_merge_speculate_only_opt_in():
    nova, flux_opts = cli.stt_core_options("nova"), cli.stt_core_options("flux")
    assert nova == cli.core_options() and "speculative" not in nova
    assert flux_opts == {**cli.core_options(), "hold_s": 0.0}
    assert flux_opts["merge_gap_s"] == cli.core_options()["merge_gap_s"]
    assert cli.stt_core_options("flux", True) == {**flux_opts, "speculative": True}
    assert cli.stt_core_options("nova", True) == nova


def test_speculative_flag_and_profile_resolution(caplog):
    parser = cli.build_parser()
    assert parser.parse_args(["--live"]).speculative is None
    assert parser.parse_args(["--live", "--speculative"]).speculative is True
    assert parser.parse_args(["--live", "--no-speculative"]).speculative is False
    assert cli.resolve_speculative(None, None, "flux") is False  # default off, even for Flux
    assert cli.resolve_speculative(None, True, "flux") is True  # profile setting
    assert cli.resolve_speculative(False, True, "flux") is False  # flag wins
    assert cli.resolve_speculative(True, None, "flux") is True
    assert cli.resolve_speculative(False, None, "nova") is False
    with pytest.raises(cli.SettingError, match="--speculative needs --stt flux"):
        cli.resolve_speculative(True, None, "nova")
    with caplog.at_level(logging.WARNING, logger="live_answer_assist.cli"):
        assert cli.resolve_speculative(None, True, "nova") is False  # profile: ignored
    assert "speculative ignored" in caplog.text


def test_profile_speculative_setting_validated(tmp_path):
    base = {"description": "d", "audience_prompt": "a.md", "sources": "s.csv"}
    (tmp_path / "a.md").write_text("x")
    (tmp_path / "s.csv").write_text("x")
    profile = parse_profile("p", tmp_path, {**base, "settings": {"speculative": True}})
    assert profile.settings["speculative"] is True
    with pytest.raises(ProfileError):
        parse_profile("p", tmp_path, {**base, "settings": {"speculative": "yes"}})


@pytest.mark.parametrize("value", [0.3, 0.45, 0.9, 1])
def test_profile_flux_eager_eot_threshold_accepted(tmp_path, value):
    base = {"description": "d", "audience_prompt": "a.md", "sources": "s.csv"}
    (tmp_path / "a.md").write_text("x")
    (tmp_path / "s.csv").write_text("x")
    if value == 1:  # outside the SDK's 0.3-0.9
        with pytest.raises(ProfileError, match="from 0.3 to 0.9"):
            parse_profile("p", tmp_path, {**base, "settings": {"flux_eager_eot_threshold": 1}})
        return
    profile = parse_profile("p", tmp_path, {**base,
                                            "settings": {"flux_eager_eot_threshold": value}})
    assert profile.settings["flux_eager_eot_threshold"] == value


@pytest.mark.parametrize("value", [0.29, 0.91, "0.5", True, float("nan"), float("inf"), None])
def test_profile_flux_eager_eot_threshold_rejected(tmp_path, value):
    base = {"description": "d", "audience_prompt": "a.md", "sources": "s.csv"}
    (tmp_path / "a.md").write_text("x")
    (tmp_path / "s.csv").write_text("x")
    with pytest.raises(ProfileError, match="flux_eager_eot_threshold"):
        parse_profile("p", tmp_path, {**base, "settings": {"flux_eager_eot_threshold": value}})


def test_profile_has_no_other_flux_eot_settings(tmp_path):
    """T46b: only the eager threshold is exposed; eot_threshold / eot_timeout_ms aren't."""
    base = {"description": "d", "audience_prompt": "a.md", "sources": "s.csv"}
    (tmp_path / "a.md").write_text("x")
    (tmp_path / "s.csv").write_text("x")
    for key in ("flux_eot_threshold", "flux_eot_timeout_ms"):
        with pytest.raises(ProfileError, match="unknown key"):
            parse_profile("p", tmp_path, {**base, "settings": {key: 0.7}})


def test_eager_eot_threshold_resolution(caplog):
    assert cli.resolve_eager_eot_threshold(None, "flux") == flux.DEFAULT_EAGER_EOT_THRESHOLD
    assert cli.resolve_eager_eot_threshold(0.3, "flux") == 0.3
    with caplog.at_level(logging.WARNING, logger="live_answer_assist.cli"):
        assert cli.resolve_eager_eot_threshold(None, "nova") == 0.5
        assert "ignored" not in caplog.text
        assert cli.resolve_eager_eot_threshold(0.3, "nova") == 0.3  # unused by Nova
    assert "flux_eager_eot_threshold ignored" in caplog.text


def test_make_stt_passes_profile_eager_threshold_to_flux():
    class Capture:
        sample_rate, channels = 16000, 2

    args = cli.build_parser().parse_args(["--live", "--stt", "flux"])
    args.model, args.keyterms, args.eager_eot_threshold = FLUX_MODEL, [], 0.3
    stt = cli.make_stt(args, {"DEEPGRAM_API_KEY": "k"}, Capture())
    assert isinstance(stt, FluxStt) and stt.options["eager_eot_threshold"] == 0.3


# ---------- cli ----------

def test_stt_flag_parsing_and_resolution():
    parser = cli.build_parser()
    assert parser.parse_args(["--live", "--stt", "flux"]).stt == "flux"
    with pytest.raises(SystemExit):
        parser.parse_args(["--live", "--stt", "whisper"])
    assert cli.resolve_stt(None, None, None) == ("nova", "nova-3")
    assert cli.resolve_stt("flux", None, None) == ("flux", FLUX_MODEL)
    assert cli.resolve_stt(None, None, "flux") == ("flux", FLUX_MODEL)
    assert cli.resolve_stt("nova", None, "flux") == ("nova", "nova-3")  # flag wins
    assert cli.resolve_stt("nova", "nova-2", None) == ("nova", "nova-2")
    assert cli.resolve_stt("flux", "flux-general-multi", None) == ("flux", "flux-general-multi")
    with pytest.raises(cli.SettingError):
        cli.resolve_stt("flux", "nova-3", None)
    with pytest.raises(cli.SettingError):
        cli.resolve_stt(None, FLUX_MODEL, None)


def test_profile_stt_setting_validated(tmp_path):
    base = {"description": "d", "audience_prompt": "a.md", "sources": "s.csv"}
    (tmp_path / "a.md").write_text("x")
    (tmp_path / "s.csv").write_text("x")
    profile = parse_profile("p", tmp_path, {**base, "settings": {"stt": "flux"}})
    assert profile.settings["stt"] == "flux"
    with pytest.raises(ProfileError):
        parse_profile("p", tmp_path, {**base, "settings": {"stt": "whisper"}})


def test_cli_flux_wires_flux_adapter(cli_replay, monkeypatch, capsys):
    instances: list[Any] = []

    class RecordingStt(cli_replay["stt"]):  # the fixture's scripted STT, recording kwargs
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            instances.append(self)

    monkeypatch.setattr(cli, "FluxStt", RecordingStt)
    seen: dict[str, Any] = {}
    real_core = cli.Core

    def spy_core(*args: Any, **kwargs: Any) -> Core:
        seen.update(kwargs)
        return real_core(*args, **kwargs)

    monkeypatch.setattr(cli, "Core", spy_core)
    assert cli.main(cli_replay["argv"]("--stt", "flux")) == 0
    out = capsys.readouterr().out
    [stt] = instances
    assert stt.kwargs["model"] == FLUX_MODEL and stt.kwargs["channels"] == 2
    assert stt.kwargs["sample_rate"] == 16000 and stt.kwargs["api_key"] == "dg-test-key"
    assert stt.kwargs["eager_eot_threshold"] == flux.DEFAULT_EAGER_EOT_THRESHOLD
    assert f"speech-to-text: Flux ({FLUX_MODEL}), one connection per speaker" in out
    assert "dg-test-key" not in out
    assert seen["hold_s"] == 0.0 and seen["merge_gap_s"] == cli.core_options()["merge_gap_s"]
    assert "speculative" not in seen and "speculative" not in out  # its own opt-in, off
    assert out.count("ANSWER:") == 1


def test_cli_flux_speculative_opt_in_wires_core_and_status(cli_replay, monkeypatch, capsys):
    monkeypatch.setattr(cli, "FluxStt", cli_replay["stt"])
    seen: dict[str, Any] = {}
    real_core = cli.Core

    def spy_core(*args: Any, **kwargs: Any) -> Core:
        seen.update(kwargs)
        return real_core(*args, **kwargs)

    monkeypatch.setattr(cli, "Core", spy_core)
    assert cli.main(cli_replay["argv"]("--stt", "flux", "--speculative")) == 0
    out = capsys.readouterr().out
    assert seen["speculative"] is True
    assert "speculative cards on (experimental)" in out
    assert "speculative runs: started=0 used=0 wasted=0" in out  # end-of-run status line
    assert out.count("ANSWER:") == 1


def test_cli_speculative_with_nova_is_usage_error(cli_replay, capsys):
    assert cli.main(cli_replay["argv"]("--speculative")) == 2
    assert "--speculative needs --stt flux" in capsys.readouterr().err


def test_cli_nova_default_has_no_flux_status(cli_replay, monkeypatch, capsys):
    monkeypatch.setattr(cli, "FluxStt", None)  # never constructed on the default path
    assert cli.main(cli_replay["argv"]()) == 0
    out = capsys.readouterr().out
    assert "Flux" not in out and "speculative" not in out


def test_cli_flux_with_nova_model_is_usage_error(cli_replay, capsys):
    assert cli.main(cli_replay["argv"]("--stt", "flux", "--model", "nova-3")) == 2
    assert "not a Flux model" in capsys.readouterr().err


# ---------- measurement helper ----------

def test_stt_latency_percentile(monkeypatch, capsys):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    spec = importlib.util.spec_from_file_location("stt_latency", REPO / "scripts" / "stt_latency.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    values = [100.0, 300.0, 200.0, 400.0]
    assert module.percentile(values, 50) == 200.0
    assert module.percentile(values, 95) == 400.0
    assert module.main(["x.wav"]) == 2  # no key in env: one-line error, no network
    assert "DEEPGRAM_API_KEY" in capsys.readouterr().err
