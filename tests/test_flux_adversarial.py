"""T45 tester: adversarial checks of the Flux adapter with fake connections (no network, no keys).

Complements tests/test_flux.py: interleaved channels, odd chunk boundaries, turn edge cases,
mid-stream failures and cancellation, keep-alive timing, Nova byte-identity pins.
"""

import asyncio
import contextlib
import json
import random
import urllib.parse
from typing import Any

import pytest

from dg_link_helper import cli
from dg_link_helper.engine.core import Core
from dg_link_helper.engine.flux import (
    ChannelSplitter,
    FluxStt,
    FluxTurnAssembler,
    build_flux_options,
    split_channels,
)
from dg_link_helper.engine.stt import SttError, build_connect_options
from dg_link_helper.events import EventError, TranscriptEvent, parse_event
from tests.test_core import RecordingPipeline
from tests.test_flux import (
    QUESTION_WORDS,
    FakeFlux,
    _mono,
    _stereo,
    chunks,
    question_turn,
    run_flux,
    turn,
)


# ---------- interleaved channels ----------

class PacedFlux(FakeFlux):
    """FakeFlux that waits `delay` before each scripted message (forces interleaving)."""

    def __init__(self, scripted: list[dict[str, Any]], delay: float) -> None:
        super().__init__(scripted)
        self.delay = delay

    async def messages(self):
        for message in self.scripted:
            await asyncio.sleep(self.delay)
            yield message
        await self._finished.wait()


def test_interleaved_channels_keep_speaker_and_per_speaker_order():
    rep_script = [turn("Update", f"rep {i}", [("rep", i, i + 0.5)]) for i in range(5)]
    rep_script.append(turn("EndOfTurn", "rep 4", [("rep", 4.0, 4.5)]))
    cust_script = [turn("Update", f"cust {i}", [("cust", i, i + 0.5)]) for i in range(5)]
    cust_script.append(question_turn())
    rep, customer = PacedFlux(rep_script, 0.003), PacedFlux(cust_script, 0.004)
    events = run_flux([rep, customer], tuple(_stereo([0] * 10, [0] * 10) for _ in range(20)))
    speakers = [e.speaker for e in events]
    # actually interleaved (not all rep first)
    assert speakers != sorted(speakers) and speakers != sorted(speakers, reverse=True)
    rep_texts = [e.text for e in events if e.speaker == "rep"]
    cust_texts = [e.text for e in events if e.speaker == "customer"]
    assert rep_texts == [f"rep {i}" for i in range(5)] + ["rep 4"]
    assert cust_texts == [f"cust {i}" for i in range(5)] + ["Does Nova-3 diarize?"]
    assert all(e.text.startswith("rep") for e in events if e.speaker == "rep")
    assert [e.utterance_end for e in events].count(True) == 2


# ---------- odd frame sizes ----------

def _random_cuts(data: bytes, seed: int) -> list[bytes]:
    rng = random.Random(seed)
    out, i = [], 0
    while i < len(data):
        n = rng.randint(1, 37)
        out.append(data[i:i + n])
        i += n
    return out


@pytest.mark.parametrize("seed", range(5))
def test_stereo_odd_chunk_boundaries_reassemble_exactly(seed):
    rng = random.Random(1000 + seed)
    rep = [rng.randint(-32768, 32767) for _ in range(301)]
    cust = [rng.randint(-32768, 32767) for _ in range(301)]
    data = _stereo(rep, cust)
    splitter = ChannelSplitter(2)
    got_rep, got_cust = bytearray(), bytearray()
    for piece in _random_cuts(data, seed):
        r, c = splitter.split(piece)
        assert len(r) % 2 == 0 and len(r) == len(c)
        got_rep += r
        got_cust += c
    assert bytes(got_rep) == _mono(rep) and bytes(got_cust) == _mono(cust)


def test_stream_with_odd_chunks_and_trailing_partial_frame():
    data = _stereo(list(range(50)), [-x for x in range(50)])
    pieces = tuple(_random_cuts(data + b"\x07\x00\x01", 7))  # + 3 stray bytes (partial frame)
    rep, customer = FakeFlux([]), FakeFlux([question_turn()])
    events = run_flux([rep, customer], pieces)
    assert b"".join(rep.sent) == _mono(list(range(50)))
    assert b"".join(customer.sent) == _mono([-x for x in range(50)])
    assert all(chunk for chunk in rep.sent + customer.sent)  # never an empty send
    assert all(len(chunk) % 2 == 0 for chunk in rep.sent + customer.sent)
    assert [e.utterance_end for e in events] == [True]


def test_mono_odd_chunks_never_send_half_samples():
    data = _mono(list(range(-40, 41)))
    pieces = tuple(_random_cuts(data + b"\x09", 3))
    customer = FakeFlux([])
    run_flux([customer], pieces, channels=1)
    assert b"".join(customer.sent) == data
    assert all(len(chunk) % 2 == 0 and chunk for chunk in customer.sent)


def test_split_channels_rejects_partial_frames_directly():
    with pytest.raises(ValueError):
        split_channels(b"\x00" * 6, 2)
    assert split_channels(b"", 2) == [b"", b""]


# ---------- turn edge cases ----------

def test_end_of_turn_with_empty_words_uses_window_or_zero():
    asm = FluxTurnAssembler("customer")
    [e] = asm.handle(turn("EndOfTurn", "Is it HIPAA?", [], window=(4.0, 5.5)))
    assert (e.start, e.end, e.is_final, e.turn) == (4.0, 5.5, True, "end")
    msg = turn("EndOfTurn", "Hello", None)
    msg.update(words=None, audio_window_start=None, audio_window_end=None)
    [e] = FluxTurnAssembler("customer").handle(msg)
    assert (e.start, e.end) == (0.0, 0.0)
    # words without timings fall back too; end never precedes start
    msg = turn("EndOfTurn", "Hi", None, window=(3.0, 1.0))
    msg["words"] = [{"word": "Hi"}]
    [e] = FluxTurnAssembler("customer").handle(msg)
    assert e.start == 3.0 and e.end >= e.start


def test_empty_end_of_turn_after_update_commits_the_last_known_text():
    """T46 follow-up: an EndOfTurn with no transcript after an Update with text commits the
    Update's text (and its word span) instead of dropping the turn; nothing is left to flush."""
    asm = FluxTurnAssembler("customer")
    assert len(asm.handle(turn("Update", "um is it", [("um", 1.0, 1.2), ("it", 1.4, 1.6)]))) == 1
    [final] = asm.handle(turn("EndOfTurn", "", [], window=(0.0, 9.0)))
    assert (final.text, final.is_final, final.utterance_end, final.turn) == (
        "um is it", True, True, "end")
    assert (final.start, final.end) == (1.0, 1.6)
    assert asm.flush() == []
    assert asm.handle(turn("EndOfTurn", "", [])) == []  # no open turn: still nothing
    # the next turn's first Update is emitted again (interim dedup was reset)
    assert len(asm.handle(turn("Update", "um is it", [("um", 2.0, 2.2)]))) == 1


def test_update_after_end_of_turn_starts_a_fresh_turn():
    asm = FluxTurnAssembler("customer")
    events = []
    events += asm.handle(turn("Update", "Hi", [("Hi", 0.1, 0.3)], index=0))
    events += asm.handle(turn("EndOfTurn", "Hi", [("Hi", 0.1, 0.3)], index=0))
    # the next turn opens with the same words as the last interim: still emitted (dedup reset)
    events += asm.handle(turn("Update", "Hi", [("Hi", 2.0, 2.2)], index=1))
    events += asm.handle(turn("Update", "Hi again", [("Hi", 2.0, 2.2), ("again", 2.2, 2.6)],
                              index=1))
    assert [(e.text, e.is_final, e.start) for e in events] == [
        ("Hi", False, 0.1), ("Hi", True, 0.1), ("Hi", False, 2.0), ("Hi again", False, 2.0)]
    [flushed] = asm.flush()  # only the new turn is closed at end of stream
    assert (flushed.text, flushed.start, flushed.end, flushed.turn) == ("Hi again", 2.0, 2.6, "end")


def test_end_of_turn_text_wins_over_eager_text():
    asm = FluxTurnAssembler("customer")
    asm.handle(turn("EagerEndOfTurn", "Does Nova", QUESTION_WORDS[:2]))
    asm.handle(turn("TurnResumed", "Does Nova", QUESTION_WORDS[:2]))
    [final] = asm.handle(question_turn())
    assert final.text == "Does Nova-3 diarize?" and final.utterance_end


def test_whitespace_is_normalized_in_turn_text():
    [e] = FluxTurnAssembler("customer").handle(turn("EndOfTurn", "  Does\n it   work? ", []))
    assert e.text == "Does it work?"


def test_unknown_turn_event_is_ignored_but_keeps_text_open():
    asm = FluxTurnAssembler("customer")
    assert asm.handle(turn("SomethingNew", "future text", [("x", 1.0, 2.0)])) == []
    [flushed] = asm.flush()
    assert flushed.text == "future text"


# ---------- failures mid-stream ----------

class CrashingFlux(FakeFlux):
    """Yields its script, then the websocket dies with an exception."""

    async def messages(self):
        for message in self.scripted:
            await asyncio.sleep(0)
            yield message
        await asyncio.sleep(0.02)
        raise ConnectionResetError("socket dropped")


def test_connection_error_on_one_channel_while_other_runs():
    rep = PacedFlux([turn("Update", f"talking {i}", [("t", i, i + 0.1)]) for i in range(50)],
                    0.01)
    customer = CrashingFlux([turn("Update", "Does", QUESTION_WORDS[:1])])
    with pytest.raises(SttError, match="customer connection failed \\(ConnectionResetError\\)"):
        run_flux([rep, customer], tuple(_stereo([0], [0]) for _ in range(5)), timeout=3)
    assert rep.calls.count("close") >= 1 and customer.calls.count("close") >= 1


def test_send_failure_on_one_channel_surfaces_and_closes_both():
    class BadSend(FakeFlux):
        async def send(self, audio: bytes) -> None:
            raise ConnectionResetError("send failed")

    rep, customer = FakeFlux([]), BadSend([])
    with pytest.raises(ConnectionResetError, match="send failed"):
        run_flux([rep, customer], (_stereo([0], [0]),))
    assert "close" in rep.calls and "close" in customer.calls


def test_close_errors_never_skip_the_other_connection():
    class BadClose(FakeFlux):
        async def close(self) -> None:
            self.calls.append("close")
            self._closed.set()
            raise RuntimeError("close failed")

    rep, customer = BadClose([]), FakeFlux([question_turn()])
    events = run_flux([rep, customer], (_stereo([0], [0]),))
    assert [e.speaker for e in events] == ["customer"]
    assert "close" in rep.calls and "close" in customer.calls


# ---------- cancel / close mid-turn ----------

def _adapter(conns: list[FakeFlux], **kwargs: Any) -> FluxStt:
    pending = list(conns)
    return FluxStt(api_key="", sample_rate=16000, connection_factory=lambda o: pending.pop(0),
                   **kwargs)


def test_consumer_closing_mid_turn_closes_connections_and_audio():
    rep = FakeFlux([])
    customer = FakeFlux([turn("Update", "Does", QUESTION_WORDS[:1]),
                         turn("Update", "Does Nova-3", QUESTION_WORDS[:2])])
    adapter = _adapter([rep, customer], keepalive_s=0.01)
    audio_closed = []

    async def endless():
        try:
            while True:
                await asyncio.sleep(0.001)
                yield _stereo([0], [0])
        finally:
            audio_closed.append(True)

    async def go() -> list[TranscriptEvent]:
        got = []
        async with contextlib.aclosing(adapter.stream(endless())) as events:
            async for event in events:
                got.append(event)
                break  # leave mid-turn
        keepalives = (rep.calls.count("keep_alive"), customer.calls.count("keep_alive"))
        await asyncio.sleep(0.05)  # nothing keeps running after close
        assert (rep.calls.count("keep_alive"), customer.calls.count("keep_alive")) == keepalives
        return got

    got = asyncio.run(asyncio.wait_for(go(), 5))
    assert [e.text for e in got] == ["Does"]
    assert "close" in rep.calls and "close" in customer.calls
    assert "finish" not in customer.calls  # audio never ended: no flush, no fake final
    assert audio_closed == [True]


def test_task_cancel_mid_turn_closes_connections():
    rep, customer = FakeFlux([]), FakeFlux([turn("Update", "Does", QUESTION_WORDS[:1])])
    adapter = _adapter([rep, customer])
    seen: list[TranscriptEvent] = []

    async def endless():
        while True:
            await asyncio.sleep(0.001)
            yield _stereo([0], [0])

    async def consume() -> None:
        async with contextlib.aclosing(adapter.stream(endless())) as events:
            async for event in events:
                seen.append(event)

    async def go() -> None:
        task = asyncio.create_task(consume())
        while not seen:
            await asyncio.sleep(0.005)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(asyncio.wait_for(go(), 5))
    assert "close" in rep.calls and "close" in customer.calls
    assert not any(e.utterance_end for e in seen)


# ---------- mono WAV ----------

def test_mono_maps_only_customer_and_opens_one_connection():
    opened: list[dict[str, Any]] = []
    customer = FakeFlux([turn("Update", "Hi", [("Hi", 0.1, 0.2)]), question_turn()])

    def factory(options):
        opened.append(options)
        return customer

    adapter = FluxStt(api_key="", sample_rate=8000, channels=1, connection_factory=factory)

    async def go():
        return [e async for e in adapter.stream(chunks(_mono([1, 2]), _mono([3])))]

    events = asyncio.run(asyncio.wait_for(go(), 5))
    assert len(opened) == 1 and opened[0]["sample_rate"] == 8000
    assert {e.speaker for e in events} == {"customer"}
    assert customer.sent == [_mono([1, 2]), _mono([3])]


# ---------- keep-alive ----------

def test_no_keepalive_while_audio_flows():
    rep, customer = FakeFlux([]), FakeFlux([])
    adapter = _adapter([rep, customer], keepalive_s=0.2)

    async def go():
        async for _ in adapter.stream(chunks(*(_stereo([0], [0]) for _ in range(40)),
                                             pause=0.005)):
            pass

    asyncio.run(asyncio.wait_for(go(), 5))
    assert "keep_alive" not in rep.calls and "keep_alive" not in customer.calls


def test_keepalive_disabled_and_never_after_finish():
    rep, customer = FakeFlux([]), FakeFlux([])
    adapter = _adapter([rep, customer], keepalive_s=0)

    async def go():
        async for _ in adapter.stream(chunks(_stereo([0], [0]), _stereo([0], [0]), pause=0.05)):
            pass

    asyncio.run(asyncio.wait_for(go(), 5))
    assert "keep_alive" not in rep.calls + customer.calls

    class SlowDrain(FakeFlux):
        async def messages(self):
            await self._finished.wait()
            await asyncio.sleep(0.1)  # server still sending after end of audio
            return
            yield  # pragma: no cover  (makes this an async generator)

    rep, customer = SlowDrain([]), SlowDrain([])
    adapter = _adapter([rep, customer], keepalive_s=0.02)
    asyncio.run(asyncio.wait_for(go(), 5))
    for conn in (rep, customer):
        assert "keep_alive" not in conn.calls[conn.calls.index("finish"):]


# ---------- end to end into the core ----------

def test_flux_stream_into_core_cards_only_customer_finals():
    rep = FakeFlux([turn("EndOfTurn", "How does Nova-3 handle accents?", [("How", 0.5, 2.0)])])
    customer = FakeFlux([
        turn("Update", "Does Nova-3", QUESTION_WORDS[:2]),
        question_turn("EagerEndOfTurn"),
        turn("TurnResumed", "Does Nova-3 diarize?", QUESTION_WORDS),
        question_turn(),
    ])
    pending = [rep, customer]
    adapter = FluxStt(api_key="", sample_rate=16000, connection_factory=lambda o: pending.pop(0))
    pipeline = RecordingPipeline()
    core = Core(pipeline, **cli.stt_core_options("flux"))

    async def go():
        return [c async for c in core.run(adapter.stream(chunks(_stereo([0], [0]))))]

    cards = asyncio.run(asyncio.wait_for(go(), 10))
    # T46: the eager signal starts a speculative run, TurnResumed wastes it, the committed
    # turn runs again; only the committed run's card is shown.
    calls = [u for _, u in pipeline.calls]
    assert calls[-1] == "Does Nova-3 diarize?" and set(calls) == {"Does Nova-3 diarize?"}
    stats = core.spec_stats()
    assert len(calls) == 1 + stats.cancelled + stats.discarded and stats.used == 0
    assert len(cards) == 1


# ---------- SDK URL ----------

@pytest.mark.parametrize("kwargs", [
    {"sample_rate": 8000, "eager_eot_threshold": None},
    {"sample_rate": 48000, "model": "flux-general-multi", "eot_threshold": 0.7,
     "eot_timeout_ms": 5000},
])
def test_sdk_url_always_has_mip_opt_out(monkeypatch, kwargs):
    from deepgram import AsyncDeepgramClient
    from deepgram.listen.v2 import client as v2_client

    seen: dict[str, Any] = {}

    class Stop(Exception):
        pass

    @contextlib.asynccontextmanager
    async def fake_connect(url: str, **kw: Any):
        seen["url"] = url
        seen["headers"] = kw
        raise Stop
        yield  # pragma: no cover

    monkeypatch.setattr(v2_client, "websockets_client_connect", fake_connect)
    options = build_flux_options(**kwargs)

    async def go() -> None:
        async with AsyncDeepgramClient(api_key="k-secret").listen.v2.connect(**options):
            pass  # pragma: no cover

    with pytest.raises(Stop):
        asyncio.run(go())
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(seen["url"]).query)
    assert query["mip_opt_out"] == ["true"]
    assert query["sample_rate"] == [str(kwargs["sample_rate"])]
    assert "keyterm" not in query
    assert ("eager_eot_threshold" in query) == (kwargs.get("eager_eot_threshold", 0.5) is not None)
    assert "k-secret" not in seen["url"]


# ---------- Nova byte identity (pinned to the pre-T45 output) ----------

def test_nova_transcript_json_is_byte_identical_to_pre_t45():
    event = TranscriptEvent(speaker="customer", text="Hi?", is_final=True, utterance_end=True,
                            start=1.0, end=2.5)
    expected = ('{"speaker": "customer", "text": "Hi?", "is_final": true, "utterance_end": true, '
                '"start": 1.0, "end": 2.5, "type": "transcript", "v": 1}')
    assert event.to_json() == expected
    assert parse_event(expected).to_json() == expected
    assert list(event.to_dict()) == ["speaker", "text", "is_final", "utterance_end", "start",
                                     "end", "type", "v"]


def test_nova_connect_options_unchanged():
    assert build_connect_options(sample_rate=16000, keyterms=["async"]) == {
        "model": "nova-3", "encoding": "linear16", "sample_rate": 16000, "channels": 2,
        "multichannel": True, "interim_results": True, "endpointing": 300,
        "utterance_end_ms": 1000, "vad_events": True, "smart_format": True, "punctuate": True,
        "mip_opt_out": True, "keyterm": ["async"],
    }
    assert cli.stt_core_options("nova") == cli.core_options() == {"hold_s": 1.0,
                                                                   "merge_gap_s": 2.0}
    assert cli.stt_core_options("nova") is not cli.stt_core_options("nova")  # no shared state


def test_turn_field_rejects_bad_json_values():
    base = json.loads(TranscriptEvent(speaker="rep", text="x").to_json())
    for bad in ("END", "maybe", 1, None):
        with pytest.raises(EventError):
            parse_event(json.dumps({**base, "turn": bad}))
    assert parse_event(json.dumps({**base, "turn": ""})).to_json() == json.dumps(base)


def test_profile_flux_with_explicit_nova_model_is_rejected():
    with pytest.raises(cli.SettingError):
        cli.resolve_stt(None, "nova-3", "flux")  # profile picks flux, flag model is Nova
    assert cli.resolve_stt("nova", None, "flux") == ("nova", "nova-3")
