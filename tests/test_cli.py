"""Tests for the CLI wiring (no network, no audio devices, no real keys)."""

from __future__ import annotations

import ast
import asyncio
import logging
import os
import re
import signal
import wave
from pathlib import Path
from typing import Any

import pytest

from live_answer_assist import cli
from live_answer_assist.engine.answer import WARMUP_CRITIC_USER, WARMUP_WRITER_USER
from live_answer_assist.engine.guards import check_commitments
from live_answer_assist.engine.docs_index import Chunk, DocsIndex, LoadedDocs
from live_answer_assist.engine.sources import load_sources
from live_answer_assist.engine.stt import SttError
from live_answer_assist.engine.toc import build_toc, toc_page_count
from live_answer_assist.events import TranscriptEvent
from live_answer_assist.profiles import load_profile
from tests.fakes import FakeLlm, LlmCall, critic_json, ends_stopped

REPO = Path(__file__).resolve().parent.parent
PACKAGE = REPO / "live_answer_assist"
DIAR = "https://developers.deepgram.com/docs/diarization"
QUESTION = "Can you send me the diarization docs?"
SECRET_DG = "dg-test-SECRET-123"
SECRET_AN = "sk-test-SECRET-456"

WRITER_CARD = f"""QUESTION: {QUESTION}
SAY THIS: Turn on diarization with diarize=true; each word gets a speaker label.
DETAILS:
LINKS:
- Speaker Diarization — {DIAR}
CONFIDENCE: High — none"""
PASS_JSON = critic_json()


@pytest.fixture(autouse=True)
def _restore_logging():
    logger = logging.getLogger("live_answer_assist")
    level = logger.level
    yield
    logger.setLevel(level)


@pytest.fixture
def keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPGRAM_API_KEY", SECRET_DG)
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET_AN)
    monkeypatch.delenv("WRITER_MODEL", raising=False)
    monkeypatch.delenv("CRITIC_MODEL", raising=False)
    monkeypatch.delenv("WRITER_EFFORT", raising=False)
    monkeypatch.delenv("CRITIC_EFFORT", raising=False)
    monkeypatch.delenv("MIN_CRITIC_SCORE", raising=False)


def _wav(path: Path, seconds: float = 0.2, rate: int = 16000, channels: int = 1) -> Path:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\x00\x00" * channels * int(rate * seconds))
    return path


# ---------- argument parsing ----------

def test_modes_are_required_and_exclusive(capsys):
    parser = cli.build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args([])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--live", "--replay", "x.wav"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit):
        parser.parse_args(["--live", "--list-devices"])


def test_defaults():
    args = cli.build_parser().parse_args(["--live"])
    assert args.live and args.replay is None and not args.list_devices
    assert args.profile is None and args.package is None
    assert cli.package_name(args) == "appeng"  # default package (--profile is an alias)
    assert args.sources is None and args.audience is None  # resolved from the profile
    assert args.mic_device is None and args.system_device is None
    assert args.cache_dir == Path(".cache/sources")
    assert args.refresh_sources is False
    assert args.prompts_dir is None
    assert args.model is None and args.stt is None  # resolved with the profile (T45)
    assert cli.resolve_stt(args.stt, args.model, None) == ("nova", "nova-3")
    assert args.verbose == 0


def test_device_specs_digit_to_int():
    args = cli.build_parser().parse_args(
        ["--live", "--mic-device", "3", "--system-device", "BlackHole 2ch", "-v"]
    )
    assert args.mic_device == 3
    assert args.system_device == "BlackHole 2ch"
    assert args.verbose == 1
    assert cli.device_spec(" 12 ") == 12
    assert cli.device_spec("MacBook Pro Microphone") == "MacBook Pro Microphone"


@pytest.mark.parametrize("argv, message", [
    (["--live", "--mic-as-customer", "--system-device", "BlackHole"], "--system-device"),
    (["--replay", "x.wav", "--mic-as-customer"], "requires --live"),
    (["--list-devices", "--mic-as-customer"], "requires --live"),
])
def test_mic_as_customer_invalid_combinations_exit_2(argv, message, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_mic_as_customer_parses_with_live_and_mic_device():
    args = cli.build_parser().parse_args(["--live", "--mic-as-customer", "--mic-device", "USB"])
    assert args.mic_as_customer and args.mic_device == "USB"
    assert cli.build_parser().parse_args(["--live"]).mic_as_customer is False


def test_audience_choices():
    assert cli.build_parser().parse_args(["--live", "--audience", "sales"]).audience == "sales"
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["--live", "--audience", "cfo"])


def _appeng() -> Any:
    return load_profile("appeng", REPO / "profiles")


def test_default_prompts_dir_is_repo_prompts():
    assert cli.default_prompts_dir() == REPO / "prompts"


# ---------- keys ----------

@pytest.mark.parametrize(
    ("env", "missing"),
    [
        ({}, ["DEEPGRAM_API_KEY", "ANTHROPIC_API_KEY"]),
        ({"DEEPGRAM_API_KEY": SECRET_DG}, ["ANTHROPIC_API_KEY"]),
        ({"ANTHROPIC_API_KEY": SECRET_AN, "DEEPGRAM_API_KEY": "  "}, ["DEEPGRAM_API_KEY"]),
    ],
)
def test_missing_keys_exit_2_names_vars_never_values(monkeypatch, capsys, tmp_path, env, missing):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    def boom(*a: Any, **k: Any) -> None:
        raise AssertionError("must not start anything before keys are checked")

    monkeypatch.setattr(cli, "load_sources", boom)
    monkeypatch.setattr(cli, "ReplayCapture", boom)
    code = cli.main(["--replay", str(_wav(tmp_path / "a.wav"))])
    out, err = capsys.readouterr()
    assert code == 2
    assert out == ""
    assert len(err.strip().splitlines()) == 1
    for name in missing:
        assert name in err
    for name in set(cli.KEY_VARS) - set(missing):
        assert name not in err
    assert SECRET_DG not in out + err and SECRET_AN not in out + err


def test_read_keys_strips_and_returns_both():
    keys = cli.read_keys({"DEEPGRAM_API_KEY": " a ", "ANTHROPIC_API_KEY": "b"})
    assert keys == {"DEEPGRAM_API_KEY": "a", "ANTHROPIC_API_KEY": "b"}


# ---------- --list-devices ----------

def test_list_devices_needs_no_keys(monkeypatch, capsys):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(
        cli, "list_input_devices", lambda: [(0, "MacBook Pro Microphone", 1), (4, "BlackHole 2ch", 2)]
    )
    assert cli.main(["--list-devices"]) == 0
    out, err = capsys.readouterr()
    assert "  0  MacBook Pro Microphone  (1 ch)" in out
    assert "  4  BlackHole 2ch  (2 ch)" in out
    assert err == ""


def test_list_devices_error_exit_1(monkeypatch, capsys):
    def broken() -> list:
        raise OSError("PortAudio not available")

    monkeypatch.setattr(cli, "list_input_devices", broken)
    assert cli.main(["--list-devices"]) == 1
    err = capsys.readouterr().err
    assert err.strip() == "live-answer-assist: error: PortAudio not available"


# ---------- end-to-end replay wiring with fakes ----------

class FakeStt:
    """Stands in for DeepgramStt: drains the audio, then yields scripted events."""

    instances: list["FakeStt"] = []
    events: list[TranscriptEvent] = []
    action: Any = None  # optional async callable run after the audio is drained

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.chunks = 0
        FakeStt.instances.append(self)

    async def stream(self, audio):
        async for _ in audio:
            self.chunks += 1
        if FakeStt.action is not None:
            await FakeStt.action()
        for event in FakeStt.events:
            yield event


def _customer(text: str) -> TranscriptEvent:
    return TranscriptEvent(speaker="customer", text=text, is_final=True, utterance_end=True)


@pytest.fixture
def fakes(monkeypatch, keys, tmp_path):
    """Patch network-facing pieces; return the FakeLlm and recorded state."""

    def handler(call: LlmCall) -> str:
        return PASS_JSON if "# Card to review" in call.user else WRITER_CARD

    llm = FakeLlm(handler=handler)
    state: dict[str, Any] = {"llm_keys": [], "closed": []}

    def make_llm(api_key: str, **kw: Any) -> FakeLlm:
        state["llm_keys"].append(api_key)
        return llm

    async def fake_load_docs_index(sources, **kw):
        state["index_kwargs"] = kw
        chunk = Chunk(url=DIAR, title="Speaker Diarization", text="Set diarize=true.",
                      topic="Speech-to-text")
        return LoadedDocs(
            index=DocsIndex([chunk]),
            statuses={s.url: "cached" for s in sources},
            elapsed_s=0.0,
        )

    real_replay = cli.ReplayCapture

    def make_replay(path):
        capture = real_replay(path)
        original_close = capture.close

        def close() -> None:
            state["closed"].append(True)
            original_close()

        capture.close = close
        return capture

    FakeStt.instances = []
    FakeStt.events = [
        TranscriptEvent(speaker="rep", text="Hi, thanks for joining.", is_final=True,
                        utterance_end=True),
        TranscriptEvent(speaker="customer", text="Can you send", is_final=False),
        _customer(QUESTION),
    ]
    FakeStt.action = None
    monkeypatch.setattr(cli, "AnthropicLlm", make_llm)
    monkeypatch.setattr(cli, "load_docs_index", fake_load_docs_index)
    monkeypatch.setattr(cli, "DeepgramStt", FakeStt)
    monkeypatch.setattr(cli, "ReplayCapture", make_replay)
    state["llm"] = llm
    state["wav"] = _wav(tmp_path / "call.wav")
    state["cache"] = tmp_path / "cache"
    return state


def _replay_args(fakes: dict[str, Any], *extra: str, warmup: bool = False) -> list[str]:
    """Replay args; warm-up is off unless asked for, so LLM calls are only per-card calls."""
    return [
        "--replay", str(fakes["wav"]), "--sources", str(REPO / "sources.csv"),
        "--cache-dir", str(fakes["cache"]), *([] if warmup else ["--no-warmup"]), *extra,
    ]


def test_replay_end_to_end_prints_one_card(fakes, capsys):
    code = cli.main(_replay_args(fakes, "--model", "nova-2"))
    out, err = capsys.readouterr()
    assert code == 0, err
    assert err == ""
    assert out.count("ANSWER:") == 1
    assert f"Q: {QUESTION}" in out
    assert f"• Speaker Diarization — {DIAR}" in out
    assert "High · " in out
    assert re.search(r"loading \d+ approved sources…", out)
    assert "knowledge ready in 0.0s (" in out
    assert "cached, 0 fetched, 0 failed, 0 link-only; 1 docs chunks)" in out
    assert out.rstrip().endswith("replay finished")
    # wiring
    stt = FakeStt.instances[0]
    assert stt.kwargs == {
        "api_key": SECRET_DG, "sample_rate": 16000, "channels": 2, "model": "nova-2",
        "keyterms": list(load_profile("appeng", REPO / "profiles").settings["keyterms"]),
    }
    assert stt.chunks == 2  # 0.2 s at 100 ms chunks
    assert fakes["llm_keys"] == [SECRET_AN]
    assert [c.model for c in fakes["llm"].calls] == ["claude-haiku-5-5"] * 2
    assert fakes["closed"]
    assert SECRET_DG not in out and SECRET_AN not in out


def test_docs_index_wiring_and_refresh_flag(fakes, capsys):
    assert cli.main(_replay_args(fakes)) == 0
    kwargs = dict(fakes["index_kwargs"])
    assert callable(kwargs.pop("progress"))
    assert kwargs == {"cache_dir": fakes["cache"], "refresh": False,
                      "deadline_s": cli.DEFAULT_FETCH_DEADLINE_S}
    writer = fakes["llm"].calls[0]
    retrieved = writer.system[-1]["text"]
    assert retrieved.startswith("# Knowledge sources (retrieved for this question)")
    assert DIAR in retrieved and "cache_control" not in writer.system[-1]
    assert cli.main(_replay_args(fakes, "--refresh-sources")) == 0
    assert fakes["index_kwargs"]["refresh"] is True
    assert cli.main(_replay_args(fakes, "--fetch-deadline", "7.5")) == 0
    assert fakes["index_kwargs"]["deadline_s"] == 7.5


def test_notes_dir_flag_adds_internal_notes_to_search(fakes, capsys, tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / ("Diarization Tips " + "a" * 32 + ".md")).write_text(
        "# Diarization Tips\n\nInternal: diarization docs requests go to the wiki "
        "https://wiki.example/diar.\n", encoding="utf-8")
    code = cli.main(_replay_args(fakes, "--notes-dir", str(notes)))
    out, err = capsys.readouterr()
    assert code == 0, err
    assert "internal notes: 1 file(s), 1 chunks; used for answers, never linked" in out
    retrieved = fakes["llm"].calls[0].system[-1]["text"]
    assert "internal note: Diarization Tips" in retrieved
    assert "wiki.example" not in retrieved and "note:Diarization" not in retrieved
    assert out.count("ANSWER:") == 1  # the docs card still shows


def _profile_with_notes(tmp_path: Path, notes_dir: str) -> Path:
    """A profiles dir with profile "n" whose notes_dir is `notes_dir` (relative to it)."""
    profile_dir = tmp_path / "profiles" / "n"
    profile_dir.mkdir(parents=True)
    (profile_dir / "profile.toml").write_text(
        'description = "notes"\n'
        f'audience_prompt = "{REPO / "prompts" / "audience_appeng.md"}"\n'
        f'sources = "{REPO / "sources.csv"}"\n'
        f'notes_dir = "{notes_dir}"\n',
        encoding="utf-8",
    )
    return tmp_path / "profiles"


def _note(folder: Path, title: str, body: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{title}.md").write_text(f"# {title}\n\n{body}\n", encoding="utf-8")


def test_notes_dir_flag_beats_profile_notes_dir_end_to_end(fakes, monkeypatch, capsys,
                                                           tmp_path):
    profiles = _profile_with_notes(tmp_path, "profile-notes")
    _note(profiles / "n" / "profile-notes", "Profile Note", "Diarization docs from profile.")
    _note(tmp_path / "flag-notes", "Flag Note", "Diarization docs from the flag.")
    monkeypatch.setattr(cli, "default_profiles_dir", lambda: profiles)

    assert cli.main(_replay_args(fakes, "--profile", "n")) == 0
    retrieved = fakes["llm"].calls[0].system[-1]["text"]
    assert "internal note: Profile Note" in retrieved

    fakes["llm"].calls.clear()
    args = _replay_args(fakes, "--profile", "n", "--notes-dir", str(tmp_path / "flag-notes"))
    assert cli.main(args) == 0
    retrieved = fakes["llm"].calls[0].system[-1]["text"]
    assert "internal note: Flag Note" in retrieved and "Profile Note" not in retrieved


def test_profile_notes_dir_missing_folder_exits_2(fakes, monkeypatch, capsys, tmp_path):
    profiles = _profile_with_notes(tmp_path, "no-such-notes")
    monkeypatch.setattr(cli, "default_profiles_dir", lambda: profiles)
    assert cli.main(_replay_args(fakes, "--profile", "n")) == 2
    assert "notes directory not found" in capsys.readouterr().err
    assert fakes["llm"].calls == []


def test_notes_never_crowd_out_docs_in_cli(fakes, capsys, tmp_path):
    for i in range(4):
        _note(tmp_path / "notes", f"Note {i}",
              "Send me the diarization docs: diarization docs diarization speakers.")
    assert cli.main(_replay_args(fakes, "--notes-dir", str(tmp_path / "notes"))) == 0
    retrieved = fakes["llm"].calls[0].system[-1]["text"]
    assert retrieved.count("internal note:") == 2
    assert f"URL: {DIAR}" in retrieved


def test_toc_of_all_sources_is_in_the_cached_block(fakes, capsys):
    assert cli.main(_replay_args(fakes)) == 0
    toc = build_toc(load_sources(REPO / "sources.csv"))
    calls = fakes["llm"].calls
    assert len(calls) == 2  # writer + critic
    for call in calls:
        static, instructions, retrieved = call.system
        assert static == {"type": "text", "text": "# Knowledge sources\n" + toc,
                          "cache_control": {"type": "ephemeral"}}
        assert instructions["cache_control"] == {"type": "ephemeral"}
        assert "cache_control" not in retrieved
    assert calls[0].system[0] == calls[1].system[0]  # shared cached prefix


# ---------- warm-up and cache TTL ----------

def test_default_run_warms_up_once_without_a_card(fakes, capsys):
    code = cli.main(_replay_args(fakes, warmup=True))
    out, err = capsys.readouterr()
    assert code == 0, err
    calls = fakes["llm"].calls
    assert len(calls) == 4  # warm-up writer + critic, then the card's writer + critic
    warm_writer, warm_critic = calls[0], calls[1]
    assert warm_writer.user == WARMUP_WRITER_USER and warm_critic.user == WARMUP_CRITIC_USER
    # warm-up sends exactly the cached blocks the card calls start with (no retrieved block)
    assert warm_writer.system == calls[2].system[:2]
    assert warm_critic.system == calls[3].system[:2]
    assert out.count("ANSWER:") == 1  # the warm-up's writer output never became a card
    assert "warming up the prompt cache…" in out
    assert re.search(r"prompt cache warm in \d+\.\ds", out)
    assert out.index("prompt cache warm") < out.index("(Ctrl-C to stop)")


def test_no_warmup_flag_skips_warm_up(fakes, capsys):
    assert cli.main(_replay_args(fakes)) == 0
    out = capsys.readouterr().out
    assert [c.user for c in fakes["llm"].calls].count(WARMUP_WRITER_USER) == 0
    assert "warming up" not in out


def test_warm_up_failure_does_not_stop_startup(fakes, capsys, caplog):
    def handler(call: LlmCall) -> str:
        if call.user in (WARMUP_WRITER_USER, WARMUP_CRITIC_USER):
            raise RuntimeError(f"overloaded {SECRET_AN}")
        return PASS_JSON if "# Card to review" in call.user else WRITER_CARD

    fakes["llm"].handler = handler
    code = cli.main(_replay_args(fakes, warmup=True))
    out, err = capsys.readouterr()
    assert code == 0, err
    assert "prompt cache warm-up failed; continuing" in out
    assert out.count("ANSWER:") == 1  # the call still produced its card
    assert SECRET_AN not in out + err
    assert all(SECRET_AN not in r.getMessage() for r in caplog.records)


def test_warm_up_that_raises_is_caught_by_cli(fakes, monkeypatch, capsys):
    async def boom(self):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(cli.CardPipeline, "warm_up", boom)
    assert cli.main(_replay_args(fakes, warmup=True)) == 0
    out = capsys.readouterr().out
    assert "prompt cache warm-up failed; continuing" in out
    assert out.count("ANSWER:") == 1


def test_cache_ttl_flag_sets_both_breakpoints(fakes, capsys):
    assert cli.main(_replay_args(fakes, "--cache-ttl", "1h")) == 0
    for call in fakes["llm"].calls:
        static, instructions, retrieved = call.system
        assert static["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
        assert instructions["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
        assert "cache_control" not in retrieved


def test_cache_ttl_default_and_choices(capsys):
    args = cli.build_parser().parse_args(["--live"])
    assert args.cache_ttl is None
    assert cli.apply_profile(args, _appeng(), {}).cache_ttl == "5m"
    assert cli.build_parser().parse_args(["--live"]).no_warmup is False
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(["--live", "--cache-ttl", "2h"])
    assert exc.value.code == 2


def test_toc_page_count_logged_from_toc(fakes, capsys, caplog):
    with caplog.at_level(logging.INFO, logger="live_answer_assist.cli"):
        assert cli.main(_replay_args(fakes, "-v")) == 0
    toc = build_toc(load_sources(REPO / "sources.csv"))
    line = next(r.getMessage() for r in caplog.records
                if r.getMessage().startswith("table of contents:"))
    assert line.startswith(f"table of contents: {toc_page_count(toc)} pages, ")
    assert toc_page_count(toc) == toc.count(" <https://")


@pytest.mark.parametrize("value", ["0", "-1", "abc", "inf", "nan"])
def test_fetch_deadline_must_be_positive(value, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(["--live", "--fetch-deadline", value])
    assert exc.value.code == 2


def test_default_fetch_deadline():
    args = cli.build_parser().parse_args(["--live"])
    assert cli.apply_profile(args, _appeng(), {}).fetch_deadline == 60.0


def test_progress_printer_is_quiet_on_fast_starts_then_throttled():
    now = [0.0]
    lines: list[str] = []
    progress = cli.progress_printer(lines.append, clock=lambda: now[0])
    progress(1, 10)  # within the first 2 s: silent
    now[0] = 2.5
    progress(2, 10)
    now[0] = 4.0
    progress(3, 10)  # < 5 s since the last line: silent
    now[0] = 7.6
    progress(4, 10)
    now[0] = 8.0
    progress(10, 10)  # the last page always prints once past the first delay
    assert lines == ["fetching docs pages: 2/10", "fetching docs pages: 4/10",
                     "fetching docs pages: 10/10"]


def test_fetch_timeout_prints_status_line(fakes, monkeypatch, capsys):
    async def timed_out(sources, **kw):
        chunk = Chunk(url=DIAR, title="Speaker Diarization", text="Set diarize=true.")
        statuses = {s.url: "cached" for s in sources}
        statuses[DIAR] = cli.DOC_FETCH_TIMEOUT
        return LoadedDocs(index=DocsIndex([chunk]), statuses=statuses, elapsed_s=60.0)

    monkeypatch.setattr(cli, "load_docs_index", timed_out)
    assert cli.main(_replay_args(fakes)) == 0
    out = capsys.readouterr().out
    assert "docs fetch deadline of 60s reached: 1 page(s) use their short description" in out


def test_call_search_is_retriever_and_sees_interims(fakes, monkeypatch, capsys):
    seen: list[TranscriptEvent] = []
    real = cli.CallSearch

    class SpySearch(real):
        def observe(self, event: TranscriptEvent) -> None:
            seen.append(event)
            super().observe(event)

    monkeypatch.setattr(cli, "CallSearch", SpySearch)
    assert cli.main(_replay_args(fakes)) == 0
    assert [e.text for e in seen] == ["Hi, thanks for joining.", "Can you send", QUESTION]
    retrieved = fakes["llm"].calls[0].system[-1]["text"]
    assert DIAR in retrieved


def test_env_models_are_used(fakes, monkeypatch, capsys):
    monkeypatch.setenv("WRITER_MODEL", "writer-x")
    monkeypatch.setenv("CRITIC_MODEL", "critic-y")
    assert cli.main(_replay_args(fakes)) == 0
    assert [c.model for c in fakes["llm"].calls] == ["writer-x", "critic-y"]


def test_profile_settings_reach_pipeline_and_env_wins(fakes, monkeypatch, capsys, tmp_path):
    profile_dir = tmp_path / "profiles" / "cs"
    profile_dir.mkdir(parents=True)
    (profile_dir / "profile.toml").write_text(
        'description = "CS"\n'
        f'audience_prompt = "{REPO / "prompts" / "audience_sales.md"}"\n'
        f'sources = "{REPO / "sources.csv"}"\n'
        '[settings]\nwriter_model = "w-prof"\ncritic_model = "c-prof"\n'
        'critic_effort = "medium"\ncache_ttl = "1h"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(cli, "default_profiles_dir", lambda: tmp_path / "profiles")
    monkeypatch.setenv("CRITIC_MODEL", "c-env")
    assert cli.main(_replay_args(fakes, "--profile", "cs")) == 0
    calls = fakes["llm"].calls
    assert [(c.model, c.effort) for c in calls] == [("w-prof", "low"), ("c-env", "medium")]
    sales = (REPO / "prompts" / "audience_sales.md").read_text(encoding="utf-8").strip()
    assert sales in calls[0].system[1]["text"]
    assert calls[0].system[0]["cache_control"]["ttl"] == "1h"


def test_default_effort_low_and_thinking_disabled(fakes, capsys):
    assert cli.main(_replay_args(fakes)) == 0
    calls = fakes["llm"].calls
    assert [(c.effort, c.thinking) for c in calls] == [("low", {"type": "disabled"})] * 2


def test_env_efforts_are_used(fakes, monkeypatch, capsys):
    monkeypatch.setenv("WRITER_EFFORT", "medium")
    monkeypatch.setenv("CRITIC_EFFORT", " HIGH ")
    assert cli.main(_replay_args(fakes)) == 0
    assert [c.effort for c in fakes["llm"].calls] == ["medium", "high"]


def test_invalid_env_effort_falls_back_to_low(fakes, monkeypatch, capsys, caplog):
    monkeypatch.setenv("WRITER_EFFORT", "max")
    assert cli.main(_replay_args(fakes)) == 0
    assert [c.effort for c in fakes["llm"].calls] == ["low", "low"]
    assert any("WRITER_EFFORT" in r.getMessage() for r in caplog.records)


def test_display_renders_question_not_utterance(fakes, capsys):
    FakeStt.events = [_customer("so um can you like send the diarization docs")]
    assert cli.main(_replay_args(fakes)) == 0
    out = capsys.readouterr().out
    assert f"Q: {QUESTION}" in out
    assert "so um can you like" not in out


def test_unapproved_link_gives_redirect_without_draft(fakes, capsys):
    bad = WRITER_CARD.replace(DIAR, "https://evil.example.com/docs")
    fakes["llm"].handler = lambda call: PASS_JSON if "# Card to review" in call.user else bad
    assert cli.main(_replay_args(fakes)) == 0
    out = capsys.readouterr().out
    assert "ANSWER" not in out and "evil" not in out
    assert "No approved answer — ask: " in out


def test_live_mic_as_customer_wires_capture_and_prints_status(fakes, monkeypatch, capsys):
    made: list[dict[str, Any]] = []

    class FakeLiveCapture:
        sample_rate = 16000
        channels = 2

        def __init__(self, **kwargs: Any) -> None:
            made.append(kwargs)

        async def chunks(self):
            yield bytes(4 * 1600)

        def close(self) -> None:
            pass

    monkeypatch.setattr(cli, "LiveCapture", FakeLiveCapture)
    argv = ["--live", "--mic-as-customer", "--sources", str(REPO / "sources.csv"),
            "--cache-dir", str(fakes["cache"]), "--no-warmup"]
    code = cli.main(argv)
    out, err = capsys.readouterr()
    assert code == 0, err
    assert made == [{"mic_device": None, "system_device": None, "mic_as_customer": True}]
    assert out.count("solo test mode: mic → customer channel") == 1
    assert out.count("ANSWER:") == 1
    assert out.rstrip().endswith("capture ended")


def test_live_default_wiring_is_not_solo(fakes, monkeypatch, capsys):
    made: list[dict[str, Any]] = []

    class FakeLiveCapture:
        sample_rate = 16000
        channels = 2

        def __init__(self, **kwargs: Any) -> None:
            made.append(kwargs)

        async def chunks(self):
            yield bytes(4 * 1600)

        def close(self) -> None:
            pass

    monkeypatch.setattr(cli, "LiveCapture", FakeLiveCapture)
    argv = ["--live", "--system-device", "BlackHole", "--sources", str(REPO / "sources.csv"),
            "--cache-dir", str(fakes["cache"]), "--no-warmup"]
    code = cli.main(argv)
    out, err = capsys.readouterr()
    assert code == 0, err
    assert made == [{"mic_device": None, "system_device": "BlackHole", "mic_as_customer": False}]
    assert "solo test mode" not in out


def test_keyboard_interrupt_exits_0_and_closes_capture(fakes, capsys):
    async def interrupt() -> None:
        os.kill(os.getpid(), signal.SIGINT)
        await asyncio.sleep(5)

    FakeStt.action = interrupt
    code = cli.main(_replay_args(fakes))
    out, err = capsys.readouterr()
    assert code == 0
    assert ends_stopped(out)
    assert "Traceback" not in err
    assert fakes["closed"]


def test_keyboard_interrupt_during_startup_prints_stopping(fakes, monkeypatch, capsys):
    async def slow_knowledge(sources, **kw):
        os.kill(os.getpid(), signal.SIGINT)
        await asyncio.sleep(5)

    monkeypatch.setattr(cli, "load_docs_index", slow_knowledge)
    code = cli.main(_replay_args(fakes))
    out, err = capsys.readouterr()
    assert code == 0
    assert "loading" in out
    assert ends_stopped(out)
    assert not FakeStt.instances  # never got as far as STT
    assert fakes["closed"]


def test_stt_error_exits_1_with_one_line(fakes, capsys):
    async def fail() -> None:
        raise SttError(f"Deepgram error (Error): bad auth for {SECRET_DG}")

    FakeStt.action = fail
    code = cli.main(_replay_args(fakes))
    out, err = capsys.readouterr()
    assert code == 1
    assert err.strip().splitlines() == [
        "live-answer-assist: error: Deepgram error (Error): bad auth for ***"
    ]
    assert SECRET_DG not in err
    assert fakes["closed"]


def test_stt_error_with_verbose_shows_traceback(fakes, capsys):
    async def fail() -> None:
        raise SttError("boom")

    FakeStt.action = fail
    assert cli.main(_replay_args(fakes, "-v")) == 1
    assert "Traceback" in capsys.readouterr().err


def test_missing_replay_file_exits_1(fakes, capsys, tmp_path):
    code = cli.main(["--replay", str(tmp_path / "nope.wav"), "--sources", str(REPO / "sources.csv")])
    err = capsys.readouterr().err
    assert code == 1
    assert len(err.strip().splitlines()) == 1
    assert "replay file not found" in err
    assert not fakes["llm_keys"]  # failed before any network client was built


def test_sources_error_exits_1(fakes, capsys, tmp_path):
    code = cli.main(["--replay", str(fakes["wav"]), "--sources", str(tmp_path / "none.csv")])
    err = capsys.readouterr().err
    assert code == 1
    assert err.strip() == \
        f"live-answer-assist: error: sources file not found: {tmp_path / 'none.csv'}"


def test_verbose_enables_info_logging(fakes, capsys):
    assert cli.main(_replay_args(fakes, "-v")) == 0
    assert logging.getLogger("live_answer_assist").getEffectiveLevel() == logging.INFO
    assert not logging.getLogger("live_answer_assist.answer").isEnabledFor(logging.DEBUG)


def test_double_verbose_logs_raw_model_output_at_debug(fakes, capsys, caplog):
    with caplog.at_level(logging.DEBUG, logger="live_answer_assist.answer"):
        assert cli.main(_replay_args(fakes, "-vv")) == 0
    assert logging.getLogger("live_answer_assist").getEffectiveLevel() == logging.DEBUG
    raw = [r.getMessage() for r in caplog.records if r.name == "live_answer_assist.answer"]
    assert any(r.startswith("writer raw (stop_reason=end_turn):") and "SAY THIS:" in r
               for r in raw)
    assert any(r.startswith("critic raw (stop_reason=end_turn):") and '"passes"' in r
               for r in raw)
    _, err = capsys.readouterr()
    for record in caplog.records:
        assert SECRET_DG not in record.getMessage() and SECRET_AN not in record.getMessage()
    assert SECRET_DG not in err and SECRET_AN not in err


# ---------- consistency ----------

def _public_flags() -> set[str]:
    flags = set()
    for action in cli.build_parser()._actions:
        flags |= {opt for opt in action.option_strings if opt.startswith("--")}
    return flags - {"--help"}


def test_readme_flags_match_parser():
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    mentioned = set(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*", readme))
    assert mentioned == _public_flags()


def test_addendum_example_deflections_pass_commitment_guard():
    text = " ".join((REPO / "prompts" / "live_addendum.md").read_text(encoding="utf-8").split())
    deflection = text.split("For any pricing, discount, roadmap, release-date or SLA question", 1)[1]
    examples = [q for q in re.findall(r'"([^"]+)"', deflection) if len(q.split()) >= 5]
    assert len(examples) == 2
    for example in examples:
        assert check_commitments(example) == [], example


# ---------- import rule ----------

COMPONENTS = ("capture", "engine", "display")


def _imports(path: Path) -> set[str]:
    """Absolute live_answer_assist.* modules imported anywhere in a file (incl. inside
    functions)."""
    module_parts = list(path.relative_to(REPO).with_suffix("").parts)
    package = module_parts[:-1]  # the containing package (also right for __init__.py)
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[: len(package) - node.level + 1]
                module = ".".join(base + ([node.module] if node.module else []))
            else:
                module = node.module or ""
            found.add(module)
            found |= {f"{module}.{alias.name}" for alias in node.names}
    return {m for m in found if m == "live_answer_assist" or m.startswith("live_answer_assist.")}


def _component(module: str) -> str | None:
    parts = module.split(".")
    if len(parts) > 1 and parts[1] in COMPONENTS:
        return parts[1]
    if len(parts) > 1 and parts[1] == "cli":
        return "cli"
    return None


def _package_files() -> dict[str, set[str]]:
    return {
        str(path.relative_to(REPO)): _imports(path) for path in sorted(PACKAGE.rglob("*.py"))
    }


def _only(imports: set[str], *allowed: str) -> set[str]:
    """Imports that are not one of ``allowed`` (or a name inside one of them)."""
    return {m for m in imports if not any(m == a or m.startswith(a + ".") for a in allowed)}


def test_import_rule():
    files = _package_files()
    assert "live_answer_assist/cli.py" in files
    for name, imports in files.items():
        if name.startswith("live_answer_assist/engine/"):
            bad = {m for m in imports if _component(m) in ("capture", "display", "cli")}
            assert not bad, (name, bad)
        elif name.startswith("live_answer_assist/capture/"):
            bad = _only(imports, "live_answer_assist.events", "live_answer_assist.capture.base")
            assert not bad, (name, bad)
        elif name == "live_answer_assist/display/web/window.py":
            # the floating window shows the web display's page (same component)
            bad = _only(imports, "live_answer_assist.events",
                        "live_answer_assist.display.web.server")
            assert not bad, (name, bad)
        elif name.startswith("live_answer_assist/display/"):
            bad = _only(imports, "live_answer_assist.events")
            assert not bad, (name, bad)
        elif name == "live_answer_assist/events.py":
            assert not imports, (name, imports)
        elif name == "live_answer_assist/__main__.py":
            assert not _only(imports, "live_answer_assist.cli"), (name, imports)


def test_only_cli_imports_across_components():
    crossing = {
        name for name, imports in _package_files().items()
        if len({_component(m) for m in imports} - {None, "cli"}) >= 2
    }
    assert crossing == {"live_answer_assist/cli.py"}
