"""Tests for role profiles (profiles/<name>/profile.toml) and their CLI resolution."""

from __future__ import annotations

from pathlib import Path

import pytest

from live_answer_assist import cli
from live_answer_assist.engine.answer import DEFAULT_CACHE_TTL, DEFAULT_EFFORT, DEFAULT_MODEL
from live_answer_assist.engine.answer import load_prompts
from live_answer_assist.engine.docs_index import DEFAULT_FETCH_DEADLINE_S
from live_answer_assist.profiles import (
    ProfileError,
    available_profiles,
    default_profiles_dir,
    load_profile,
)

REPO = Path(__file__).resolve().parent.parent
PROFILES = REPO / "profiles"
ENV_VARS = ("WRITER_MODEL", "CRITIC_MODEL", "WRITER_EFFORT", "CRITIC_EFFORT")


def _write(profiles_dir: Path, name: str, body: str) -> Path:
    """A profile dir with profile.toml, plus the files BASE points at (aud.md, ../s.csv)."""
    directory = profiles_dir / name
    directory.mkdir(parents=True)
    (directory / "profile.toml").write_text(body, encoding="utf-8")
    (directory / "aud.md").write_text("Reader\n", encoding="utf-8")
    (profiles_dir / "s.csv").write_text("url,title,type,customer_safe,notes\n", encoding="utf-8")
    return directory


BASE = 'description = "Test"\naudience_prompt = "aud.md"\nsources = "../s.csv"\n'
FULL_SETTINGS = """
[settings]
writer_model = "w-profile"
critic_model = "c-profile"
writer_effort = "medium"
critic_effort = "high"
cache_ttl = "1h"
fetch_deadline = 12
"""


@pytest.fixture
def custom(tmp_path: Path) -> Path:
    _write(tmp_path, "cs", BASE + FULL_SETTINGS)
    return tmp_path


def _args(*extra: str):
    return cli.build_parser().parse_args(["--live", *extra])


# ---------- loading ----------

def test_shipped_profiles_load():
    assert default_profiles_dir() == PROFILES
    assert {"appeng", "sales"} <= set(available_profiles(PROFILES))
    for name in available_profiles(PROFILES):
        profile = load_profile(name, PROFILES)
        assert profile.description
        assert profile.audience_prompt.is_file()
        assert profile.sources.is_file()


def test_paths_resolve_relative_to_profile_dir(custom):
    profile = load_profile("cs", custom)
    assert profile.audience_prompt == (custom / "cs" / "aud.md").resolve()
    assert profile.sources == (custom / "s.csv").resolve()
    assert profile.settings == {
        "writer_model": "w-profile", "critic_model": "c-profile", "writer_effort": "medium",
        "critic_effort": "high", "cache_ttl": "1h", "fetch_deadline": 12.0,
    }


def test_unknown_profile_lists_available(custom):
    with pytest.raises(ProfileError) as exc:
        load_profile("nope", custom)
    assert str(exc.value) == "unknown profile 'nope'; available: cs"


def test_path_like_profile_name_is_unknown(custom):
    with pytest.raises(ProfileError, match="unknown profile"):
        load_profile("../cs", custom)


def test_unknown_top_level_key(tmp_path):
    _write(tmp_path, "bad", BASE + 'writer_model = "x"\n')
    with pytest.raises(ProfileError, match=r"unknown key\(s\) in .*: writer_model; allowed:"):
        load_profile("bad", tmp_path)


def test_unknown_settings_key(tmp_path):
    _write(tmp_path, "bad", BASE + "[settings]\ntemperature = 0.2\n")
    with pytest.raises(ProfileError, match=r"\[settings\]: temperature"):
        load_profile("bad", tmp_path)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ('description = "x"\nsources = "s.csv"\n', "audience_prompt must be"),
        (BASE + '[settings]\nwriter_effort = "max"\n', "writer_effort must be one of"),
        (BASE + '[settings]\ncache_ttl = "2h"\n', "cache_ttl must be one of"),
        (BASE + "[settings]\nfetch_deadline = 0\n", "fetch_deadline must be a positive"),
        (BASE + "[settings]\nfetch_deadline = true\n", "fetch_deadline must be a positive"),
        (BASE + '[settings]\nwriter_model = ""\n', "writer_model must be a non-empty"),
        (BASE + 'settings = "x"\n', "settings must be a table"),
        ("description = \n", "invalid TOML"),
    ],
)
def test_invalid_values(tmp_path, body, message):
    _write(tmp_path, "bad", body)
    with pytest.raises(ProfileError, match=message):
        load_profile("bad", tmp_path)


# ---------- precedence ----------

def test_builtin_defaults_when_profile_has_no_settings():
    args = cli.apply_profile(_args(), load_profile("appeng", PROFILES), {})
    assert args.sources == REPO / "sources.csv"
    assert args.audience_file == REPO / "prompts" / "audience_appeng.md"
    assert (args.writer_model, args.critic_model) == (DEFAULT_MODEL, DEFAULT_MODEL)
    assert (args.writer_effort, args.critic_effort) == (DEFAULT_EFFORT, DEFAULT_EFFORT)
    assert args.cache_ttl == DEFAULT_CACHE_TTL
    assert args.fetch_deadline == DEFAULT_FETCH_DEADLINE_S


def test_profile_settings_beat_defaults(custom):
    args = cli.apply_profile(_args(), load_profile("cs", custom), {})
    assert (args.writer_model, args.critic_model) == ("w-profile", "c-profile")
    assert (args.writer_effort, args.critic_effort) == ("medium", "high")
    assert (args.cache_ttl, args.fetch_deadline) == ("1h", 12.0)


def test_env_beats_profile(custom):
    env = {"WRITER_MODEL": "w-env", "CRITIC_MODEL": " ", "WRITER_EFFORT": "LOW",
           "CRITIC_EFFORT": ""}
    args = cli.apply_profile(_args(), load_profile("cs", custom), env)
    assert (args.writer_model, args.critic_model) == ("w-env", "c-profile")
    assert (args.writer_effort, args.critic_effort) == ("low", "high")


def test_invalid_env_effort_falls_back_to_profile(custom, caplog):
    args = cli.apply_profile(_args(), load_profile("cs", custom), {"WRITER_EFFORT": "max"})
    assert args.writer_effort == "medium"
    assert any("WRITER_EFFORT" in r.getMessage() for r in caplog.records)


def test_cli_flags_beat_profile(custom, tmp_path):
    args = _args("--sources", str(tmp_path / "x.csv"), "--audience", "sales",
                 "--cache-ttl", "5m", "--fetch-deadline", "3")
    args = cli.apply_profile(args, load_profile("cs", custom), {})
    assert args.sources == tmp_path / "x.csv"
    assert args.audience == "sales" and args.audience_file is None
    assert (args.cache_ttl, args.fetch_deadline) == ("5m", 3.0)


# ---------- appeng equivalence ----------

def test_appeng_profile_matches_previous_default():
    args = cli.apply_profile(_args(), load_profile("appeng", PROFILES), {})
    via_profile = load_prompts(REPO / "prompts", audience_file=args.audience_file)
    assert via_profile == load_prompts(REPO / "prompts", "appeng")
    assert args.sources.read_bytes() == (REPO / "sources.csv").read_bytes()


def test_sales_profile_matches_sales_audience():
    profile = load_profile("sales", PROFILES)
    via_profile = load_prompts(REPO / "prompts", audience_file=profile.audience_prompt)
    assert via_profile == load_prompts(REPO / "prompts", "sales")
    assert profile.sources == load_profile("appeng", PROFILES).sources


# ---------- main ----------

def test_main_unknown_profile_exits_2_one_line(monkeypatch, capsys):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    assert cli.main(["--live", "--profile", "nope"]) == 2
    err = capsys.readouterr().err.strip()
    assert len(err.splitlines()) == 1
    # --profile is an alias of --package (T35): the error lists the packages.
    assert err.startswith("live-answer-assist: error: unknown package 'nope'; available: ")
    assert "appeng" in err and "sales" in err


def test_main_invalid_profile_exits_2(monkeypatch, capsys, tmp_path):
    _write(tmp_path, "bad", BASE + "extra = 1\n")
    monkeypatch.setattr(cli, "default_profiles_dir", lambda: tmp_path)
    assert cli.main(["--live", "--profile", "bad"]) == 2
    assert "unknown key(s)" in capsys.readouterr().err


def test_list_profiles_needs_no_keys(monkeypatch, capsys, tmp_path):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    _write(tmp_path, "cs", BASE)
    _write(tmp_path, "broken", "nope = 1\n")
    monkeypatch.setattr(cli, "default_profiles_dir", lambda: tmp_path)
    assert cli.main(["--list-profiles"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("broken") and "(invalid: unknown key(s)" in lines[0]
    assert lines[1].split() == ["cs", "Test"]


def test_list_profiles_is_a_mode():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["--live", "--list-profiles"])


# ---------- T24c: keyterms, referenced files must exist ----------

def test_appeng_ships_short_keyterm_list_and_sales_has_none():
    keyterms = load_profile("appeng", PROFILES).settings["keyterms"]
    assert {"async", "SDK", "WebSocket", "diarization", "Nova-3", "utterance end"} <= set(keyterms)
    assert 5 <= len(keyterms) <= 20
    assert "keyterms" not in load_profile("sales", PROFILES).settings
    args = cli.apply_profile(_args(), load_profile("sales", PROFILES), {})
    assert args.keyterms == []


def test_keyterms_setting_is_normalized_and_reaches_args(tmp_path):
    _write(tmp_path, "cs", BASE + '[settings]\nkeyterms = [" Nova-3 ", "nova-3", "smart format"]\n')
    profile = load_profile("cs", tmp_path)
    assert profile.settings["keyterms"] == ("Nova-3", "smart format")
    assert cli.apply_profile(_args(), profile, {}).keyterms == ["Nova-3", "smart format"]


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ('"async"', "must be a list of strings"),
        ('["ok", ""]', "non-empty string"),
        ('["ok", 3]', "non-empty string"),
        ("[" + ", ".join(f'"t{i}"' for i in range(51)) + "]", "too many keyterms"),
        ('["' + "x" * 61 + '"]', "too long"),
    ],
)
def test_invalid_keyterms(tmp_path, value, message):
    _write(tmp_path, "bad", BASE + f"[settings]\nkeyterms = {value}\n")
    with pytest.raises(ProfileError, match=message):
        load_profile("bad", tmp_path)


@pytest.mark.parametrize("missing", ["aud.md", "s.csv"])
def test_missing_audience_or_sources_file_is_a_profile_error(tmp_path, missing):
    directory = _write(tmp_path, "cs", BASE)
    (directory / missing if missing == "aud.md" else tmp_path / missing).unlink()
    key = "audience_prompt" if missing == "aud.md" else "sources"
    with pytest.raises(ProfileError, match=f"{key} file not found: .*{missing}"):
        load_profile("cs", tmp_path)


def test_main_missing_profile_file_exits_2(monkeypatch, capsys, tmp_path):
    directory = _write(tmp_path, "cs", BASE)
    (directory / "aud.md").unlink()
    monkeypatch.setattr(cli, "default_profiles_dir", lambda: tmp_path)
    assert cli.main(["--live", "--profile", "cs"]) == 2
    err = capsys.readouterr().err
    assert "audience_prompt file not found" in err and "Traceback" not in err
