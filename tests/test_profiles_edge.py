"""Edge cases for role profiles: cwd independence, --prompts-dir, env fallback, odd paths."""

from __future__ import annotations

from pathlib import Path

import pytest

from live_answer_assist import cli
from live_answer_assist.engine.answer import load_prompts
from live_answer_assist.profiles import ProfileError, load_profile
from tests.test_cli import _restore_logging, _replay_args, fakes, keys  # noqa: F401

REPO = Path(__file__).resolve().parent.parent
PROFILES = REPO / "profiles"


def _args(*extra: str):
    return cli.build_parser().parse_args(["--live", *extra])


def _write(profiles_dir: Path, name: str, body: str) -> Path:
    """A profile dir with profile.toml plus the a.md / s.csv files the bodies here refer to."""
    directory = profiles_dir / name
    directory.mkdir(parents=True)
    (directory / "profile.toml").write_text(body, encoding="utf-8")
    (directory / "a.md").write_text("Reader\n", encoding="utf-8")
    (directory / "s.csv").write_text("url,title,type,customer_safe,notes\n", encoding="utf-8")
    return directory


def test_default_profile_paths_work_from_another_cwd(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    args = cli.apply_profile(_args(), load_profile("appeng", cli.default_profiles_dir()), {})
    assert args.sources.is_absolute() and args.sources == REPO / "sources.csv"
    assert args.audience_file.is_absolute() and args.audience_file.is_file()


def test_main_default_profile_from_another_cwd(fakes, monkeypatch, capsys, tmp_path):
    run_dir = tmp_path / "elsewhere"
    run_dir.mkdir()
    monkeypatch.chdir(run_dir)
    argv = [a for a in _replay_args(fakes) if a not in ("--sources", str(REPO / "sources.csv"))]
    assert "--sources" not in argv
    code = cli.main(argv)
    out, err = capsys.readouterr()
    assert code == 0, err
    assert out.count("ANSWER:") == 1


def test_prompts_dir_without_audience_keeps_profile_audience(tmp_path):
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for f in (REPO / "prompts").iterdir():
        if f.is_file():
            (prompts / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
    (prompts / "audience_appeng.md").write_text("CUSTOM APPENG READER\n", encoding="utf-8")
    args = cli.apply_profile(_args("--prompts-dir", str(prompts)),
                             load_profile("sales", PROFILES), {})
    loaded = load_prompts(args.prompts_dir, args.audience or "appeng",
                          audience_file=args.audience_file)
    sales = (REPO / "prompts" / "audience_sales.md").read_text(encoding="utf-8").strip()
    assert sales in loaded.writer and "CUSTOM APPENG READER" not in loaded.writer

    # --audience switches to the audience file inside --prompts-dir.
    args = cli.apply_profile(_args("--prompts-dir", str(prompts), "--audience", "appeng"),
                             load_profile("sales", PROFILES), {})
    loaded = load_prompts(args.prompts_dir, args.audience, audience_file=args.audience_file)
    assert "CUSTOM APPENG READER" in loaded.writer


@pytest.mark.parametrize("var", ["WRITER_EFFORT", "CRITIC_EFFORT"])
def test_invalid_env_effort_falls_back_to_profile_each(tmp_path, var, caplog):
    _write(tmp_path, "cs", 'description = "x"\naudience_prompt = "a.md"\nsources = "s.csv"\n'
                           '[settings]\nwriter_effort = "medium"\ncritic_effort = "high"\n')
    args = cli.apply_profile(_args(), load_profile("cs", tmp_path), {var: "ultra"})
    assert (args.writer_effort, args.critic_effort) == ("medium", "high")
    assert any(var in r.getMessage() and "using" in r.getMessage() for r in caplog.records)


def test_env_effort_is_case_insensitive_and_beats_profile(tmp_path):
    _write(tmp_path, "cs", 'description = "x"\naudience_prompt = "a.md"\nsources = "s.csv"\n'
                           '[settings]\ncritic_effort = "low"\n')
    args = cli.apply_profile(_args(), load_profile("cs", tmp_path), {"CRITIC_EFFORT": " HIGH "})
    assert args.critic_effort == "high"


@pytest.mark.parametrize("name", ["..", ".", "", "/etc", "appeng/", "../profiles/appeng",
                                  "appeng/../sales"])
def test_traversal_like_names_rejected(name):
    with pytest.raises(ProfileError, match="unknown profile"):
        load_profile(name, PROFILES)


def test_paths_outside_profile_dir_and_absolute_are_resolved(tmp_path):
    outside = tmp_path / "shared" / "aud.md"
    outside.parent.mkdir()
    outside.write_text("Reader\n", encoding="utf-8")
    (tmp_path / "s.csv").write_text("url,title,type,customer_safe,notes\n", encoding="utf-8")
    _write(tmp_path / "profiles", "cs",
           f'description = "x"\naudience_prompt = "{outside}"\nsources = "../../s.csv"\n')
    profile = load_profile("cs", tmp_path / "profiles")
    assert profile.audience_prompt == outside.resolve()
    assert profile.sources == (tmp_path / "s.csv").resolve()


def test_profile_missing_audience_file_fails_clearly(fakes, monkeypatch, capsys, tmp_path):
    _write(tmp_path / "profiles", "cs",
           'description = "x"\naudience_prompt = "missing.md"\n'
           f'sources = "{REPO / "sources.csv"}"\n')
    monkeypatch.setattr(cli, "default_profiles_dir", lambda: tmp_path / "profiles")
    code = cli.main(_replay_args(fakes, "--profile", "cs"))
    err = capsys.readouterr().err
    assert code != 0
    assert "missing.md" in err
    assert "Traceback" not in err


def test_profile_fetch_deadline_reaches_docs_loader(fakes, monkeypatch, capsys, tmp_path):
    _write(tmp_path / "profiles", "cs",
           f'description = "x"\naudience_prompt = "{REPO / "prompts" / "audience_appeng.md"}"\n'
           f'sources = "{REPO / "sources.csv"}"\n[settings]\nfetch_deadline = 7\n')
    monkeypatch.setattr(cli, "default_profiles_dir", lambda: tmp_path / "profiles")
    assert cli.main(_replay_args(fakes, "--profile", "cs")) == 0
    assert 7.0 in fakes["index_kwargs"].values()
    capsys.readouterr()
    assert cli.main(_replay_args(fakes, "--profile", "cs", "--fetch-deadline", "3")) == 0
    assert 3.0 in fakes["index_kwargs"].values()
