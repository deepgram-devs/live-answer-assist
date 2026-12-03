"""T62 (tester): settings file vs a profile that really sets values.

The shipped profiles leave min_score/models commented out, so the main T62 tests only show
"settings file > built-in default". These pin "settings file > profile" and
"profile > default when the file sets nothing", with env and flags still winning.
"""

from __future__ import annotations

import argparse
import dataclasses

from live_answer_assist import cli
from live_answer_assist.settings_store import SettingsStore, UserSettings

PROFILE_SETTINGS = {"min_score": 6, "writer_model": "w-profile", "critic_model": "c-profile",
                    "session_log": True}


def _package_with_profile_settings() -> cli.Package:
    package = cli.resolve_package("appeng", cli.default_packages_dir(),
                                  cli.default_profiles_dir())
    profile = dataclasses.replace(package.profile,
                                  settings={**package.profile.settings, **PROFILE_SETTINGS})
    return dataclasses.replace(package, profile=profile)


def _args(*argv: str) -> argparse.Namespace:
    return cli.build_parser().parse_args(["--live", *argv])


def test_profile_applies_when_settings_file_sets_nothing() -> None:
    args = cli.apply_package(_args(), _package_with_profile_settings(), {}, UserSettings())
    assert args.min_score == 6
    assert (args.writer_model, args.critic_model) == ("w-profile", "c-profile")
    assert args.session_log is True and args.debug is False


def test_settings_file_beats_a_profile_that_sets_values() -> None:
    user = UserSettings(model_preset="fast", strictness="strict", session_log=False)
    args = cli.apply_package(_args(), _package_with_profile_settings(), {}, user)
    assert args.min_score == 9
    assert args.writer_model == args.critic_model == "claude-haiku-5-5"
    assert args.session_log is False


def test_env_and_flag_still_beat_settings_file_and_profile() -> None:
    user = UserSettings(model_preset="fast", strictness="balanced", session_log=False)
    env = {"MIN_CRITIC_SCORE": "7", "CRITIC_MODEL": "c-env"}
    args = cli.apply_package(_args("--session-log"), _package_with_profile_settings(), env,
                             user)
    assert args.min_score == 7
    assert args.writer_model == "claude-haiku-5-5" and args.critic_model == "c-env"
    assert args.session_log is True
    args = cli.apply_package(_args("--min-score", "10"), _package_with_profile_settings(), env,
                             user)
    assert args.min_score == 10


def test_store_from_process_env_is_the_temp_path_not_library(_settings_in_tmp) -> None:
    import os

    path = SettingsStore(environ=os.environ).path
    assert path == _settings_in_tmp
    assert "Library" not in path.parts
