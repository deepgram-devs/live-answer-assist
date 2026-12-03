"""T46b tester checks: flux_eager_eot_threshold end to end (TOML -> profile -> apply_profile ->
make_stt), extra validation edges, and the Nova path left unchanged. No network."""
from __future__ import annotations

import logging
from pathlib import Path

import pytest

from live_answer_assist import cli
from live_answer_assist.engine import flux
from live_answer_assist.engine.flux import FluxStt
from live_answer_assist.engine.stt import DeepgramStt
from live_answer_assist.profiles import ProfileError, load_profile
from tests.test_profiles import BASE, _args, _write

REPO = Path(__file__).resolve().parent.parent


class _Capture:
    sample_rate, channels = 16000, 2


@pytest.mark.parametrize("raw", ["false", "-inf", "nan", "0", "1", "[0.5]", "{ v = 0.5 }",
                                 '"0.5"', "0.2999", "0.9001"])
def test_toml_threshold_rejected(tmp_path, raw) -> None:
    _write(tmp_path, "p", BASE + f"[settings]\nflux_eager_eot_threshold = {raw}\n")
    with pytest.raises(ProfileError, match="flux_eager_eot_threshold"):
        load_profile("p", tmp_path)


@pytest.mark.parametrize("raw, value", [("0.3", 0.3), ("0.9", 0.9), ("0.7", 0.7)])
def test_toml_threshold_accepted_as_float(tmp_path, raw, value) -> None:
    _write(tmp_path, "p", BASE + f"[settings]\nflux_eager_eot_threshold = {raw}\n")
    got = load_profile("p", tmp_path).settings["flux_eager_eot_threshold"]
    assert got == value and type(got) is float


def test_profile_threshold_reaches_flux_adapter(tmp_path) -> None:
    _write(tmp_path, "p", BASE + '[settings]\nstt = "flux"\nflux_eager_eot_threshold = 0.7\n')
    args = cli.apply_profile(_args(), load_profile("p", tmp_path), {})
    assert args.stt == "flux" and args.eager_eot_threshold == 0.7
    stt = cli.make_stt(args, {"DEEPGRAM_API_KEY": "k"}, _Capture())
    assert isinstance(stt, FluxStt) and stt.options["eager_eot_threshold"] == 0.7
    assert "eot_threshold" not in stt.options and "eot_timeout_ms" not in stt.options


def test_flux_without_profile_setting_uses_default(tmp_path) -> None:
    _write(tmp_path, "p", BASE + '[settings]\nstt = "flux"\n')
    args = cli.apply_profile(_args(), load_profile("p", tmp_path), {})
    stt = cli.make_stt(args, {"DEEPGRAM_API_KEY": "k"}, _Capture())
    assert stt.options["eager_eot_threshold"] == flux.DEFAULT_EAGER_EOT_THRESHOLD == 0.5


def test_nova_ignores_threshold_with_one_log_and_unchanged_options(tmp_path, caplog) -> None:
    _write(tmp_path, "p", BASE + "[settings]\nflux_eager_eot_threshold = 0.4\n")
    with caplog.at_level(logging.WARNING, logger="live_answer_assist.cli"):
        args = cli.apply_profile(_args(), load_profile("p", tmp_path), {})
    assert args.stt == "nova"
    assert caplog.text.count("flux_eager_eot_threshold ignored") == 1
    stt = cli.make_stt(args, {"DEEPGRAM_API_KEY": "k"}, _Capture())
    _write(tmp_path, "q", BASE)
    plain = cli.make_stt(cli.apply_profile(_args(), load_profile("q", tmp_path), {}),
                         {"DEEPGRAM_API_KEY": "k"}, _Capture())
    assert isinstance(stt, DeepgramStt) and isinstance(plain, DeepgramStt)
    assert stt.options == plain.options  # the threshold has no effect on Nova's options
    assert not any("eager" in str(key) or "eot" in str(key) for key in stt.options)


def test_nova_without_setting_logs_nothing(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="live_answer_assist.cli"):
        cli.apply_profile(_args(), _shipped(), {})
    assert "flux_eager_eot_threshold" not in caplog.text


def test_shipped_commented_example_is_valid_when_uncommented(tmp_path) -> None:
    text = (REPO / "profiles" / "appeng" / "profile.toml").read_text(encoding="utf-8")
    line = next(l for l in text.splitlines() if "flux_eager_eot_threshold" in l)
    assert line.startswith("# ")
    _write(tmp_path, "p", BASE + "[settings]\n" + line[2:] + "\n")
    assert load_profile("p", tmp_path).settings["flux_eager_eot_threshold"] == 0.5


def _shipped():
    return load_profile("appeng", REPO / "profiles")
