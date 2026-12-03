"""T27 gap tests: --mic-as-customer edge cases (fake sounddevice / fake capture, no network)."""

from __future__ import annotations

from typing import Any

import pytest

from live_answer_assist import cli
from tests.test_cli import REPO, fakes, keys  # noqa: F401  (fixture re-export)
from tests.test_live import FakeSoundDevice, make_capture


def test_system_device_index_zero_rejected_with_mic_as_customer(capsys):
    # "0" parses to int 0 (falsy); the check must use `is not None`, not truthiness
    with pytest.raises(SystemExit) as exc:
        cli.main(["--live", "--mic-as-customer", "--system-device", "0"])
    assert exc.value.code == 2
    assert "--system-device" in capsys.readouterr().err


def test_capture_rejects_system_device_index_zero():
    with pytest.raises(ValueError, match="system device"):
        make_capture(FakeSoundDevice(), mic_as_customer=True, system_device=0)


def test_solo_mode_opens_only_one_stream_and_no_blackhole_needed():
    fake = FakeSoundDevice([{"name": "USB Headset Mic", "max_input_channels": 1}])
    capture = make_capture(fake, mic_as_customer=True, mic_device="USB")
    assert capture.system_device is None
    assert capture.mic_device[0] == 0


def test_cli_forwards_mic_device_and_status_precedes_loading(fakes, monkeypatch, capsys):  # noqa: F811
    made: list[dict[str, Any]] = []

    class FakeLiveCapture:
        sample_rate = 16000
        channels = 2

        def __init__(self, **kwargs: Any) -> None:
            made.append(kwargs)

        async def chunks(self):
            if False:
                yield b""

        def close(self) -> None:
            pass

    monkeypatch.setattr(cli, "LiveCapture", FakeLiveCapture)
    argv = ["--live", "--mic-as-customer", "--mic-device", "3",
            "--sources", str(REPO / "sources.csv"),
            "--cache-dir", str(fakes["cache"]), "--no-warmup"]
    code = cli.main(argv)
    out, err = capsys.readouterr()
    assert code == 0, err
    assert made == [{"mic_device": 3, "system_device": None, "mic_as_customer": True}]
    assert out.index("solo test mode") < out.index("loading")


def test_normal_live_has_no_solo_status(fakes, monkeypatch, capsys):  # noqa: F811
    class FakeLiveCapture:
        sample_rate = 16000
        channels = 2

        def __init__(self, **kwargs: Any) -> None:
            assert kwargs["mic_as_customer"] is False

        async def chunks(self):
            if False:
                yield b""

        def close(self) -> None:
            pass

    monkeypatch.setattr(cli, "LiveCapture", FakeLiveCapture)
    code = cli.main(["--live", "--sources", str(REPO / "sources.csv"),
                     "--cache-dir", str(fakes["cache"]), "--no-warmup"])
    out, err = capsys.readouterr()
    assert code == 0, err
    assert "solo test mode" not in out
