"""Smoke tests: package and subpackages import, CLI help runs."""

import importlib

import pytest


@pytest.mark.parametrize(
    "name",
    [
        "live_answer_assist",
        "live_answer_assist.cli",
        "live_answer_assist.events",
        "live_answer_assist.engine",
        "live_answer_assist.capture",
        "live_answer_assist.display",
    ],
)
def test_imports(name: str) -> None:
    assert importlib.import_module(name) is not None


def test_cli_main_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    from live_answer_assist.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "live-answer-assist" in capsys.readouterr().out
