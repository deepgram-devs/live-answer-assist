"""Smoke tests: package and subpackages import, CLI help runs."""

import importlib

import pytest


@pytest.mark.parametrize(
    "name",
    [
        "dg_link_helper",
        "dg_link_helper.cli",
        "dg_link_helper.events",
        "dg_link_helper.engine",
        "dg_link_helper.capture",
        "dg_link_helper.display",
    ],
)
def test_imports(name: str) -> None:
    assert importlib.import_module(name) is not None


def test_cli_main_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    from dg_link_helper.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "dg-link-helper" in capsys.readouterr().out
