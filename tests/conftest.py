"""Shared pytest fixtures.

Knowledge packages: the real `packages/<name>/data/` holds internal FAQ content (gitignored) once
the FAQ is synced. Tests must never read it, and their output must not depend on whether it
exists, so every test sees a copy of the committed `package.toml` files with no data.
Tests that need FAQ data build their own fixture package.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from dg_link_helper import cli, packages
from dg_link_helper.eval import scorecard

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def committed_packages_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A packages/ folder with only the committed package.toml files (no data/)."""
    root = tmp_path_factory.mktemp("packages")
    for toml in sorted((REPO / "packages").glob(f"*/{packages.PACKAGE_FILE}")):
        (root / toml.parent.name).mkdir()
        shutil.copy(toml, root / toml.parent.name / packages.PACKAGE_FILE)
    return root


@pytest.fixture(autouse=True)
def _no_real_package_data(monkeypatch: pytest.MonkeyPatch, committed_packages_dir: Path) -> None:
    """Point every packages-dir lookup at the data-free copy."""
    for module in (cli, packages, scorecard):
        monkeypatch.setattr(module, "default_packages_dir", lambda: committed_packages_dir)
