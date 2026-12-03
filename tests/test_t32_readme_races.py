"""T32 tester checks: README commands parse against argparse, README claims match code, and the
window's destroy paths (watchdog, pipeline thread, _on_shown) never destroy twice when they race.
Fake webview only; no GUI, no network, no keys."""

from __future__ import annotations

import re
import shlex
import threading
import tomllib
from typing import Any

import pytest

from live_answer_assist import cli
from live_answer_assist.display.web.window import FloatingWindow
from tests.test_cli import REPO
from tests.test_web_window import PAGE, FakeWindow, fake_webview

README = (REPO / "README.md").read_text(encoding="utf-8")


# ---------- README commands vs argparse ----------

def _readme_commands() -> list[str]:
    """Every `live-answer-assist ...` invocation inside README code blocks."""
    blocks = re.findall(r"```(?:sh)?\n(.*?)```", README, re.DOTALL)
    commands = []
    for block in blocks:
        for line in block.splitlines():
            line = line.split("#", 1)[0].strip()
            m = re.match(
                r"^\.venv/bin/(?:live-answer-assist|python -m live_answer_assist)\s+(.*)$", line)
            if m:
                commands.append(m.group(1))
    return commands


def test_readme_has_the_phase_1b_commands() -> None:
    commands = _readme_commands()
    assert "--live --mic-as-customer --ui window --debug" in commands
    assert any("--ui browser" in c for c in commands)
    assert any("--debug" in c and "--replay" in c for c in commands)


@pytest.mark.parametrize("args", _readme_commands())
def test_every_readme_command_parses(args: str) -> None:
    parsed = cli.build_parser().parse_args(shlex.split(args))
    if parsed.mic_as_customer:  # README promises it's --live only and not with --system-device
        assert parsed.live and parsed.system_device is None


def test_ui_choices_in_readme_match_parser() -> None:
    assert set(cli.UI_CHOICES) == {"terminal", "window", "browser"}
    assert "--ui terminal|window|browser" in README
    for choice in cli.UI_CHOICES:
        assert f"| `{choice}`" in README


def test_ui_extra_exists_and_install_hint_matches_readme() -> None:
    data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    extras = data["project"]["optional-dependencies"]
    assert any(dep.startswith("pywebview") for dep in extras["ui"])
    assert ".venv/bin/pip install -e '.[ui]'" in README
    assert ".venv/bin/pip install -e '.[ui]'" in cli.UI_INSTALL_HINT


def test_readme_min_score_precedence_matches_code() -> None:
    assert "`--min-score` >\nenv `MIN_CRITIC_SCORE` > profile `[settings] min_score` > 8" in README
    env = {"MIN_CRITIC_SCORE": "6"}
    assert cli.resolve_min_score("9", env, 5) == 9
    assert cli.resolve_min_score(None, env, 5) == 6
    assert cli.resolve_min_score(None, {}, 5) == 5
    assert cli.resolve_min_score(None, {}, None) == 8 == cli.DEFAULT_MIN_SCORE


@pytest.mark.parametrize("bad", ["0", "11", "x"])
def test_readme_min_score_range_is_enforced(bad: str) -> None:
    with pytest.raises(Exception):
        cli.resolve_min_score(bad, {}, None)


def test_readme_default_routing_table_matches_shipped_default() -> None:
    from live_answer_assist import profiles

    text = repr(vars(profiles))
    for team in ("Product / Engineering", "Research", "Account team", "Security / Compliance",
                 "Support", "Product"):
        assert f"| {team}" in README
        assert team in text or team in (REPO / "profiles" / "appeng" / "profile.toml").read_text(
            encoding="utf-8")


def test_readme_window_claims_match_code() -> None:
    js = (REPO / "live_answer_assist" / "display" / "web" / "static" / "app.js").read_text(
        encoding="utf-8")
    assert "the last 10 are kept" in README and "const MAX_ITEMS = 10;" in js
    window_src = (REPO / "live_answer_assist" / "display" / "web" / "window.py").read_text(
        encoding="utf-8")
    assert "NSWindow.sharingType = none" in README and "setSharingType_" in window_src
    assert "share a single window or tab, never the entire screen" in README


# ---------- watchdog vs pipeline thread vs _on_shown: at most one destroy ----------

def _racing_app() -> tuple[FloatingWindow, FakeWindow]:
    app = FloatingWindow(webview=fake_webview(), stop_timeout_s=0.0)
    window = FakeWindow("t", {"width": 380, "height": 560}, None)
    window.events.shown.fired.set()
    app._window = window
    return app, window


@pytest.mark.parametrize("round_", range(60))
def test_watchdog_pipeline_end_and_shown_race_destroy_once(round_: int) -> None:
    app, window = _racing_app()
    gate = threading.Barrier(3)

    async def pipeline() -> None:
        app.page_ready(PAGE)

    def watchdog() -> None:
        gate.wait()
        app._watchdog()  # timeout 0: fires right away, races the pipeline's end

    def pipeline_end() -> None:
        gate.wait()
        app._pipeline_thread(pipeline)

    def shown() -> None:
        gate.wait()
        app._on_shown()

    threads = [threading.Thread(target=t) for t in (watchdog, pipeline_end, shown)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert not any(t.is_alive() for t in threads)
    assert app._done.is_set()
    # Whoever wins: exactly one destroy once the window is shown and the pipeline is done.
    assert window.destroyed == 1 and window.gone.is_set()


def test_watchdog_after_window_closed_externally_never_destroys() -> None:
    app, window = _racing_app()
    app._stop_timeout_s = 5.0  # the watchdog that user_close() starts stays waiting
    window.events.closing += app._on_closing
    window.events.closed += app._on_closed
    app._on_shown()
    window.user_close()  # first close: hidden, cancelled
    window._close()  # then the window really goes away (e.g. force quit)
    assert app._window_closed.wait(5)  # the fake fires `closed` handlers in their own thread
    app._stop_timeout_s = 0.0
    app._watchdog()  # times out now, but the window is already gone
    assert window.destroyed == 0


def test_close_before_shown_watchdog_never_touches_an_unshown_window() -> None:
    app = FloatingWindow(webview=fake_webview(), stop_timeout_s=0.0)
    window = FakeWindow("t", {"width": 380, "height": 560}, None)
    app._window = window  # created, not shown: hide()/destroy() would block in pywebview
    app.close()
    app._watchdog()
    assert window.hidden == 0 and window.destroyed == 0 and not app._destroy_claimed
