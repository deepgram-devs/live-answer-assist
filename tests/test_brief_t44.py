"""T44: brief cleaning stays bounded-time for direct callers (no CLI 2 KB cap). No network."""

from __future__ import annotations

import re
import time

import pytest

from live_answer_assist.engine.answer import BRIEF_HEADER, brief_section, writer_message
from live_answer_assist.engine.brief import (
    BRIEF_MAX_LINE_CHARS,
    BRIEF_MAX_LINES,
    BRIEF_MAX_SCAN_CHARS,
    clean_brief,
    neutralize_line,
)
from tests.test_brief import CONVO, UTTERANCE, _llm, _pipeline, _run

MB = 1024 * 1024

HUGE = {
    "single_line_tags": ("[x] " * (MB // 4)) + "tail",
    "single_line_plain": "a" * MB,
    "single_line_unclosed_lt": "<a" * (MB // 2),
    "many_lines": "# header\n" * (MB // 9),
    "many_blank_lines": "\n" * MB,
}

# The pre-T44 neutralizer (one prefix per pass), kept here as the reference behavior.
_OLD_PREFIX_RE = re.compile(r"^(?:#+|>+|\[[^\[\]]*\]|</?[A-Za-z_!?][^<>]*>)\s*")


def _old_neutralize(line: str) -> str:
    while True:
        stripped = _OLD_PREFIX_RE.sub("", line, count=1)
        if stripped == line:
            return line
        line = stripped


def _elapsed(fn) -> float:
    fn()  # warm-up
    started = time.perf_counter()
    fn()
    return time.perf_counter() - started


@pytest.mark.parametrize("name", sorted(HUGE))
def test_1mb_brief_clean_is_bounded_time(name: str):
    text = HUGE[name]
    assert len(text) >= MB - 16
    assert _elapsed(lambda: clean_brief(text)) < 0.05
    once = clean_brief(text)
    lines = once.split("\n") if once else []
    assert len(lines) <= BRIEF_MAX_LINES
    assert all(len(line) <= BRIEF_MAX_LINE_CHARS for line in lines)


@pytest.mark.parametrize("name", sorted(HUGE))
def test_1mb_brief_pipeline_path_is_bounded_time(name: str):
    """What CardPipeline.run does with a brief: clean it, then build the framed messages."""
    text = HUGE[name]

    def path() -> None:
        cleaned = clean_brief(text)
        writer_message(CONVO, UTTERANCE, brief=cleaned)
        brief_section(cleaned)

    assert _elapsed(path) < 0.05


@pytest.mark.parametrize("name", ["single_line_tags", "many_lines"])
def test_1mb_brief_through_pipeline_run_is_bounded(name: str):
    llm = _llm()
    started = time.perf_counter()
    result = _run(_pipeline(llm), brief=HUGE[name])
    assert time.perf_counter() - started < 0.5  # whole fake run, generous for slow CI
    assert result.reason == "card"
    for call in llm.calls:
        if BRIEF_HEADER in call.user:
            section = call.user.split(BRIEF_HEADER, 1)[1].split("\n\n", 1)[0]
            assert len(section) <= BRIEF_MAX_LINES * (BRIEF_MAX_LINE_CHARS + 3)


def test_only_the_first_scan_chars_are_read():
    head = "kept line\n"
    text = head + "\n" * BRIEF_MAX_SCAN_CHARS + "never seen"
    assert clean_brief(text) == "kept line"


def test_scan_cap_covers_the_cli_cap():
    assert BRIEF_MAX_SCAN_CHARS >= 4 * 2048


@pytest.mark.parametrize("line", [
    "# a", "[a] [b] # c", "> > # quoted", "<x> </y> [z]> text", "#>#> [] <a> b",
    "[[x]] y", "<a <b> c", "[a]\t\t<b>\t# c", "<3 the product", "</> x", "<!x> y",
    "[] " * 682, "<a>" * 682, "#>" * 1024, "> # [x] <y> " * 170, "<a" * 1024,
    "[" + "a" * 2047, "[[" * 512 + "]]" * 512,
])
def test_one_pass_neutralize_matches_the_old_iterative_one(line: str):
    assert neutralize_line(line) == _old_neutralize(line)
