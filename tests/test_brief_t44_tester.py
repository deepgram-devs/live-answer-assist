"""T44 tester checks: the one-pass neutralizer and the scan cap change nothing for CLI-sized
briefs compared to the T43d implementation (reimplemented here verbatim). No network."""

from __future__ import annotations

import random
import re
import time

import pytest

from live_answer_assist.cli import BRIEF_MAX_BYTES
from live_answer_assist.engine.brief import (
    BRIEF_MAX_LINE_CHARS,
    BRIEF_MAX_LINES,
    BRIEF_MAX_SCAN_CHARS,
    BriefEdits,
    clean_brief,
    clean_brief_counted,
    neutralize_line,
)
from live_answer_assist.engine.text import sanitize_text

# ---- T43d reference (commit 7135f85), copied verbatim ----
_T43D_PREFIX_RE = re.compile(r"^(?:#+|>+|\[[^\[\]]*\]|</?[A-Za-z_!?][^<>]*>)\s*")


def _t43d_neutralize(line: str) -> str:
    while True:
        stripped = _T43D_PREFIX_RE.sub("", line, count=1)
        if stripped == line:
            return line
        line = stripped


def _t43d_clean_counted(text: str | None) -> tuple[str, BriefEdits]:
    kept: list[str] = []
    shortened = neutralized = 0
    for raw in (text or "").splitlines():
        line = sanitize_text(raw)
        if not line:
            continue
        if len(kept) == BRIEF_MAX_LINES:
            break
        plain = _t43d_neutralize(line)
        if plain != line:
            neutralized += 1
        if not plain:
            continue
        if len(plain) > BRIEF_MAX_LINE_CHARS:
            shortened += 1
            plain = plain[:BRIEF_MAX_LINE_CHARS].rstrip()
        kept.append(plain)
    return "\n".join(kept), BriefEdits(shortened=shortened, neutralized=neutralized)


# ---- fuzz alphabet: prefix pieces, whitespace of all kinds, unicode, line breaks ----
_PIECES = [
    "#", "##", ">", ">>", "[", "]", "[x]", "[Customer]", "[Deepgram - Rep]", "[]", "[[", "]]",
    "<", ">", "<a>", "</a>", "<!x>", "<?y>", "<_z>", "<3", "</>", "< a>", "<a", "a>", "<<", ">>",
    " ", "  ", "\t", " ", " ", "　", "​", "‮", "﻿", "\x0b", "\x0c",
    "\x1c", "\x85", " ", " ", "\r", "\n", "\r\n",
    "a", "Nova-3", "é", "ß", "İ", "ﬁ", "Ⅻ", "＃", "＞", "［", "］", "＜", "＞", "①", "😀", "中文",
    "́", "x" * 50, "\U0001f9ea",
]


def _random_string(rng: random.Random, max_pieces: int) -> str:
    return "".join(rng.choice(_PIECES) for _ in range(rng.randint(0, max_pieces)))


def _fuzz(seed: int, count: int, max_pieces: int) -> list[str]:
    rng = random.Random(seed)
    return [_random_string(rng, max_pieces) for _ in range(count)]


def test_neutralize_line_matches_t43d_on_6000_random_strings():
    cases = _fuzz(4401, 6000, 24)
    mismatches = [s for s in cases if neutralize_line(s) != _t43d_neutralize(s)]
    assert not mismatches, repr(mismatches[:5])


def test_neutralize_line_matches_t43d_on_sanitized_random_strings():
    """What clean_brief actually passes in: sanitized lines (whitespace collapsed, NFKC)."""
    cases = [sanitize_text(s) for s in _fuzz(4402, 6000, 24)]
    mismatches = [s for s in cases if neutralize_line(s) != _t43d_neutralize(s)]
    assert not mismatches, repr(mismatches[:5])


def test_neutralize_line_matches_t43d_with_whitespace_between_prefixes():
    rng = random.Random(4403)
    prefixes = ["#", "###", ">", "> >", "[a]", "[Customer]", "<x>", "</y>", "<!z>"]
    spaces = ["", " ", "  ", "\t", " ", " ", " \t "]
    for _ in range(5000):
        line = "".join(rng.choice(prefixes) + rng.choice(spaces)
                       for _ in range(rng.randint(1, 8)))
        line += rng.choice(["", "text", " text", "<3 text", "[open", "é ünïcode"])
        assert neutralize_line(line) == _t43d_neutralize(line), repr(line)


def _random_brief_within_cli_cap(rng: random.Random) -> str:
    lines = [_random_string(rng, 30) for _ in range(rng.randint(0, 60))]
    text = rng.choice(["\n", "\r\n", "\n\n"]).join(lines)
    data = text.encode("utf-8")
    if len(data) > BRIEF_MAX_BYTES:
        text = data[:BRIEF_MAX_BYTES].decode("utf-8", errors="ignore")
    return text


def test_cli_capped_briefs_clean_identically_to_t43d():
    rng = random.Random(4404)
    for _ in range(3000):
        text = _random_brief_within_cli_cap(rng)
        assert len(text.encode("utf-8")) <= BRIEF_MAX_BYTES
        assert clean_brief_counted(text) == _t43d_clean_counted(text), repr(text[:200])


@pytest.mark.parametrize("text", [
    "a" * BRIEF_MAX_BYTES,
    "\n" * BRIEF_MAX_BYTES,
    ("[x] " * (BRIEF_MAX_BYTES // 4)),
    ("# header\n" * (BRIEF_MAX_BYTES // 9)),
    ("é" * (BRIEF_MAX_BYTES // 2)),
    ("<a>" * (BRIEF_MAX_BYTES // 3)),
    "\n".join(["line " + "b" * 300] * 6),
])
def test_cli_cap_sized_briefs_clean_identically_to_t43d(text: str):
    assert len(text.encode("utf-8")) <= BRIEF_MAX_BYTES
    assert clean_brief_counted(text) == _t43d_clean_counted(text)


def test_scan_cap_is_at_least_the_cli_cap_in_characters():
    assert BRIEF_MAX_SCAN_CHARS >= BRIEF_MAX_BYTES  # a byte cap bounds the character count


def _timed(fn) -> float:
    started = time.perf_counter()
    fn()
    return time.perf_counter() - started


MB = 1024 * 1024


@pytest.mark.parametrize("text", [
    "#" * MB,
    ">" * MB,
    "[" * MB,
    "<" * MB,
    "<a" * (MB // 2),
    "[a" * (MB // 2),
    "# " * (MB // 2),
    "<a> " * (MB // 4),
    "　" * MB,
    "​" * MB,
    "\r\n" * (MB // 2),
    "ﬁ" * MB,
    ("[x]\t" * 4000 + "\n") * (MB // 16001),
])
def test_adversarial_1mb_inputs_clean_in_bounded_time(text: str):
    elapsed = _timed(lambda: clean_brief(text))
    assert elapsed < 0.2, f"{elapsed:.3f}s"
    once = clean_brief(text)
    assert clean_brief(once) == once  # still idempotent
    lines = once.split("\n") if once else []
    assert len(lines) <= BRIEF_MAX_LINES
    assert all(len(line) <= BRIEF_MAX_LINE_CHARS for line in lines)


def test_neutralize_line_alone_is_linear_on_1mb_prefix_runs():
    """Direct callers of neutralize_line have no scan cap; the one-pass regex must stay linear."""
    for text in ["[x] " * (MB // 4), "<a> " * (MB // 4), "#>" * (MB // 2), "> " * (MB // 2)]:
        elapsed = _timed(lambda: neutralize_line(text))
        assert elapsed < 0.5, f"{elapsed:.3f}s"
        assert neutralize_line(text) == ""
