"""Terminal display: renders CardEvents as compact text blocks the rep can glance at mid-call.

Imports only ``dg_link_helper.events`` and the stdlib (no engine, capture or cli).
"""

from __future__ import annotations

import os
import re
import sys
import textwrap
from collections.abc import AsyncIterator
from typing import TextIO

from dg_link_helper.events import CARD_NO_ANSWER, MAX_LINKS, CardEvent

RESET = "\x1b[0m"
BOLD = "\x1b[1m"
DIM = "\x1b[2m"
CYAN = "\x1b[36m"
YELLOW = "\x1b[33m"

MIN_WIDTH = 20
# Shown to the rep. "ANSWER", not "SAY THIS": the card is information, not a script.
ANSWER_LABEL = "ANSWER: "
# No-answer redirect cards: the question plus who to ask, never any draft text or links.
NO_ANSWER_LABEL = "No approved answer — ask: "

_WHITESPACE_CONTROLS_RE = re.compile(r"[\t\n\r\v\f]+")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def _clean(text: str) -> str:
    """Turn tabs/newlines into spaces and drop other C0, DEL and C1 control chars (incl. ESC)."""
    return _CONTROL_RE.sub("", _WHITESPACE_CONTROLS_RE.sub(" ", text))


def _style(text: str, code: str, color: bool) -> str:
    """Wrap ``text`` in an ANSI code when color is on."""
    return f"{code}{text}{RESET}" if color else text


def _wrap_labeled(label: str, text: str, width: int, color: bool, code: str) -> list[str]:
    """Wrap ``text`` after ``label``, indenting continuation lines under the text."""
    indent = " " * len(label)
    lines = textwrap.wrap(
        text,
        width=width,
        initial_indent=label,
        subsequent_indent=indent,
        break_long_words=False,
        break_on_hyphens=False,
    ) or [label.rstrip()]
    if color:
        lines[0] = _style(label.rstrip(), code, True) + lines[0][len(label.rstrip()):]
    return lines


def _footer(card: CardEvent) -> str:
    """Format confidence and latency, e.g. ``confidence 0.9 · 1.8s``."""
    return f"confidence {card.confidence:g} · {card.latency_ms / 1000:.1f}s"


def render_card(card: CardEvent, *, color: bool = False, width: int = 80) -> str:
    """Render a card as a multi-line string. URLs are never wrapped or truncated."""
    width = max(width, MIN_WIDTH)
    lines = [_style("─" * width, DIM, color)]
    lines += _wrap_labeled("Q: ", _clean(card.question), width, color, BOLD)
    if card.kind == CARD_NO_ANSWER:
        # Only the team: a no_answer card has no say/links, and none are rendered here.
        lines += _wrap_labeled(NO_ANSWER_LABEL, _clean(card.ask).strip(), width, color, YELLOW)
        lines.append(_style(f"{card.latency_ms / 1000:.1f}s", DIM, color))
        return "\n".join(lines)
    say = _clean(card.say).strip()
    if say:
        lines += _wrap_labeled(ANSWER_LABEL, say, width, color, BOLD)
    for link in card.links[:MAX_LINKS]:
        lines.append(f"• {_clean(link.title)} — {_style(_clean(link.url), CYAN, color)}")
    lines.append(_style(_footer(card), DIM, color))
    return "\n".join(lines)


def _auto_color(stream: TextIO) -> bool:
    """Color only for a TTY and when NO_COLOR is not set."""
    isatty = getattr(stream, "isatty", None)
    return bool(isatty and isatty()) and "NO_COLOR" not in os.environ


class TerminalDisplay:
    """Writes rendered cards and status lines to a text stream."""

    def __init__(self, stream: TextIO | None = None, color: bool | None = None,
                 width: int | None = None) -> None:
        self.stream = stream if stream is not None else sys.stdout
        self.color = _auto_color(self.stream) if color is None else color
        self.width = width

    def _width(self) -> int:
        """Configured width, else the terminal width capped at 100."""
        if self.width is not None:
            return self.width
        try:
            return min(os.get_terminal_size(self.stream.fileno()).columns, 100)
        except (AttributeError, OSError, ValueError):
            return 80

    def show(self, card: CardEvent) -> None:
        """Write one card followed by a blank line."""
        self.stream.write(render_card(card, color=self.color, width=self._width()) + "\n\n")
        self.stream.flush()

    def status(self, msg: str) -> None:
        """Write a dim one-line status message."""
        self.stream.write(_style(_clean(msg), DIM, self.color) + "\n")
        self.stream.flush()

    async def run(self, cards: AsyncIterator[CardEvent]) -> None:
        """Show every card from ``cards`` until the iterator ends."""
        async for card in cards:
            self.show(card)
