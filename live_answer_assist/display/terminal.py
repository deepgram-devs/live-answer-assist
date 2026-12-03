"""Terminal display: renders CardEvents as compact text blocks the rep can glance at mid-call,
and (``--debug`` only) DebugEvents as clearly marked "draft, not approved" blocks.

Imports only ``live_answer_assist.events`` and the stdlib (no engine, capture or cli).
"""

from __future__ import annotations

import os
import re
import sys
import textwrap
from collections.abc import AsyncIterator
from typing import TextIO

from live_answer_assist.events import CARD_NO_ANSWER, MAX_LINKS, CardEvent, DebugEvent

RESET = "\x1b[0m"
BOLD = "\x1b[1m"
DIM = "\x1b[2m"
CYAN = "\x1b[36m"
YELLOW = "\x1b[33m"
MAGENTA = "\x1b[35m"

MIN_WIDTH = 20
# Shown to the rep. "ANSWER", not "SAY THIS": the card is information, not a script.
ANSWER_LABEL = "ANSWER: "
# No-answer redirect cards: the question plus who to ask, never any draft text or links.
NO_ANSWER_LABEL = "No approved answer — ask: "
# Debug blocks: draft text the engine did NOT approve, for testing only.
DEBUG_HEADER = "DEBUG — draft, not approved"
REJECTED_MARK = "  REJECTED"
# Answer cards reused from the answer cache (no new writer or critic call).
CACHED_LABEL = "cached"
CACHED_DEBUG_LINE = "cached — reused approved card, no new draft or critic call"

_WHITESPACE_CONTROLS_RE = re.compile(r"[\t\n\r\v\f]+")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
# A rejected draft URL: optional scheme, slashes (browsers also accept "\\" and 3+), host, rest.
_DEFANG_RE = re.compile(r"^(?:([a-z][a-z0-9+.-]*):)?([/\\]{2,})?([^/?#]*)(.*)$",
                        re.IGNORECASE | re.DOTALL)
# Leading whitespace (incl. Unicode spaces) and zero-width/format chars (ZWSP..RLM, bidi
# embeddings/overrides LRE..RLO, word joiner..invisible plus, bidi isolates LRI..PDI, Mongolian
# vowel separator, BOM) a renderer might skip before linking.
_LEADING_SPACE_RE = re.compile(
    r"^[\s\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]+"
)


def defang(url: str) -> str:
    """Make a rejected URL non-clickable in terminals: ``https://a.b/x`` -> ``hxxps://a[.]b/x``
    (``http`` -> ``hxxp``, any other scheme gets ``[:]``, dots in the host become ``[.]``).
    Leading whitespace and zero-width/format chars are dropped and a protocol-relative
    ``//host`` gets its host defanged too."""
    url = _LEADING_SPACE_RE.sub("", url)
    match = _DEFANG_RE.match(url)
    if match is None:  # unreachable (the pattern matches any string); stay safe anyway
        return url.replace(":", "[:]").replace(".", "[.]")
    scheme, slashes, host, rest = match.groups()
    out = ""
    if scheme is not None:
        lower = scheme.lower()
        if lower in ("http", "https"):
            out = "hxxp" + lower[4:] + ":"
        else:
            out = scheme + "[:]"
    out += slashes or ""
    # A URL nested in the path/query (e.g. "?next=https://...") must not be linkable either.
    return out + host.replace(".", "[.]") + rest.replace("://", "[:]//")


_URL_IN_TEXT_RE = re.compile(r"\b(?:[a-z][a-z0-9+.-]*://|www\.|mailto:)\S+", re.IGNORECASE)


def defang_text(text: str) -> str:
    """Defang every URL-looking token in free text (draft answer, guard reasons)."""
    return _URL_IN_TEXT_RE.sub(lambda m: defang(m.group(0)), text)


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


def confidence_label(level: str, note: str) -> str:
    """The confidence word plus the writer's double-check note, e.g. ``Medium · check PCI
    scope`` (just ``High`` without a note); "" without a level. The note is display-sanitized."""
    if not level:
        return ""
    note = defang_text(_clean(note)).strip()
    return f"{level.capitalize()} · {note}" if note else level.capitalize()


def _footer(card: CardEvent) -> str:
    """Format confidence and latency, e.g. ``Medium · check PCI scope · 1.8s`` (``· cached``
    when the card was reused from the answer cache)."""
    label = confidence_label(card.level(), card.confidence_note)
    footer = f"{label} · {card.latency_ms / 1000:.1f}s"
    return footer + (f" · {CACHED_LABEL}" if card.cached else "")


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


def _score_line(event: DebugEvent) -> str:
    """E.g. ``score 6 / threshold 8 · critic passes: no``."""
    score = "—" if event.critic_score is None else f"{event.critic_score:g}"
    passes = {True: "yes", False: "no", None: "—"}[event.critic_passes]
    return f"score {score} / threshold {event.threshold} · critic passes: {passes}"


def _timings_line(timings: dict[str, float]) -> str:
    """E.g. ``writer 812ms · critic 401ms · total 1300ms``."""
    parts = [f"{_clean(name).removesuffix('_ms')} {ms:g}ms" for name, ms in timings.items()]
    return " · ".join(parts)


def render_debug(event: DebugEvent, *, color: bool = False, width: int = 80) -> str:
    """Render a DebugEvent as a marked block. Draft links are plain text, never clickable;
    unapproved ones are marked REJECTED. The raw utterance is never rendered."""
    width = max(width, MIN_WIDTH)
    lines = ["┄" * width, DEBUG_HEADER]
    lines += _wrap_labeled("Q: ", _clean(event.question), width, False, "")
    lines += _wrap_labeled("Draft: ", defang_text(_clean(event.draft_say)).strip() or "(none)",
                           width,
                           False, "")
    quote = defang_text(_clean(event.quote)).strip()
    if quote:  # the writer's supporting quote (quote check); never on the card itself
        lines += _wrap_labeled("Quote: ", quote, width, False, "")
    for link in event.draft_links:
        # Rejected URLs are defanged so the terminal can't turn them into clickable links.
        title, url = _clean(link.title), _clean(link.url)
        if not link.allowlisted:
            title, url = defang_text(title), defang(url)
        mark = "" if link.allowlisted else REJECTED_MARK
        lines.append(f"  • {title} — {url}{mark}")
    confidence = confidence_label(event.confidence_level, event.confidence_note)
    if confidence:
        lines += _wrap_labeled("Confidence: ", confidence, width, False, "")
    lines.append(_score_line(event))
    if event.cached:
        lines.append(CACHED_DEBUG_LINE)
    if event.failed_checks:
        lines += _wrap_labeled("Failed checks: ", ", ".join(map(_clean, event.failed_checks)),
                               width, False, "")
    for reason in event.guard_reasons:
        lines += _wrap_labeled("Guard: ", defang_text(_clean(reason)), width, False, "")
    reason = defang_text(_clean(event.reason))
    outcome = event.outcome + (f" ({reason})" if event.reason else "")
    lines += _wrap_labeled("Outcome: ", outcome, width, False, "")
    if event.outcome == CARD_NO_ANSWER:
        lines += _wrap_labeled(NO_ANSWER_LABEL, _clean(event.ask).strip(), width, False, "")
    if event.timings:
        lines += _wrap_labeled("", _timings_line(event.timings), width, False, "")
    if color:
        lines = [_style(line, MAGENTA if i == 1 else DIM + MAGENTA, True)
                 for i, line in enumerate(lines)]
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

    def show(self, card: CardEvent | DebugEvent) -> None:
        """Write one card (or, in debug mode, a debug block) followed by a blank line."""
        render = render_debug if isinstance(card, DebugEvent) else render_card
        self.stream.write(render(card, color=self.color, width=self._width()) + "\n\n")
        self.stream.flush()

    def status(self, msg: str, state: str = "info") -> None:
        """Write a dim one-line status message (``state`` is for richer displays; unused)."""
        self.stream.write(_style(_clean(msg), DIM, self.color) + "\n")
        self.stream.flush()

    async def run(self, cards: AsyncIterator[CardEvent | DebugEvent]) -> None:
        """Show every card (and debug block) from ``cards`` until the iterator ends."""
        async for card in cards:
            self.show(card)
