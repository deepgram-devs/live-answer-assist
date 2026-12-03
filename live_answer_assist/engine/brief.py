"""The rep's pre-call brief (T43b/T43d): bounded, sanitized, structure-free context lines.

Shared by the core (CallContext.brief), the card pipeline (writer/critic messages) and the CLI
(loading + status counts), so every path applies the same deterministic rules.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from live_answer_assist.engine.text import sanitize_text

# Context only, kept short. Longer input is cut to these bounds.
BRIEF_MAX_LINES = 20
BRIEF_MAX_LINE_CHARS = 200
# Raw input scanned at most (4x the CLI's 2048-byte cap, so CLI-sized briefs are unaffected).
# Direct callers (CardPipeline.run, Core) have no CLI cap; this keeps cleaning bounded-time.
BRIEF_MAX_SCAN_CHARS = 8192

# A leading run that could pass for message structure in a pasted email: markdown headers
# ('# Latest customer utterance'), quote markers ('> '), speaker/bracket tags ('[Customer]',
# '[Deepgram - Rep]') and XML-like tags ('<pre_call_notes>', '</notes>').
# One anchored pass strips the whole run (linear time, no per-prefix string rebuilds).
_STRUCTURE_PREFIX_RE = re.compile(r"^(?:(?:#+|>+|\[[^\[\]]*\]|</?[A-Za-z_!?][^<>]*>)\s*)+")


@dataclass(frozen=True)
class BriefEdits:
    """How many kept lines were cut at BRIEF_MAX_LINE_CHARS or had a header-like prefix
    removed (counts only, never content)."""

    shortened: int = 0
    neutralized: int = 0


def neutralize_line(line: str) -> str:
    """The line without any leading header, quote, bracket-tag or XML-tag prefixes."""
    return _STRUCTURE_PREFIX_RE.sub("", line, count=1)


def clean_brief_counted(text: str | None) -> tuple[str, BriefEdits]:
    """`clean_brief` plus how many lines it shortened or neutralized."""
    kept: list[str] = []
    shortened = neutralized = 0
    for raw in (text or "")[:BRIEF_MAX_SCAN_CHARS].splitlines():
        line = sanitize_text(raw)
        if not line:
            continue
        if len(kept) == BRIEF_MAX_LINES:
            break
        plain = neutralize_line(line)
        if plain != line:
            neutralized += 1
        if not plain:
            continue
        if len(plain) > BRIEF_MAX_LINE_CHARS:
            shortened += 1
            plain = plain[:BRIEF_MAX_LINE_CHARS].rstrip()
        kept.append(plain)
    return "\n".join(kept), BriefEdits(shortened=shortened, neutralized=neutralized)


def clean_brief(text: str | None) -> str:
    """The brief as at most BRIEF_MAX_LINES non-blank lines of at most BRIEF_MAX_LINE_CHARS
    each: control/format chars dropped, whitespace collapsed (see `sanitize_text`), leading
    header-like prefixes ('#', '>', '[Speaker]', '<tag>') removed. Only the first
    BRIEF_MAX_SCAN_CHARS characters are read. Idempotent."""
    return clean_brief_counted(text)[0]
