"""Text sanitizing shared by the engine's checks and card building.

Everything the guards check, and everything put on a card, goes through ``sanitize_text`` first,
so the checked text is exactly the shown text (no hidden characters that a display might later
drop and thereby join pieces into an unchecked URL or promise).
"""

from __future__ import annotations

import re
import unicodedata

# Ideographic / halfwidth / small full stops that read as "." on screen.
_DOT_LIKE = str.maketrans({"。": ".", "｡": ".", "﹒": "."})
_SPACES_RE = re.compile(r" {2,}")
# Invisible characters that are not Cc/Cf but render as nothing.
_INVISIBLE = {"͏"}  # combining grapheme joiner


def _map_char(ch: str) -> str:
    """Whitespace/separators -> space; control, format and invisible chars -> dropped."""
    if ch.isspace() or unicodedata.category(ch) in ("Zs", "Zl", "Zp"):
        return " "
    if unicodedata.category(ch) in ("Cc", "Cf") or ch in _INVISIBLE:
        return ""
    return ch


def sanitize_text(text: str) -> str:
    """NFKC, drop control/format chars, map whitespace and dot look-alikes, collapse spaces."""
    text = unicodedata.normalize("NFKC", text).translate(_DOT_LIKE)
    text = "".join(_map_char(ch) for ch in text)
    return _SPACES_RE.sub(" ", text).strip()
