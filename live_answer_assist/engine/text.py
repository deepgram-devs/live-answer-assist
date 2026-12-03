"""Text sanitizing shared by the engine's checks and card building.

Everything the guards check, and everything put on a card, goes through ``sanitize_text`` first,
so the checked text is exactly the shown text (no hidden characters that a display might later
drop and thereby join pieces into an unchecked URL or promise).
"""

from __future__ import annotations

import re
import unicodedata

# Ideographic / halfwidth / small full stops that read as "." on screen.
# Also raised dot and Syriac supralinear/sublinear full stops.
_DOT_LIKE = str.maketrans(
    {"。": ".", "｡": ".", "﹒": ".", "\u2e33": ".", "\u0701": ".", "\u0702": "."}
)
_SPACES_RE = re.compile(r" {2,}")
# Default_Ignorable code points that are not Cc/Cf (or are, but listed for clarity) and
# render as nothing: (first, last) inclusive ranges.
_INVISIBLE_RANGES = [
    (0x034F, 0x034F),  # combining grapheme joiner
    (0x115F, 0x1160),  # Hangul choseong/jungseong fillers
    (0x17B4, 0x17B5),  # Khmer inherent vowels
    (0x180B, 0x180D),  # Mongolian free variation selectors 1-3
    (0x180F, 0x180F),  # Mongolian free variation selector 4
    (0x3164, 0x3164),  # Hangul filler
    (0xFE00, 0xFE0F),  # variation selectors 1-16
    (0xFFA0, 0xFFA0),  # halfwidth Hangul filler
    (0x1BCA0, 0x1BCA3),  # shorthand format controls
    (0xE0100, 0xE01EF),  # variation selectors 17-256
]
_INVISIBLE = frozenset(
    chr(cp) for first, last in _INVISIBLE_RANGES for cp in range(first, last + 1)
)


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
