"""Dot look-alikes in URL detection and subdomain checks on the deepgram.com email exemption.

Characters that render like "." but that NFKC doesn't map must still split host labels, so a
hidden host can't pass as one word. Word separators with spaces around them must not join
ordinary words into hosts. Plain deepgram.com emails pass only when every subdomain label is a
valid hostname label that doesn't itself read as another domain.
"""

from pathlib import Path

import pytest

from live_answer_assist.engine import guards
from live_answer_assist.engine.guards import check_card, find_urls
from live_answer_assist.engine.sources import Allowlist, load_sources

REPO_SOURCES = Path(__file__).resolve().parent.parent / "sources.csv"

DOT_LIKES = [
    "·",  # middle dot
    "·",  # Greek ano teleia (NFKC -> middle dot)
    "։",  # Armenian full stop
    "٠",  # Arabic-Indic digit zero
    "۔",  # Arabic full stop
    "۰",  # extended Arabic-Indic digit zero
    "܁",  # Syriac supralinear full stop
    "܂",  # Syriac sublinear full stop
    "་",  # Tibetan intersyllabic tsheg
    "ᐧ",  # Canadian syllabics final middle dot
    "᛫",  # runic single punctuation
    "᠃",  # Mongolian full stop
    "•",  # bullet
    "․",  # one dot leader
    "‧",  # hyphenation point
    "∙",  # bullet operator
    "⋅",  # dot operator
    "⦁",  # Z notation spot
    "⸰",  # ring point
    "⸱",  # word separator middle dot
    "⸳",  # raised dot
    "⸼",  # stenographic full stop
    "。",  # ideographic full stop
    "・",  # katakana middle dot
    "ꓸ",  # Lisu letter tone mya ti
    "꘎",  # Vai full stop
    "﹒",  # small full stop
    "．",  # fullwidth full stop
    "｡",  # halfwidth ideographic full stop
    "･",  # halfwidth katakana middle dot
    "\U00010101",  # Aegean word separator dot
]


@pytest.fixture(scope="module")
def allowlist() -> Allowlist:
    return Allowlist(load_sources(REPO_SOURCES))


# --- dot look-alikes split hosts ---------------------------------------------


@pytest.mark.parametrize("dot", DOT_LIKES, ids=lambda dot: f"U+{ord(dot):04X}")
def test_dot_look_alike_host_is_found(dot: str, allowlist: Allowlist) -> None:
    say = f"See evil{dot}io now."
    assert find_urls(say) == ["evil.io"]
    assert not check_card(say, [], allowlist).ok


@pytest.mark.parametrize("dot", DOT_LIKES, ids=lambda dot: f"U+{ord(dot):04X}")
def test_dot_look_alike_in_email_local_part_is_rejected(dot: str, allowlist: Allowlist) -> None:
    assert not check_card(f"Write to evil{dot}io+x@deepgram.com.", [], allowlist).ok


@pytest.mark.parametrize(
    "say",
    [
        "See evil·com for details.",
        "Go to evil·io·x today.",
        "Docs at www·example·net.",
        "Write to x@evil·io.deepgram.com.",
    ],
)
def test_middle_dot_hosts_are_rejected(say: str, allowlist: Allowlist) -> None:
    assert not check_card(say, [], allowlist).ok


# --- separators between ordinary words stay text ------------------------------


@pytest.mark.parametrize(
    "say",
    [
        "Nova-3 · streaming · batch.",
        "Nova-3·streaming works for both.",
        "Diarization · pre-recorded and streaming.",
        "Nova-3 · live audio is supported.",
        "Features • diarization • smart formatting.",
        "Latency is about 1·5 seconds on v3·1.",
        "Speaker labels ・ word timings ・ punctuation.",
    ],
)
def test_word_separators_are_not_hosts(say: str, allowlist: Allowlist) -> None:
    assert find_urls(say) == []
    assert check_card(say, [], allowlist).ok


def test_unspaced_separator_before_real_tld_fails_closed(allowlist: Allowlist) -> None:
    # "speech.live" is a valid domain shape, so the card is dropped.
    assert not check_card("Try speech·live today.", [], allowlist).ok


def test_shown_text_keeps_middle_dot() -> None:
    # Only detection treats the middle dot as "."; the card text itself is not rewritten.
    from live_answer_assist.engine.text import sanitize_text

    assert sanitize_text("Nova-3 · streaming") == "Nova-3 · streaming"


# --- deepgram.com email subdomains -------------------------------------------


@pytest.mark.parametrize(
    "say",
    [
        "Email sales@developers.deepgram.com.",
        "Email support@eu.deepgram.com.",
        "Email sales.ops@us.deepgram.com.",
        "Email security@deepgram.com.",
        "Email help@api-eu.deepgram.com.",
        "Email SUPPORT@EU.DEEPGRAM.COM.",
    ],
)
def test_plain_deepgram_subdomain_emails_pass(say: str, allowlist: Allowlist) -> None:
    assert check_card(say, [], allowlist).ok


@pytest.mark.parametrize(
    "say",
    [
        "Email x@evil.io.deepgram.com.",
        "Email x@evil.com.deepgram.com.",
        "Email x@evil.net.deepgram.com.",
        "Email x@evil.io1.deepgram.com.",
        "Email x@evil.io-x.deepgram.com.",
        "Email x@-.deepgram.com.",
        "Email x@-eu.deepgram.com.",
        "Email x@eu-.deepgram.com.",
        "Email x@eu.-.deepgram.com.",
        "Email x@" + "a" * 64 + ".deepgram.com.",
        "Email x@deepgram.com.evil.io.",
        "Email x@evildeepgram.com.",
    ],
)
def test_hidden_host_or_invalid_subdomain_emails_are_rejected(
    say: str, allowlist: Allowlist
) -> None:
    assert not check_card(say, [], allowlist).ok


def test_nested_subdomain_with_tld_label_fails_closed(allowlist: Allowlist) -> None:
    # "api.eu" reads as a domain of its own ("eu" is a TLD), so it is rejected.
    assert not check_card("Email x@api.eu.deepgram.com.", [], allowlist).ok


# --- reading look-alikes as dots only adds detections --------------------------

# Some look-alikes are also letters or digits, so without the dot reading they make a
# mixed-script label; that must stay caught.
MIXED_SCRIPT_SAYS = [
    "evil.c۰m now",
    "evil.c٠m now",
    "see config.a٠b",
    "x.ᐧio",
    "evil.cꓸm",
    "a٠b@deepgram.com",
    "x@eu٠x.deepgram.com",
]


@pytest.mark.parametrize("say", MIXED_SCRIPT_SAYS)
def test_letter_or_digit_look_alikes_stay_rejected(say: str, allowlist: Allowlist) -> None:
    assert not check_card(say, [], allowlist).ok


def _sample_says() -> list[str]:
    words = ["evil", "c", "io", "com", "Nova-3", "live", "a", "b", "eu", "x", "1", "docs"]
    joiners = [".", " ", "@", *DOT_LIKES]
    says = list(MIXED_SCRIPT_SAYS)
    for first in words:
        for joiner in joiners:
            for second in words:
                says.append(f"See {first}{joiner}{second} now.")
                says.append(f"Mail {first}{joiner}{second}@deepgram.com today.")
                says.append(f"Mail x@{first}{joiner}{second}.deepgram.com today.")
    return says


def test_dot_reading_rejects_superset(allowlist: Allowlist, monkeypatch: pytest.MonkeyPatch) -> None:
    says = _sample_says()
    with_dots = {say: check_card(say, [], allowlist).ok for say in says}
    # An empty table gives the detection without the dot reading.
    monkeypatch.setattr(guards, "_HOST_DOT_LIKE", {})
    without_dots = {say: check_card(say, [], allowlist).ok for say in says}
    loosened = [say for say in says if not without_dots[say] and with_dots[say]]
    assert loosened == []
    assert any(without_dots[say] and not with_dots[say] for say in says)


# --- unspaced separators fail closed -------------------------------------------


@pytest.mark.parametrize("say", ["Nova-3•live", "API•Docs", "1•2•3•4"])
def test_unspaced_bullet_drops_card(say: str, allowlist: Allowlist) -> None:
    # Read as "Nova-3.live", "API.Docs" (both real TLDs) and an IPv4 address.
    assert not check_card(say, [], allowlist).ok


def test_spaced_bullet_passes(allowlist: Allowlist) -> None:
    assert check_card("Nova-3 • live", [], allowlist).ok
