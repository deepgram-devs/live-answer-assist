"""Adversarial probes for notes URL neutralization (T26 re-verify).

Passing cases pin current behavior; strict xfails record known gaps, so a fix flips them to
XPASS and fails the run (remove the xfail then).
"""

import pytest

from live_answer_assist.engine.guards import find_urls
from live_answer_assist.engine.notes import INTERNAL_LINK, neutralize_urls

NEUTRALIZED = {
    "upper_scheme": ("HTTPS://SECRET.ACME.IO/X", "SECRET"),
    "pct_lower_hex": ("Https%3a%2f%2fsecret.acme.io%2fx", "secret"),
    "defanged_colon": ("hxxps[:]//secret[.]acme[.]io/x", "secret"),
    "port_only": ("jira.acme.io:443", "jira"),
    "file_ext_with_path": ("evil.js/path", "evil"),
    "deepgram_suffix_attack": ("deepgram.com.evil.io", "evil"),
    "public_host_with_path": ("developers.deepgram.com/docs/x", "docs/x"),
    "public_host_with_port": ("api.deepgram.com:443", "443"),
    "multi_suffix": ("file.tar.gz", "tar"),
    "s3_scheme": ("s3://bucket/key", "bucket"),
    "smb_scheme": ("smb://fs.acme/share", "share"),
    "data_uri": ("data:text/html;base64,PHNjcmlwdD4=", "base64"),
    "scheme_unicode_dot": ("http://evil。com/x", "evil"),
    "ipv6_with_scheme": ("http://[fe80::1]:8080/x", "fe80"),
    "ipv6_bare": ("bare [fe80::1]", "fe80"),
    "unicode_ideographic_dot": ("evil。com", "evil"),
    "fullwidth_dot_with_path": ("evil．acme．io/path", "evil"),
    "halfwidth_ideographic_dot": ("evil｡acme｡io", "evil"),
}


@pytest.mark.parametrize("text,secret", NEUTRALIZED.values(), ids=NEUTRALIZED.keys())
def test_probe_neutralized(text, secret):
    out = neutralize_urls(text)
    assert INTERNAL_LINK in out and secret not in out


KEPT = [
    "internal.js", "acme.md", "developers.deepgram.com", "Deepgram.com.",
    "e.g. this, i.e. that, etc.", "Node.js and Next.js", "v1.2.3 and nova-3.",
    "99.9% uptime", "Q3. Next", "U.S. customers, Ph.D, a.m.",
]


@pytest.mark.parametrize("text", KEPT)
def test_probe_prose_kept(text):
    assert neutralize_urls(text) == text


# Left as gaps: matching TLD-less "user@host" or "word:port/path" would also hit prose
# ("meet@noon", "Step:1/2"). The card guard is the backstop for these.
GAPS = {
    "user_at_host_no_tld": "mail ops@acme",
    "intranet_host_port": "intranet:8080/path",
}


@pytest.mark.xfail(strict=True, reason="known neutralization gap (T26 re-verify)")
@pytest.mark.parametrize("text", GAPS.values(), ids=GAPS.keys())
def test_probe_known_gaps(text):
    assert neutralize_urls(text) != text


def test_card_guard_still_catches_ipv6_and_unicode_dot_urls():
    """Fail-closed backstop: if a gap leaks into a card's answer, the allowlist guard sees it."""
    assert find_urls("see http://[fe80::1]:8080/x")
    assert find_urls("evil。com")
