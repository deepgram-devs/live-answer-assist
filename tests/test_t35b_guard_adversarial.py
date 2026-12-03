"""T35b tester probes: URL-guard precision must not open new holes."""

from __future__ import annotations

import pytest

from live_answer_assist.engine.guards import find_urls


@pytest.mark.parametrize(
    "say",
    [
        "See ＥＶＩＬ.ＩＯ now.",  # fullwidth letters (NFKC)
        "See evil.ｉｏ now.",
        "See evil.i­o now.",  # soft hyphen inside the TLD
        "See evil｡io now.",  # halfwidth ideographic full stop
        "Open //evil.io in a browser.",
        "Open http:evil.io in a browser.",
        "Write to user(at)evil.io.",
        "See evil.io?x=1 for that.",
        "See evil.io:8080 for that.",
        "See evil.xn--p1ai now.",
        "See evil.рф now.",
        "See evil.onion now.",
        "See evil.example now.",
        "See intranet.internal now.",
        "See bucket.s3.aws now.",
        "Use `x_y.com` here.",  # legacy gTLD is a host even in code with underscore
        "Use sub.evil_.io now.",  # outside code: no underscore exemption
        "``a_b.io`` is it.",  # empty double-backtick spans are not code: fail closed
        "`a_b.io is unclosed.",  # unbalanced backtick: not code
        "`x` then a_b.io then `y`.",  # token between two code spans is prose
        "`a_b.io` and evil.io",  # exemption does not leak to prose tokens
        "evil.cOm",
    ],
)
def test_hosts_still_found(say: str) -> None:
    assert find_urls(say), say


@pytest.mark.parametrize(
    "say",
    [
        "Use `my_app.io` there.",
        "Use `a_b.c_d.io` there.",
        "Use `x_y.app_z.dev` there.",
        "Read `results.channels` here.",
        "Model nova-3.general works.",
        "Version v1.2.3 shipped.",
        "That is evil .io with a space.",
        "That is evil[.]io defanged.",
        "That is evil dot io spelled out.",
    ],
)
def test_non_hosts_pass(say: str) -> None:
    assert find_urls(say) == [], say


# Pre-existing gap (also missed by the T3/HEAD regex, not a T35b regression): a host wrapped in
# or followed by underscores reads as one \w token whose last label ("io_") is not a TLD.
# Displays render say text as plain text, so the rep would see "_evil.io_" literally.
@pytest.mark.xfail(reason="pre-existing: underscore-wrapped host (markdown italics) not caught", strict=True)
@pytest.mark.parametrize("say", ["See _evil.io_ now.", "See __evil.io__ now.", "See evil.io_ now."])
def test_underscore_wrapped_host_gap(say: str) -> None:
    assert find_urls(say)
