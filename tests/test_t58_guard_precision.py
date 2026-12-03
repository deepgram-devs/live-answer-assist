"""Commitment/URL guard precision in both directions.

False positives seen in live answers: only plain deepgram.com emails now pass. "guaranteed",
"working on" and dated past releases stay always flagged: no exemption shape held up against
roadmap or service-guarantee tails, so they are documented accepted fail-closed cases.
Earlier false negatives (percent-lower pricing, availability dates) must be dropped.
"""

from pathlib import Path

import pytest

from live_answer_assist.engine.guards import (
    APPROVED_EMAIL_DOMAIN,
    check_card,
    check_commitments,
    find_urls,
)
from live_answer_assist.engine.sources import Allowlist, Source, load_sources

REPO_SOURCES = Path(__file__).resolve().parent.parent / "sources.csv"


@pytest.fixture(scope="module")
def allowlist() -> Allowlist:
    return Allowlist(load_sources(REPO_SOURCES))


# --- "guaranteed": always a commitment (unchanged behavior) ------------------


@pytest.mark.parametrize(
    "say",
    [
        "We guarantee 99.9% uptime.",
        "Guaranteed delivery within the hour.",
        "You get a guaranteed response from support.",
        "It's guaranteed to work.",
        "Guaranteed results for your team.",
        "Guaranteed.",
        "Deepgram offers guaranteed capacity.",
        "That's a guarantee.",
        "Nova-3 guarantees accuracy.",
        # Possession/offer forms.
        "Enterprise has guaranteed concurrency.",
        "Customers on Enterprise enjoy guaranteed concurrency.",
        "Enterprise has a guaranteed concurrency limit.",
        "Enterprise customers enjoy guaranteed GPU allocation.",
        "Enterprise accounts have guaranteed headroom.",
        "Enterprise has guaranteed HIPAA compliance.",
        "Self-hosted has guaranteed data residency.",
        "Dedicated hosting has guaranteed isolation.",
        "Your data has guaranteed deletion within a day.",
        "There is guaranteed data deletion after processing.",
        "It is a guaranteed fit for you.",
        # Condition/advice frames around service guarantees.
        "For guaranteed HIPAA compliance, sign a BAA.",
        "For guaranteed data residency, use the EU endpoint.",
        "If you want guaranteed data residency, use the EU endpoint.",
        "For guaranteed compliance, use the EU region.",
        "For guaranteed data deletion, set a retention window.",
        "For guaranteed isolation, deploy on-prem.",
        "Where guaranteed isolation matters, deploy on-prem.",
        "For guaranteed concurrency, request reserved instances.",
        "For guaranteed concurrency, sign an annual commitment.",
        "For guaranteed failover, deploy in two regions.",
        "For guaranteed reliability, use two regions.",
        "For guaranteed redundancy, run a second deployment.",
        "For guaranteed coverage, add a backup region.",
        "For guaranteed retention, store transcripts yourself.",
        "For guaranteed GPUs, reserve them in advance.",
        "For guaranteed compute, use dedicated hosting.",
        "With guaranteed headroom, bursts won't throttle.",
        "For guaranteed isolation, on-prem, and that's covered contractually.",
    ],
)
def test_guarantee_always_flagged(say: str) -> None:
    assert any(r.startswith("sla") for r in check_commitments(say)), say


@pytest.mark.parametrize(
    "say",
    [
        "For one guaranteed language, use a monolingual model.",  # live answer
        "With a guaranteed speaker count, set the channel layout up front.",
        "If you have one guaranteed language, set the language parameter instead of detection.",
        "When each file has a guaranteed encoding, you can skip format detection.",
    ],
)
def test_guaranteed_technical_property_is_accepted_false_positive(say: str) -> None:
    # Accepted fail-closed false positives: no shape of "guaranteed X"
    # separates a property of the user's input from a service guarantee ("For guaranteed data
    # residency, use the EU endpoint."), so every "guaranteed" drops the card -> redirect.
    assert any(r.startswith("sla") for r in check_commitments(say)), say


# --- "working on": always a roadmap phrase (unchanged behavior) -------------


@pytest.mark.parametrize(
    "say",
    [
        "If the connection is idle, it closes and stops working on its own.",  # live answer
        "The stream stops working on its own after ten seconds of silence.",
        "The websocket keeps working on Windows and macOS.",
        "Keyterm prompting continues working on reconnect.",
    ],
)
def test_working_on_functioning_is_accepted_false_positive(say: str) -> None:
    # Accepted fail-closed false positives: any exemption shape also let roadmap tails
    # through ("continue working on reconnect handling for you"), so these drop -> redirect.
    assert any(r.startswith("roadmap") for r in check_commitments(say)), say


@pytest.mark.parametrize(
    "say",
    [
        "Engineering is working on it.",
        "We're working on Teams support right now.",
        "The team keeps working on a fix.",
        "Working on it!",
        "It keeps working on it.",
        "Deepgram keeps working on Windows support.",
        "Support keeps working on weekends.",
        "Billing keeps working on weekends.",
        "The NOC keeps working on holidays.",
        # Roadmap tails behind a "functioning" reading.
        "We'll continue working on reconnect handling for you.",
        "Continue working on reconnect handling for you.",
        "The SDK keeps working on Windows; Linux soon.",
        "It stops working on its own, but a fix is coming soon.",
    ],
)
def test_working_on_always_flagged(say: str) -> None:
    assert any(r.startswith("roadmap") for r in check_commitments(say)), say


# --- emails and dotted product names in SAY ----------------------------------


@pytest.mark.parametrize(
    "say",
    [
        "Email security@deepgram.com for the security questionnaire.",  # live answer
        "Send it to support@deepgram.com.",
        "Contact Security@Deepgram.com with the questionnaire.",
        "Ask sales@developers.deepgram.com.",
        "Email first.last@deepgram.com for that.",
        "Email jane_doe+tag@deepgram.com for that.",
        "Email jane.doe2@deepgram.com for that.",
        "Email security@deepgram.com: it is monitored.",
        "Questions? Email security@deepgram.com!",
    ],
)
def test_email_on_deepgram_domain_passes(allowlist: Allowlist, say: str) -> None:
    assert check_card(say, [], allowlist).ok, say


@pytest.mark.parametrize(
    "say",
    [
        "Contact support@evil.io for help.",
        "Email security@deepgram.com.evil.io today.",
        "Ask evil.io@deepgram.com.",
        "Ask x@evil.com@deepgram.com.",
        "mailto:security@deepgram.com",
        "[mail](mailto:security@deepgram.com)",
        "Email security@deepgram.co for that.",
        "Email security@deepgram.cоm for that.",  # Cyrillic о
        "They use Make.com for that.",  # a product name that is also a real host stays dropped
        "Zapier or Make.com can call the API.",
        "Connect it to Monday.com.",
        "Email noreply@github.com.",  # github.com is allowlisted for a URL, not for email
        "Email help@developers.deepgram.com.evil.io now.",
        "Email help@notdeepgram.com.",
        # A port, path or query after a deepgram.com email makes it a URL-like token.
        "Email security@deepgram.com:8080/x now.",
        "Email security@deepgram.com/evil now.",
        "Email security@deepgram.com?subject=x now.",
        "Email security@deepgram.com#x now.",
        # The local part must not hide a host behind a separator, digit or look-alike.
        "Email evil.io+x@deepgram.com.",
        "Email evil.io_x@deepgram.com.",
        "Email evil.ly+a@deepgram.com",
        "Email evil.io-x@deepgram.com.",
        "Email evil.io__x@deepgram.com.",
        "Email evil.io1@deepgram.com.",
        "Email evil.io42x@deepgram.com.",
        "Email evil.IO+x@deepgram.com.",
        "Email EVIL.IO_X@deepgram.com.",
        "Email evil.io%x@deepgram.com.",
        "Email evil.io=x@deepgram.com.",
        "Email evil.io~x@deepgram.com.",
        "Email evil.io'x@deepgram.com.",
        "Email evil\u3002io+x@deepgram.com.",  # ideographic full stop
        "Email evil\uff0eio+x@deepgram.com.",  # fullwidth full stop
        "Email evil.io\u200b+x@deepgram.com.",  # zero-width space
        "Email a+evil.io@deepgram.com.",
        "Email x_evil.io_y@deepgram.com.",
        "Email evil.io.x@deepgram.com.",
        "Email evil.co.uk+x@deepgram.com.",
        "Email evil.com+x@deepgram.com.",
        "Email evil.xn--p1ai+x@deepgram.com.",
        "Email evil.\u0440\u0444+x@deepgram.com.",  # Cyrillic TLD
        "Email evil.c\u043em+x@deepgram.com.",  # Cyrillic о
        "Email evil.\u2170o+x@deepgram.com.",  # roman numeral one, NFKC -> "i"
        "Email evil.io+x@sub.deepgram.com.",
    ],
)
def test_other_emails_and_real_hosts_still_dropped(allowlist: Allowlist, say: str) -> None:
    result = check_card(say, [], allowlist)
    assert not result.ok, say
    assert any("url in answer" in r for r in result.reasons)


def test_approved_email_domain_is_fixed_not_from_the_allowlist() -> None:
    assert APPROVED_EMAIL_DOMAIN == "deepgram.com"
    allowlist = Allowlist([Source(url="https://docs.acme.co.uk/x", title="X", type="doc")])
    # An allowlisted URL host never approves emails on its domain ...
    assert not check_card("Email help@acme.co.uk.", [], allowlist).ok
    assert not check_card("Email help@docs.acme.co.uk.", [], allowlist).ok
    # ... and deepgram.com emails pass whatever the allowlist holds.
    assert check_card("Email security@deepgram.com.", [], allowlist).ok


def test_find_urls_still_reports_emails() -> None:
    # The allowlist decision is made in check_card; find_urls stays broad (fail closed).
    assert find_urls("Email security@deepgram.com.") == ["security@deepgram.com"]


# --- percent-lower pricing --------------------------------------------------


@pytest.mark.parametrize(
    "say",
    [
        "Growth plan gives 20% lower rates.",  # previously missed
        "Growth gives a 20% lower rate.",
        "You get 15 percent cheaper pricing on Growth.",
        "Annual plans have 10% lower prices.",
        "That's a 25% lower price.",
        "That's 30% off rates for volume.",
        "Rates are 20% lower on annual plans.",
        "Pricing is about 20 percent lower for Growth.",
        "It's 40% cheaper than the competition.",
        "Batch is twenty percent less expensive.",
        "Growth reduces your costs by 20%.",
        "Growth saves you up to 30%.",
        "Save 15% on your bill with Growth.",
        "Expect 20% lower costs.",
        "You pay 20% less on Growth.",
        "Annual customers pay about fifteen percent less.",
    ],
)
def test_percent_lower_pricing_flagged(say: str) -> None:
    assert any(r.startswith("pricing") for r in check_commitments(say)), say


@pytest.mark.parametrize(
    "say",
    [
        "Nova-3 has 54% lower WER than competitors.",
        "Opus uses about 90% less bandwidth than linear16.",
        "Smart formatting cuts post-processing time by 30%.",
        "Diarization error dropped 20% on the benchmark.",
    ],
)
def test_percent_technical_claims_pass(say: str) -> None:
    assert check_commitments(say) == []


# --- availability and launch dates ------------------------------------------


@pytest.mark.parametrize(
    "say",
    [
        "Nova-3 Medical is GA as of March 2026.",  # previously missed
        "It's generally available as of June 2026.",
        "It's available from June 2027.",
        "Available starting in January.",
        "The model is launching in January.",
        "It's launching in 2027.",
        "Flux goes GA in 2027.",
        "The feature ships on May 4.",
        "It rolls out in early 2027.",
        "It has been available since March 2026.",
        "Available starting Q3.",
        "It's available from Q1 2027.",
        "It ships in H2.",
        "It goes GA in the H1 2027 window.",
        "It was released in May 2099.",
        "It was released in May.",
        "Nova-3 will be released in May 2024.",
        "It is released in May 2024.",
        # Roadmap tails after a past release.
        "Flux was released in May 2026; GA later.",
        "Nova-4 was released in May 2024 and will ship to EU next year.",
        "Flux was released in December 2026.",
        "Flux was released in late 2026.",
    ],
)
def test_availability_dates_flagged(say: str) -> None:
    assert any(r.startswith("roadmap") for r in check_commitments(say)), say


@pytest.mark.parametrize(
    "say",
    [
        "Nova-3 was released in May 2024.",
        "Aura was first released in early 2024.",
        "Flux was released in November 2026.",
    ],
)
def test_dated_past_release_is_accepted_false_positive(say: str) -> None:
    # Accepted fail-closed false positives: a past-release exemption would let roadmap
    # tails through ("Flux was released in May 2026; GA later."), so "in <month>" /
    # "in early <year>" stay flagged.
    assert any(r.startswith("roadmap") for r in check_commitments(say)), say


@pytest.mark.parametrize(
    "say",
    [
        # The availability-date rule only covers present/future forms, so past-tense
        # "launched/released in <year>" isn't flagged.
        "Nova-2 launched in 2024.",
        "Nova-3 was released in 2025.",
        "Streaming is available in 36 languages.",
        "Diarization is available on both streaming and pre-recorded audio.",
    ],
)
def test_plain_availability_and_past_years_pass(say: str) -> None:
    assert check_commitments(say) == []
