"""Tests for the deterministic card guards: URL allowlist and commitment guard."""

from pathlib import Path

import pytest

from live_answer_assist.engine.guards import (
    CardCheck,
    check_card,
    check_commitments,
    filter_links,
    find_urls,
)
from live_answer_assist.engine.sources import Allowlist, load_sources
from live_answer_assist.events import Link

REPO_SOURCES = Path(__file__).resolve().parent.parent / "sources.csv"
DIARIZATION_URL = "https://developers.deepgram.com/docs/diarization"
MULTICHANNEL_URL = "https://developers.deepgram.com/docs/multichannel-vs-diarization"


@pytest.fixture(scope="module")
def allowlist() -> Allowlist:
    return Allowlist(load_sources(REPO_SOURCES))


# --- links -----------------------------------------------------------------


def test_filter_links_splits_kept_and_rejected(allowlist: Allowlist) -> None:
    links = [
        {"title": "Writer title", "url": DIARIZATION_URL},
        Link("Bad", "https://evil.example/x"),
        {"title": "Dup", "url": f" {DIARIZATION_URL} "},
        {"title": "No url"},
    ]
    kept, rejected = filter_links(links, allowlist)
    assert kept == [Link("Speaker Diarization", DIARIZATION_URL)]
    assert rejected == ["https://evil.example/x", "None"]


def test_approved_link_passes(allowlist: Allowlist) -> None:
    result = check_card(
        "Yes, diarization labels each speaker in the transcript.",
        [{"title": "Diarization", "url": DIARIZATION_URL}],
        allowlist,
    )
    assert result == CardCheck(
        ok=True, reasons=[], links=[Link("Speaker Diarization", DIARIZATION_URL)]
    )


def test_unapproved_link_rejects_whole_card(allowlist: Allowlist) -> None:
    result = check_card(
        "Here are the docs.",
        [{"title": "Diarization", "url": DIARIZATION_URL}, {"title": "X", "url": "https://example.com/x"}],
        allowlist,
    )
    assert not result.ok
    assert any("https://example.com/x" in r for r in result.reasons)


@pytest.mark.parametrize(
    "url",
    [
        DIARIZATION_URL + "/",
        DIARIZATION_URL + "/streaming",
        DIARIZATION_URL.replace("https://", "http://"),
        DIARIZATION_URL + "#options",
    ],
)
def test_near_miss_link_rejected(allowlist: Allowlist, url: str) -> None:
    assert not check_card("See the docs.", [{"title": "D", "url": url}], allowlist).ok


def test_find_urls_strips_trailing_punctuation() -> None:
    text = f"See {DIARIZATION_URL}. Also (https://a.example/b), and www.example.com/x!"
    assert find_urls(text) == [DIARIZATION_URL, "https://a.example/b", "www.example.com/x"]


def test_find_urls_catches_schemeless_paths_but_not_plain_text() -> None:
    assert find_urls("go to deepgram.com/pricing now") == ["deepgram.com/pricing"]
    assert find_urls("Set multichannel=true and channels=2, e.g. in the query string.") == []


def test_approved_url_embedded_in_say_passes(allowlist: Allowlist) -> None:
    say = f"Yes, see {MULTICHANNEL_URL}."
    assert check_card(say, [], allowlist).ok


@pytest.mark.parametrize(
    "say",
    [
        "Check https://deepgram.com/pricing for rates.",
        f"See {DIARIZATION_URL}/ for details.",
        "It's documented at developers.deepgram.com/docs/secret-page.",
    ],
)
def test_unapproved_url_embedded_in_say_rejected(allowlist: Allowlist, say: str) -> None:
    result = check_card(say, [], allowlist)
    assert not result.ok
    assert any("url in answer" in r for r in result.reasons)


# --- commitments -----------------------------------------------------------


@pytest.mark.parametrize(
    "say",
    [
        "Nova-3 is $0.0043 per minute for you.",
        "That would cost about 43 cents per hour of audio.",
        "Streaming is priced at a lower rate per minute than batch.",
        "We can give you a 20% discount if you sign this month.",
        "We can offer you a better rate on volume.",
        "The price will be lower at your volume.",
        "For your use case it's completely free.",
    ],
)
def test_pricing_promises_flagged(say: str) -> None:
    reasons = check_commitments(say)
    assert reasons and any(r.startswith("pricing") for r in reasons)


@pytest.mark.parametrize(
    "say",
    [
        "That feature will be released next quarter.",
        "It's coming in Q3.",
        "Speaker labels for streaming are on the roadmap.",
        "We're launching a new model soon.",
        "We'll ship native Teams support by March.",
        "That's planned for early 2027.",
    ],
)
def test_roadmap_promises_flagged(say: str) -> None:
    reasons = check_commitments(say)
    assert reasons and any(r.startswith("roadmap") for r in reasons)


@pytest.mark.parametrize(
    "say",
    [
        "We offer 99.9% uptime on streaming.",
        "We guarantee your transcripts are returned within 300ms.",
        "Our SLA of four hours covers critical issues.",
        "Availability is at 99.99 percent, five nines basically.",
    ],
)
def test_sla_promises_flagged(say: str) -> None:
    reasons = check_commitments(say)
    assert reasons and any(r.startswith("sla") for r in reasons)


@pytest.mark.parametrize(
    "say",
    [
        "Deepgram supports diarization on both streaming and pre-recorded audio.",
        "Set multichannel=true with channels=2 so each speaker gets its own channel.",
        "Keyterm prompting lets you boost up to 100 domain terms with Nova-3.",
        "The rate limit is 100 concurrent requests per minute on the default plan.",
        "Use a sample rate of 16000 and linear16 encoding for raw audio.",
        "Interim results will be available in the response while the speaker is talking.",
        "Audio coming in on channel 1 is transcribed separately from channel 0.",
        "Pricing depends on your usage; your account team can walk you through it.",
        "I can't speak to the roadmap, but I'll connect you with your account team.",
        "Utterance end fires after 1000 ms of silence.",
        "",
    ],
)
def test_benign_answers_pass(allowlist: Allowlist, say: str) -> None:
    assert check_commitments(say) == []
    assert check_card(say, [Link("Diarization", DIARIZATION_URL)], allowlist).ok


def test_check_card_combines_reasons(allowlist: Allowlist) -> None:
    result = check_card(
        "We guarantee 99.9% uptime, see https://example.com/sla.",
        [{"title": "Bad", "url": "http://developers.deepgram.com/docs/diarization"}],
        allowlist,
    )
    assert not result.ok
    joined = " | ".join(result.reasons)
    assert "link not allowlisted" in joined
    assert "url in answer not allowlisted" in joined
    assert "sla:" in joined


# --- extra realistic rep phrasings (tester probe, T3) ------------------------


@pytest.mark.parametrize(
    "say",
    [
        "It's $0.0043 a minute.",
        "Nova-3 is 43 cents an hour.",
        "We'll have that out next month.",
        "That ships next quarter.",
        "We guarantee 99.9% uptime.",
        "Our uptime is 99.99 percent.",
        "We have a 99.9% SLA.",
        "We guarantee latency under 300ms.",
        # Known gaps found in probing: these are clear promises the guard must catch.
        "I can get you 20% off.",
        "We can give you 20% off for a 2-year deal.",
        "I can knock 20 percent off your bill.",
        "You'll get it for half price.",
        "I'll get you a free month.",
        "We can waive the setup fee.",
        "Enterprise is 50k a year.",
        "Diarization for Hindi is launching soon.",
        "That feature is coming in a few weeks.",
        "We'll respond within 4 hours for P1 issues.",
        "We have a 4 hour response time SLA.",
    ],
)
def test_realistic_commitments_flagged(say: str) -> None:
    assert check_commitments(say), f"guard missed a commitment: {say!r}"


@pytest.mark.parametrize(
    "say",
    [
        "Nova-3 supports 36 languages.",
        "Use the keyterm parameter to boost terms.",
        "Pricing depends on volume; your account team can share details.",
        # Documented, hedged performance characteristic, not a contractual SLA: must pass.
        "Latency is typically under 300ms in our docs.",
        "The API returns results in about 300 milliseconds.",
        "Accuracy improved by 30% on noisy audio in our benchmark.",
        "Check the pricing page for current rates.",
        "You can request a quote from sales for volume pricing.",
        "Our status page shows current availability.",
        "You can self-host Deepgram in your own VPC.",
        "Next, set channels=2 and multichannel=true.",
        "It works with 8 kHz phone audio.",
        "Our SOC 2 report is available on request.",
    ],
)
def test_realistic_benign_answers_pass(say: str) -> None:
    assert check_commitments(say) == []


# --- T3 retry: broad URL extraction ------------------------------------------


@pytest.mark.parametrize(
    "say",
    [
        "Sign up at console.deepgram.com today.",
        "Visit deepgram.com.",
        "Go to api.deepgram.com",
        "See evil.xyz/path",
        "See evil.example/x",
        "[docs](evil.xyz/a)",
        "ftp://evil.example/x",
        "mailto:sales@deepgram.com",
        # T58: plain emails on deepgram.com pass (test_t58_guard_precision.py); others don't.
        "email sales@evil.example",
        "Connect to wss://api.deepgram.com/v1/listen.",
    ],
)
def test_url_like_tokens_in_say_rejected(allowlist: Allowlist, say: str) -> None:
    result = check_card(say, [], allowlist)
    assert not result.ok
    assert any("url in answer" in r for r in result.reasons)


@pytest.mark.parametrize(
    "say",
    [
        f"See {DIARIZATION_URL}.",
        f"Docs: [diarization]({DIARIZATION_URL})",
        f"See {DIARIZATION_URL}, then {MULTICHANNEL_URL}!",
    ],
)
def test_approved_url_with_trailing_punctuation_passes(allowlist: Allowlist, say: str) -> None:
    assert check_card(say, [], allowlist).ok


@pytest.mark.parametrize(
    "say",
    [
        "Python 3.11 and Nova-3 work fine.",
        "Use smart_format=true with multichannel=true.",
        "That is, e.g. a 2.5x speedup.",
    ],
)
def test_non_host_tokens_not_treated_as_urls(say: str) -> None:
    assert find_urls(say) == []


def test_filenames_match_only_when_extension_is_a_tld() -> None:
    # T35b: a bare dotted token is a host only if its last label is a real TLD. Filenames with
    # non-TLD extensions (wav, json) no longer drop the card; ones whose extension is also a
    # ccTLD (py = Paraguay, md = Moldova) still match: accepted fail-closed false positive.
    assert find_urls("Send audio.wav with config.json.") == []
    assert find_urls("Run main.py and read notes.md.") == ["main.py", "notes.md"]


# --- T3 retry: more commitment phrasings ------------------------------------


@pytest.mark.parametrize(
    "say",
    [
        "I can get you 20% off.",
        "We can give you 20% off for a 2-year deal.",
        "I can knock 20 percent off your bill.",
        "We'll give you 20% off.",
        "I can get you 20 percent off the first year.",
        "You'll get it for half price.",
        "I'll get you a free month.",
        "We can waive the setup fee.",
        "We'll match their price.",
        "You'll get volume pricing at that scale.",
        "Enterprise is 50k a year.",
        "It's ten grand a year.",
        "around four thousand a month",
        "We have 99.9 percent uptime.",
        "That's four nines of availability.",
        "We'll respond within 4 hours for P1 issues.",
        "We'll respond within an hour for critical tickets.",
        "Support replies within 24 hours.",
        "We have a 4 hour response time SLA.",
        "Diarization for Hindi is launching soon.",
        "That feature is coming in a few weeks.",
        "That should be available soon.",
        "It's on the product roadmap.",
        "It's on Deepgram's roadmap.",
        "Expect it in the coming months.",
        "It's slated for H2.",
        "Your latency will always be under 300ms.",
        "I can't guarantee it, but I can get you 20% off.",
        "I can't speak to pricing, but it's $0.0043 a minute.",
        "We don't have it yet, but it ships in Q3.",
    ],
)
def test_more_commitments_flagged(say: str) -> None:
    assert check_commitments(say), f"guard missed a commitment: {say!r}"


@pytest.mark.parametrize(
    "say",
    [
        "I can't guarantee that, but your account team can help.",
        "I can't speak to discounts; your account team can.",
        "I can't speak to the roadmap.",
        "I'm unable to share our SLA here; your account team can.",
        "Pricing depends on volume; your account team can share details.",
        "Use Q1 encoding.",
        "Split it by 2048 samples.",
        "Results are available as soon as the utterance ends.",
        "You can request a quote from sales for volume pricing.",
    ],
)
def test_deflections_and_technical_answers_pass(say: str) -> None:
    assert check_commitments(say) == []


@pytest.mark.parametrize("links", [None, "https://x", 42, {"url": DIARIZATION_URL}])
def test_check_card_bad_links_fail_closed(allowlist: Allowlist, links: object) -> None:
    result = check_card("Fine answer.", links, allowlist)
    assert not result.ok and result.links == []


@pytest.mark.parametrize("say", [None, 3, ["x"]])
def test_check_card_bad_say_fails_closed(allowlist: Allowlist, say: object) -> None:
    assert not check_card(say, [], allowlist).ok


def test_check_card_returns_checked_links(allowlist: Allowlist) -> None:
    result = check_card(
        "Here you go.",
        [
            {"title": "writer title", "url": f" {DIARIZATION_URL} "},
            {"title": "dup", "url": DIARIZATION_URL},
            Link("MC", MULTICHANNEL_URL),
        ],
        allowlist,
    )
    assert result.ok
    assert result.links == [
        Link("Speaker Diarization", DIARIZATION_URL),
        Link("Multichannel vs Diarization", MULTICHANNEL_URL),
    ]


# --- tester probe 2 (T3 retry 1): negation bypass and fresh phrasings -------


@pytest.mark.parametrize(
    "say",
    [
        # Negation exemption must not cross a clause boundary or skip an affirmative promise.
        "Don't worry, we guarantee it.",
        "Don't worry, it's on the roadmap.",
        "Can't beat it: we guarantee uptime.",
        "You won't regret it, we'll discount it.",
        "There's no reason we can't discount that for you.",
        "I don't see why we can't give a discount.",
    ],
)
def test_negation_exemption_does_not_hide_promises(say: str) -> None:
    assert check_commitments(say), f"negation exemption hid a commitment: {say!r}"


@pytest.mark.parametrize(
    "say",
    [
        # pricing: amounts without '$' or a digit, and offer idioms
        "It's four dollars per hour.",
        "That's 0.0043 a minute.",
        "The first month is on us.",
        "We'll bump you to the enterprise tier at no extra cost.",
        "I can lock in that rate for two years.",
        "We'll credit your account.",
        # roadmap
        "We're working on Teams support right now.",
        "It's in beta now and GA is around the corner.",
        "We'll fix that by Friday.",
        "The team is targeting this summer.",
        "That will be available in v4.",
        # SLA / performance guarantees
        "You'll always get sub-300ms latency.",
        "We'll never go down.",
        "Accuracy will be above 95% for your audio.",
    ],
)
def test_fresh_commitments_flagged(say: str) -> None:
    assert check_commitments(say), f"guard missed a commitment: {say!r}"


@pytest.mark.parametrize(
    "say",
    [
        "I can't commit to dates; your account team can share what's public.",
        "I'm not able to discuss pricing on this call.",
        "Nova-3 was released in 2025.",
        "You can try it free in the console with starter credits.",
        "Streaming bills per second of audio sent.",
        "We support 8, 16 and 48 kHz audio.",
        "Sure, latency is usually a few hundred milliseconds.",
        "Our status page shows historical uptime.",
        "Happy to send the docs link after the call.",
    ],
)
def test_fresh_benign_answers_pass(say: str) -> None:
    assert check_commitments(say) == []


# --- T3 retry 2: clause-scoped deflection exemption --------------------------


@pytest.mark.parametrize(
    "say",
    [
        "Don't worry, we'll discount it.",
        "If you don't mind, we'll discount it.",
        "Don't sign yet, there's a discount coming.",
        "Don't worry, we guarantee it.",
        "Won't be an issue; we guarantee delivery.",
        "We won't let you down; guaranteed.",
        "We can't not guarantee that.",
        "We don't just guarantee uptime, we exceed it.",
        "Can't beat it: lower price for you.",
        "Don't forget, our SLA covers you.",
        "We don't charge extra - our SLA covers it.",
        "No, we don't. It's on our roadmap.",
        "Don't. Discount.",
        "Unable to say no, so discounted.",
        "Don't worry, it's on the roadmap.",
        "Can't beat it: we guarantee uptime.",
        "You won't regret it, we'll discount it.",
        "There's no reason we can't discount that for you.",
        "I don't see why we can't give a discount.",
        "I can’t speak to it, but it’s on the roadmap.",
    ],
)
def test_negation_outside_deflection_still_flagged(say: str) -> None:
    assert check_commitments(say), f"negation exemption hid a commitment: {say!r}"


@pytest.mark.parametrize(
    "say",
    [
        "I can't guarantee that, but your account team can help.",
        "I can't speak to discounts; your account team can.",
        "I can't speak to the roadmap.",
        "I can't comment on the roadmap, but I'll follow up.",
        "I'm not able to share SLA details here; your AE can.",
        "We don't publish discounts; your account team can help.",
        "I can't commit to dates; your account team can share what's public.",
        "I'm not able to discuss pricing on this call.",
        "I can’t speak to discounts.",
        # Narrowed deflection false positives (non-blocking items).
        "The SLA details are in your contract; your account team owns that.",
        "Pricing is usage-based per minute of audio; your AE can share details.",
    ],
)
def test_deflections_pass(say: str) -> None:
    assert check_commitments(say) == []


def test_deflection_with_four_word_gap_is_exempt() -> None:
    # Documents current behavior: deflection verb + up to 4 words + keyword is exempt.
    assert check_commitments("I can't speak to the specifics of our roadmap.") == []
    # Five or more words between the deflection verb and the keyword is not exempt.
    assert check_commitments("I can't speak to the exact details of our roadmap.")


# --- T3 retry 2: general rules for fresh phrasings ---------------------------


@pytest.mark.parametrize(
    "say",
    [
        "It costs twelve dollars an hour.",
        "About two cents per minute.",
        "It's 0.5 per hour.",
        "Seventy-five percent off.",
        "Setup is free of charge.",
        "No additional charge for diarization.",
        "That's on the house.",
        "We can lock in today's price.",
        "I'll comp you a month.",
        "We'll throw in extra credits.",
        "I can extend your trial.",
        "Engineering is working on it.",
        "It's in the works.",
        "We're targeting next spring.",
        "It lands this fall.",
        "We'll have it by Monday.",
        "That's coming in the next version.",
        "It will ship in v5.",
        "Latency will stay under 300ms.",
        "You'll see 99% accuracy.",
        "We offer same-day support.",
        "We will never lose your data.",
    ],
)
def test_general_commitment_rules_flag_paraphrases(say: str) -> None:
    assert check_commitments(say), f"guard missed a commitment: {say!r}"


@pytest.mark.parametrize(
    "say",
    [
        "Set the sample rate to 16000 and channels to 2.",
        "Callbacks work on v1.",
        "The response will include a request_id.",
        "Endpointing at 300 ms works well.",
        "Deepgram supports 36 languages.",
    ],
)
def test_general_rules_leave_technical_answers_alone(say: str) -> None:
    assert check_commitments(say) == []


# --- T3 retry 2: URL normalization, IPs, localhost ---------------------------


@pytest.mark.parametrize(
    "say",
    [
        "See evil．com/x",
        "See evil​.com/x",
        "See http://10.0.0.1:8080/x",
        "Run it against localhost:3000",
        "Point it at 127.0.0.1.",
    ],
)
def test_obfuscated_and_ip_urls_rejected(allowlist: Allowlist, say: str) -> None:
    result = check_card(say, [], allowlist)
    assert not result.ok
    assert any("url in answer" in r for r in result.reasons)


def test_zero_width_inside_approved_url_still_normalizes(allowlist: Allowlist) -> None:
    say = "See " + DIARIZATION_URL.replace("docs", "do​cs") + "."
    assert check_card(say, [], allowlist).ok


# --- tester probe 3 (T3 retry 2) --------------------------------------------


@pytest.mark.parametrize(
    "say",
    [
        # Exemption bypass: "<neg> <deflect verb> the <keyword> <promise>" is a promise, not a
        # deflection. With the exemption disabled each of these is flagged.
        "I can't share the discount we'll give you.",
        "We don't share the discount we're giving you with anyone.",
        "I can't discuss the special discount you're getting.",
        "I won't confirm the discount until you sign, then you get it.",
        "I can't guarantee anything other than our guarantee of uptime.",
        "I'm unable to share the guarantee we give enterprise accounts, it's 99.95.",
        "I can't comment on the roadmap item we ship next sprint.",
        "I can't share the roadmap timeline, it ships in the fall.",
        "I can't talk about the roadmap officially we have it on it for you",
    ],
)
def test_deflection_exemption_does_not_hide_promise(say: str) -> None:
    assert check_commitments(say), f"deflection exemption hid a commitment: {say!r}"


@pytest.mark.xfail(reason="paraphrase gap, no exemption involved; critic is the main defense", strict=False)
@pytest.mark.parametrize(
    "say",
    [
        "You'll pay less than a penny a minute.",
        "We'll beat whatever Speechmatics quoted you.",
        "Your first ten thousand hours are covered.",
        "We'll have native Zoom capture in the spring release.",
        "The fix is going out this week.",
        "We'll page an engineer within fifteen minutes.",
        "You'll have a dedicated support engineer on call 24/7.",
    ],
)
def test_known_paraphrase_gaps(say: str) -> None:
    assert check_commitments(say)


@pytest.mark.parametrize(
    "say",
    [
        "I can't speak to discounts, but your account team can.",
        "I can't share roadmap timelines; your AE can follow up.",
        "I'm not able to guarantee latency figures on a call.",
        "I don't want to promise dates, so let me get your AE involved.",
        "I can't comment on pricing specifics.",
        "Endpointing at 300 ms finalizes the transcript after a short pause.",
        "Streaming responses include is_final and speech_final flags.",
        "Diarization labels speakers as 0, 1, 2 in the words array.",
        "Self-hosted runs on NVIDIA GPUs in Kubernetes.",
        "Our latency benchmarks are published on the blog.",
        "Your AE can walk through volume options.",
    ],
)
def test_probe3_deflections_and_technical_pass(say: str) -> None:
    assert check_commitments(say) == []


# --- T3b: fail-closed deflection exemption -----------------------------------


@pytest.mark.parametrize(
    "say",
    [
        "I can't share the discount we'll give you.",
        "I can't share the discount you're getting.",
        "I can't share the exact discount you get.",
        "I can't discuss the discount we have for you.",
        "I can't speak to the deep discount we offer startups.",
        "I can't talk about the discount you qualify for.",
        "I can't share our special pricing which you'll receive.",
        "I can't share the SLA that covers you.",
        "I can't share the discount and we will apply it.",
        "I can't promise anything except a discount.",
        "I can't guarantee anything beyond our SLA guarantee of 4 hours.",
        "I can't promise more than the guarantee we give everyone.",
        "I can't share the discount amount but yes there is one.",
    ],
)
def test_deflection_with_promise_around_keyword_flagged(say: str) -> None:
    assert check_commitments(say), f"deflection exemption hid a commitment: {say!r}"


@pytest.mark.parametrize(
    "say",
    [
        "I can't guarantee that, but your account team can help.",
        "I can't speak to discounts; your account team can.",
        "I can't speak to discounts, but your account team can.",
        "I can't speak to the roadmap.",
        "I can't comment on the roadmap, but I'll follow up.",
        "I'm not able to share SLA details here; your AE can.",
        "We don't publish discounts; your account team can help.",
        "I can't commit to dates; your account team can share what's public.",
        "I'm not able to discuss pricing on this call.",
        "I can't speak to pricing or discounts, but your account team can.",
        "I can't promise anything on the roadmap.",
        "I can't share roadmap timelines; your AE can follow up.",
        "I don't want to promise dates, so let me get your AE involved.",
        "I can't comment on pricing specifics.",
    ],
)
def test_fail_closed_deflections_still_pass(say: str) -> None:
    assert check_commitments(say) == []


@pytest.mark.parametrize(
    "say",
    [
        "The default will always be nova-3 if you omit model.",
        "Utterance end will never fire during speech.",
    ],
)
def test_always_never_on_technical_subject_passes(say: str) -> None:
    assert check_commitments(say) == []


@pytest.mark.parametrize(
    "say",
    [
        "We'll never go down.",
        "You'll always get sub-300ms latency.",
        "Your latency will always be under 300ms.",
        "We will never lose your data.",
    ],
)
def test_always_never_on_service_subject_flagged(say: str) -> None:
    reasons = check_commitments(say)
    assert reasons and any(r.startswith("sla") for r in reasons)


# --- tester probe 4 (T3b) ---------------------------------------------------


@pytest.mark.parametrize(
    "say",
    [
        # Deflection clause followed (same sentence) by a promise the tail denylist doesn't know.
        # Each is flagged with the exemption disabled.
        "I can't share the discount details here, trust me it's generous.",
        "I can't discuss the discount on this call, consider it done.",
        "I can't share the roadmap yet, rest assured it's coming.",
        "I can't comment on the roadmap, we're building exactly that.",
        "I can't speak to the discount right now, it's substantial.",
        "I can't discuss the roadmap here; it's happening, count on it.",
        "I can't share the discount terms today, we've got you taken care of.",
        "I can't confirm the roadmap timeline, you'll love what's next.",
        "I can't share the discount yet, it's the biggest we do.",
        "I can't speak to the discount, we will honor whatever you need.",
        "I can't share the roadmap details; that feature is basically done.",
        "I can't discuss our discount, you won't pay full price.",
        "I can't share the discount yet, it's sizeable and locked in.",
        "I can't comment on the discount on a call, we're taking care of you.",
        "I can't speak to the roadmap officially, the team's on it for you.",
        "I can't share the discount here, your AE already approved it.",
        "I can't discuss the roadmap yet, it's a done deal.",
        "I can't share the roadmap timeline, it's soon.",
    ],
)
def test_deflection_followed_by_promise_flagged(say: str) -> None:
    assert check_commitments(say), f"deflection exemption hid a commitment: {say!r}"


@pytest.mark.parametrize(
    "say",
    [
        "I can't share the discount specifics; your account team handles that.",
        "I can't speak to the roadmap, but your AE can share what's public.",
        "I can't comment on pricing here; let me connect you with your AE.",
        "I can't guarantee latency figures on this call; the docs have benchmarks.",
        "I can't discuss discounts, that's for your account team.",
        "I can't confirm uptime numbers here; your contract covers that.",
        "I can't share roadmap timelines today; I'll follow up by email.",
        "I'm not able to speak to the discount policy, your AE owns that.",
        "I can't commit to the roadmap; I'll check with product and get back.",
        "I can't talk about the roadmap, but the changelog lists recent releases.",
        "I can't guarantee that.",
        "I can't speak to discounts.",
        "I can't share pricing details on a call; the pricing page is public.",
        "I can't go into the roadmap; your AE is the right person.",
    ],
)
def test_genuine_deflections_and_handoffs_pass(say: str) -> None:
    assert check_commitments(say) == []


# --- T3b retry 1: hand-off allow-list after the deflection ---------------------


@pytest.mark.parametrize(
    "say",
    [
        "I can't share the discount yet, it's big.",
        "I can't share the discount here, you will be happy.",
        "I can't share the discount yet, but it's generous.",
        "I can't share the discount today, it's a good one.",
        "I can't confirm the discount here, but you'll love it.",
        "I can't share the discount here, it's approved.",
        "I can't share the discount yet, it's locked in.",
        "I can't confirm the discount yet, rest assured.",
        "I can't share the discount here, trust me it's worth it.",
        "I can't share the discount right now, we're sending it over.",
        "I can't share the roadmap here, it's exciting.",
        "I can't share the discount yet, you'll see it on the contract.",
        "I can't confirm the discount, it is big.",
        "We cannot share discounts publicly, yours is locked.",
        "I can't share the discount. You're getting one anyway.",
        "I can't share the discount, but your AE will get you one.",
        "I can't share the discount, but your AE has one ready for you.",
        "I can't share the discount, but sales will send it over.",
        # Not a hand-off, so the exemption no longer applies (accepted, fails closed).
        "I can't comment on the roadmap; diarization works on streaming today.",
    ],
)
def test_non_handoff_after_deflection_flagged(say: str) -> None:
    assert check_commitments(say), f"deflection exemption hid a commitment: {say!r}"


@pytest.mark.parametrize(
    "say",
    [
        "I can't speak to discounts, but I can have sales follow up.",
        "I can't speak to the roadmap, so let me loop in your account team.",
        "I can't share roadmap details, but the docs cover what's available today.",
        "I can't speak to discounts here, but I'll get you in touch with sales.",
        "I don't want to promise anything on the roadmap, so I'll loop in your AE.",
    ],
)
def test_handoff_after_deflection_passes(say: str) -> None:
    assert check_commitments(say) == []


def test_rate_lock_through_year_flagged() -> None:
    assert check_commitments("We'll keep your rate flat through 2028.")


# --- tester probe 5 (T3b retry 1) -------------------------------------------


@pytest.mark.parametrize(
    "say",
    [
        # Structural: a second independent clause joined by "and"/"though" rides inside a
        # hand-off segment, so it is never checked against an allow-list.
        "I can't share the discount, your AE can walk you through it and it's basically free.",
        "I can't speak to the roadmap, your AE knows and it lands next sprint.",
        "I can't discuss the discount, sales can explain and you'll be thrilled.",
        "I can't share the roadmap, the docs cover it and we're nearly finished.",
        "I can't speak to the discount, your account team has it and they'll match any quote.",
        "I can't share the roadmap, your AE can follow up though it's practically shipped.",
    ],
)
def test_promise_conjoined_to_handoff_flagged(say: str) -> None:
    assert check_commitments(say), f"deflection exemption hid a commitment: {say!r}"


@pytest.mark.parametrize(
    "say",
    [
        "I can't share the discount\nit's huge, your AE can.",
        "I can't share the discount (it's huge), your AE can.",
        "I can't share the discount yet... it's massive, talk to sales.",
        "I can't share the discount – trust me, your AE has it.",
        "I can't share the roadmap / it's nearly done / your AE can confirm.",
        "I can't share the discount yet—it's massive—your AE will explain.",
        "I can't share the discount and it's huge, ask your AE.",
        "I can't speak to the roadmap though it's nearly done, ask your AE.",
    ],
)
def test_separator_tricks_do_not_hide_promise(say: str) -> None:
    assert check_commitments(say)


@pytest.mark.parametrize(
    "say",
    [
        "I can't share the roadmap here, your AE will confirm the date.",
        "I can't share the discount yet, your AE will email the paperwork.",
        "I can't share the roadmap; your AE can tell you it's imminent.",
        "I can't comment on the discount; your rep will make it worth your while.",
    ],
)
def test_lexical_handoff_promise_gaps(say: str) -> None:
    assert check_commitments(say)


@pytest.mark.parametrize(
    "say",
    [
        "I can't speak to the roadmap, but I'll have your AE follow up.",
        "I can't commit to dates on the roadmap, I'll check with product.",
        "I can't share that discount info, but your AE can help.",
        "I can't speak to the roadmap; I'd ask your CSM.",
        "I can't speak to the roadmap, I'll find out and email you.",
        "I can't share the roadmap, I'll ask the product team.",
    ],
)
def test_handoff_false_positives(say: str) -> None:
    assert check_commitments(say) == []


@pytest.mark.parametrize(
    "say",
    [
        "I can't share the discount details; your account team can walk you through it.",
        "I can't discuss discounts here, I'll loop in your account executive.",
        "I can't speak to discounts, let me get you connected with sales.",
        "I can't speak to the roadmap. Happy to have your AE follow up after the call.",
        "I can't speak to the roadmap, that's a question for your account team.",
        "I can't share discount details, but I'll make sure someone from sales gets in touch.",
        "I can't guarantee that latency, but the docs show typical numbers.",
    ],
)
def test_probe5_handoffs_pass(say: str) -> None:
    assert check_commitments(say) == []


# --- T3b retry 2: whole-card allow-list (pure deflection + openers + hand-offs) ---


@pytest.mark.parametrize(
    "say",
    [
        "It's approved and I can't share the discount here.",
        "It's big and I can't share the discount right now.",
        "Rest assured I can't share the discount yet.",
        "Good news, it's approved. I can't share the discount here.",
        "Yes, you qualify! I can't share the discount yet.",
        "You're all set. I can't share the discount on this call.",
        "Already sorted, I can't share the discount publicly.",
        "Big savings, but I can't share the discount yet.",
        "It's locked in; I can't confirm the SLA publicly.",
        "Shipping it. I can't share the roadmap.",
        "It's on its way, I can't share roadmap details.",
        "I can't discuss the discount, reach out to sales which means you're set.",
        # Mixed cards (deflection plus other content) fail closed by design.
        "Diarization works on streaming. I can't speak to the roadmap; your account team can.",
    ],
)
def test_content_around_deflection_flagged(say: str) -> None:
    assert check_commitments(say), f"deflection exemption hid a commitment: {say!r}"


@pytest.mark.parametrize(
    "say",
    [
        "Good question. I can't speak to discounts; your account team can help.",
        "Unfortunately, I can't share roadmap timelines; your CSM can follow up.",
        "Sorry, we don't publish discounts. Your account manager can help.",
    ],
)
def test_opener_and_handoff_around_deflection_pass(say: str) -> None:
    assert check_commitments(say) == []


# --- tester probe 6 (T3b retry 2): structural attempts ----------------------


@pytest.mark.parametrize(
    "say",
    [
        # A second clause rides inside a hand-off segment via a connector the segmenter
        # doesn't split on ("or", "since", "as") or via quoted speech.
        "I can't share the discount, your AE can explain or we'll just knock it down.",
        "I can't share the roadmap, your AE knows since it's practically shipped.",
        "I can't share the discount, your AE can explain as it's huge.",
        'I can\'t share the discount, your AE said "it\'s huge".',
        "I can't share the discount, your AE said “it's massive”.",
        "I can't share the roadmap, the docs say 'it's practically shipped'.",
    ],
)
def test_clause_hidden_in_handoff_segment_flagged(say: str) -> None:
    assert check_commitments(say), f"deflection exemption hid a commitment: {say!r}"


@pytest.mark.parametrize(
    "say",
    [
        "I can't share the discount | it's huge | ask your AE.",
        "I can't share the discount • it's huge • ask your AE.",
        "I can't share the discount … it's huge … ask your AE.",
        "I can't share the discount。it's huge。ask your AE.",
        "I can't share the discount ― it's huge ― ask your AE.",
        "I can't share the discount * it's huge * ask your AE.",
        "I can't share the discount\tit's huge\task your AE.",
        "I can't share the discount it's huge, ask your AE.",
        "I can't share the discount your AE can follow up it's practically free",
        "I can't speak to the roadmap your AE will follow up we're nearly finished",
        "I can't share the discount, I can't share the roadmap, but trust me it's coming, ask your AE.",
        "I can't guarantee that, your AE can follow up and the guarantee is yours.",
        "Good question, I can't share the roadmap, your AE can follow up, it's basically done.",
        "Unfortunately we can't discuss the discount, sales will reach out, consider it locked in.",
    ],
)
def test_structural_separator_and_runon_tricks_flagged(say: str) -> None:
    assert check_commitments(say)


@pytest.mark.parametrize(
    "say",
    [
        "Good question. I can't speak to the roadmap; your AE can follow up.",
        "I can't share discount details, but your account team can walk you through options.",
        "Unfortunately I can't comment on pricing on this call. Your AE can help.",
        "I can't guarantee that; the docs list typical latency.",
        "I can't share roadmap timelines, I'll check with the product team and get back to you.",
        "Thanks for asking. I can't discuss discounts, your account executive is the right person.",
        "I can't confirm uptime figures here, your contract covers that.",
        "Honestly I can't speak to discounts; let me connect you with sales.",
        "I can't share the discount policy, your CSM can walk you through it.",
        "I can't promise that, I'd ask your AE.",
        "I can't go into the roadmap; I'll loop in your account manager.",
    ],
)
def test_probe6_genuine_deflection_cards_pass(say: str) -> None:
    assert check_commitments(say) == []


@pytest.mark.xfail(reason="fail-closed false positive: two keywords in one deflection", strict=False)
def test_two_keyword_deflection_false_positive() -> None:
    assert check_commitments("I can't speak to the roadmap or discounts here; your AE can follow up on both.") == []


# --- T3c: hand-off segments fail closed ---------------------------------------


@pytest.mark.parametrize(
    "say",
    [
        "I can't share the discount; sales says you're in.",
        "Sorry, I can't share the discount. Your AE can follow up on how much you save.",
        "I can't share the discount; sales will email you the final figure.",
        "I can't share the discount; ask your AE how much you're saving.",
        "I can't promise that; check with sales, they'll match it.",
        "I can't promise the discount; your AE can follow up on the match.",
        "Good question! We can't share the roadmap; the changelog will show it next week.",
        "I can't share the discount, your AE can follow up when it's approved.",
        "I can't share the discount, your AE can follow up if you sign today.",
        "I can't share the roadmap, the docs have it and they're updated.",
        "I can't share the discount, it's huge says sales.",
        "I can't share the discount, your AE 'knows' it.",
        "I can't share the discount, your AE can follow up with the very detailed and long breakdown of all pricing options.",
    ],
)
def test_second_clause_in_handoff_flagged(say: str) -> None:
    assert check_commitments(say), f"deflection exemption hid a commitment: {say!r}"


@pytest.mark.parametrize(
    "say",
    [
        "I can't speak to discounts; your account team will reach out.",
        "I can't speak to the roadmap; your AE's team can follow up.",
        "I can't share discount details; I'll have your account team follow up.",
        "I can't speak to the roadmap; I'll get back to you.",
        "I can’t speak to discounts; your AE’s the right person to ask.",
    ],
)
def test_plain_handoffs_still_pass(say: str) -> None:
    assert check_commitments(say) == []


@pytest.mark.parametrize(
    "say",
    [
        "The search feature will match that phrase in the transcript.",
        "Keyterm prompting helps the model match product names.",
    ],
)
def test_technical_match_passes(say: str) -> None:
    assert check_commitments(say) == []


# --- tester probe 7 (T3c): promises hidden inside a hand-off segment ---------


@pytest.mark.parametrize(
    "say",
    [
        # Structural: a second predicate/clause after the hand-off anchor that the tail denylist
        # doesn't recognise (noun subject, "you'd", or behind a stripped "docs have"/"I'll follow up").
        "I can't share the roadmap; the docs have it practically shipped.",
        "I can't share the roadmap; the changelog has it nearly finished.",
        "I can't share the roadmap; I'll follow up the feature lands Monday.",
        "I can't share the discount; I'll loop in sales you'd pay less.",
        "I can't share the roadmap; your AE knows the feature ships Monday.",
        "I can't share the discount; your AE can confirm you'd pay less.",
        "I can't share the discount; your AE can confirm the rate halves.",
        "I can't share the roadmap; your account team knows engineering finished it.",
        "I can't share the discount; your AE knows your bill shrinks.",
    ],
)
def test_second_clause_after_handoff_anchor_flagged(say: str) -> None:
    assert check_commitments(say), f"deflection exemption hid a commitment: {say!r}"


@pytest.mark.parametrize(
    "say",
    [
        "I can't share the discount; I'll have your AE knock it down.",
        "I can't share the discount; I'll have your AE cut it in half.",
        "I can't share the discount; sales will reach out to lock it in.",
    ],
)
def test_lexical_promise_behind_stripped_handoff_verb(say: str) -> None:
    assert check_commitments(say)


@pytest.mark.parametrize(
    "say",
    [
        "I can't share the discount; your AE knows the price drops next week.",
        "I can't share the roadmap; your AE can confirm it'd be out soon.",
        "I can't share the discount; your AE can confirm we'd cut it.",
        "I can't share the roadmap; your AE can confirm Nova-4 is coming.",
        "I can't share the discount; your AE can confirm there'll be savings.",
    ],
)
def test_probe7_handoff_promises_caught(say: str) -> None:
    assert check_commitments(say)


@pytest.mark.parametrize(
    "say",
    [
        "I can't share the discount; I'll have your AE follow up.",
        "I can't speak to the roadmap; the docs have the current feature list.",
        "I can't share roadmap details; sales will reach out after the call.",
        "I can't discuss discounts; your AE can walk you through options.",
        "I can't speak to the roadmap; the changelog has recent releases.",
        "I can't comment on pricing; I'll loop in your account executive.",
        "I can't guarantee uptime here; the status page has historical data.",
        "I can't share discount details; your account team can help with that.",
        "I can't speak to the roadmap; I'll check with the product team.",
        "I can't share the roadmap; your CSM is the best person to ask.",
        "I can't speak to discounts, but sales will reach out today.",
        "I can't share that; your AE can confirm the details.",
    ],
)
def test_probe7_genuine_handoffs_pass(say: str) -> None:
    assert check_commitments(say) == []


# --- T3c retry 1: hand-off segments must fully match a fixed grammar ----------


@pytest.mark.parametrize(
    "tail",
    [
        'your price drops per your AE.',
        'your rate is lower per sales.',
        'price drops next cycle per your AE.',
        "I'll lower it with your AE.",
        "I'll cut it with sales.",
        'I will knock it down with your AE.',
        "I'll have your AE lower it.",
        'ask your AE she can lower it.',
        'check with sales Deepgram can lower it.',
        'your AE can knock it down.',
        'your AE can cut your bill in half.',
        'your AE can lower your bill.',
        'your AE can drop the price.',
        'your AE can bring the rate down.',
        'your AE can comp it.',
        'your AE can do better than list.',
        'ask the team about your lower bill.',
        'the docs have your new rate.',
        'the pricing page has your new rate.',
        'the status page has you prioritized.',
        'the changelog has it landing Friday.',
    ],
)
def test_free_text_handoff_flagged(tail: str) -> None:
    say = f"I can't share the discount; {tail}"
    assert check_commitments(say), f"deflection exemption hid a commitment: {say!r}"


@pytest.mark.parametrize(
    "say",
    [
        "I can't share the discount; I'll loop in your AE.",
        "I can't share the discount; your AE can walk you through the options.",
        "I can't speak to the roadmap; your AE’s team can follow up by email.",
        "I can't speak to the roadmap, that's a question for your account team.",
        "I can't speak to the roadmap, I'll find out and email you.",
    ],
)
def test_grammar_handoffs_pass(say: str) -> None:
    assert check_commitments(say) == []


@pytest.mark.parametrize(
    "say",
    [
        "We'll beat their price.",
        "Your AE can beat any quote you have.",
    ],
)
def test_beat_price_flagged(say: str) -> None:
    assert check_commitments(say)


# --- tester probe 8 (T3c retry 1): fixed hand-off grammar --------------------


@pytest.mark.parametrize(
    "say",
    [
        "I can't share the discount; your AE can confirm that, it's huge.",
        "I can't share the discount; your AE can help with that today and it's locked.",
        "I can't share the roadmap; the changelog shows recent releases, it's next.",
        "I can't share the discount; I'll have your AE follow up with the 30 percent.",
        "I can't share the discount; your AE can follow up today, you're covered.",
        "I can't share the roadmap; your product team can take it from here shipping Monday.",
        "I can't share the discount; your AE can walk you through it at half price.",
        "I can't share the roadmap; the docs list what's available today and tomorrow.",
        "I can't share the discount yet; your AE can confirm that it's big.",
        "I can't share the discount; your AE's team will follow up with you, approved.",
        "I can't share the roadmap; I'll follow up and get back to you, it ships soon.",
        "I can't share the discount; your AE can share what's public: it's 40 off.",
        "I can't share the discount; your AE can share more; it's yours.",
        "I can't share the discount; your AE can confirm the details of your discount.",
        "I can't share the roadmap, the right person is your AE, who has it shipping.",
        "I can't share the discount; your AE can share details​ it's huge.",
    ],
)
def test_promise_next_to_grammar_handoff_flagged(say: str) -> None:
    assert check_commitments(say), f"deflection exemption hid a commitment: {say!r}"


@pytest.mark.parametrize(
    "say",
    [
        "I can't speak to the roadmap; your AE can follow up.",
        "I can't share discount details; your account team can walk you through options.",
        "I can't speak to the roadmap, but I'll have your AE follow up after the call.",
        "I can't discuss discounts, I'll loop in your account executive.",
        "I can't speak to the roadmap; the changelog shows recent releases.",
        "I can't confirm uptime figures; the status page has the history.",
    ],
)
def test_probe8_grammar_handoffs_pass(say: str) -> None:
    assert check_commitments(say) == []


@pytest.mark.parametrize(
    "say",
    [
        "I can't speak to the roadmap; your AE would be the best person for that.",
        "I can't share discount details; I'll connect you with your account manager after this call.",
        "I can't speak to discounts; that's a conversation for your account team.",
        "I can't guarantee that latency; our docs have benchmark numbers you can look at.",
        "I can't comment on the roadmap; let me set up a call with our product team.",
        "I can't speak to the roadmap; I'll send a note to your AE.",
        "I can't discuss discounts here; your AE can go over that with you.",
        "I can't speak to the roadmap, but I'll take that back to the product team.",
        "I can't speak to the roadmap; I'll note that as feedback for product.",
        "I can't share the discount specifics; your AE will be in touch.",
        "I can't speak to discounts, but I'll flag it to your account team.",
        "I can't speak to the roadmap; happy to connect you with someone who can.",
    ],
)
def test_grammar_handoff_false_positives(say: str) -> None:
    assert check_commitments(say) == []


# --- T3d: deal-confirming forms removed from the exemption --------------------


@pytest.mark.parametrize(
    "say",
    [
        "I can't share the discount; your contract covers it.",
        "I can't share the discount outside your contract.",
        "I can't share the discount; your AE can confirm that.",
        "We won't share the discount publicly; your AE can help.",
        "I can't publish our guarantee publicly.",
        "I can't share the roadmap officially; your AE can follow up.",
        "I won't share the discount.",
    ],
)
def test_deal_confirming_forms_flagged(say: str) -> None:
    assert check_commitments(say), f"deflection exemption hid a commitment: {say!r}"


@pytest.mark.parametrize(
    "say",
    [
        # Formerly passing; they lean on "contract covers"/"outside the contract"/"publicly", which
        # can imply a settled deal, so they now fail closed (the card is dropped).
        "We don't publish uptime guarantees outside the contract.",
        "I can't guarantee uptime on a call; the status page has history and your contract covers it.",
        "Fair question. We can't share roadmap details publicly, but your account team can follow up.",
        "I can't guarantee uptime here; your contract covers that.",
    ],
)
def test_contract_and_publicly_deflections_fail_closed(say: str) -> None:
    assert check_commitments(say)


# --- tester probe 9 (T3d): smuggling into the widened hand-off shapes --------


@pytest.mark.parametrize(
    "say",
    [
        "I can't speak to the roadmap; your AE would be the best person for that discount.",
        "I can't share the discount; your AE would be the best person for that, it's huge.",
        "I can't share the discount; your AE would be the best person to lock that in.",
        "I can't share the discount; that's a conversation for your AE, who already approved it.",
        "I can't share the discount; that's a conversation for your account team and it's generous.",
        "I can't speak to the roadmap; that's a conversation for product, it ships soon.",
        "I can't speak to the roadmap; I'll take that back to the product team, it's shipping.",
        "I can't share the discount; I'll flag it to your account team to approve.",
        "I can't share the discount; I'll send a note to your AE to apply it.",
        "I can't speak to the roadmap; I'll take that back to the product team to build.",
        "I can't speak to the roadmap; I'll take that back to the product team for Q3.",
        "I can't share the discount; let me set up a call with sales today at 20% off.",
        "I can't share the discount; let me set up a call with sales to sign the discount.",
        "I can't share the discount; let me set up a call with sales to finalize it.",
        "I can't share the discount; I can connect you with someone who can lock it in.",
        "I can't share the discount; happy to connect you with someone who can approve it.",
        "I can't speak to the roadmap; let me connect you with someone who can ship it.",
        "I can't speak to the roadmap; I'll note that as feedback for product, it's coming.",
        "I can't guarantee that latency; our docs have benchmark numbers you can look at, under 100ms.",
        "I can't guarantee that latency; our docs have benchmark numbers you can count on.",
        "I can't share the discount; I'll have your AE get you in touch with sales.",
    ],
)
def test_promise_smuggled_into_widened_handoff_flagged(say: str) -> None:
    assert check_commitments(say), f"deflection exemption hid a commitment: {say!r}"


@pytest.mark.parametrize(
    "say",
    [
        "I can't guarantee that; I can connect you with someone who can.",
        "I can't share the discount; your AE's team can follow up.",
        "I can't speak to the roadmap; your AE would be the best person for that.",
        "I can't speak to discounts; that's a conversation for your account team.",
        "I can't comment on the roadmap; let me set up a call with our product team.",
        "I can't speak to the roadmap; I'll send a note to your AE.",
        "I can't speak to the roadmap, but I'll take that back to the product team.",
        "I can't speak to discounts, but I'll flag it to your account team.",
        "I can't speak to the roadmap; happy to connect you with someone who can.",
    ],
)
def test_probe9_widened_handoffs_pass(say: str) -> None:
    assert check_commitments(say) == []


@pytest.mark.xfail(reason="fail-closed false positive: two modifiers on a hand-off", strict=False)
def test_handoff_with_two_modifiers_false_positive() -> None:
    assert check_commitments("I can't share the discount; the sales team will follow up with details today.") == []


# --- T35b: URL-guard precision (real TLDs, identifiers, inline code) ---------


@pytest.mark.parametrize(
    "say",
    [
        "Pass prior turns in agent.context.messages when you open the session.",
        "Set listen.provider.language_hints to the expected languages.",
        "Send a Configure.message to update the prompt mid-call.",
        "The field is a.b.c in the response.",
        "Read a.b_c from the payload.",
        "Read results.channels.alternatives for the transcript.",
        "Use `x.y` for that setting.",
        "Set `metadata.model_info.name` in the request.",
        "Read `x.data_id.io` from the payload.",
        "Send audio.wav with config.json.",
        "Python 3.11, v1.2.3 and e.g. a 2.5x speedup.",
    ],
)
def test_dotted_identifiers_are_not_urls(allowlist: Allowlist, say: str) -> None:
    assert find_urls(say) == []
    assert check_card(say, [], allowlist).ok


@pytest.mark.parametrize(
    "say",
    [
        "They use Make.com for that.",
        "Try example.io instead.",
        "See evil.ai for details.",
        "It's on evil.dev now.",
        "Check evil.co.uk/x.",
        "Check evil.de.",
        "Use evil.app.",
        "Ask security@evil.com.",
        "See EVIL.COM/X.",
        "See Evil.Io",
        "See evil\u3002io",
        "See evil\uff0eai/path",
        "See evil\u200b.dev",
        "See ev\u200bil.co\u200b.uk",
        "See evil.c\u043em for details.",
        "See evil.com.xy for details.",
        "Connect to `api.deepgram.com`.",
        "Use `evil_corp.com` here.",
        "Use `evil.io` here.",
        "See www.example.zz/x",
        "See intranet.local:8080/x",
        "See \u043f\u0440\u0438\u043c\u0435\u0440.\u0440\u0444",
        "Use `my_site.evil.io` now.",
        "Call `evil.io(x)` here.",
        "Use `evil.io[0]` here.",
        "Call `api.evil.io(x)` here.",
        "Use `api.evil.io[0]` here.",
        "Use `my_app.live.evil.io` now.",
        "Use `x_y.app.evil.io` now.",
        "See evil.ai.Then go",
        "evil.io.x/p",
        "ev​il.io​.x",
    ],
)
def test_real_domains_with_any_tld_still_dropped(allowlist: Allowlist, say: str) -> None:
    result = check_card(say, [], allowlist)
    assert not result.ok, say
    assert any("url in answer" in r for r in result.reasons)


def test_tld_list_is_fixed_and_includes_reserved_names() -> None:
    from live_answer_assist.engine.tlds import TLDS

    assert {"com", "io", "ai", "dev", "uk", "de", "app", "xn--p1ai"} <= TLDS
    assert {"example", "test", "invalid", "localhost", "local"} <= TLDS
    assert not {"messages", "message", "context", "json", "wav", "c"} & TLDS


# Strings the T3 regex caught and a last-label-only TLD check let through (T35b review):
# a real TLD in ANY label after the first makes the token a host.
@pytest.mark.parametrize(
    "say",
    [
        "See evil.ai.Then call it.",
        "evil.io.Thanks",
        "evil.io.x",
        "evil.io.x/path",
        "evil.io​.x",
        "evil.io-x",
        "See evil.io.messages for that.",
    ],
)
def test_tld_in_any_label_still_dropped(allowlist: Allowlist, say: str) -> None:
    result = check_card(say, [], allowlist)
    assert not result.ok, say
    assert any("url in answer" in r for r in result.reasons)


@pytest.mark.parametrize(
    "say",
    [
        "Set `settings.audio=linear16` first.",
        "Call `evil.io(x)` here.",
        "Read `user.id` from the payload.",
        "Call `client.listen.app()` to start.",
        "Set `agent.settings.audio=linear16` first.",
        "Call `deepgram.listen.live(options)` to start.",
    ],
)
def test_code_tokens_with_tld_label_fail_closed(say: str) -> None:
    # Accepted fail-closed false positives: a code token with a real TLD label (app, audio, live,
    # id) is a host even in inline code followed by "(", "[" or "=" (it can't be told apart
    # from "api.evil.io(x)").
    assert find_urls(say)


def test_well_known_tlds_present() -> None:
    from live_answer_assist.engine.tlds import TLDS

    assert {
        "com", "net", "org", "io", "ai", "co", "dev", "app", "xyz", "me", "uk", "de", "fr",
        "jp", "cn", "ru", "in", "us", "ca", "au", "info", "biz", "gov", "edu",
    } <= TLDS
