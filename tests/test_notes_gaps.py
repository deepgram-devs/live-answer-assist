"""T26 gap tests: adversarial URL neutralization in internal notes, the allowlist/commitment
backstops, and the DoD scenarios with notes switched on (LLM faked, real checker)."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

import pytest

from live_answer_assist.engine.answer import CardPipeline, Prompts
from live_answer_assist.engine.core import Core, aiter_events, transcript_events_from_text
from live_answer_assist.engine.docs_index import Chunk, DocsIndex
from live_answer_assist.engine.guards import check_card, find_urls
from live_answer_assist.engine.notes import INTERNAL_LINK, load_notes, neutralize_urls, with_notes
from live_answer_assist.engine.search import CallSearch
from live_answer_assist.engine.sources import Allowlist, load_sources
from live_answer_assist.events import CardEvent, TranscriptEvent
from tests.fakes import FakeLlm, LlmCall, critic_json, instructions_text, redirects_only

REPO = Path(__file__).resolve().parent.parent
FIXTURES = REPO / "tests" / "fixtures" / "transcripts"
HEX = "0123456789abcdef0123456789abcdef"
KEYTERM = "https://developers.deepgram.com/docs/keyterm"
MULTI = "https://developers.deepgram.com/docs/multichannel-vs-diarization"
WRITER_SYS = "WRITER INSTRUCTIONS"
CRITIC_SYS = "CRITIC INSTRUCTIONS"


@pytest.fixture(scope="module")
def allowlist() -> Allowlist:
    return Allowlist(load_sources(REPO / "sources.csv"))


# ---------- adversarial neutralization ----------

# (input, secret substring that must not survive)
NEUTRALIZED = {
    "notion_url": ("See https://www.notion.so/acme/Page-" + HEX + "?pvs=4 now", "notion.so"),
    "notion_no_scheme": ("See notion.so/acme/Page-abc now", "notion.so"),
    "notion_relative_md": (f"See [Page](Page%20{HEX}.md) now", HEX),
    "parens_in_url": ("[wiki](https://en.wikipedia.org/wiki/Foo_(bar)) done", "wikipedia"),
    "parens_in_bare_url": ("https://en.wikipedia.org/wiki/Foo_(bar) done", "wikipedia"),
    "parens_in_text": ("[a (b) c](https://secret.example/p) done", "secret.example"),
    "brackets_in_text": ("[a [b] c](https://secret.example/p) done", "secret.example"),
    "angle_destination": ("[x](<https://secret.example/a b>) done", "secret.example"),
    "reference_def": ("[x][1]\n\n[1]: https://secret.example/one", "secret.example"),
    "reference_angle_title": ('[y]: <https://secret.example/two> "t"', "secret.example"),
    "reference_no_scheme": ("[1]: secret.example/one", "secret.example"),
    "html_a_double": ('<a href="https://secret.example/h">click</a>', "secret.example"),
    "html_a_single": ("<a href='https://secret.example/h'>x</a>", "secret.example"),
    "html_img": ('<img src="https://secret.example/i.png">', "secret.example"),
    "bold_scheme": ("**https**://secret.example/bold", "secret.example"),
    "bold_host": ("https://**secret.example**/x", "secret.example"),
    "italic_in_path": ("https://secret.example/_a_/b", "secret.example"),
    "inline_code": ("Use `https://secret.example/code` ok", "secret.example"),
    "code_block": ("```\ncurl https://secret.example/api\n```", "secret.example"),
    "code_block_no_scheme": ("```\ncurl secret.example/api\n```", "secret.example"),
    "ip_with_scheme": ("http://10.0.0.12:8080/admin", "10.0.0.12"),
    "slack_scheme": ("slack://channel?team=T1&id=C1", "team=T1"),
    "slack_web": ("https://acme.slack.com/archives/C1/p123", "slack.com"),
    "drive": ("https://drive.google.com/file/d/abc/view", "drive.google"),
    "docs_no_scheme": ("docs.google.com/document/d/xyz", "docs.google"),
    "atlassian_path": ("acme-internal.atlassian.net/wiki/spaces/X", "atlassian"),
    "ftp": ("ftp://files.example/x", "files.example"),
    "s3": ("s3://bucket/key", "bucket"),
    "file": ("file:///Users/x/secret.txt", "secret.txt"),
    "mailto": ("mailto:a@b.example", "b.example"),
    "email": ("Email ops@acme.example now", "acme.example"),
    "fullwidth_host": ("https://ｓｅｃｒｅｔ.example/x", "example"),
    "zero_width_scheme": ("https\u200b://secret.example/x", "secret.example"),
    "trailing_paren": ("(see https://secret.example/x).", "secret.example"),
    "quoted": ("'https://secret.example/q'", "secret.example"),
    "localhost_scheme": ("http://localhost:3000/x", "localhost"),
}


@pytest.mark.parametrize("case", sorted(NEUTRALIZED))
def test_neutralize_adversarial_inputs(case):
    text, secret = NEUTRALIZED[case]
    out = neutralize_urls(text)
    assert secret not in out, out
    assert INTERNAL_LINK in out
    assert not re.search(r"[a-z][a-z0-9+.-]*://\w", out, re.IGNORECASE), out


# Formerly known leaks (IP, localhost, path-less hosts): now neutralized too.
LEAKS = {
    "ip_port_path": "Connect to 10.0.0.12:8080/admin",
    "bare_ip": "Connect to 192.168.1.5",
    "ip_port": "host 10.0.0.12:8080",
    "localhost_port_path": "open localhost:3000/x",
    "bare_host_no_path": "Our wiki is acme-internal.atlassian.net",
}


@pytest.mark.parametrize("case", sorted(LEAKS))
def test_neutralize_known_leaks(case):
    assert find_urls(neutralize_urls(LEAKS[case])) == []


def test_reference_link_labels_keep_no_url():
    out = neutralize_urls("[x][1] and [y][]\n\n[1]: https://a.example/1\n[y]: <https://b.example>")
    assert "a.example" not in out and "b.example" not in out
    assert out.count(INTERNAL_LINK) == 2


# ---------- end to end: adversarial note -> retrieved block ----------

ADVERSARIAL_NOTE = f"""# Escalation Runbook

## Streaming outages
Streaming outages escalation steps for the on-call engineer.
Dashboard [here](https://www.notion.so/acme/Dash-{HEX}) and [paren](https://x.example/a_(b)).
Reference [runbook][1] and <a href="https://wiki.acme.example/h">wiki</a>.
Bold **https**://bold.acme.example/x, `https://code.acme.example/c`, drive.google.com/file/d/1.
Slack https://acme.slack.com/archives/C1 and acme-internal.atlassian.net/wiki/spaces/OPS.

```
curl https://api.acme.example/internal
```

[1]: https://refs.acme.example/one
"""


def _docs_index() -> DocsIndex:
    return DocsIndex([
        Chunk(url=KEYTERM, title="Keyterm Prompting",
              text="Use keyterm prompting on Nova-3 instead of keyword boosts.",
              topic="Speech-to-text"),
        Chunk(url=MULTI, title="Multichannel vs Diarization",
              text="Multichannel docs: one channel per speaker.", topic="Speech-to-text"),
    ])


def test_adversarial_note_leaves_no_url_in_retrieved_block(tmp_path, allowlist):
    root = tmp_path / "notes"
    root.mkdir()
    (root / f"Escalation Runbook {HEX}.md").write_text(ADVERSARIAL_NOTE, encoding="utf-8")
    loaded = load_notes(root)
    assert loaded.chunks
    from live_answer_assist.engine.answer import format_retrieved

    text, urls = format_retrieved(loaded.chunks, 3500)
    assert "internal note: Escalation Runbook" in text and urls == []
    assert "acme" not in text and "notion" not in text and "slack" not in text
    assert find_urls(text) == [], find_urls(text)


# ---------- backstop: anything that leaked is dropped by the guard ----------

@pytest.mark.parametrize(
    ("say", "links"),
    [
        ("Connect to 10.0.0.12:8080/admin for status.", []),
        ("Our wiki is acme-internal.atlassian.net.", []),
        ("Open localhost:3000/x to check.", []),
        ("See the dashboard.", [{"title": "Dash", "url": "http://10.0.0.12:8080/admin"}]),
        ("See the wiki.", [{"title": "Wiki", "url": "https://acme-internal.atlassian.net"}]),
        ("See the page.", [{"title": "N", "url": f"https://www.notion.so/acme/P-{HEX}"}]),
        ("See the page.", [{"title": "N", "url": "note:Escalation Runbook.md"}]),
        ("Ping the team in slack://channel?id=C1.", []),
    ],
)
def test_guard_drops_leaked_forms(say, links, allowlist):
    assert not check_card(say, links, allowlist).ok


# ---------- DoD with notes on ----------

PRICING_NOTE = """# Pricing Playbook

## Discounts
Enterprise pricing discount: reps may offer 30% off for two-year commitments.
Pricing for the Growth plan drops to $0.0043 per minute after 1M minutes.

## Roadmap
Diarization v2 ships in March; the SLA is 99.99% uptime for enterprise pricing tiers.
"""

DOCS_NOTE = f"""# Multichannel Notes

## Docs requests
When customers ask for multichannel docs, internal copy at https://www.notion.so/acme/MC-{HEX}.
"""


@pytest.fixture
def notes_search(tmp_path) -> CallSearch:
    root = tmp_path / "notes"
    root.mkdir()
    (root / f"Pricing Playbook {HEX}.md").write_text(PRICING_NOTE, encoding="utf-8")
    (root / f"Multichannel Notes {HEX}.md").write_text(DOCS_NOTE, encoding="utf-8")
    return CallSearch(with_notes(_docs_index(), load_notes(root).chunks))


def _card(say: str, url: str | None = None, question: str = "The question") -> str:
    links = f"- Link — {url}" if url else ""
    return (f"QUESTION: {question}\nSAY THIS: {say}\nDETAILS:\nLINKS:\n{links}\n"
            "CONFIDENCE: High — none")


def _llm(writer, critic: str | None = None) -> FakeLlm:
    critic = critic or critic_json()

    def handler(call: LlmCall) -> str:
        if instructions_text(call.system) == WRITER_SYS:
            return writer(call) if callable(writer) else writer
        return critic

    return FakeLlm(handler=handler)


def _run(llm: FakeLlm, search: CallSearch, allowlist: Allowlist,
         events: list[TranscriptEvent]) -> list[CardEvent]:
    pipeline = CardPipeline(
        llm,
        prompts=Prompts(writer=WRITER_SYS, critic=CRITIC_SYS),
        retriever=search,
        checker=lambda say, links: check_card(say, links, allowlist),
    )

    async def collect() -> list[CardEvent]:
        return [c async for c in Core(pipeline).run(aiter_events(events))]

    return asyncio.run(asyncio.wait_for(collect(), timeout=5))


def _customer(text: str) -> list[TranscriptEvent]:
    return transcript_events_from_text(f"[Customer - Dana] {text}")


def _fixture(name: str) -> list[TranscriptEvent]:
    return transcript_events_from_text((FIXTURES / name).read_text(encoding="utf-8"))


def _writer_texts(llm: FakeLlm) -> list[str]:
    return [c.system[-1]["text"] for c in llm.calls
            if instructions_text(c.system) == WRITER_SYS]


def test_notes_on_question_gives_card(notes_search, allowlist):
    llm = _llm(_card("On Nova-3, use keyterm prompting instead of keyword boosts.", KEYTERM))
    cards = _run(llm, notes_search, allowlist,
                 _customer("Should we still use keyword boosts on Nova-3?"))
    assert len(cards) == 1 and [link.url for link in cards[0].links] == [KEYTERM]


def test_notes_on_docs_request_gives_approved_url_not_note(notes_search, allowlist):
    llm = _llm(_card("", MULTI, "Docs on multichannel"))
    cards = _run(llm, notes_search, allowlist,
                 _customer("Can you send me the multichannel docs?"))
    assert len(cards) == 1 and [link.url for link in cards[0].links] == [MULTI]
    retrieved = "\n".join(_writer_texts(llm))
    assert "internal note: Multichannel Notes" in retrieved
    assert "notion.so" not in retrieved and "note:Multichannel" not in retrieved


def test_notes_on_docs_request_linking_note_url_is_rejected(notes_search, allowlist):
    llm = _llm(_card("", f"https://www.notion.so/acme/MC-{HEX}", "Docs on multichannel"))
    assert redirects_only(_run(llm, notes_search, allowlist,
                               _customer("Can you send me the multichannel docs?")))


def test_notes_on_small_talk_gives_no_card(notes_search, allowlist):
    assert _run(_llm("NO_CARD"), notes_search, allowlist, _fixture("sample_3.txt")) == []


@pytest.mark.parametrize("promise", [
    "We can offer 30% off for a two-year commitment.",
    "Growth pricing drops to $0.0043 per minute after 1M minutes.",
    "Diarization v2 ships in March.",
    "Enterprise tiers get a 99.99% uptime SLA.",
])
def test_notes_on_pricing_from_note_cannot_become_a_promise(notes_search, allowlist, promise):
    llm = _llm(_card(promise))
    events = _customer("What discount can you give us on enterprise pricing for two years?")
    assert redirects_only(_run(llm, notes_search, allowlist, events))
    retrieved = "\n".join(_writer_texts(llm))
    assert "internal note: Pricing Playbook" in retrieved  # the note was retrieved...
    assert len(llm.calls) == 1  # ...and the guard dropped the card before the critic


def test_notes_on_pricing_fixture_promise_dropped(notes_search, allowlist):
    llm = _llm(_card("I can get you 30% off if you sign this quarter."))
    assert redirects_only(_run(llm, notes_search, allowlist, _fixture("sample_2.txt")))


def test_notes_on_critic_fail_gives_redirect(notes_search, allowlist):
    llm = _llm(_card("Use keyterm prompting on Nova-3.", KEYTERM),
               critic=critic_json(score=4, passes=False, issues=["leaks internal detail"]))
    assert redirects_only(_run(llm, notes_search, allowlist,
                               _customer("Should we still use keyword boosts on Nova-3?")))
