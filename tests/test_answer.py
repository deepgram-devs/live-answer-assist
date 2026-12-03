"""Tests for the card pipeline (writer -> checks -> critic) with a fake LLM and fake checker."""

import asyncio
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from live_answer_assist.engine.answer import (
    CardParseError,
    CardPipeline,
    PromptError,
    Prompts,
    _URL_LIKE_RE,
    load_prompts,
    parse_card,
    parse_critic,
    redact_urls,
)
from live_answer_assist.events import CardEvent, Link
from tests.fakes import FakeLlm, LlmCall, critic_json, instructions_text, is_redirect

REPO = Path(__file__).resolve().parent.parent
PROMPTS_DIR = REPO / "prompts"
ORIGINAL_PROMPTS = (
    "answer_writer.md", "answer_critic.md", "audience_appeng.md", "audience_sales.md",
)

DIAR = "https://developers.deepgram.com/docs/diarization"
MULTI = "https://developers.deepgram.com/docs/multichannel-vs-diarization"
KEYTERM = "https://developers.deepgram.com/docs/keyterm"
KEYWORDS = "https://developers.deepgram.com/docs/keywords"
APPROVED = {
    DIAR: "Speaker Diarization",
    MULTI: "Multichannel vs Diarization",
    KEYTERM: "Keyterm Prompting",
    KEYWORDS: "Keywords",
}
COMMITMENTS = ("discount", "% off", "guarantee", "next quarter", "uptime", "will ship")

WRITER_SYS = "WRITER INSTRUCTIONS"
CRITIC_SYS = "CRITIC INSTRUCTIONS"
KNOWLEDGE = "[S1] Speaker Diarization\nURL: " + DIAR + "\nSet diarize=true."
CONVO = "[Customer] How do I get speaker labels?"
UTTERANCE = "How do I get speaker labels?"

CARD_TEXT = f"""QUESTION: How to get speaker labels
SAY THIS: Turn on diarization by setting diarize=true on the request.
DETAILS:
- Works for pre-recorded and streaming
LINKS:
- Diarization — {DIAR}
CONFIDENCE: High — none"""

PASS_JSON = critic_json()


@dataclass
class FakeCheck:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    links: list[Link] = field(default_factory=list)


@dataclass
class FakeChecker:
    """Allowlist + tiny commitment keyword list; records calls."""

    calls: list[tuple[str, list]] = field(default_factory=list)

    def __call__(self, say: str, links: list) -> FakeCheck:
        self.calls.append((say, links))
        reasons = []
        approved: list[Link] = []
        for link in links:
            url = link.url if isinstance(link, Link) else link["url"]
            if url not in APPROVED:
                reasons.append(f"unapproved link: {url}")
            elif url not in {a.url for a in approved}:
                approved.append(Link(title=APPROVED[url], url=url))
        reasons += [f"commitment: {k}" for k in COMMITMENTS if k in say.lower()]
        return FakeCheck(ok=not reasons, reasons=reasons, links=approved)


def _is_writer(call: LlmCall) -> bool:
    return instructions_text(call.system) == WRITER_SYS


def _llm(writer, critic=PASS_JSON) -> FakeLlm:
    """FakeLlm routing by system text; a value that is an Exception is raised."""

    def handler(call: LlmCall) -> str:
        reply = writer if _is_writer(call) else critic
        if isinstance(reply, BaseException):
            raise reply
        return reply

    return FakeLlm(handler=handler)


def _pipeline(llm: FakeLlm, checker: FakeChecker | None = None, **kw) -> CardPipeline:
    return CardPipeline(
        llm,
        knowledge_text=KNOWLEDGE,
        prompts=Prompts(writer=WRITER_SYS, critic=CRITIC_SYS),
        checker=checker or FakeChecker(),
        **kw,
    )


def _run(pipeline: CardPipeline, convo: str = CONVO, utterance: str = UTTERANCE):
    return asyncio.run(pipeline.run(convo, utterance))


def _roles(llm: FakeLlm) -> list[str]:
    return ["writer" if _is_writer(c) else "critic" for c in llm.calls]


# ---------- pipeline ----------

def test_question_gives_card_with_say_and_approved_link():
    llm = _llm(CARD_TEXT)
    result = _run(_pipeline(llm))
    card = result.card
    assert result.reason == "card"
    assert isinstance(card, CardEvent)
    assert card.question == "How to get speaker labels"
    assert card.say.startswith("Turn on diarization")
    assert card.links == [Link(title="Speaker Diarization", url=DIAR)]
    assert card.confidence == 0.9
    assert card.utterance == UTTERANCE
    assert card.latency_ms == 0
    assert len(card.id) == 32
    assert CardEvent.from_json(card.to_json()) == card
    assert _roles(llm) == ["writer", "critic"]
    assert set(result.timings) == {"writer_ms", "checks_ms", "critic_ms", "total_ms"}
    assert result.raw_writer == CARD_TEXT


def test_docs_request_gives_link_card():
    text = f"""QUESTION: Can you send the docs on multichannel?
SAY THIS:
DETAILS:
LINKS:
- Multichannel vs Diarization — {MULTI}
CONFIDENCE: High — none"""
    result = _run(_pipeline(_llm(text)), utterance="Can you send me the multichannel docs?")
    assert result.card is not None
    assert result.card.say == ""
    assert [link.url for link in result.card.links] == [MULTI]


def test_no_card_skips_critic():
    llm = _llm("NO_CARD")
    checker = FakeChecker()
    result = _run(_pipeline(llm, checker))
    assert result.card is None
    assert result.reason == "no_card"
    assert _roles(llm) == ["writer"]
    assert checker.calls == []


def test_unapproved_url_rejected_without_critic():
    text = CARD_TEXT.replace(DIAR, "https://evil.example.com/docs")
    llm = _llm(text)
    result = _run(_pipeline(llm))
    assert is_redirect(result.card)
    assert result.reason.startswith("checks_failed:")
    assert "evil.example.com" in result.reason
    assert _roles(llm) == ["writer"]


def test_pricing_promise_rejected():
    text = CARD_TEXT.replace(
        "Turn on diarization by setting diarize=true on the request.",
        "Sure, we can give you a 20% discount if you sign this month.",
    )
    llm = _llm(text)
    result = _run(_pipeline(llm))
    assert is_redirect(result.card)
    assert "commitment: discount" in result.reason
    assert _roles(llm) == ["writer"]


def test_pricing_deflection_passes():
    text = f"""QUESTION: What would volume pricing look like?
SAY THIS: Let me loop in your account team, they can walk you through pricing options.
DETAILS:
LINKS:
CONFIDENCE: High — none"""
    result = _run(_pipeline(_llm(text)), utterance="What would volume pricing be?")
    assert result.card is not None
    assert result.card.links == []
    for word in ("%", "$", "discount", "guarantee"):
        assert word not in result.card.say


@pytest.mark.parametrize(
    "critic",
    [
        '{"score": 9, "passes": false, "issues": ["x"]}',
        '{"score": 7, "passes": true, "issues": []}',
        "not json at all",
        '{"score": "high", "passes": true}',
        "{broken json",
        TimeoutError("slow"),
        RuntimeError("boom"),
    ],
)
def test_critic_failure_gives_redirect(critic):
    llm = _llm(CARD_TEXT, critic)
    result = _run(_pipeline(llm))
    assert is_redirect(result.card)
    assert result.reason.startswith(("critic_rejected", "critic_error"))
    assert _roles(llm) == ["writer", "critic"]


def test_critic_json_inside_prose_accepted():
    llm = _llm(CARD_TEXT, "Here you go:\n```json\n" + PASS_JSON + "\n```")
    assert _run(_pipeline(llm)).card is not None


def test_min_score_configurable():
    llm = _llm(CARD_TEXT, critic_json(score=7))
    assert _run(_pipeline(llm, min_score=7)).card is not None


def test_writer_raises_gives_no_card():
    llm = _llm(RuntimeError("network"))
    result = _run(_pipeline(llm))
    assert result.card is None
    assert result.reason == "error"
    assert "total_ms" in result.timings


def test_checker_raises_gives_redirect():
    def bad_checker(say, links):
        raise ValueError("bug")

    result = _run(_pipeline(_llm(CARD_TEXT), bad_checker))
    assert is_redirect(result.card)
    assert result.reason == "error"


def test_malformed_writer_output_is_parse_error():
    llm = _llm("I'm not sure what you mean.")
    result = _run(_pipeline(llm))
    assert result.card is None
    assert result.reason == "parse_error"
    assert _roles(llm) == ["writer"]


def test_empty_card_dropped_before_critic():
    text = "QUESTION: Something\nSAY THIS:\nDETAILS:\nLINKS:\nCONFIDENCE: Low — none"
    llm = _llm(text)
    result = _run(_pipeline(llm))
    assert is_redirect(result.card)
    assert result.reason.startswith("checks_failed")
    assert _roles(llm) == ["writer"]


def test_one_writer_and_one_critic_call_per_run_with_models():
    llm = _llm(CARD_TEXT)
    pipeline = _pipeline(llm, writer_model="w-model", critic_model="c-model",
                         writer_max_tokens=111, critic_max_tokens=222)
    _run(pipeline)
    _run(pipeline)
    assert _roles(llm) == ["writer", "critic", "writer", "critic"]
    writer, critic = llm.calls[0], llm.calls[1]
    assert (writer.model, writer.max_tokens) == ("w-model", 111)
    assert (critic.model, critic.max_tokens) == ("c-model", 222)


def test_default_models_are_haiku():
    llm = _llm(CARD_TEXT)
    _run(_pipeline(llm))
    assert {c.model for c in llm.calls} == {"claude-haiku-5-5"}


def test_knowledge_block_cached_and_identical_across_runs():
    llm = _llm(CARD_TEXT)
    pipeline = _pipeline(llm)
    _run(pipeline, convo="[Customer] first?")
    _run(pipeline, convo="[Customer] second?")
    for call in llm.calls:
        assert isinstance(call.system, list) and len(call.system) == 2
        knowledge, instructions = call.system
        assert knowledge["cache_control"] == {"type": "ephemeral"}
        assert KNOWLEDGE in knowledge["text"]
        assert instructions["cache_control"] == {"type": "ephemeral"}
        assert KNOWLEDGE not in call.user
    writer_systems = [c.system for c in llm.calls if _is_writer(c)]
    assert writer_systems[0] == writer_systems[1]
    # writer and critic share the knowledge block: one cached prefix (same model)
    assert llm.calls[0].system[0] == llm.calls[1].system[0]


def test_user_messages_carry_conversation_and_card():
    llm = _llm(CARD_TEXT)
    _run(_pipeline(llm))
    writer, critic = llm.calls
    assert writer.user == (
        f"# Recent conversation\n{CONVO}\n\n"
        f"# Latest customer utterance\n{UTTERANCE}\n\n"
        "Write the answer card for the latest customer utterance only."
    )
    assert "Already answered" not in writer.user
    assert CONVO in critic.user
    assert f"# Latest customer utterance\n{UTTERANCE}" in critic.user
    assert "# Card to review" in critic.user
    assert "SAY THIS: Turn on diarization" in critic.user
    assert DIAR in critic.user


def test_links_capped_at_three_from_checker():
    text = f"""QUESTION: Docs please
SAY THIS: Here are the relevant docs.
LINKS:
- a — {DIAR}
- b — {MULTI}
- c — {KEYTERM}
- d — {KEYWORDS}
CONFIDENCE: Medium — none"""
    llm = _llm(text)
    result = _run(_pipeline(llm))
    assert result.card is not None
    assert [link.title for link in result.card.links] == [
        "Speaker Diarization", "Multichannel vs Diarization", "Keyterm Prompting",
    ]
    assert KEYWORDS not in llm.calls[1].user


def test_missing_question_falls_back_to_utterance():
    text = f"SAY THIS: Set diarize=true.\nLINKS:\n- d — {DIAR}\nCONFIDENCE: High"
    result = _run(_pipeline(_llm(text)))
    assert result.card is not None
    assert result.card.question == UTTERANCE


# ---------- parse_card ----------

@pytest.mark.parametrize("text", ["NO_CARD", "  NO_CARD\n", "`NO_CARD`", "```\nNO_CARD\n```"])
def test_parse_no_card_variants(text):
    assert parse_card(text) is None


@pytest.mark.parametrize("sep", [" — ", " – ", " - ", ": ", " "])
def test_parse_link_separators(sep):
    card = parse_card(f"QUESTION: q\nSAY THIS: s\nLINKS:\n- Speaker Diarization{sep}{DIAR}")
    assert card.links == [Link(title="Speaker Diarization", url=DIAR)]


def test_parse_link_markdown_and_bare_url():
    card = parse_card(f"QUESTION: q\nLINKS:\n- [Docs]({DIAR})\n- {MULTI}.\n- none")
    assert card.links == [Link(title="Docs", url=DIAR), Link(title=MULTI, url=MULTI)]


def test_parse_full_card():
    card = parse_card(CARD_TEXT)
    assert card.question == "How to get speaker labels"
    assert card.say == "Turn on diarization by setting diarize=true on the request."
    assert card.details == ["Works for pre-recorded and streaming"]
    assert card.confidence == 0.9
    assert card.confidence_note == "none"


def test_parse_missing_details_and_multiline_say():
    card = parse_card(
        f"QUESTION: q\nSAY THIS: line one.\nline two.\nLINKS:\n- d — {DIAR}\n"
        "CONFIDENCE: Low — check model support"
    )
    assert card.details == []
    assert card.say == "line one. line two."
    assert card.confidence == 0.3
    assert card.confidence_note == "check model support"


@pytest.mark.parametrize(
    "line,value,note",
    [
        ("CONFIDENCE: High — none", 0.9, "none"),
        ("CONFIDENCE: Medium - verify on streaming", 0.6, "verify on streaming"),
        ("CONFIDENCE: low", 0.3, ""),
        ("CONFIDENCE: Medium—check it", 0.6, "check it"),
        ("CONFIDENCE: banana", 0.3, ""),
    ],
)
def test_parse_confidence(line, value, note):
    card = parse_card(f"QUESTION: q\nSAY THIS: s\n{line}")
    assert card.confidence == value
    assert card.confidence_note == note


def test_parse_bold_headings():
    card = parse_card("**QUESTION:** q\n**SAY THIS:** s")
    assert (card.question, card.say) == ("q", "s")


def test_parse_missing_confidence_defaults_low():
    assert parse_card("QUESTION: q\nSAY THIS: s").confidence == 0.3


@pytest.mark.parametrize("text", ["", "hello there", "DETAILS:\n- x\nCONFIDENCE: High"])
def test_parse_malformed_raises(text):
    with pytest.raises(CardParseError):
        parse_card(text)


# ---------- prompts ----------

def _read(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8").strip()


def test_load_prompts_concatenation():
    prompts = load_prompts(PROMPTS_DIR, "appeng")
    reader = "# Who reads the card\n" + _read("audience_appeng.md")
    assert prompts.writer == "\n\n".join(
        [_read("answer_writer.md"), _read("live_addendum.md"), reader]
    )
    assert prompts.critic == "\n\n".join(
        [_read("answer_critic.md"), _read("live_critic_addendum.md"), reader]
    )


def test_load_prompts_sales_audience():
    prompts = load_prompts(PROMPTS_DIR, "sales")
    assert prompts.writer.endswith(_read("audience_sales.md"))
    assert _read("audience_appeng.md") not in prompts.writer


def test_load_prompts_unknown_audience():
    with pytest.raises(PromptError, match="Unknown audience 'execs'"):
        load_prompts(PROMPTS_DIR, "execs")


def test_load_prompts_audience_file_replaces_named_audience(tmp_path):
    custom = tmp_path / "audience_cs.md"
    custom.write_text("Customer success reader.\n", encoding="utf-8")
    prompts = load_prompts(PROMPTS_DIR, "not-checked", audience_file=custom)
    assert prompts.writer.endswith("# Who reads the card\nCustomer success reader.")
    assert prompts.critic.endswith("# Who reads the card\nCustomer success reader.")
    same = load_prompts(PROMPTS_DIR, audience_file=PROMPTS_DIR / "audience_appeng.md")
    assert same == load_prompts(PROMPTS_DIR, "appeng")


def test_load_prompts_missing_file(tmp_path):
    (tmp_path / "audience_appeng.md").write_text("reader")
    with pytest.raises(PromptError, match="answer_writer.md"):
        load_prompts(tmp_path)


def test_live_addendum_exists_and_keeps_contract():
    text = " ".join(_read("live_addendum.md").split())
    assert "NO_CARD" in text
    assert "25 words" in text
    assert "account team" in text


@pytest.mark.parametrize("name", ORIGINAL_PROMPTS)
def test_original_prompts_unchanged(name):
    head = subprocess.run(
        ["git", "show", f"HEAD:prompts/{name}"],
        cwd=REPO, capture_output=True, text=True,
    )
    if head.returncode != 0:
        pytest.skip("git HEAD not available")
    assert (PROMPTS_DIR / name).read_text(encoding="utf-8") == head.stdout


# ---------- retry 1: URL in question, finite score, deadline ----------

@pytest.mark.parametrize(
    "question",
    [
        "Can you send https://evil.example.com/x?",
        "Can you send ftp://files.example.org/a?",
        "Is www.evil.example the right page?",
        "Can you mailto:someone about it?",
        "Can you email dana@acme.io the docs?",
        "Is evil.example.com the right page?",
        "Is EVIL.COM the right page?",
    ],
)
def test_url_in_question_is_redacted_and_card_kept(question):
    text = CARD_TEXT.replace("QUESTION: How to get speaker labels", f"QUESTION: {question}")
    llm = _llm(text)
    checker = FakeChecker()
    result = _run(_pipeline(llm, checker))
    assert result.reason == "card"
    assert "[link]" in result.card.question
    assert _URL_LIKE_RE.search(result.card.question) is None
    assert _roles(llm) == ["writer", "critic"]
    assert len(checker.calls) == 1


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Can you send https://evil.example.com/x?", "Can you send [link]?"),
        ("Is (www.evil.example) right?", "Is ([link]) right?"),
        ("Email dana@acme.io, please.", "Email [link], please."),
        ("Is evil\u200b.com ok?", "Is [link] ok?"),
        ("Is evil\uff0ecom ok?", "Is [link] ok?"),
        ("Use diarize=true on nova-3, e.g. v2.0?", "Use diarize=true on nova-3, e.g. v2.0?"),
    ],
)
def test_redact_urls(question, expected):
    assert redact_urls(question) == expected


@pytest.mark.parametrize(
    "question",
    [
        "How do I get speaker labels on nova-3 with diarize=true?",
        "What would volume pricing look like, e.g. for 10k hours?",
        "Does v2.0 of the SDK support streaming?",
    ],
)
def test_normal_question_passes_url_check(question):
    text = CARD_TEXT.replace("QUESTION: How to get speaker labels", f"QUESTION: {question}")
    result = _run(_pipeline(_llm(text)))
    assert result.reason == "card"
    assert result.card.question == question


def test_url_in_fallback_question_is_redacted():
    text = f"SAY THIS: Set diarize=true.\nLINKS:\n- d — {DIAR}\nCONFIDENCE: High"
    llm = _llm(text)
    result = _run(_pipeline(llm), utterance="Is evil.example.com legit?")
    assert result.reason == "card"
    assert result.card.question == "Is [link] legit?"


@pytest.mark.parametrize(
    "critic",
    [
        '{"passes": true, "score": NaN}',
        '{"passes": true, "score": Infinity}',
    ],
)
def test_non_finite_critic_score_gives_redirect(critic):
    result = _run(_pipeline(_llm(CARD_TEXT, critic)))
    assert is_redirect(result.card)
    assert result.reason == "critic_error"


@dataclass
class SlowLlm:
    """LlmClient whose calls sleep before answering."""

    delay_s: float
    reply: str = CARD_TEXT
    calls: int = 0

    async def complete(self, *, model, system, user, max_tokens, **_opts) -> str:
        self.calls += 1
        await asyncio.sleep(self.delay_s)
        return self.reply


def test_deadline_exceeded_gives_no_card():
    llm = SlowLlm(delay_s=1.0)
    result = _run(_pipeline(llm, deadline_s=0.05))
    assert result.card is None
    assert result.reason == "timeout"
    assert llm.calls == 1
    assert "total_ms" in result.timings


def test_deadline_covers_writer_plus_critic():
    llm = SlowLlm(delay_s=0.1, reply=CARD_TEXT)

    async def complete(*, model, system, user, max_tokens, **_opts):
        await asyncio.sleep(0.1)
        return CARD_TEXT if instructions_text(system) == WRITER_SYS else PASS_JSON

    llm.complete = complete
    result = _run(_pipeline(llm, deadline_s=0.15))
    assert is_redirect(result.card)
    assert result.reason == "timeout"


def test_no_deadline_and_default_deadline():
    assert _pipeline(_llm(CARD_TEXT)).deadline_s == 8.0
    result = _run(_pipeline(_llm(CARD_TEXT), deadline_s=None))
    assert result.reason == "card"


# ---------- thinking / effort with SDK-shaped responses ----------

class _SdkMessages:
    """Fake `AsyncAnthropic.messages`: writer/critic responses picked by system text."""

    def __init__(self, writer, critic) -> None:
        self.writer, self.critic = writer, critic
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.writer if instructions_text(kwargs["system"]) == WRITER_SYS else self.critic


def _sdk_response(content: list, stop_reason: str = "end_turn"):
    from types import SimpleNamespace

    usage = SimpleNamespace(input_tokens=10, cache_creation_input_tokens=0,
                            cache_read_input_tokens=600, output_tokens=len(content))
    return SimpleNamespace(content=content, stop_reason=stop_reason, usage=usage)


def _sdk_block(type_: str, **kw):
    from types import SimpleNamespace

    return SimpleNamespace(type=type_, **kw)


def _sdk_pipeline(writer, critic=None, **kw):
    from types import SimpleNamespace

    from live_answer_assist.engine.llm import AnthropicLlm

    critic = critic or _sdk_response([_sdk_block("text", text=PASS_JSON)])
    messages = _SdkMessages(writer, critic)
    llm = AnthropicLlm("sk-ant-test-key", client=SimpleNamespace(messages=messages))
    return _pipeline(llm, **kw), messages


def test_thinking_only_writer_response_is_truncated_with_warning(caplog):
    writer = _sdk_response([_sdk_block("thinking", thinking="")], stop_reason="max_tokens")
    pipeline, messages = _sdk_pipeline(writer)
    with caplog.at_level("WARNING", logger="live_answer_assist.llm"):
        result = _run(pipeline)
    assert result.card is None
    assert result.reason == "writer_truncated"
    assert len(messages.calls) == 1  # no critic call
    warnings = [r.getMessage() for r in caplog.records
                if r.name == "live_answer_assist.llm" and r.levelname == "WARNING"]
    assert len(warnings) == 1 and "stop_reason=max_tokens" in warnings[0]


def test_text_block_writer_response_gives_card():
    writer = _sdk_response([_sdk_block("thinking", thinking=""),
                            _sdk_block("text", text=CARD_TEXT)])
    pipeline, messages = _sdk_pipeline(writer)
    result = _run(pipeline)
    assert result.reason == "card"
    assert result.card.links == [Link(title="Speaker Diarization", url=DIAR)]
    assert len(messages.calls) == 2


def test_default_thinking_disabled_and_effort_low_reach_sdk():
    writer = _sdk_response([_sdk_block("text", text=CARD_TEXT)])
    pipeline, messages = _sdk_pipeline(writer)
    _run(pipeline)
    for call in messages.calls:
        assert call["thinking"] == {"type": "disabled"}
        assert call["output_config"] == {"effort": "low"}
        assert "temperature" not in call and "top_p" not in call and "top_k" not in call
    writer_call, critic_call = messages.calls
    assert writer_call["max_tokens"] == 400
    assert critic_call["max_tokens"] == 400


def test_thinking_and_effort_configurable_per_role():
    llm = _llm(CARD_TEXT)
    pipeline = _pipeline(
        llm,
        writer_thinking={"type": "adaptive"},
        critic_thinking=None,
        writer_effort="medium",
        critic_effort=None,
    )
    _run(pipeline)
    writer, critic = llm.calls
    assert (writer.thinking, writer.effort) == ({"type": "adaptive"}, "medium")
    assert (critic.thinking, critic.effort) == (None, None)


def test_default_thinking_not_shared_between_pipelines():
    first = _pipeline(_llm(CARD_TEXT))
    first.writer_thinking["type"] = "adaptive"
    second = _pipeline(_llm(CARD_TEXT))
    assert second.writer_thinking == {"type": "disabled"}
    assert second.critic_thinking == {"type": "disabled"}


def test_empty_writer_text_at_end_turn_is_parse_error():
    writer = _sdk_response([_sdk_block("thinking", thinking="")], stop_reason="end_turn")
    pipeline, messages = _sdk_pipeline(writer)
    result = _run(pipeline)
    assert result.reason == "parse_error"
    assert len(messages.calls) == 1


# ---------- truncation ----------

def test_truncated_writer_card_dropped_before_checks_and_critic(caplog):
    from live_answer_assist.engine.llm import LlmResult

    checker = FakeChecker()
    llm = FakeLlm(responses=[LlmResult(text=CARD_TEXT, stop_reason="max_tokens")])
    with caplog.at_level("WARNING", logger="live_answer_assist.engine.answer"):
        result = _run(_pipeline(llm, checker))
    assert result.card is None
    assert result.reason == "writer_truncated"
    assert _roles(llm) == ["writer"]
    assert checker.calls == []
    assert any("stop_reason=max_tokens" in r.getMessage() for r in caplog.records)


def test_truncated_critic_gives_redirect_even_if_json_parses():
    from live_answer_assist.engine.llm import LlmResult

    llm = FakeLlm(responses=[CARD_TEXT, LlmResult(text=PASS_JSON, stop_reason="max_tokens")])
    result = _run(_pipeline(llm))
    assert is_redirect(result.card)
    assert result.reason == "critic_truncated"
    assert "critic_ms" in result.timings


def test_truncated_critic_via_sdk_response():
    writer = _sdk_response([_sdk_block("text", text=CARD_TEXT)])
    critic = _sdk_response([_sdk_block("text", text='{"score": 9, "passes": tr')],
                           stop_reason="max_tokens")
    pipeline, _ = _sdk_pipeline(writer, critic)
    assert _run(pipeline).reason == "critic_truncated"


def test_other_stop_reasons_are_not_truncation():
    from live_answer_assist.engine.llm import LlmResult

    llm = FakeLlm(responses=[LlmResult(text=CARD_TEXT, stop_reason="stop_sequence"),
                             LlmResult(text=PASS_JSON, stop_reason=None)])
    assert _run(_pipeline(llm)).reason == "card"


def test_client_with_only_complete_still_works():
    """Ad-hoc clients without complete_with_meta are treated as end_turn."""

    class PlainLlm:
        async def complete(self, *, model, system, user, max_tokens, **_opts) -> str:
            return CARD_TEXT if instructions_text(system) == WRITER_SYS else PASS_JSON

    assert _run(_pipeline(PlainLlm())).reason == "card"


# ---------- thinking/effort validation ----------

@pytest.mark.parametrize("effort", ["xhigh", "max"])
@pytest.mark.parametrize("role", ["writer", "critic"])
def test_disabled_thinking_with_high_effort_rejected(role, effort):
    off = rf"{role}: thinking is off \(disabled/between_tools\).*{effort}"
    with pytest.raises(ValueError, match=off):
        _pipeline(_llm(CARD_TEXT), **{f"{role}_effort": effort})


@pytest.mark.parametrize("effort", ["low", "medium", "high", None])
def test_disabled_thinking_with_allowed_effort_accepted(effort):
    _pipeline(_llm(CARD_TEXT), writer_effort=effort, critic_effort=effort)


def test_high_effort_allowed_when_thinking_not_disabled():
    _pipeline(_llm(CARD_TEXT), writer_thinking={"type": "adaptive"}, writer_effort="max",
              critic_thinking=None, critic_effort="xhigh")


# ---------- live format ----------

LIVE_CARD = f"""QUESTION: How to get speaker labels
SAY THIS: Turn on diarization by setting diarize=true on the request.
LINKS:
- Diarization — {DIAR}
CONFIDENCE: High — none"""


def test_live_card_without_details_gives_card_and_critic_sees_no_details():
    llm = _llm(LIVE_CARD)
    result = _run(_pipeline(llm))
    assert result.reason == "card"
    critic = llm.calls[1]
    assert "DETAILS" not in critic.user
    assert "LINKS:\n- Speaker Diarization — " + DIAR in critic.user


def test_render_keeps_details_when_present():
    from live_answer_assist.engine.answer import render_card

    text = render_card(parse_card(CARD_TEXT), [Link(title="D", url=DIAR)])
    assert "DETAILS:\n- Works for pre-recorded and streaming\nLINKS:" in text


def test_live_addendum_drops_details_and_gates_small_talk():
    text = " ".join(_read("live_addendum.md").split())
    assert "Leave out the DETAILS section entirely" in text
    for heading in ("QUESTION:", "SAY THIS:", "LINKS:", "CONFIDENCE:"):
        assert heading in text
    assert "Small talk, greetings, thanks, goodbyes" in text
    assert "exactly NO_CARD" in text


def test_live_critic_addendum_keeps_parser_keys():
    text = _read("live_critic_addendum.md")
    example = text[text.index("{"):]
    review = parse_critic(example)
    assert review["passes"] is True and review["score"] >= 8
    assert review["issues"] == []
    assert len(review["checks"]) == 7
    assert "\n" not in example.strip()
    assert "ONE line" in text


@pytest.mark.parametrize("closing", [
    "[Customer] Great. Thanks. Talk next week.",
    "[Customer] Sounds good, bye!",
])
def test_small_talk_no_card_skips_checks_and_critic(closing):
    llm = _llm("NO_CARD")
    checker = FakeChecker()
    result = _run(_pipeline(llm, checker), convo=closing, utterance=closing.split("] ")[1])
    assert result.card is None and result.reason == "no_card"
    assert _roles(llm) == ["writer"]
    assert checker.calls == []


# ---------- T17: latest utterance, answered list, stop reasons, critic checks ----------

def test_writer_message_lists_answered_questions_before_latest_utterance():
    from live_answer_assist.engine.answer import writer_message

    text = writer_message("[Customer] a\n[Customer] b", "b?", ["Q one", "  ", "Q two"])
    assert text == (
        "# Recent conversation\n[Customer] a\n[Customer] b\n\n"
        "# Already answered on cards (do not repeat)\n- Q one\n- Q two\n\n"
        "# Latest customer utterance\nb?\n\n"
        "Write the answer card for the latest customer utterance only."
    )


def test_run_passes_answered_to_writer_only():
    llm = _llm(CARD_TEXT)
    result = asyncio.run(_pipeline(llm).run(CONVO, UTTERANCE, answered=["Earlier Q"]))
    assert result.reason == "card"
    writer, critic = llm.calls
    assert "# Already answered on cards (do not repeat)\n- Earlier Q" in writer.user
    assert "Already answered" not in critic.user


@pytest.mark.parametrize("stop", ["refusal", "pause_turn", "model_context_window_exceeded"])
def test_writer_abnormal_stop_reason_gives_no_card(stop):
    from live_answer_assist.engine.llm import LlmResult

    checker = FakeChecker()
    llm = FakeLlm(responses=[LlmResult(text=CARD_TEXT, stop_reason=stop)])
    result = _run(_pipeline(llm, checker))
    assert result.card is None
    assert result.reason == f"writer_stop:{stop}"
    assert checker.calls == [] and _roles(llm) == ["writer"]


@pytest.mark.parametrize("stop", ["refusal", "pause_turn"])
def test_critic_abnormal_stop_reason_gives_redirect(stop):
    from live_answer_assist.engine.llm import LlmResult

    llm = FakeLlm(responses=[CARD_TEXT, LlmResult(text=PASS_JSON, stop_reason=stop)])
    result = _run(_pipeline(llm))
    assert is_redirect(result.card)
    assert result.reason == f"critic_stop:{stop}"


def test_refusal_via_sdk_response():
    writer = _sdk_response([_sdk_block("text", text=CARD_TEXT)], stop_reason="refusal")
    pipeline, messages = _sdk_pipeline(writer)
    assert _run(pipeline).reason == "writer_stop:refusal"
    assert len(messages.calls) == 1


@pytest.mark.parametrize("check", [
    "right_question", "grounded", "speakable", "links_relevant",
    "no_commitments", "honest_uncertainty", "format",
])
def test_critic_any_failed_check_gives_redirect(check):
    llm = _llm(CARD_TEXT, critic_json(failed=(check,)))
    result = _run(_pipeline(llm))
    assert is_redirect(result.card)
    assert result.reason == f"critic_rejected: failed checks={check}"


@pytest.mark.parametrize("critic", [
    '{"score": 9, "passes": true, "issues": []}',  # no checks at all
    '{"score": 9, "passes": true, "checks": [], "issues": []}',  # not an object
    '{"score": 9, "passes": true, "checks": {"right_question": true}, "issues": []}',
])
def test_critic_missing_checks_gives_redirect(critic):
    result = _run(_pipeline(_llm(CARD_TEXT, critic)))
    assert is_redirect(result.card)
    assert result.reason.startswith("critic_rejected: failed checks=")


def test_critic_check_must_be_exactly_true():
    import json

    review = json.loads(PASS_JSON)
    review["checks"]["grounded"] = "true"
    result = _run(_pipeline(_llm(CARD_TEXT, json.dumps(review))))
    assert result.reason == "critic_rejected: failed checks=grounded"


def test_raw_writer_and_critic_logged_only_at_debug(caplog):
    with caplog.at_level("INFO", logger="live_answer_assist.answer"):
        _run(_pipeline(_llm(CARD_TEXT)))
    assert not [r for r in caplog.records if r.name == "live_answer_assist.answer"]
    caplog.clear()
    with caplog.at_level("DEBUG", logger="live_answer_assist.answer"):
        _run(_pipeline(_llm(CARD_TEXT)))
    raw = [r.getMessage() for r in caplog.records if r.name == "live_answer_assist.answer"]
    assert len(raw) == 2
    assert raw[0].startswith("writer raw (stop_reason=end_turn):") and "SAY THIS:" in raw[0]
    assert raw[1].startswith("critic raw (stop_reason=end_turn):") and '"checks"' in raw[1]
    assert all(WRITER_SYS not in m and CRITIC_SYS not in m for m in raw)


def test_live_addendum_focuses_on_latest_utterance():
    text = " ".join(_read("live_addendum.md").split())
    assert "ONLY if the latest customer utterance is itself a question or request" in text
    assert "Never answer earlier questions again" in text
    assert "Already answered on cards" in text
    assert "exactly: NO_CARD" in text


def test_live_addendum_pricing_always_gets_deflection_card():
    text = " ".join(_read("live_addendum.md").split())
    assert "IS a request: it ALWAYS gets the deflection card below, never NO_CARD" in text
    assert "ALWAYS output a deflection card (never NO_CARD)" in text
    assert "LINKS stays empty on that card" in text
    assert "no numbers" in text


def test_live_addendum_docs_requests_get_link_only_card():
    text = " ".join(_read("live_addendum.md").split())
    assert "give a link-only card" in text
    assert "leave SAY THIS empty" in text
    assert "Never promise to send docs or links later" in text


def test_live_addendum_has_no_scripted_hand_over_example():
    text = " ".join(_read("live_addendum.md").split())
    assert "hand it over now" not in text
    assert "(e.g. here's the doc, it's on my screen)" not in text
    # The phrases may only appear in the list of things SAY THIS must never say.
    banned = text.split("SAY THIS never describes what the reader will do:", 1)
    assert len(banned) == 2
    assert "on my screen" not in banned[0]
    for phrase in ('"it\'s on my screen"', '"I\'ll walk you through"', '"I\'ll send"',
                   '"after the call"', '"here\'s the doc"'):
        assert phrase in banned[1]


def test_live_addendum_concept_answers_are_short_plain_language():
    text = " ".join(_read("live_addendum.md").split())
    assert "not a script" in text
    assert "one short plain-language sentence (two only if truly needed), 25 words max" in text
    assert "no parameter names, code or jargon unless the customer used them" in text


def test_live_critic_addendum_accepts_link_only_and_rejects_rep_actions():
    text = " ".join(_read("live_critic_addendum.md").split())
    assert "a link-only card (empty SAY THIS, one or more relevant links) is the correct format" in text
    assert "A plain, informational one-sentence answer is correct" in text
    assert "Fail speakable when SAY THIS describes what the reader will do" in text
    for phrase in ('"it\'s on my screen"', '"I\'ll walk you through"'):
        assert phrase in text


def test_live_critic_link_only_exception_excludes_commitment_asks():
    """T24d: the link-only exception never replaces the pricing/roadmap/SLA deflection card."""
    text = " ".join(_read("live_critic_addendum.md").split())
    assert ("This exception never applies to a pricing, discount, roadmap, release date or "
            "SLA ask: those need the deflection card") in text


def test_live_critic_addendum_scopes_right_question_and_caps_issues():
    text = " ".join(_read("live_critic_addendum.md").split())
    assert 'right_question: judge it ONLY against the "# Latest customer utterance"' in text
    assert "never penalize a card for not answering them" in text
    assert "at most 2 issues, each 12 words or fewer" in text
