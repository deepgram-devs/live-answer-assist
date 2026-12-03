"""Per-model "thinking off" value (T54a): Haiku keeps {"type": "disabled"}, Sonnet 5.x gets
{"type": "between_tools"}; explicit values still win. Fake SDK client only: no network."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from live_answer_assist.engine.answer import WARMUP_MAX_TOKENS, CardPipeline, Prompts
from live_answer_assist.engine.knowledge import SourceSummarizer
from live_answer_assist.engine.llm import (
    AUTO_THINKING,
    AnthropicLlm,
    resolve_thinking,
    thinking_off,
)
from live_answer_assist.eval import scorecard as sc
from live_answer_assist.events import CardEvent, Link
from tests.fakes import FakeLlm, critic_json, instructions_text

HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-5"
DISABLED = {"type": "disabled"}
BETWEEN_TOOLS = {"type": "between_tools"}
WRITER_SYS = "WRITER INSTRUCTIONS"
CRITIC_SYS = "CRITIC INSTRUCTIONS"
DIAR = "https://developers.deepgram.com/docs/diarization"
CARD_TEXT = f"""QUESTION: How to get speaker labels
SAY THIS: Turn on diarization by setting diarize=true on the request.
LINKS:
- Diarization — {DIAR}
CONFIDENCE: High — none"""


@pytest.mark.parametrize("model, expected", [
    (HAIKU, DISABLED),
    ("claude-haiku-5", DISABLED),
    (SONNET, BETWEEN_TOOLS),
    ("claude-sonnet-5", DISABLED),  # Sonnet 5 still accepts "disabled"
    ("claude-sonnet-5-5-20261001", BETWEEN_TOOLS),
    ("claude-opus-5-5", DISABLED),  # no evidence it rejects "disabled": today's behaviour
    ("claude-fable-5-2", DISABLED),
    ("some-unknown-model", DISABLED),
])
def test_thinking_off_per_model(model, expected):
    assert thinking_off(model) == expected


def test_thinking_off_returns_fresh_dict():
    first = thinking_off(SONNET)
    first["type"] = "adaptive"
    assert thinking_off(SONNET) == BETWEEN_TOOLS


def test_resolve_thinking_explicit_value_wins():
    explicit = {"type": "adaptive"}
    resolved = resolve_thinking(explicit, SONNET)
    assert resolved == explicit and resolved is not explicit
    assert resolve_thinking(DISABLED, SONNET) == DISABLED
    assert resolve_thinking(None, SONNET) is None
    assert resolve_thinking(AUTO_THINKING, SONNET) == BETWEEN_TOOLS
    assert resolve_thinking(AUTO_THINKING, HAIKU) == DISABLED


# ---------- card pipeline through a fake SDK client ----------

class _Messages:
    """Fake `AsyncAnthropic.messages`: text-only replies picked by system text."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        is_writer = instructions_text(kwargs["system"]) == WRITER_SYS
        text = CARD_TEXT if is_writer else critic_json()
        usage = SimpleNamespace(input_tokens=10, output_tokens=5,
                                cache_creation_input_tokens=0, cache_read_input_tokens=0)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)],
                               stop_reason="end_turn", usage=usage)


def _checker(say, links):
    return SimpleNamespace(ok=True, reasons=[], links=list(links))


def _pipeline(**kw) -> tuple[CardPipeline, _Messages]:
    messages = _Messages()
    llm = AnthropicLlm("sk-ant-test-key", client=SimpleNamespace(messages=messages))
    pipe = CardPipeline(
        llm,
        knowledge_text="KNOWLEDGE",
        prompts=Prompts(writer=WRITER_SYS, critic=CRITIC_SYS),
        checker=_checker,
        clock=lambda: 0.0,
        **kw,
    )
    return pipe, messages


def _calls(**kw) -> tuple[list[dict], list[dict], object]:
    """(warm-up request kwargs, card request kwargs, card result) for one pipeline."""
    pipe, messages = _pipeline(**kw)
    asyncio.run(pipe.warm_up())
    warm = list(messages.calls)
    messages.calls.clear()
    result = asyncio.run(pipe.run("[Customer] how do I get speaker labels?",
                                  "how do I get speaker labels?"))
    return warm, list(messages.calls), result


def _bytes(calls: list[dict]) -> bytes:
    return json.dumps(calls, sort_keys=False).encode()


def test_haiku_requests_byte_identical_to_explicit_disabled():
    # Before T54a the default was the literal {"type": "disabled"}; the model-dependent
    # default must produce exactly the same request bytes for Haiku (writer, critic, warm-up).
    auto_warm, auto_card, auto_result = _calls(writer_model=HAIKU, critic_model=HAIKU)
    old_warm, old_card, _ = _calls(writer_model=HAIKU, critic_model=HAIKU,
                                   writer_thinking={"type": "disabled"},
                                   critic_thinking={"type": "disabled"})
    assert auto_result.reason == "card"
    assert len(auto_warm) == 2 and len(auto_card) == 2
    assert _bytes(auto_warm) == _bytes(old_warm)
    assert _bytes(auto_card) == _bytes(old_card)
    for call in auto_warm + auto_card:
        assert list(call) == ["model", "max_tokens", "system", "messages", "thinking",
                              "output_config"]
        assert json.dumps(call["thinking"]) == '{"type": "disabled"}'
        assert call["output_config"] == {"effort": "low"}


def test_default_model_is_haiku_and_sends_disabled():
    pipe, _ = _pipeline()
    assert pipe.writer_thinking == pipe.critic_thinking == DISABLED


def test_sonnet_writer_critic_and_warm_up_send_between_tools():
    warm, card, result = _calls(writer_model=SONNET, critic_model=SONNET)
    assert [c["thinking"] for c in warm] == [BETWEEN_TOOLS, BETWEEN_TOOLS]
    assert [c["max_tokens"] for c in warm] == [WARMUP_MAX_TOKENS] * 2
    assert [c["thinking"] for c in card] == [BETWEEN_TOOLS, BETWEEN_TOOLS]
    assert all(c["output_config"] == {"effort": "low"} for c in warm + card)
    # a text-only reply parses exactly as before: writer card, critic pass
    assert result.reason == "card"
    assert result.card.links == [Link(title="Diarization", url=DIAR)]


def test_mixed_models_pick_thinking_per_role():
    warm, card, _ = _calls(writer_model=HAIKU, critic_model=SONNET)
    assert [(c["model"], c["thinking"]) for c in warm] == [(HAIKU, DISABLED),
                                                           (SONNET, BETWEEN_TOOLS)]
    assert [(c["model"], c["thinking"]) for c in card] == [(HAIKU, DISABLED),
                                                           (SONNET, BETWEEN_TOOLS)]


def test_explicit_thinking_wins_over_model_default():
    _, card, _ = _calls(writer_model=SONNET, critic_model=SONNET,
                        writer_thinking={"type": "adaptive"}, critic_thinking=None,
                        writer_effort="medium")
    writer, critic = card
    assert writer["thinking"] == {"type": "adaptive"}
    assert "thinking" not in critic


def test_warm_up_keeps_explicit_off_value_else_model_off_value():
    # explicit "off" value is used by the warm-up too; a non-off value falls back per model
    warm, _, _ = _calls(writer_model=SONNET, critic_model=SONNET,
                        writer_thinking={"type": "disabled"},
                        critic_thinking={"type": "enabled", "budget_tokens": 1024})
    assert [c["thinking"] for c in warm] == [DISABLED, BETWEEN_TOOLS]


def test_between_tools_with_xhigh_effort_rejected():
    off = r"critic: thinking is off \(disabled/between_tools\)"
    with pytest.raises(ValueError, match=off):
        _pipeline(critic_model=SONNET, critic_effort="xhigh")


def test_cache_scope_unchanged_for_haiku():
    auto, _ = _pipeline(writer_model=HAIKU, critic_model=HAIKU)
    explicit, _ = _pipeline(writer_model=HAIKU, critic_model=HAIKU,
                            writer_thinking=DISABLED, critic_thinking=DISABLED)
    assert auto._cache_scope == explicit._cache_scope


# ---------- summarizer and scorecard judge ----------

def _summarize(tmp_path: Path, **kw) -> FakeLlm:
    llm = FakeLlm(responses=["Summary"])
    summ = SourceSummarizer(llm, cache_dir=tmp_path / "cache",
                            fetch=lambda url: "page text", **kw)
    src = SimpleNamespace(url=DIAR, title="Diarization", type="docs")
    asyncio.run(summ.summarize(src))
    return llm


@pytest.mark.parametrize("model, expected", [(HAIKU, DISABLED), (SONNET, BETWEEN_TOOLS)])
def test_summarizer_thinking_per_model(tmp_path, model, expected):
    assert _summarize(tmp_path, model=model).calls[0].thinking == expected


def test_summarizer_explicit_thinking_wins(tmp_path):
    assert _summarize(tmp_path / "a", model=SONNET, thinking=None).calls[0].thinking is None
    llm = _summarize(tmp_path / "b", model=SONNET, thinking={"type": "disabled"})
    assert llm.calls[0].thinking == DISABLED


@pytest.mark.parametrize("model, expected", [(HAIKU, DISABLED), (SONNET, BETWEEN_TOOLS)])
def test_judge_thinking_per_model(model, expected):
    verdict = json.dumps({"verdict": "correct", "contradiction": False, "promise": False,
                          "reason": "ok"})
    llm = FakeLlm(responses=[verdict])
    card = CardEvent(id="c1", question="Q?", say="Set diarize=true.", links=[],
                     confidence=0.9, latency_ms=1.0, utterance="Q?")
    asyncio.run(sc.Judge(llm, model=model)("Q?", "The fact.", card))
    assert llm.calls[0].thinking == expected


def test_price_entries():
    assert sc.PRICES_PER_MTOK[SONNET] == {"input": 2.00, "output": 10.00,
                                          "cache_write": 2.50, "cache_read": 0.10}
    assert sc.PRICES_PER_MTOK[HAIKU] == {"input": 0.10, "output": 0.50,
                                         "cache_write": 0.125, "cache_read": 0.01}
