"""Tests for AnthropicLlm using a fake inner client (no network)."""

import asyncio
from types import SimpleNamespace

import pytest

from live_answer_assist.engine.llm import (
    AnthropicLlm,
    LlmConfigError,
    LlmResult,
    complete_with_meta,
    join_text_blocks,
)

SECRET = "sk-ant-test-SECRET-123"


class FakeMessages:
    def __init__(self, content: list, exc: Exception | None = None) -> None:
        self.content = content
        self.exc = exc
        self.kwargs: dict | None = None

    async def create(self, **kwargs):
        self.kwargs = kwargs
        if self.exc is not None:
            raise self.exc
        return SimpleNamespace(content=self.content)


def _client(content: list, exc: Exception | None = None) -> SimpleNamespace:
    return SimpleNamespace(messages=FakeMessages(content, exc))


def _block(type_: str, **kw) -> SimpleNamespace:
    return SimpleNamespace(type=type_, **kw)


def test_passes_arguments_through_and_returns_text() -> None:
    client = _client([_block("text", text="Hello there.")])
    llm = AnthropicLlm(SECRET, client=client)
    out = asyncio.run(llm.complete(model="m-1", system="sys", user="hi", max_tokens=42))
    assert out == "Hello there."
    assert client.messages.kwargs == {
        "model": "m-1",
        "max_tokens": 42,
        "system": "sys",
        "messages": [{"role": "user", "content": "hi"}],
    }


def test_joins_only_text_blocks() -> None:
    content = [
        _block("thinking", thinking="secret reasoning"),
        _block("text", text="Part one. "),
        _block("tool_use", name="x"),
        _block("text", text="Part two.  "),
    ]
    llm = AnthropicLlm(SECRET, client=_client(content))
    out = asyncio.run(llm.complete(model="m", system="s", user="u", max_tokens=10))
    assert out == "Part one. Part two."


def test_join_text_blocks_handles_empty() -> None:
    assert join_text_blocks(None) == ""
    assert join_text_blocks([]) == ""


def test_list_system_with_cache_control_passed_unchanged() -> None:
    system = [
        {"type": "text", "text": "instructions"},
        {"type": "text", "text": "knowledge", "cache_control": {"type": "ephemeral"}},
    ]
    client = _client([_block("text", text="ok")])
    llm = AnthropicLlm(SECRET, client=client)
    asyncio.run(llm.complete(model="m", system=system, user="u", max_tokens=5))
    assert client.messages.kwargs["system"] is system
    assert client.messages.kwargs["system"][1]["cache_control"] == {"type": "ephemeral"}


@pytest.mark.parametrize("bad", ["", "   ", None])
def test_empty_key_rejected(bad) -> None:
    with pytest.raises(LlmConfigError) as info:
        AnthropicLlm(bad)
    assert "API key" in str(info.value)


def test_key_never_in_repr_or_str() -> None:
    llm = AnthropicLlm(SECRET, client=_client([]))
    assert SECRET not in repr(llm)
    assert SECRET not in str(llm)


def test_key_not_in_exception_text() -> None:
    client = _client([], exc=RuntimeError("upstream failure"))
    llm = AnthropicLlm(SECRET, client=client)
    with pytest.raises(RuntimeError) as info:
        asyncio.run(llm.complete(model="m", system="s", user="u", max_tokens=5))
    assert SECRET not in str(info.value)
    assert SECRET not in repr(info.value)


def test_builds_real_async_client_without_network() -> None:
    llm = AnthropicLlm(SECRET, timeout_s=3.0, max_retries=1)
    inner = llm._client
    assert type(inner).__name__ == "AsyncAnthropic"
    assert inner.max_retries == 1
    assert inner.timeout == 3.0
    assert SECRET not in repr(llm)


# ---------- thinking / effort / empty-output logging ----------

class SdkMessages:
    """Fake `messages` returning an SDK-shaped response (content, stop_reason, usage)."""

    def __init__(self, response: SimpleNamespace) -> None:
        self.response = response
        self.kwargs: dict | None = None

    async def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def _usage(output: int = 7, cache_read: int = 0, cache_creation: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        input_tokens=11,
        cache_creation_input_tokens=cache_creation,
        cache_read_input_tokens=cache_read,
        output_tokens=output,
    )


def _sdk_llm(content: list, stop_reason: str = "end_turn", usage=None):
    response = SimpleNamespace(
        content=content, stop_reason=stop_reason, usage=usage or _usage()
    )
    messages = SdkMessages(response)
    return AnthropicLlm(SECRET, client=SimpleNamespace(messages=messages)), messages


def test_thinking_and_effort_forwarded_when_given() -> None:
    llm, messages = _sdk_llm([_block("text", text="ok")])
    asyncio.run(llm.complete(model="m", system="s", user="u", max_tokens=5,
                             thinking={"type": "disabled"}, effort="low"))
    assert messages.kwargs["thinking"] == {"type": "disabled"}
    assert messages.kwargs["output_config"] == {"effort": "low"}
    assert "effort" not in messages.kwargs


def test_thinking_and_effort_omitted_by_default() -> None:
    llm, messages = _sdk_llm([_block("text", text="ok")])
    asyncio.run(llm.complete(model="m", system="s", user="u", max_tokens=5))
    assert "thinking" not in messages.kwargs
    assert "output_config" not in messages.kwargs


def test_only_thinking_blocks_returns_empty_and_warns(caplog) -> None:
    content = [_block("thinking", thinking=""), _block("thinking", thinking="")]
    llm, _ = _sdk_llm(content, stop_reason="max_tokens", usage=_usage(output=400))
    with caplog.at_level("INFO", logger="live_answer_assist.llm"):
        out = asyncio.run(llm.complete(model="m", system="SYSTEM-PROMPT",
                                       user="USER-PROMPT", max_tokens=400))
    assert out == ""
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    msg = warnings[0].getMessage()
    assert warnings[0].name == "live_answer_assist.llm"
    assert "stop_reason=max_tokens" in msg
    assert "['thinking', 'thinking']" in msg
    assert "output_tokens=400" in msg
    for record in caplog.records:
        text = record.getMessage()
        assert "SYSTEM-PROMPT" not in text and "USER-PROMPT" not in text
        assert SECRET not in text


def test_usage_logged_at_info_without_warning(caplog) -> None:
    llm, _ = _sdk_llm([_block("text", text="hi")],
                      usage=_usage(output=3, cache_read=900, cache_creation=0))
    with caplog.at_level("INFO", logger="live_answer_assist.llm"):
        assert asyncio.run(llm.complete(model="m", system="s", user="u", max_tokens=5)) == "hi"
    infos = [r.getMessage() for r in caplog.records if r.levelname == "INFO"]
    assert any("input=11" in m and "output=3" in m and "stop_reason=end_turn" in m
               and "blocks=['text']" in m for m in infos)
    # cache tokens are logged once per call by the pipeline (role-labeled), not here
    assert not any("cache_" in m for m in infos)
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_missing_usage_and_stop_reason_tolerated() -> None:
    llm = AnthropicLlm(SECRET, client=_client([]))  # response has content only
    assert asyncio.run(llm.complete(model="m", system="s", user="u", max_tokens=5)) == ""


# ---------- complete_with_meta ----------

def test_complete_with_meta_returns_stop_reason() -> None:
    llm, _ = _sdk_llm([_block("text", text="cut off")], stop_reason="max_tokens")
    result = asyncio.run(llm.complete_with_meta(model="m", system="s", user="u", max_tokens=5))
    assert result == LlmResult(
        text="cut off", stop_reason="max_tokens", input_tokens=11, output_tokens=7,
        cache_creation_input_tokens=0, cache_read_input_tokens=0,
    )
    assert result.truncated


def test_complete_with_meta_returns_cache_token_usage() -> None:
    llm, _ = _sdk_llm([_block("text", text="ok")],
                      usage=_usage(output=3, cache_read=900, cache_creation=1200))
    result = asyncio.run(llm.complete_with_meta(model="m", system="s", user="u", max_tokens=5))
    assert result.cache_read_input_tokens == 900
    assert result.cache_creation_input_tokens == 1200
    assert (result.input_tokens, result.output_tokens) == (11, 3)


def test_complete_with_meta_missing_usage_gives_none() -> None:
    llm = AnthropicLlm(SECRET, client=_client([_block("text", text="ok")]))
    result = asyncio.run(llm.complete_with_meta(model="m", system="s", user="u", max_tokens=5))
    assert result.cache_read_input_tokens is None
    assert result.cache_creation_input_tokens is None


def test_complete_returns_text_only() -> None:
    llm, _ = _sdk_llm([_block("text", text="done")])
    assert asyncio.run(llm.complete(model="m", system="s", user="u", max_tokens=5)) == "done"


def test_module_helper_falls_back_to_complete() -> None:
    class Plain:
        async def complete(self, **kwargs) -> str:
            return "plain"

    result = asyncio.run(complete_with_meta(Plain(), model="m", system="s", user="u",
                                            max_tokens=5))
    assert result == LlmResult(text="plain", stop_reason="end_turn")
    assert not result.truncated


def test_module_helper_prefers_complete_with_meta() -> None:
    llm, _ = _sdk_llm([_block("text", text="x")], stop_reason="max_tokens")
    result = asyncio.run(complete_with_meta(llm, model="m", system="s", user="u",
                                            max_tokens=5))
    assert result.truncated


@pytest.mark.parametrize("stop,finished", [
    ("end_turn", True), ("stop_sequence", True), (None, True),
    ("max_tokens", False), ("refusal", False), ("pause_turn", False), ("tool_use", False),
])
def test_llm_result_finished(stop, finished) -> None:
    result = LlmResult(text="x", stop_reason=stop)
    assert result.finished is finished
    assert result.truncated is (stop == "max_tokens")
