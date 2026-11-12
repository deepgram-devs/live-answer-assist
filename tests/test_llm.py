"""Tests for AnthropicLlm using a fake inner client (no network)."""

import asyncio
from types import SimpleNamespace

import pytest

from dg_link_helper.engine.llm import AnthropicLlm, LlmConfigError, join_text_blocks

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
