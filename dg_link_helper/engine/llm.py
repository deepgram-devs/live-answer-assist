"""Thin LLM interface so the engine can use Anthropic in production and fakes in tests."""

from __future__ import annotations

from typing import Any, Protocol

SystemPrompt = str | list[dict[str, Any]]


class LlmClient(Protocol):
    """Anything that can turn a system prompt + user message into text."""

    async def complete(
        self, *, model: str, system: SystemPrompt, user: str, max_tokens: int
    ) -> str:
        """Return the model's text output (text blocks joined, other blocks ignored)."""
        ...


class LlmConfigError(ValueError):
    """Raised when the LLM client is misconfigured (e.g. missing API key)."""


def join_text_blocks(content: Any) -> str:
    """Join the text of all `type == "text"` blocks; skip thinking/tool/other blocks."""
    parts = [
        getattr(block, "text", "")
        for block in content or []
        if getattr(block, "type", None) == "text"
    ]
    return "".join(parts).strip()


class AnthropicLlm:
    """`LlmClient` backed by `anthropic.AsyncAnthropic`.

    `system` may be a plain string or a list of text blocks, e.g.
    `[{"type": "text", "text": knowledge, "cache_control": {"type": "ephemeral"}}]`
    to enable prompt caching on the static knowledge block. It is passed through unchanged.
    """

    def __init__(
        self,
        api_key: str,
        *,
        timeout_s: float = 10.0,
        max_retries: int = 1,
        client: Any = None,
    ) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise LlmConfigError("Anthropic API key is missing or empty.")
        if client is None:
            import anthropic

            client = anthropic.AsyncAnthropic(
                api_key=api_key, timeout=timeout_s, max_retries=max_retries
            )
        self._client = client
        self.timeout_s = timeout_s
        self.max_retries = max_retries

    def __repr__(self) -> str:
        return (
            f"AnthropicLlm(timeout_s={self.timeout_s!r}, "
            f"max_retries={self.max_retries!r})"
        )

    __str__ = __repr__

    async def complete(
        self, *, model: str, system: SystemPrompt, user: str, max_tokens: int
    ) -> str:
        """Send one user message and return the joined text output."""
        response = await self._client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return join_text_blocks(getattr(response, "content", None))
