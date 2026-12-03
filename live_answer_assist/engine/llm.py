"""Thin LLM interface so the engine can use Anthropic in production and fakes in tests."""

from __future__ import annotations

import logging
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Iterable, Protocol

log = logging.getLogger("live_answer_assist.llm")

SystemPrompt = str | list[dict[str, Any]]
STOP_END_TURN = "end_turn"
STOP_MAX_TOKENS = "max_tokens"
STOP_SEQUENCE = "stop_sequence"
# Stop reasons meaning "the model finished its answer"; anything else (max_tokens, refusal,
# pause_turn, ...) means the text must not be used. None = unknown (e.g. simple clients).
FINISHED_STOP_REASONS = frozenset({STOP_END_TURN, STOP_SEQUENCE, None})

# "Thinking off" is spelled differently per model: Sonnet 5.x rejects {"type": "disabled"}
# Sonnet 5.5 rejects {"type": "disabled"} (400, "send between_tools instead"); Haiku 5.5
# (and Sonnet 5) accept it and Haiku rejects {"type": "between_tools"}. Both turn thinking
# off; with no tools in the request the reply is text blocks only. Rule: model ids starting
# with a prefix below get between_tools, every other model keeps disabled. Only Haiku 5.5
# and Sonnet 5.5 are supported thinking-off models in this app (Opus 5.5 and Fable always
# think and reject "disabled"; they are deliberately not handled here).
THINKING_DISABLED_TYPE = "disabled"
THINKING_BETWEEN_TOOLS_TYPE = "between_tools"
THINKING_OFF_TYPES = frozenset({THINKING_DISABLED_TYPE, THINKING_BETWEEN_TOOLS_TYPE})
BETWEEN_TOOLS_MODEL_PREFIXES = ("claude-sonnet-5-5",)


class _AutoThinking:
    """Sentinel type: "send this model's thinking-off value" (see `thinking_off`)."""

    def __repr__(self) -> str:
        return "AUTO_THINKING"


# Default for thinking constructor args: resolved per model by `resolve_thinking`.
AUTO_THINKING = _AutoThinking()
ThinkingArg = dict[str, Any] | None | _AutoThinking


def thinking_off(model: str) -> dict[str, Any]:
    """The `thinking` value that turns thinking off for `model` (a fresh dict).

    Supported thinking-off models: Haiku 5.5 (disabled) and Sonnet 5.5 (between_tools).
    """
    if model.startswith(BETWEEN_TOOLS_MODEL_PREFIXES):
        return {"type": THINKING_BETWEEN_TOOLS_TYPE}
    return {"type": THINKING_DISABLED_TYPE}


def resolve_thinking(thinking: ThinkingArg, model: str) -> dict[str, Any] | None:
    """AUTO_THINKING -> `thinking_off(model)`; an explicit value (or None) wins, copied."""
    if isinstance(thinking, _AutoThinking):
        return thinking_off(model)
    return dict(thinking) if thinking is not None else None


def is_thinking_off(thinking: dict[str, Any] | None) -> bool:
    """True if `thinking` explicitly turns thinking off (disabled or between_tools)."""
    return bool(thinking) and thinking.get("type") in THINKING_OFF_TYPES


@dataclass(frozen=True)
class LlmResult:
    """Text output, why the model stopped (e.g. "end_turn", "max_tokens") and token usage.

    Token counts come from the response's `usage` (None if unknown, e.g. fakes).
    """

    text: str
    stop_reason: str | None = STOP_END_TURN
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    cache_read_input_tokens: int | None = None

    @property
    def truncated(self) -> bool:
        """True if the output was cut off by the max_tokens limit."""
        return self.stop_reason == STOP_MAX_TOKENS

    @property
    def finished(self) -> bool:
        """True if the model finished normally (end_turn, stop_sequence or unknown)."""
        return self.stop_reason in FINISHED_STOP_REASONS


@dataclass
class LlmTally:
    """LLM calls and token usage of one unit of work (counts only, never content).

    `calls` counts calls started, `finished` those that returned a response; the difference
    is calls cut off in flight (e.g. cancelled), whose tokens are unknown. Unknown token
    counts (None, e.g. fakes) count as 0.
    """

    calls: int = 0
    finished: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0

    @property
    def in_flight(self) -> int:
        """Calls started that never returned a response."""
        return self.calls - self.finished

    def record(self, result: LlmResult) -> None:
        """Count one finished call and its token usage."""
        self.finished += 1
        self.input_tokens += result.input_tokens or 0
        self.output_tokens += result.output_tokens or 0
        self.cache_creation_input_tokens += result.cache_creation_input_tokens or 0
        self.cache_read_input_tokens += result.cache_read_input_tokens or 0

    @classmethod
    def total(cls, tallies: Iterable[LlmTally]) -> LlmTally:
        """The sum of `tallies`."""
        out = cls()
        for tally in tallies:
            out.calls += tally.calls
            out.finished += tally.finished
            out.input_tokens += tally.input_tokens
            out.output_tokens += tally.output_tokens
            out.cache_creation_input_tokens += tally.cache_creation_input_tokens
            out.cache_read_input_tokens += tally.cache_read_input_tokens
        return out


# The tally `complete_with_meta` counts into (None = not counted). Set it inside a task to
# count that task's calls only, e.g. the core's speculative card runs (T46).
LLM_TALLY: ContextVar[LlmTally | None] = ContextVar("live_answer_assist_llm_tally", default=None)


class LlmClient(Protocol):
    """Anything that can turn a system prompt + user message into text."""

    async def complete(
        self,
        *,
        model: str,
        system: SystemPrompt,
        user: str,
        max_tokens: int,
        thinking: dict[str, Any] | None = None,
        effort: str | None = None,
    ) -> str:
        """Return the model's text output (text blocks joined, other blocks ignored).

        `thinking` (e.g. `{"type": "disabled"}`) and `effort` (e.g. `"low"`) are optional;
        None means "use the model's default".
        """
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
    (optionally with `"ttl": "1h"`) to enable prompt caching on the static knowledge block.
    It is passed through unchanged.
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
        self,
        *,
        model: str,
        system: SystemPrompt,
        user: str,
        max_tokens: int,
        thinking: dict[str, Any] | None = None,
        effort: str | None = None,
    ) -> str:
        """Send one user message and return the joined text output ('' if there is none)."""
        result = await self.complete_with_meta(
            model=model,
            system=system,
            user=user,
            max_tokens=max_tokens,
            thinking=thinking,
            effort=effort,
        )
        return result.text

    async def complete_with_meta(
        self,
        *,
        model: str,
        system: SystemPrompt,
        user: str,
        max_tokens: int,
        thinking: dict[str, Any] | None = None,
        effort: str | None = None,
    ) -> LlmResult:
        """Like `complete`, but also return the response's stop_reason."""
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        if thinking is not None:
            kwargs["thinking"] = thinking
        if effort is not None:
            kwargs["output_config"] = {"effort": effort}
        response = await self._client.messages.create(**kwargs)
        content = getattr(response, "content", None)
        usage = _usage_counts(getattr(response, "usage", None))
        stop_reason = getattr(response, "stop_reason", None)
        blocks = [getattr(block, "type", None) for block in content or []]
        # Cache token counts are logged once per call, role-labeled, by the card pipeline.
        log.info(
            "llm usage: model=%s input=%s output=%s stop_reason=%s blocks=%s",
            model,
            usage["input"],
            usage["output"],
            stop_reason,
            blocks,
        )
        text = join_text_blocks(content)
        if not text:
            log.warning(
                "llm returned no text: model=%s stop_reason=%s blocks=%s output_tokens=%s",
                model,
                stop_reason,
                blocks,
                usage["output"],
            )
        return LlmResult(
            text=text,
            stop_reason=stop_reason,
            input_tokens=usage["input"],
            output_tokens=usage["output"],
            cache_creation_input_tokens=usage["cache_creation"],
            cache_read_input_tokens=usage["cache_read"],
        )


async def complete_with_meta(llm: LlmClient, **kwargs: Any) -> LlmResult:
    """Call `llm.complete_with_meta` if it exists, else `llm.complete` (stop_reason end_turn).

    Lets simple clients implement only `complete` and still work with callers that need
    to know whether the output was truncated. Counts the call into `LLM_TALLY`, if set.
    """
    tally = LLM_TALLY.get()
    if tally is not None:
        tally.calls += 1
    method = getattr(llm, "complete_with_meta", None)
    if method is not None:
        result = await method(**kwargs)
    else:
        result = LlmResult(text=await llm.complete(**kwargs))
    if tally is not None:
        tally.record(result)
    return result


def _usage_counts(usage: Any) -> dict[str, Any]:
    """Token counts from an SDK `usage` object (None where missing); never any content."""
    return {
        "input": getattr(usage, "input_tokens", None),
        "cache_creation": getattr(usage, "cache_creation_input_tokens", None),
        "cache_read": getattr(usage, "cache_read_input_tokens", None),
        "output": getattr(usage, "output_tokens", None),
    }
