"""Test doubles for the engine's external interfaces (no network, no API keys)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class LlmCall:
    """One recorded `FakeLlm.complete` call."""

    model: str
    system: Any
    user: str
    max_tokens: int
    thinking: dict[str, Any] | None = None
    effort: str | None = None


@dataclass
class FakeLlm:
    """Scripted `LlmClient`.

    `responses` items are returned in order; an Exception item is raised instead.
    Alternatively `handler(call) -> str` computes the reply (it may raise).
    """

    responses: list[Any] = field(default_factory=list)
    handler: Callable[[LlmCall], str] | None = None
    calls: list[LlmCall] = field(default_factory=list)

    async def complete(
        self,
        *,
        model: str,
        system: Any,
        user: str,
        max_tokens: int,
        thinking: dict[str, Any] | None = None,
        effort: str | None = None,
    ) -> str:
        call = LlmCall(
            model=model,
            system=system,
            user=user,
            max_tokens=max_tokens,
            thinking=thinking,
            effort=effort,
        )
        self.calls.append(call)
        if self.handler is not None:
            return self.handler(call)
        if not self.responses:
            raise AssertionError("FakeLlm got an unexpected call")
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item
