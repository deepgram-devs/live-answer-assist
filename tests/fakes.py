"""Test doubles for the engine's external interfaces (no network, no API keys)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from live_answer_assist.engine.llm import LlmResult
from live_answer_assist.engine.routing import ROUTING_HEADER


CRITIC_CHECK_NAMES = (
    "right_question", "grounded", "speakable", "links_relevant",
    "no_commitments", "honest_uncertainty", "format",
)


def critic_json(score: int = 9, passes: bool = True, issues: list[str] | None = None,
                failed: tuple[str, ...] = ()) -> str:
    """Critic reply in the prompt's JSON shape; all 7 checks true except `failed`."""
    checks = {name: name not in failed for name in CRITIC_CHECK_NAMES}
    return json.dumps(
        {"score": score, "passes": passes, "checks": checks, "issues": issues or []}
    )


def instructions_text(system: Any) -> str:
    """The writer/critic instructions in a pipeline system prompt.

    It is the last prompt-cached block: after the table of contents (if any), before the
    uncached retrieved block (if any).
    The writer's team list (appended by the pipeline, see engine.routing) is left out, so
    tests can compare against the configured instructions.
    """
    cached = [b for b in system if isinstance(b, dict) and "cache_control" in b]
    return cached[-1]["text"].split("\n\n" + ROUTING_HEADER, 1)[0]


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
    Alternatively `handler(call)` computes the reply (it may raise).
    A reply is a str (stop_reason "end_turn") or an `LlmResult` (e.g. to script truncation).
    """

    responses: list[Any] = field(default_factory=list)
    handler: Callable[[LlmCall], str | LlmResult] | None = None
    calls: list[LlmCall] = field(default_factory=list)

    async def complete(self, **kwargs: Any) -> str:
        return (await self.complete_with_meta(**kwargs)).text

    async def complete_with_meta(
        self,
        *,
        model: str,
        system: Any,
        user: str,
        max_tokens: int,
        thinking: dict[str, Any] | None = None,
        effort: str | None = None,
    ) -> LlmResult:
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
            item = self.handler(call)
        else:
            if not self.responses:
                raise AssertionError("FakeLlm got an unexpected call")
            item = self.responses.pop(0)
            if isinstance(item, BaseException):
                raise item
        return item if isinstance(item, LlmResult) else LlmResult(text=item)


def is_redirect(card: Any) -> bool:
    """True for a "No approved answer" card: kind no_answer, no say and no links."""
    return (
        card is not None
        and card.kind == "no_answer"
        and card.say == ""
        and card.links == []
        and bool(card.ask)
    )


def redirects_only(cards: list[Any]) -> bool:
    """True if `cards` is non-empty and every card is a no-draft-content redirect."""
    return bool(cards) and all(is_redirect(card) for card in cards)


def ends_stopped(out: str) -> bool:
    """True if the output ends with "stopping…" then "stopped". The answer cache's hit/miss
    line (printed during shutdown, on by default since T51) may sit between them."""
    lines = out.rstrip().splitlines()
    if lines[-2:] == ["stopping…", "stopped"]:
        return True
    # At most one cache summary line, and only between "stopping…" and "stopped".
    return (len(lines) >= 3 and lines[-3] == "stopping…"
            and lines[-2].startswith("answer cache: ") and lines[-1] == "stopped")


class FakeKeychain:
    """Stands in for the macOS Keychain (live_answer_assist.keychain.KeyStore); in memory only."""

    def __init__(self, values: dict[str, str] | None = None, available: bool = True,
                 fail: bool = False) -> None:
        self.values = dict(values or {})
        self.is_available = available
        self.fail = fail  # every call raises KeychainError (e.g. a locked Keychain)
        self.calls: list[tuple[str, str]] = []  # (method, key name); never values

    def _check(self, method: str, name: str) -> None:
        from live_answer_assist.keychain import KeychainError

        self.calls.append((method, name))
        if self.fail or not self.is_available:
            raise KeychainError(f"could not use the Keychain for {name}")

    def available(self) -> bool:
        return self.is_available

    def get(self, name: str) -> str | None:
        self._check("get", name)
        return self.values.get(name)

    def has(self, name: str) -> bool:
        self._check("has", name)
        return bool(self.values.get(name))

    def set(self, name: str, value: str) -> None:
        self._check("set", name)
        self.values[name] = value

    def delete(self, name: str) -> None:
        self._check("delete", name)
        self.values.pop(name, None)
