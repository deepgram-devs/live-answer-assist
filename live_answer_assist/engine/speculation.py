"""Deferred state changes for speculative card runs (T46).

A speculative run (started on Flux's eager end of turn) may be cancelled or discarded, so it
must not change per-call state (e.g. the docs search's call topics) while it runs. Code that
would change such state checks `SPECULATIVE_EFFECTS`: when set (only inside a speculative
run's task), it defers the change instead. The core applies the deferred changes only when it
uses the run's result for the committed turn, so the end state equals a normal run's; a
wasted run's changes are simply dropped.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Callable


class DeferredEffects:
    """State changes a speculative run would have made, in order. Each is called with the
    committed turn's utterance (it may differ from the eager text in case/punctuation)."""

    def __init__(self) -> None:
        self._effects: list[Callable[[str], None]] = []

    def defer(self, effect: Callable[[str], None]) -> None:
        self._effects.append(effect)

    def apply(self, utterance: str) -> None:
        """Run every deferred change once, in order (then forget them)."""
        effects, self._effects = self._effects, []
        for effect in effects:
            effect(utterance)

    def __len__(self) -> int:
        return len(self._effects)


# Set only inside a speculative run's task (its own context copy); None everywhere else.
SPECULATIVE_EFFECTS: ContextVar[DeferredEffects | None] = ContextVar(
    "live_answer_assist_speculative_effects", default=None
)


def is_speculative() -> bool:
    """True inside a speculative run's task (e.g. to tag its log lines)."""
    return SPECULATIVE_EFFECTS.get() is not None
