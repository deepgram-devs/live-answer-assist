"""Engine core: speaker-labeled TranscriptEvents in, CardEvents out (plus DebugEvents in debug
mode).

Runs with no audio and no Deepgram, so tests (or Saga) can feed transcripts directly. No env
reads, no globals, no terminal dependencies: everything comes in through constructor arguments.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from collections import deque
from dataclasses import dataclass, replace
from typing import AsyncIterator, Callable, Iterable, Protocol, Sequence

from dg_link_helper.events import CARD_ANSWER, CardEvent, DebugEvent, TranscriptEvent

log = logging.getLogger("dg_link_helper.core")

LABELS = {"rep": "[Deepgram - Rep]", "customer": "[Customer]"}
LOG_TEXT_CHARS = 60
_LINE_RE = re.compile(r"^\[\s*(Deepgram|Customer)\b[^\]]*\]\s*(.*)$", re.IGNORECASE)


class PipelineResultLike(Protocol):
    """What the core needs from a pipeline run (e.g. engine.answer.PipelineResult).

    In debug mode the core also reads an optional `debug: DebugEvent | None` attribute;
    pipelines without it simply produce no DebugEvents.
    """

    card: CardEvent | None
    reason: str
    timings: dict[str, float]


class Pipeline(Protocol):
    """Turns conversation text + the triggering utterance into at most one card. Never raises.

    `answered` (questions already shown on cards) is passed only when non-empty, so simple
    pipelines that take just (conversation, utterance) keep working until a card is shown.
    """

    async def run(
        self, conversation: str, utterance: str, answered: Sequence[str] | None = None
    ) -> PipelineResultLike: ...


@dataclass(frozen=True)
class CallContext:
    """Optional call context supplied at startup (Phase 2 hook; Phase 1 passes none)."""

    customer_name: str | None = None
    customer_domain: str | None = None
    notes: str | None = None

    def header(self) -> str:
        """A short header for the conversation text, or '' if nothing is set."""
        parts = []
        if self.customer_name:
            parts.append(f"Customer: {self.customer_name}")
        if self.customer_domain:
            parts.append(f"Domain: {self.customer_domain}")
        if self.notes:
            parts.append(f"Notes: {self.notes}")
        if not parts:
            return ""
        return "# Call context\n" + "\n".join(parts)


@dataclass(frozen=True)
class _Job:
    """A customer utterance waiting for (or in) the pipeline."""

    utterance: str
    conversation: str
    received: float


_DONE = object()


def _short(text: str) -> str:
    """Truncate text for INFO logs."""
    return text if len(text) <= LOG_TEXT_CHARS else text[: LOG_TEXT_CHARS - 3] + "..."


class Core:
    """Detects customer questions on utterance end and runs the card pipeline.

    One pipeline run at a time. Customer utterances that arrive while a run is in flight are
    coalesced: only the newest is kept and run next. Use one Core per call.

    `observer` (optional) sees every transcript event, interim ones included, right after the
    core has handled it (e.g. `engine.search.CallSearch.observe` narrows the docs search while
    the customer talks). It must be fast and synchronous; an error in it is logged and ignored.

    `debug` (off by default): pass the pipeline's DebugEvent for each utterance it handled
    through to the output, right after that utterance's card (if any). The pipeline must be
    built with debug on too; with debug off the core never emits a DebugEvent.
    """

    def __init__(
        self,
        pipeline: Pipeline,
        *,
        context: CallContext | None = None,
        max_turns: int = 12,
        max_context_chars: int = 4000,
        clock: Callable[[], float] = time.monotonic,
        min_question_chars: int = 0,
        max_answered: int = 5,
        observer: Callable[[TranscriptEvent], None] | None = None,
        debug: bool = False,
    ) -> None:
        if max_turns < 1 or max_context_chars < 1:
            raise ValueError("max_turns and max_context_chars must be >= 1")
        if max_answered < 0:
            raise ValueError("max_answered must be >= 0")
        self._pipeline = pipeline
        self._context = context
        self.max_context_chars = max_context_chars
        self.min_question_chars = min_question_chars
        self._clock = clock
        self._turns: deque[str] = deque(maxlen=max_turns)
        # Questions of cards already shown in this call (newest last), so they aren't repeated.
        self._answered: deque[str] = deque(maxlen=max_answered)
        self._pending: _Job | None = None
        self._input_done = False
        self._observer = observer
        self.debug = debug

    # ---------- context ----------

    def _add_turn(self, speaker: str, text: str) -> None:
        """Append a labeled turn; drop oldest turns beyond the char budget."""
        prefix = f"{LABELS[speaker]} "
        line = prefix + text
        if len(line) > self.max_context_chars:
            budget = self.max_context_chars - len(prefix)
            # Keep the speaker label and cut only the oldest part of the text.
            line = prefix + text[-budget:] if budget > 0 else line[-self.max_context_chars:]
        self._turns.append(line)
        while len(self._turns) > 1 and self._turns_chars() > self.max_context_chars:
            self._turns.popleft()

    def _turns_chars(self) -> int:
        return sum(len(t) for t in self._turns) + max(len(self._turns) - 1, 0)

    def answered(self) -> list[str]:
        """Questions already shown on cards in this call (oldest first, bounded)."""
        return list(self._answered)

    def conversation(self) -> str:
        """The current conversation text passed to the pipeline (header + recent turns)."""
        body = "\n".join(self._turns)
        header = self._context.header() if self._context else ""
        return f"{header}\n\n{body}" if header else body

    # ---------- intake ----------

    def _on_event(self, event: TranscriptEvent) -> _Job | None:
        """Update context; return a job if this event should trigger the pipeline."""
        if not event.utterance_end:
            return None  # interim and segment events are ignored
        text = event.text.strip()
        if not text:
            return None
        received = self._clock()
        self._add_turn(event.speaker, text)
        if event.speaker != "customer":
            return None
        if len(text) < self.min_question_chars:
            log.info("no card: reason=too_short utterance=%r", _short(text))
            return None
        return _Job(utterance=text, conversation=self.conversation(), received=received)

    async def _intake(self, events: AsyncIterator[TranscriptEvent], wake: asyncio.Event) -> None:
        try:
            async for event in events:
                job = self._on_event(event)
                if job is not None:
                    if self._pending is not None:
                        log.info(
                            "coalesced: dropping pending utterance=%r for newer one",
                            _short(self._pending.utterance),
                        )
                    self._pending = job
                    wake.set()
                self._observe(event)
        finally:
            self._input_done = True
            wake.set()

    def _observe(self, event: TranscriptEvent) -> None:
        """Pass the event to the observer (after the job, if any, is queued)."""
        if self._observer is None:
            return
        try:
            self._observer(event)
        except Exception as exc:  # an observer never breaks the call
            log.warning("transcript observer error: %s", type(exc).__name__)

    # ---------- pipeline worker ----------

    async def _process(self, job: _Job) -> list[CardEvent | DebugEvent]:
        """Run the pipeline for one utterance; log timings; set latency on the card.

        Returns the card (if any), then the DebugEvent in debug mode.
        """
        debug: DebugEvent | None = None
        try:
            answered = self.answered()
            if answered:
                result = await self._pipeline.run(
                    job.conversation, job.utterance, answered=answered
                )
            else:
                result = await self._pipeline.run(job.conversation, job.utterance)
            card, reason, timings = result.card, self._log_reason(result), dict(result.timings)
            if self.debug:
                debug = getattr(result, "debug", None)
        except Exception as exc:  # the pipeline should never raise; be defensive anyway
            log.warning("pipeline error: %s", type(exc).__name__)
            card, reason, timings = None, "error", {}
            if self.debug:
                debug = DebugEvent(id=uuid.uuid4().hex, utterance=job.utterance,
                                   outcome="error", reason="error")
        latency_ms = round((self._clock() - job.received) * 1000.0, 1)
        events: list[CardEvent | DebugEvent] = []
        log.info(
            "card timing: reason=%s retrieve_ms=%s writer_ms=%s checks_ms=%s critic_ms=%s "
            "total_ms=%s latency_ms=%s",
            reason,
            timings.get("retrieve_ms"),
            timings.get("writer_ms"),
            timings.get("checks_ms"),
            timings.get("critic_ms"),
            timings.get("total_ms"),
            latency_ms,
        )
        if card is None:
            log.info("no card: reason=%s utterance=%r", reason, _short(job.utterance))
        else:
            events.append(self._shown(card, reason, latency_ms))
        if debug is not None:
            events.append(replace(debug, timings={**debug.timings, "latency_ms": latency_ms}))
        return events

    def _log_reason(self, result: object) -> str:
        """The pipeline's reason for logs: without debug (and below -vv), its codes-only
        `log_reason` when it has one, so no draft text or rejected URL reaches INFO logs."""
        reason = getattr(result, "reason", "")
        if self.debug or log.isEnabledFor(logging.DEBUG):
            return reason
        return getattr(result, "log_reason", "") or reason

    def _shown(self, card: CardEvent, reason: str, latency_ms: float) -> CardEvent:
        """The card with its real latency; remembers answered questions."""
        shown = replace(card, latency_ms=latency_ms)
        # A no_answer redirect is not an answer: if the customer asks again (e.g. rephrased),
        # the writer may still answer it, so it never goes on the "already answered" list.
        if shown.kind == CARD_ANSWER and shown.question.strip():
            self._answered.append(shown.question.strip())
        if shown.kind != CARD_ANSWER:
            log.info("no_answer card: reason=%s ask=%r", reason, shown.ask)
        return shown

    async def _worker(self, wake: asyncio.Event, out: asyncio.Queue) -> None:
        while True:
            await wake.wait()
            wake.clear()
            while self._pending is not None:
                job, self._pending = self._pending, None
                for event in await self._process(job):
                    await out.put(event)
            if self._input_done:
                return

    # ---------- public ----------

    async def run(
        self, events: AsyncIterator[TranscriptEvent]
    ) -> AsyncIterator[CardEvent | DebugEvent]:
        """Consume transcript events and yield cards in completion order.

        In debug mode each handled utterance also yields its DebugEvent, after its card.
        """
        self._pending, self._input_done = None, False
        self._answered.clear()
        wake = asyncio.Event()
        out: asyncio.Queue = asyncio.Queue()
        intake = asyncio.create_task(self._intake(events, wake))
        worker = asyncio.create_task(self._worker(wake, out))

        def _finish(_: asyncio.Task) -> None:
            out.put_nowait(_DONE)

        worker.add_done_callback(_finish)
        try:
            while True:
                item = await out.get()
                if item is _DONE:
                    break
                yield item
            await worker  # surface a worker error first, without waiting on open input
            await intake  # re-raise an input error, if any
        finally:
            for task in (intake, worker):
                if not task.done():
                    task.cancel()
            await asyncio.gather(intake, worker, return_exceptions=True)


def transcript_events_from_text(text: str, *, gap_s: float = 1.0) -> list[TranscriptEvent]:
    """Turn '[Deepgram - X] ...' / '[Customer - Y] ...' lines into utterance_end events.

    Deepgram lines become rep turns, Customer lines customer turns, with increasing start/end
    times (gap_s apart). Blank lines are skipped; any other line raises ValueError.
    """
    events: list[TranscriptEvent] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        match = _LINE_RE.match(line)
        if match is None:
            raise ValueError(f"unrecognized transcript line: {_short(line)!r}")
        speaker = "rep" if match.group(1).lower() == "deepgram" else "customer"
        start = len(events) * gap_s
        events.append(
            TranscriptEvent(
                speaker=speaker,
                text=match.group(2).strip(),
                is_final=True,
                utterance_end=True,
                start=start,
                end=start + gap_s,
            )
        )
    return events


async def aiter_events(events: Iterable[TranscriptEvent]) -> AsyncIterator[TranscriptEvent]:
    """Wrap a plain iterable of events as an async iterator (handy for tests and Saga feeding)."""
    for event in events:
        yield event
