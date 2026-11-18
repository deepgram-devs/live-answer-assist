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
from dataclasses import dataclass, field, replace
from typing import AsyncIterator, Awaitable, Callable, Iterable, Protocol, Sequence

from dg_link_helper.events import CARD_ANSWER, CardEvent, DebugEvent, TranscriptEvent

log = logging.getLogger("dg_link_helper.core")

LABELS = {"rep": "[Deepgram - Rep]", "customer": "[Customer]"}
LOG_TEXT_CHARS = 60
_LINE_RE = re.compile(r"^\[\s*(Deepgram|Customer)\b[^\]]*\]\s*(.*)$", re.IGNORECASE)

# Split questions (T42): what the app uses. The core's own defaults keep both off.
DEFAULT_HOLD_S = 1.0
DEFAULT_MERGE_GAP_S = 2.0
# A flushed held fragment older than this is dropped once a newer job is queued (T42c).
DEFAULT_MAX_KEPT_AGE_S = 5.0
_SENTENCE_END = ".?!\u3002\uff1f\uff01"  # . ? ! and their full-width forms
_TRAILING = "\"'\u201d\u2019\u00bb)]}"  # closing quotes/brackets after the punctuation

# Rep backchannels: a short acknowledgement while the customer pauses doesn't end their turn.
# General acknowledgement vocabulary only. "yes" is in: said mid-turn it just signals "go on".
# "no" is out: a bare "no" usually answers the customer, who then changes what they say next,
# so it ends their turn like any other rep reply.
BACKCHANNEL_MAX_WORDS = 2
_ACK_WORDS = frozenset({
    "mm", "mmm", "mhm", "mhmm", "mmhm", "mmhmm", "mm-hm", "mm-hmm", "hm", "hmm", "uh-huh",
    "uhhuh", "huh", "uh", "um", "er", "ah", "oh", "yeah", "yes", "yep", "yup", "ok", "okay",
    "sure", "right", "alright", "cool", "gotcha", "nice", "great", "perfect", "exactly",
    "totally", "absolutely", "interesting", "true", "thanks",
})
# Fixed acknowledgement phrases, matched whole; the only backchannels allowed 3 words.
_ACK_PHRASES = frozenset({
    "got it", "i see", "thank you", "makes sense", "no worries", "of course", "sounds good",
    "that makes sense",
})
_TOKEN_PUNCT = ".,!;:\u2026\"'\u201c\u201d\u2018\u2019()-"


def ends_sentence(text: str) -> bool:
    """True if `text` ends in closing punctuation (. ? !), ignoring trailing quotes/brackets.

    A trailing ellipsis ("so is that gonna...") means the speaker trailed off: not closed.
    """
    tail = text.strip().rstrip(_TRAILING).rstrip()
    if not tail or tail.endswith(("...", "\u2026")):
        return False
    return tail[-1] in _SENTENCE_END


def is_backchannel(text: str) -> bool:
    """True if `text` is only a short acknowledgement or filler ("mm-hm", "sure", "okay, yeah"):
    at most BACKCHANNEL_MAX_WORDS acknowledgement words or one fixed phrase ("makes sense"),
    never with a question mark."""
    if "?" in text or "\uff1f" in text:
        return False
    words = [w.strip(_TOKEN_PUNCT) for w in text.lower().split()]
    words = [w for w in words if w]
    if not words:
        return False
    if " ".join(words) in _ACK_PHRASES:
        return True
    return len(words) <= BACKCHANNEL_MAX_WORDS and all(w in _ACK_WORDS for w in words)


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
    seq: int = 0
    fragments: tuple[str, ...] = ()
    # Earlier jobs of the same customer turn: (seq, number of fragments they covered).
    chain: tuple[tuple[int, int], ...] = ()
    keep: bool = False  # a held fragment flushed when its turn closed: never coalesced away


@dataclass
class _Turn:
    """The open customer turn: finalized fragments that may still get a continuation."""

    fragments: list[str]
    end: float  # transcript end time (s) of the last fragment
    received: float  # clock time the last fragment's utterance end arrived
    held: bool = False  # waiting for a continuation, not yet sent to the pipeline
    sent: list[tuple[int, int]] = field(default_factory=list)
    after: int = 0  # context lines (rep backchannels) added after the turn's own line


_DONE = object()


def _short(text: str) -> str:
    """Truncate text for INFO logs."""
    return text if len(text) <= LOG_TEXT_CHARS else text[: LOG_TEXT_CHARS - 3] + "..."


class Core:
    """Detects customer questions on utterance end and runs the card pipeline.

    One pipeline run at a time. Customer utterances that arrive while a run is in flight are
    coalesced: only the newest is kept and run next (a flushed held fragment, see below, may
    be kept too and runs first). Use one Core per call.

    `observer` (optional) sees every transcript event, interim ones included, right after the
    core has handled it (e.g. `engine.search.CallSearch.observe` narrows the docs search while
    the customer talks). It must be fast and synchronous; an error in it is logged and ignored.

    `debug` (off by default): pass the pipeline's DebugEvent for each utterance it handled
    through to the output, right after that utterance's card (if any). The pipeline must be
    built with debug on too; with debug off the core never emits a DebugEvent.

    Split questions (off by default; the app turns them on): with `merge_gap_s` set,
    consecutive customer utterances with no rep turn between them and a transcript gap of at
    most `merge_gap_s` seconds form one turn, sent to the pipeline as the joined text. With
    `hold_s` > 0, a customer utterance without closing punctuation waits up to `hold_s`
    seconds (extended while the customer is still talking) for its continuation before it is
    sent; punctuated utterances are never held. If an earlier part of the turn was already
    sent: its continuation is sent as the joined text, unless that earlier part already got a
    card (answer or redirect), in which case only the new part is sent (no duplicate card).
    A held fragment is not dropped by its own turn closing: a rep turn, a too-long gap or the
    end of input sends it (a "kept" job). Each kept job ahead of the newest question adds a
    full pipeline run to that question's latency, so when a newer job is queued, at most one
    kept job stays ahead of it (the newest), and only if it was received at most
    `max_kept_age_s` seconds ago; the rest are dropped (logged, no text). A kept job that is the
    newest pending work is never dropped. A short rep acknowledgement (`is_backchannel`, e.g.
    "mm-hm", "sure") doesn't end the customer's turn; it still goes into the context, and the
    merged customer line moves after it. Context lines are ordered by when each entered the
    context: a rep line at its utterance end, the merged customer line at the utterance end of
    its latest fragment. That is roughly, not exactly, the order in which they were spoken.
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
        hold_s: float = 0.0,
        merge_gap_s: float | None = None,
        sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
        max_kept_age_s: float = DEFAULT_MAX_KEPT_AGE_S,
    ) -> None:
        if max_turns < 1 or max_context_chars < 1:
            raise ValueError("max_turns and max_context_chars must be >= 1")
        if max_answered < 0:
            raise ValueError("max_answered must be >= 0")
        if hold_s < 0 or (merge_gap_s is not None and merge_gap_s < 0):
            raise ValueError("hold_s and merge_gap_s must be >= 0")
        if max_kept_age_s < 0:
            raise ValueError("max_kept_age_s must be >= 0")
        if hold_s > 0 and merge_gap_s is None:
            raise ValueError("hold_s needs merge_gap_s (a held fragment is merged)")
        self._pipeline = pipeline
        self._context = context
        self.max_context_chars = max_context_chars
        self.min_question_chars = min_question_chars
        self._clock = clock
        self._turns: deque[str] = deque(maxlen=max_turns)
        # Questions of cards already shown in this call (newest last), so they aren't repeated.
        self._answered: deque[str] = deque(maxlen=max_answered)
        self._pending: list[_Job] = []
        self._input_done = False
        self._observer = observer
        self.debug = debug
        self.hold_s = hold_s
        self.merge_gap_s = merge_gap_s
        self._sleep = sleep
        self.max_kept_age_s = max_kept_age_s
        self._turn: _Turn | None = None
        self._deadline = 0.0
        self._timer: asyncio.Task | None = None
        self._wake: asyncio.Event | None = None
        self._seq = 0
        self._carded: set[int] = set()  # seqs of jobs that showed a card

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

    def _on_event(self, event: TranscriptEvent) -> None:
        """Update context and the open customer turn; send finished turns to the pipeline."""
        text = event.text.strip()
        if event.speaker != "customer":
            if not text:
                return
            backchannel = self._turn is not None and is_backchannel(text)
            if event.is_final and not backchannel:
                self._close_turn()  # a rep turn breaks the merge
            if event.utterance_end:
                self._add_turn(event.speaker, text)
                if self._turn is not None:
                    self._turn.after += 1
            return
        if not event.utterance_end:
            if text and self._turn is not None and self._turn.held:
                self._deadline = self._clock() + self.hold_s  # still talking: wait for final
            return
        if not text:
            return
        received = self._clock()
        turn = self._turn
        if turn is not None and not self._continues(turn, event, received):
            self._close_turn()
            turn = None
        if turn is None:
            turn = _Turn(fragments=[text], end=event.end, received=received)
            self._add_turn("customer", text)
        else:
            turn.fragments.append(text)
            turn.end, turn.received = event.end, received
            self._drop_turn_line(turn)
            self._add_turn("customer", " ".join(turn.fragments))
            turn.after = 0
            log.info("merged customer fragments: %d parts", len(turn.fragments))
        if self.merge_gap_s is None:
            self._submit(turn)  # merging off: every utterance stands alone
            return
        self._turn = turn
        if self.hold_s > 0 and not ends_sentence(text):
            turn.held = True
            self._deadline = received + self.hold_s
            self._start_timer()
        else:
            self._submit(turn)

    def _continues(self, turn: _Turn, event: TranscriptEvent, received: float) -> bool:
        """True if `event` continues the open turn: gap by transcript times when the events
        carry them, else by arrival time."""
        if event.end > 0 and turn.end > 0:
            gap = event.start - turn.end
        else:
            gap = received - turn.received
        return self.merge_gap_s is not None and gap <= self.merge_gap_s

    def _drop_turn_line(self, turn: _Turn) -> None:
        """Remove the turn's context line (only rep backchannels can follow it)."""
        index = len(self._turns) - 1 - turn.after
        if index >= 0:  # else the char budget already dropped it
            del self._turns[index]

    def _close_turn(self) -> None:
        """End the open turn; a held fragment is sent, never dropped."""
        turn, self._turn = self._turn, None
        if turn is not None and turn.held:
            self._submit(turn, keep=True)

    def _submit(self, turn: _Turn, keep: bool = False) -> None:
        """Queue the turn's joined text as a pipeline job. Newest job wins: queued jobs are
        dropped, except the newest recent flushed held fragment (`keep`), which runs first.

        The turn stays held until the job is queued, so a failure here loses nothing."""
        text = " ".join(turn.fragments)
        if len(text) < self.min_question_chars:
            turn.held = False
            log.info("no card: reason=too_short utterance=%r", _short(text))
            return
        job = _Job(utterance=text, conversation=self.conversation(), received=turn.received,
                   seq=self._seq + 1, fragments=tuple(turn.fragments), chain=tuple(turn.sent),
                   keep=keep)
        kept: list[_Job] = []
        for old in self._pending:
            if any(seq == old.seq for seq, _ in job.chain):
                log.info("merged: pending fragment superseded by its continuation")
            elif old.keep:
                kept.append(old)
            else:
                log.info("coalesced: dropping pending utterance=%r for newer one",
                         _short(old.utterance))
        self._pending = [*self._cap_kept(kept), job]
        self._seq = job.seq
        turn.sent.append((job.seq, len(turn.fragments)))
        turn.held = False
        if self._wake is not None:
            self._wake.set()

    def _cap_kept(self, kept: list[_Job]) -> list[_Job]:
        """Of the kept jobs ahead of a newer job: only the newest, and only if recent."""
        now = self._clock()
        for old in kept[:-1]:
            log.info("dropped kept fragment: reason=newer_kept")
        newest = kept[-1:]
        if newest and now - newest[0].received > self.max_kept_age_s:
            log.info("dropped kept fragment: reason=too_old")
            return []
        return newest

    def _start_timer(self) -> None:
        if self._timer is None or self._timer.done():
            self._timer = asyncio.create_task(self._hold_timer())

    async def _hold_timer(self) -> None:
        """Send the held fragment once its deadline passes with no continuation."""
        while self._turn is not None and self._turn.held:
            delay = self._deadline - self._clock()
            if delay <= 0:
                log.info("hold expired: no continuation, sending the fragment as is")
                try:
                    self._submit(self._turn)
                except Exception as exc:  # never silent; the turn stays open for a flush
                    log.warning("hold expiry: could not send the fragment: %s",
                                type(exc).__name__)
                return
            await self._sleep(delay)

    async def _intake(self, events: AsyncIterator[TranscriptEvent], wake: asyncio.Event) -> None:
        try:
            async for event in events:
                self._on_event(event)
                self._observe(event)
        finally:
            if self._timer is not None and not self._timer.done():
                self._timer.cancel()
            self._close_turn()  # end of input: send a held fragment now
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

    def _unanswered_part(self, job: _Job) -> _Job:
        """The job without fragments an earlier job of the same turn already got a card for."""
        done = max((n for seq, n in job.chain if seq in self._carded), default=0)
        if not done:
            return job
        log.info("merge: earlier fragment already has a card; sending only the continuation")
        return replace(job, utterance=" ".join(job.fragments[done:]))

    def _prune_carded(self) -> None:
        """Keep only carded seqs that can still matter: the open turn's and queued jobs'."""
        live = {seq for seq, _ in self._turn.sent} if self._turn is not None else set()
        for job in self._pending:
            live.update(seq for seq, _ in job.chain)
        self._carded &= live

    async def _worker(self, wake: asyncio.Event, out: asyncio.Queue) -> None:
        while True:
            await wake.wait()
            wake.clear()
            while self._pending:
                job = self._unanswered_part(self._pending.pop(0))
                events = await self._process(job)
                if any(isinstance(event, CardEvent) for event in events):
                    self._carded.add(job.seq)
                self._prune_carded()
                for event in events:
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
        self._pending, self._input_done = [], False
        self._answered.clear()
        self._turn, self._timer, self._carded = None, None, set()
        wake = asyncio.Event()
        self._wake = wake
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
            tasks = [t for t in (intake, worker, self._timer) if t is not None]
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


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
