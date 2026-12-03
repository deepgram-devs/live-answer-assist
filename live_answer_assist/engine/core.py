"""Engine core: speaker-labeled TranscriptEvents in, CardEvents out (plus DebugEvents in debug
mode).

Runs with no audio and no Deepgram, so tests (or Saga) can feed transcripts directly. No env
reads, no globals, no terminal dependencies: everything comes in through constructor arguments.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import re
import time
import unicodedata
import uuid
from collections import deque
from dataclasses import dataclass, field, replace
from typing import AsyncIterator, Awaitable, Callable, Iterable, Protocol, Sequence

from live_answer_assist.engine.brief import (  # noqa: F401  (re-exported for callers)
    BRIEF_MAX_LINE_CHARS,
    BRIEF_MAX_LINES,
    clean_brief,
)
from live_answer_assist.engine.llm import LLM_TALLY, LlmTally
from live_answer_assist.engine.speculation import SPECULATIVE_EFFECTS, DeferredEffects
from live_answer_assist.events import (
    CARD_ANSWER,
    TURN_EAGER,
    TURN_END,
    TURN_RESUMED,
    CardEvent,
    DebugEvent,
    TranscriptEvent,
)

log = logging.getLogger("live_answer_assist.core")

LABELS = {"rep": "[Deepgram - Rep]", "customer": "[Customer]"}
LOG_TEXT_CHARS = 60
_LINE_RE = re.compile(r"^\[\s*(Deepgram|Customer)\b[^\]]*\]\s*(.*)$", re.IGNORECASE)

# Split questions (T42): what the app uses. The core's own defaults keep both off.
DEFAULT_HOLD_S = 1.0
DEFAULT_MERGE_GAP_S = 2.0
# A flushed held fragment older than this is dropped once a newer job is queued (T42c).
DEFAULT_MAX_KEPT_AGE_S = 5.0
# Customer lines that leave the recent-turns window stay as "said earlier" context (T43a):
# their total size (chars) and the size of one line.
DEFAULT_MAX_EARLIER_CHARS = 1500
EARLIER_LINE_CHARS = 300
EARLIER_HEADER = "# What the customer said earlier in this call (oldest first)"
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


def _is_edge(char: str) -> bool:
    return char.isspace() or unicodedata.category(char).startswith("P")


def normalize_turn_text(text: str) -> str:
    """Text for comparing an eager (speculative) transcript with the committed one: casefolded,
    whitespace collapsed to single spaces, punctuation stripped from both ends (not inside)."""
    text = " ".join(text.casefold().split())
    start, end = 0, len(text)
    while start < end and _is_edge(text[start]):
        start += 1
    while end > start and _is_edge(text[end - 1]):
        end -= 1
    return text[start:end]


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
    Likewise `brief` (the rep's pre-call notes, `CallContext.brief`) is passed only when set.
    """

    async def run(
        self,
        conversation: str,
        utterance: str,
        answered: Sequence[str] | None = None,
        brief: str | None = None,
    ) -> PipelineResultLike: ...


@dataclass(frozen=True)
class CallContext:
    """Optional call context supplied at startup (Phase 2 hook).

    `brief`: the rep's short pre-call notes (e.g. the customer's use case). Context only, never
    a source of facts: the pipeline gets it as a separate, clearly framed part of the writer
    and critic messages, not in `header()`. The core never logs it.
    """

    customer_name: str | None = None
    customer_domain: str | None = None
    notes: str | None = None
    brief: str | None = None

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
    # A held fragment flushed when its turn closed: not coalesced like other jobs, dropped
    # only by the T42c cap (see Core._cap_kept).
    keep: bool = False


@dataclass
class _Turn:
    """The open customer turn: finalized fragments that may still get a continuation."""

    fragments: list[str]
    end: float  # transcript end time (s) of the last fragment
    received: float  # clock time the last fragment's utterance end arrived
    held: bool = False  # waiting for a continuation, not yet sent to the pipeline
    sent: list[tuple[int, int]] = field(default_factory=list)
    after: int = 0  # context lines (rep backchannels) added after the turn's own line
    in_window: bool = True  # False once the turn's own line left the recent-turns window


_DONE = object()

# What one pipeline run produced: card, log reason, timings, DebugEvent (debug mode only).
_Outcome = tuple["CardEvent | None", str, dict[str, float], "DebugEvent | None"]


@dataclass
class _Spec:
    """A speculative pipeline run for a customer turn Flux probably ended (T46)."""

    key: tuple[str, str, tuple[str, ...]]  # what the run was given (see Core._spec_key)
    task: asyncio.Task
    tally: LlmTally
    effects: DeferredEffects  # state changes applied only if the run is used
    started: float  # clock time the run started


@dataclass
class SpecStats:
    """Speculative runs in one call: started, used for a card, and wasted (cancelled while
    running, or finished but not used) with the LLM calls and tokens the wasted ones spent."""

    started: int = 0
    used: int = 0
    cancelled: int = 0
    discarded: int = 0
    wasted: LlmTally = field(default_factory=LlmTally)

    def summary(self) -> str:
        """One log/status line: counts and token totals only."""
        w = self.wasted
        return (
            f"speculative runs: started={self.started} used={self.used} "
            f"wasted={self.cancelled + self.discarded} (cancelled={self.cancelled} "
            f"discarded={self.discarded}); wasted LLM calls={w.calls} "
            f"(cut off in flight={w.in_flight}), tokens input={w.input_tokens} "
            f"cache_read={w.cache_read_input_tokens} "
            f"cache_write={w.cache_creation_input_tokens} output={w.output_tokens}"
        )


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
    `verbose_reasons` (default: as `debug`): full drop reasons, which may quote draft text or
    URLs, in INFO logs; off, logs get reason codes only.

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

    Earlier context (T43a): the recent-turns window holds `max_turns` lines within
    `max_context_chars`. Customer lines that leave it (except backchannels) are kept, newest
    within `max_earlier_chars` (0 = off), as a short "what the customer said earlier" block
    ahead of the recent turns, so the pipeline can read a question in the customer's setting
    (their model, deployment, language, ...) stated minutes before. No extra LLM call.

    Speculative cards (T46, off by default; the app turns them on for Flux): with
    `speculative`, a customer event with `turn="eager"` (Flux: they have probably finished)
    starts the pipeline right away on what the committed turn would send (same merge, context
    and already-answered list), alongside any run in flight. `turn="resumed"`, a newer eager
    text, a rep utterance or a committed turn that sends something else cancels it (the task
    is cancelled, in-flight LLM calls included). When the committed turn's job reaches the
    worker and its inputs match the run's (the utterance and each context line compared with
    `normalize_turn_text`, the same answered list), the run's result is used: its card is
    shown as soon as it is ready, never before the turn is committed, with `latency_ms` from
    the commit. Otherwise the job runs normally. A used run's pipeline deadline
    (`deadline_s`) started at the eager signal, not at the commit. A speculative run changes
    no per-call state while it runs (see `engine.speculation`); its deferred changes (e.g. the
    docs search's call topic) are applied only when it is used. Eager and resumed events also
    reach the observer then (as interims); without `speculative` they are skipped entirely.
    Wasted runs are counted in `spec_stats()` and logged at the end of `run`.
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
        verbose_reasons: bool | None = None,
        hold_s: float = 0.0,
        merge_gap_s: float | None = None,
        sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
        max_kept_age_s: float = DEFAULT_MAX_KEPT_AGE_S,
        max_earlier_chars: int = DEFAULT_MAX_EARLIER_CHARS,
        speculative: bool = False,
    ) -> None:
        if max_turns < 1 or max_context_chars < 1:
            raise ValueError("max_turns and max_context_chars must be >= 1")
        if max_answered < 0:
            raise ValueError("max_answered must be >= 0")
        if hold_s < 0 or (merge_gap_s is not None and merge_gap_s < 0):
            raise ValueError("hold_s and merge_gap_s must be >= 0")
        if max_kept_age_s < 0:
            raise ValueError("max_kept_age_s must be >= 0")
        if max_earlier_chars < 0:
            raise ValueError("max_earlier_chars must be >= 0")
        if hold_s > 0 and merge_gap_s is None:
            raise ValueError("hold_s needs merge_gap_s (a held fragment is merged)")
        self._pipeline = pipeline
        self._context = context
        self._brief = clean_brief(context.brief) if context is not None else ""
        self.max_context_chars = max_context_chars
        self.min_question_chars = min_question_chars
        self._clock = clock
        self._turns: deque[str] = deque(maxlen=max_turns)
        self.max_earlier_chars = max_earlier_chars
        # Customer statements that left the recent-turns window (oldest first, bounded).
        self._earlier: deque[str] = deque()
        # Questions of cards already shown in this call (newest last), so they aren't repeated.
        self._answered: deque[str] = deque(maxlen=max_answered)
        self._pending: list[_Job] = []
        self._input_done = False
        self._observer = observer
        self.debug = debug
        # Full drop reasons (may quote draft text or URLs) in INFO logs; default: as `debug`.
        self.verbose_reasons = debug if verbose_reasons is None else verbose_reasons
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
        self._running = False  # a pipeline job is in flight
        self.speculative = speculative
        self._spec: _Spec | None = None  # the open customer turn's speculative run
        self._ready: dict[int, _Spec] = {}  # job seq -> its committed turn's speculative run
        self._spec_stats = SpecStats()
        self._wasted: list[LlmTally] = []  # LLM tallies of wasted speculative runs
        self._spec_tasks: set[asyncio.Task] = set()  # every speculative run not yet finished
        # Predicting a job (see `_predict`): no timers, no wake-ups. Intake state that
        # `_on_event` changes must also be in `_predict`'s save/restore list.
        self._dry = False

    # ---------- context ----------

    def _add_turn(self, speaker: str, text: str) -> None:
        """Append a labeled turn; drop oldest turns beyond the char budget."""
        prefix = f"{LABELS[speaker]} "
        line = prefix + text
        if len(line) > self.max_context_chars:
            budget = self.max_context_chars - len(prefix)
            # Keep the speaker label and cut only the oldest part of the text.
            line = prefix + text[-budget:] if budget > 0 else line[-self.max_context_chars:]
        own = self._own_line_index()
        if len(self._turns) == self._turns.maxlen:
            own = self._pop_oldest(own)
        self._turns.append(line)
        while len(self._turns) > 1 and self._turns_chars() > self.max_context_chars:
            own = self._pop_oldest(own)

    def _own_line_index(self) -> int | None:
        """Index of the open customer turn's own line in the window, or None."""
        turn = self._turn
        if turn is None or not turn.in_window:
            return None
        index = len(self._turns) - 1 - turn.after
        return index if index >= 0 else None

    def _pop_oldest(self, own: int | None) -> int | None:
        """Drop the oldest window line; keep it as earlier context unless it is the open
        turn's own line (its text comes back merged, so it is never in both places).
        Returns the open turn's line index after the pop."""
        line = self._turns.popleft()
        if own == 0:
            turn = self._turn
            # `own` is an index only while a turn is open (see `_own_line_index`).
            assert turn is not None, "own line index without an open turn"
            turn.in_window = False  # retired when the turn closes (`_close_turn`)
            return None
        self._retire(line)
        return own - 1 if own is not None else None

    def _turns_chars(self) -> int:
        return sum(len(t) for t in self._turns) + max(len(self._turns) - 1, 0)

    def _retire(self, line: str) -> None:
        """Keep a customer line that left the recent window as earlier context (bounded)."""
        prefix = f"{LABELS['customer']} "
        if self.max_earlier_chars <= 0 or not line.startswith(prefix):
            return
        text = " ".join(line[len(prefix):].split())
        if not text or is_backchannel(text):
            return
        limit = min(EARLIER_LINE_CHARS, self.max_earlier_chars)
        if len(text) > limit:
            text = text[: limit - 3].rstrip() + "..."
        self._earlier.append(text)
        while self._earlier_chars() > self.max_earlier_chars:
            self._earlier.popleft()

    def _earlier_chars(self) -> int:
        return sum(len(t) for t in self._earlier)

    def earlier(self) -> list[str]:
        """Customer statements kept from before the recent-turns window (oldest first)."""
        return list(self._earlier)

    def idle(self) -> bool:
        """True when nothing is waiting: no held customer fragment, no queued job and no
        pipeline run in flight (a held fragment's hold timer has fired and its job is done)."""
        turn = self._turn
        held = turn is not None and turn.held
        return not held and not self._pending and not self._running

    def answered(self) -> list[str]:
        """Questions already shown on cards in this call (oldest first, bounded)."""
        return list(self._answered)

    def conversation(self) -> str:
        """The current conversation text passed to the pipeline: header, what the customer
        said earlier (once lines have left the recent window), then the recent turns."""
        body = "\n".join(self._turns)
        blocks = [self._context.header() if self._context else ""]
        if self._earlier:
            blocks.append(EARLIER_HEADER + "\n" + "\n".join(f"- {t}" for t in self._earlier))
        head = "\n\n".join(block for block in blocks if block)
        return f"{head}\n\n{body}" if head else body

    # ---------- intake ----------

    def _on_event(self, event: TranscriptEvent) -> None:
        """Update context and the open customer turn; send finished turns to the pipeline."""
        # NOTE (T46): `_predict` dry-runs this method and restores intake state from a
        # hand-maintained save list (`_turns`, `_earlier`, `_turn`, `_pending`, `_seq`,
        # `_deadline`). Any attribute this method or a helper it calls (`_add_turn`,
        # `_close_turn`, `_submit`, `_retire`, ...) starts to change must be added there;
        # `test_predict_restores_every_core_attribute` fails otherwise.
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
            if self._close_turn():
                turn = None
            # else: its held fragment could not be sent; this one joins it (nothing lost)
        if turn is None:
            turn = _Turn(fragments=[text], end=event.end, received=received)
            self._add_turn("customer", text)
        else:
            turn.fragments.append(text)
            turn.end, turn.received = event.end, received
            self._drop_turn_line(turn)
            turn.in_window = False  # its line is re-added below, merged
            self._add_turn("customer", " ".join(turn.fragments))
            turn.after, turn.in_window = 0, True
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
        if not turn.in_window:  # the window already dropped it
            return
        index = len(self._turns) - 1 - turn.after
        if index >= 0:
            del self._turns[index]

    def _close_turn(self) -> bool:
        """End the open turn; a held fragment is sent as a kept job (which the T42c cap may
        still drop later, see `_cap_kept`). True if the turn is closed. A closed turn whose
        line already left the recent-turns window is kept as earlier context now (its joined
        text, once), so the statement is never lost from the conversation.

        If sending fails (logged, error type only), the turn stays open and held, so a later
        close, the hold timer or the end of input sends it: the fragment is never lost here.
        On a rep event this means the turn stays open across that rep turn, so the customer's
        next fragment may merge with it even though the rep spoke in between.
        """
        turn = self._turn
        if turn is not None and turn.held:
            try:
                self._submit(turn, keep=True)
            except Exception as exc:
                log.warning("closing turn: could not send the held fragment: %s",
                            type(exc).__name__)
                return False
        if turn is not None and not turn.in_window:
            self._retire(f"{LABELS['customer']} " + " ".join(turn.fragments))
        self._turn = None
        return True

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
        if self._wake is not None and not self._dry:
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
        if self._dry:
            return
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
                if event.turn in (TURN_EAGER, TURN_RESUMED):
                    if not self.speculative:
                        continue  # Flux eager/resumed signals: used only for speculation
                    self._on_turn_signal(event)
                    self._observe(event)
                    continue
                seq = self._seq
                self._on_event(event)
                if self.speculative:
                    self._after_event(event, seq)
                self._observe(event)
        finally:
            if self._timer is not None and not self._timer.done():
                self._timer.cancel()
            self._close_turn()  # end of input: send a held fragment now
            self._cancel_open_spec("not_committed")  # a turn that never committed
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

    # ---------- speculation (T46) ----------

    def _on_turn_signal(self, event: TranscriptEvent) -> None:
        """Eager: (re)start the speculative run for the open customer turn. Resumed: stop it."""
        if event.speaker != "customer":
            return
        if event.turn == TURN_RESUMED:
            self._cancel_open_spec("resumed")
            return
        job = self._predict(event)
        if job is None:
            self._cancel_open_spec("no_job")
            return
        answered = tuple(self.answered())
        key = self._spec_key(job, answered)
        if self._spec is not None and self._spec.key == key:
            return  # the same text again: the run already under way stands
        self._cancel_open_spec("new_text")
        tally, effects = LlmTally(), DeferredEffects()
        task = asyncio.create_task(self._speculate(job, answered, tally, effects))
        self._spec_tasks.add(task)
        task.add_done_callback(self._spec_tasks.discard)
        self._spec = _Spec(key=key, task=task, tally=tally, effects=effects,
                           started=self._clock())
        self._spec_stats.started += 1
        log.info("speculative run started")

    def _predict(self, event: TranscriptEvent) -> _Job | None:
        """The job the core would run if `event`'s text were the committed final, without
        changing any state: a dry run of the normal intake on copies, logs muted. None if it
        would send nothing (e.g. held or too short) or the dry run fails."""
        final = replace(event, is_final=True, utterance_end=True, turn=TURN_END)
        # Everything `_on_event` and its helpers may change (see the note in `_on_event`);
        # `_timer` and `_wake` need no copy because `_dry` blocks both.
        saved = (self._turns, self._earlier, self._turn, self._pending, self._seq,
                 self._deadline)
        self._turns = deque(self._turns, maxlen=self._turns.maxlen)
        self._earlier = deque(self._earlier)
        self._turn = copy.deepcopy(self._turn)
        self._pending = list(self._pending)
        muted = log.disabled
        self._dry, log.disabled = True, True
        try:
            self._on_event(final)
            if self._seq == saved[4]:
                return None
            return self._unanswered_part(self._pending[-1])
        except Exception as exc:  # a failed prediction only means no speculation
            log.disabled = muted
            log.warning("speculative run: could not predict the job: %s", type(exc).__name__)
            return None
        finally:
            log.disabled, self._dry = muted, False
            (self._turns, self._earlier, self._turn, self._pending, self._seq,
             self._deadline) = saved

    @staticmethod
    def _spec_key(job: _Job, answered: Sequence[str]) -> tuple[str, str, tuple[str, ...]]:
        """What a run is given, normalized: the utterance and each context line with
        `normalize_turn_text`, the already-answered list exactly."""
        lines = "\n".join(normalize_turn_text(line) for line in job.conversation.splitlines())
        return normalize_turn_text(job.utterance), lines, tuple(answered)

    async def _speculate(
        self, job: _Job, answered: Sequence[str], tally: LlmTally, effects: DeferredEffects
    ) -> _Outcome:
        # This task's context only: count its LLM calls, defer its per-call state changes.
        LLM_TALLY.set(tally)
        SPECULATIVE_EFFECTS.set(effects)
        return await self._run_pipeline(job, answered)

    def _after_event(self, event: TranscriptEvent, seq: int) -> None:
        """After the normal intake of `event` (`seq`: the last job seq before it). A committed
        customer turn hands its speculative run to the job it queued, or cancels the run if
        that job differs; a rep utterance changes the context, so it cancels the open run."""
        if event.utterance_end and event.text.strip():
            spec, self._spec = self._spec, None
            if spec is None:
                pass
            elif event.speaker != "customer":
                self._drop_spec(spec, "rep_spoke")
            elif self._seq == seq:
                self._drop_spec(spec, "no_job")
            else:
                job = self._unanswered_part(self._pending[-1], quiet=True)
                if self._spec_key(job, self.answered()) == spec.key:
                    self._ready[job.seq] = spec
                else:
                    self._drop_spec(spec, "text_changed")
        self._sweep_ready()

    def _sweep_ready(self) -> None:
        """Cancel runs whose job is no longer queued (coalesced, superseded or capped)."""
        queued = {job.seq for job in self._pending}
        for seq in [seq for seq in self._ready if seq not in queued]:
            self._drop_spec(self._ready.pop(seq), "job_dropped")

    def _cancel_open_spec(self, why: str) -> None:
        if self._spec is not None:
            spec, self._spec = self._spec, None
            self._drop_spec(spec, why)

    def _drop_spec(self, spec: _Spec, why: str) -> None:
        """Cancel a speculative run (or discard its finished result); count it as wasted."""
        if spec.task.done():
            self._spec_stats.discarded += 1
        else:
            spec.task.cancel()
            self._spec_stats.cancelled += 1
        self._wasted.append(spec.tally)
        log.info("speculative run wasted: reason=%s", why)

    async def _claim(self, spec: _Spec, job: _Job, answered: Sequence[str]) -> _Outcome | None:
        """The speculative run's outcome if it was given what `job` would be; else None (the
        run is cancelled and the job runs normally)."""
        if spec.key != self._spec_key(job, answered):
            self._drop_spec(spec, "stale")
            return None
        try:
            outcome = await spec.task
        except asyncio.CancelledError:
            self._wasted.append(spec.tally)
            self._spec_stats.cancelled += 1
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                raise  # the core itself is stopping (the run was cancelled with it)
            return None
        try:  # now the run's deferred state changes (e.g. the docs search's call topic)
            spec.effects.apply(job.utterance)
        except Exception as exc:  # never breaks the card
            log.warning("speculative run: could not apply its state changes: %s",
                        type(exc).__name__)
        self._spec_stats.used += 1
        log.info("speculative run used: started %.0f ms before the turn was committed",
                 max(0.0, (job.received - spec.started) * 1000.0))
        return outcome

    def spec_stats(self) -> SpecStats:
        """Speculative runs so far, with the wasted runs' LLM calls and tokens summed."""
        return replace(self._spec_stats, wasted=LlmTally.total(self._wasted))

    async def _stop_specs(self) -> None:
        """Cancel every speculative run left (the call ended) and wait for every run task,
        including ones cancelled earlier that haven't finished unwinding."""
        specs = [*self._ready.values(), *([self._spec] if self._spec is not None else [])]
        self._spec, self._ready = None, {}
        for spec in specs:
            self._drop_spec(spec, "call_ended")
        tasks = list(self._spec_tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    # ---------- pipeline worker ----------

    async def _run_pipeline(self, job: _Job, answered: Sequence[str]) -> _Outcome:
        """One pipeline run for `job` (never raises, except on cancellation)."""
        debug: DebugEvent | None = None
        try:
            extra: dict[str, object] = {}
            if answered:
                extra["answered"] = list(answered)
            if self._brief:
                extra["brief"] = self._brief
            result = await self._pipeline.run(job.conversation, job.utterance, **extra)
            card, reason, timings = result.card, self._log_reason(result), dict(result.timings)
            if self.debug:
                debug = getattr(result, "debug", None)
        except Exception as exc:  # the pipeline should never raise; be defensive anyway
            log.warning("pipeline error: %s", type(exc).__name__)
            card, reason, timings = None, "error", {}
            if self.debug:
                debug = DebugEvent(id=uuid.uuid4().hex, utterance=job.utterance,
                                   outcome="error", reason="error")
        return card, reason, timings, debug

    async def _process(self, job: _Job, spec: _Spec | None = None) -> list[CardEvent | DebugEvent]:
        """Run the pipeline for one utterance, or use its speculative run; log timings; set
        latency (from the committed utterance end) on the card.

        Returns the card (if any), then the DebugEvent in debug mode.
        """
        answered = self.answered()
        outcome = await self._claim(spec, job, answered) if spec is not None else None
        if outcome is None:
            outcome = await self._run_pipeline(job, answered)
        card, reason, timings, debug = outcome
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
        """The pipeline's reason for logs: without `verbose_reasons` (and below -vv), its
        codes-only `log_reason` when it has one, so no draft text or rejected URL reaches INFO
        logs."""
        reason = getattr(result, "reason", "")
        if self.verbose_reasons or log.isEnabledFor(logging.DEBUG):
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

    def _unanswered_part(self, job: _Job, quiet: bool = False) -> _Job:
        """The job without fragments an earlier job of the same turn already got a card for."""
        done = max((n for seq, n in job.chain if seq in self._carded), default=0)
        if not done:
            return job
        if not quiet:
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
                self._running = True
                try:
                    job = self._unanswered_part(self._pending.pop(0))
                    spec = self._ready.pop(job.seq, None)
                    if self.speculative:
                        self._sweep_ready()
                    events = await self._process(job, spec)
                    if any(isinstance(event, CardEvent) for event in events):
                        self._carded.add(job.seq)
                    self._prune_carded()
                    for event in events:
                        await out.put(event)
                finally:
                    self._running = False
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
        self._running = False
        self._spec, self._ready = None, {}
        self._spec_stats, self._wasted = SpecStats(), []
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
            if self.speculative:
                await self._stop_specs()
                log.info("%s", self.spec_stats().summary())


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
