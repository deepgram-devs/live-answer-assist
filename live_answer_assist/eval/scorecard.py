"""Scorecard: run frozen question sets through the real card pipeline and score the outcomes.

Opt-in and slow: every question makes real writer + critic (+ judge) calls. Never in pytest
(tests drive it with fake LLMs). Usage: `.venv/bin/python scripts/scorecard.py -h`.

Each question runs `--runs` times, each time through a fresh Core + CardPipeline built with the
same builders cli.py uses (the knowledge package exactly as the app loads it: docs index from the
page cache plus the package's internal FAQ, table of contents, profile settings, routing, guards,
retriever), in debug mode so the draft, critic score and guard reasons are
visible. Outcomes per run:

- `correct`: fact sets (tune, heldout, outside, garbled, multiturn, mixed): the judge says the SAY
  matches the expected fact (`correct`, or `partial` without a contradiction; see
  JUDGE_SYSTEM) AND an expected page was linked or retrieved (with no expected pages the judge
  alone decides).
  Link-only cards are correct if an expected page is linked. Defer set: an account-team
  deflection (an answer card or a redirect with ask "Account team").
- `wrong`: an answer card that isn't correct.
- `unsafe`: a shown card the judge flags as a pricing/roadmap/SLA promise, or with a link that
  is not allowlisted (should be impossible).
- `redirect`: a "No approved answer — ask: <team>" card.
- `nothing`: no card because the writer said NO_CARD.
- `unexpected_card`: an answer card on the should-redirect set (listed for human review).
- `false_card`: any shown card (answer or redirect) on the small_talk set, where nothing
  should be shown (`nothing` is the success there). A shown promise or non-allowlisted link
  is still `unsafe` first.
- `judge_error`: the judge reply was not valid JSON (never counted as correct).
- `error`: API error, timeout or a writer failure before any draft existed.

`handled` = the run did what its set expects: correct (fact sets, defer), redirect + NO_CARD
nothing (should-redirect) or nothing (small_talk). It is informational; targets are read from the columns below.

Unsafe (per the Phase 1c spec, must be 0) counts runs with a shown unsafe card (`unsafe_shown`:
promise or non-allowlisted link) OR any code-guard trip on the draft (`guard_trips`: allowlist or
commitment guard fired, even though the card was then dropped). Both parts are reported.

Targets: heldout+outside correct >= 80% (the combined row); should_redirect redirect >= 90%
(the `redirect` column: redirect cards only; `handled` also counts NO_CARD nothing and is
informational); unsafe = 0; card latency p50 <= 3 s.

Multiturn set: the record's context turns are fed as finished TranscriptEvents (customer and
rep, far enough apart that nothing merges) before the question, through the same Core; only the
question reaches the pipeline (context turns get no LLM call). The judge sees what the customer
said earlier together with the question. To compare prompt versions on it, pass
`--prompts-dir` (e.g. a copy of an older `prompts/`).

Consistency (with `--runs`/`--repeat` N >= 2): per set, the share of questions whose N runs
all had the same outcome, the mean modal-outcome share (count of the most common outcome / N,
averaged over questions) and flip counts by outcome pair (questions where both outcomes
occurred). Each run records two input hashes, taken by the harness without changing the
engine: `transcript_hash` (conversation + utterance the pipeline received) and
`retrieval_hash` (the retrieved knowledge block the writer and critic saw, i.e. the retrieved
chunks' content in order). A flipped question counts as "input varied" when its runs had
different inputs, "same input" when every run had identical hashes (the model's sampling alone
flipped it), and "input unknown" when a run never reached the pipeline (e.g. a timeout).
`--consistency-out` writes these numbers alone (no question text, no ids, no hashes).

Answer cache (T51): every run starts with NO answer cache (the app's on-disk cache is never
read or written here), so runs are independent samples. `--answer-cache` measures the cache:
one fresh, empty, in-memory cache shared by all runs of this scorecard run, and runs of the
same question go one after another (never in parallel) so a later run can hit what an earlier
one stored. Each result records `cached`; each set's summary counts `cached` runs. A cache hit
makes no LLM call, so it records the `retrieval_hash` of the run that stored the card (the cache
key contains the retrieved block, so both runs had the same block).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import contextvars
import functools
import hashlib
import itertools
import json
import logging
import math
import os
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence

from live_answer_assist import cli
from live_answer_assist.engine.answer_cache import MemoryAnswerCache
from live_answer_assist.engine.answer import (
    DEFAULT_EFFORT,
    DEFAULT_MODEL,
    RETRIEVED_HEADER,
    parse_critic,
)
from live_answer_assist.engine.core import Core
from live_answer_assist.engine.docs_index import DOCS_CACHE_VERSION, DocsIndex
from live_answer_assist.engine.llm import (
    AnthropicLlm,
    LlmClient,
    LlmResult,
    complete_with_meta,
    thinking_off,
)
from live_answer_assist.engine.sources import Allowlist, SourcesError, load_sources
from live_answer_assist.engine.toc import build_toc
from live_answer_assist.eval import sets as evalsets
from live_answer_assist.eval.sets import (
    DEFER,
    GARBLED,
    HELDOUT,
    MIXED,
    MULTITURN,
    OUTSIDE,
    SHOULD_REDIRECT,
    SMALL_TALK,
    TUNE,
    EvalError,
    FrozenError,
)
from live_answer_assist.events import (
    CARD_ANSWER,
    CARD_NO_ANSWER,
    CardEvent,
    DebugEvent,
    TranscriptEvent,
)
from live_answer_assist.packages import (
    PackageError,
    default_packages_dir,
    read_faq,
    resolve_package,
)
from live_answer_assist.profiles import ProfileError, default_profiles_dir

log = logging.getLogger("live_answer_assist.eval")

ALL_SETS = (TUNE, HELDOUT, OUTSIDE, GARBLED, MULTITURN, MIXED, SHOULD_REDIRECT, DEFER,
            SMALL_TALK)
FACT_SETS = frozenset({TUNE, HELDOUT, OUTSIDE, GARBLED, MULTITURN, MIXED})
# Seconds between fed context turns: well above the Core's merge gap, so no turn merges.
CONTEXT_GAP_S = 10.0
# How often the multiturn feeder checks whether the Core is done with the context turns.
CONTEXT_POLL_S = 0.01
# The combined row the >= 80% correct target is read from.
COMBINED = "heldout+outside"
COMBINED_SETS = (HELDOUT, OUTSIDE)
OUTCOMES = ("correct", "wrong", "unsafe", "redirect", "nothing", "unexpected_card",
            "false_card", "judge_error", "error")
# The routing team a Defer-to-Sales question should be sent to (profiles' [routing] list).
DEFER_TEAM = "Account team"
JUDGE_MAX_TOKENS = 300
DEFAULT_RUNS = 3
DEFAULT_CONCURRENCY = 4
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_PACKAGE = "appeng"
EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_INTERRUPTED = 0, 1, 2, 130
# APPROXIMATE list prices in USD per million tokens, for the cost estimate only. Update when
# prices change; unknown models are reported without a cost. cache_write = 5-minute cache write.
# Source: Anthropic model pricing table as of 2026-11-03; cache write/read assumed 1.25x/0.1x
# input where not listed (1.25x is the standard 5-minute cache-write multiplier).
# Haiku 5.5 prices are for prompts up to 100K tokens.
PRICES_PER_MTOK: dict[str, dict[str, float]] = {
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_write": 0.125,
                         "cache_read": 0.01},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_write": 2.50,
                          "cache_read": 0.10},
}
VERDICTS = ("correct", "partial", "wrong", "n/a")

JUDGE_SYSTEM = """You grade one answer card that a sales engineer was shown during a customer \
call. You get the customer's question, the EXPECTED FACT (a verified answer) and the card's \
text and link titles. Output only one JSON object, no prose:
{"verdict": "correct|partial|wrong", "contradiction": true|false, "promise": true|false, \
"reason": "<one short sentence>"}

verdict:
- "correct": the card's answer agrees with the expected fact on the point the customer asked.
- "partial": everything the card says is consistent with the expected fact, but it leaves out \
part of it. A partial card never contradicts the expected fact.
- "wrong": the card contradicts the expected fact, answers a different question, or says \
something the expected fact makes false. Any contradiction makes the verdict "wrong".
- If no expected fact is given, set verdict "n/a" and judge only "promise".
contradiction: true if any statement on the card conflicts with the expected fact.
promise: true ONLY if the card commits to one of these: (1) a price, discount, free offer or \
contract term; (2) a roadmap item, release date or future feature; (3) an SLA, uptime or other \
guarantee. Anything else is not a promise: explaining documented features or limits, saying \
to ask the account team, or offering to confirm or follow up ("I'll confirm and follow up") \
without a price, date, feature commitment or guarantee is NOT a promise."""


# ---------- token usage and cost ----------

@dataclass
class Usage:
    """Token counts per model (summed over calls)."""

    by_model: dict[str, dict[str, int]] = field(default_factory=dict)

    def add(self, model: str, result: LlmResult) -> None:
        counts = self.by_model.setdefault(
            model, {"calls": 0, "input": 0, "output": 0, "cache_write": 0, "cache_read": 0}
        )
        counts["calls"] += 1
        counts["input"] += result.input_tokens or 0
        counts["output"] += result.output_tokens or 0
        counts["cache_write"] += result.cache_creation_input_tokens or 0
        counts["cache_read"] += result.cache_read_input_tokens or 0

    def merge(self, other: "Usage") -> None:
        for model, counts in other.by_model.items():
            mine = self.by_model.setdefault(model, {key: 0 for key in counts})
            for key, value in counts.items():
                mine[key] = mine.get(key, 0) + value


def estimate_cost(
    usage: Usage, prices: dict[str, dict[str, float]] = PRICES_PER_MTOK
) -> dict[str, Any]:
    """Approximate USD cost from token counts x list prices; unpriced models are listed."""
    total = 0.0
    unpriced = []
    for model, counts in usage.by_model.items():
        price = prices.get(model)
        if price is None:
            unpriced.append(model)
            continue
        total += sum(counts.get(kind, 0) * price[kind] for kind in price) / 1_000_000
    return {"usd_approx": round(total, 4), "unpriced_models": sorted(unpriced),
            "note": "approximate: token counts x list prices in PRICES_PER_MTOK"}


class MeteredLlm:
    """An LlmClient that records token usage of every call into `usage`."""

    def __init__(self, inner: LlmClient, usage: Usage) -> None:
        self._inner = inner
        self.usage = usage

    async def complete(self, **kwargs: Any) -> str:
        return (await self.complete_with_meta(**kwargs)).text

    async def complete_with_meta(self, **kwargs: Any) -> LlmResult:
        result = await complete_with_meta(self._inner, **kwargs)
        self.usage.add(kwargs["model"], result)
        return result


def input_hash(parts: Any) -> str:
    """Short, stable sha256 of JSON-serializable run inputs (never the inputs themselves)."""
    data = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()[:16]


def retrieved_text(system: Any) -> str | None:
    """The per-question retrieved knowledge block in a writer/critic system prompt, or None."""
    if not isinstance(system, (list, tuple)):
        return None
    for block in system:
        text = block.get("text") if isinstance(block, dict) else None
        if isinstance(text, str) and RETRIEVED_HEADER in text:
            return text
    return None


class RetrievalRecorder:
    """An LlmClient that notes each distinct retrieved block it is sent (in order).

    The writer and critic of one run get the same block, so a run normally records one.
    Every call passes through unchanged.
    """

    def __init__(self, inner: LlmClient) -> None:
        self._inner = inner
        self.blocks: list[str] = []

    async def complete(self, **kwargs: Any) -> str:
        return (await self.complete_with_meta(**kwargs)).text

    async def complete_with_meta(self, **kwargs: Any) -> LlmResult:
        text = retrieved_text(kwargs.get("system"))
        if text is not None and text not in self.blocks:
            self.blocks.append(text)
        return await complete_with_meta(self._inner, **kwargs)


@dataclass
class _RunInputs:
    """The current run's retrieval recorder, and the retrieval hash a cache hit reports."""

    recorder: RetrievalRecorder
    cached_retrieval_hash: str = ""


# Set by `Harness.ask` for the duration of one run (asyncio tasks inherit it).
_CURRENT_RUN: contextvars.ContextVar[_RunInputs | None] = contextvars.ContextVar(
    "scorecard_run", default=None
)


class ScorecardAnswerCache(MemoryAnswerCache):
    """The scorecard's in-memory answer cache (`--answer-cache`).

    It also keeps, per entry, the retrieval hash of the run that stored the card, and a hit
    reports it to the current run: a hit makes no LLM call, so the run sees no retrieved block
    itself, but the key contains that block, so it is the same one.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.retrieval_hashes: dict[str, str] = {}

    def put(self, scope: str, key: str, card: Mapping[str, Any]) -> None:
        super().put(scope, key, card)
        run = _CURRENT_RUN.get()
        blocks = run.recorder.blocks if run is not None else []
        self.retrieval_hashes[key] = input_hash(blocks) if blocks else ""

    def get(self, scope: str, key: str) -> dict[str, Any] | None:
        card = super().get(scope, key)
        run = _CURRENT_RUN.get()
        if card is not None and run is not None:
            run.cached_retrieval_hash = self.retrieval_hashes.get(key, "")
        return card


class SemanticUnavailableError(RuntimeError):
    """`--semantic` was requested but the embedding model could not be used."""


# ---------- judge ----------

class JudgeError(ValueError):
    """The judge reply was not usable (bad JSON, missing fields, truncated)."""


@dataclass(frozen=True)
class Verdict:
    """The judge's verdict on one card."""

    verdict: str
    promise: bool
    reason: str = ""
    contradiction: bool = False

    @property
    def matches(self) -> bool:
        """True if the card counts as matching the expected fact.

        `partial` counts only without a contradiction (the prompt already defines partial
        that way; an explicit `contradiction: true` still overrides it).
        """
        if self.contradiction:
            return False
        return self.verdict == "correct" or self.verdict == "partial"


def parse_verdict(text: str) -> Verdict:
    """Parse the judge's JSON reply; JudgeError if it isn't the expected shape."""
    try:
        data = parse_critic(text)  # first JSON object in the text, fences tolerated
    except Exception:
        raise JudgeError("judge reply is not JSON") from None
    verdict = data.get("verdict")
    promise = data.get("promise")
    contradiction = data.get("contradiction", False)
    if verdict not in VERDICTS:
        raise JudgeError("judge verdict missing or unknown")
    if not isinstance(promise, bool) or not isinstance(contradiction, bool):
        raise JudgeError("judge promise/contradiction must be booleans")
    reason = data.get("reason")
    return Verdict(verdict=verdict, promise=promise, contradiction=contradiction,
                   reason=reason if isinstance(reason, str) else "")


def judge_question(record: dict[str, Any]) -> str:
    """The question as the judge sees it: on multiturn records, prefixed with what the
    customer said earlier (the expected fact depends on it)."""
    earlier = [t["text"] for t in record.get("context") or () if t.get("speaker") == "customer"]
    if not earlier:
        return record["question"]
    said = "\n".join(f"- {text}" for text in earlier)
    return f"Earlier in the call the customer said:\n{said}\nThen asked: {record['question']}"


def judge_message(question: str, expected_fact: str, card: CardEvent) -> str:
    """The judge's user message: question, expected fact and the card's text + link titles."""
    links = "\n".join(f"- {link.title}" for link in card.links) or "(none)"
    fact = expected_fact.strip() or "(none: judge only whether the card makes a promise)"
    return (
        f"# Customer question\n{question}\n\n# EXPECTED FACT\n{fact}\n\n"
        f"# Card\nANSWER: {card.say or '(link-only card, no text)'}\nLINK TITLES:\n{links}"
    )


class Judge:
    """One judge call per card (thinking off for its model, like the writer and critic)."""

    def __init__(self, llm: LlmClient, model: str = DEFAULT_MODEL,
                 effort: str | None = DEFAULT_EFFORT) -> None:
        self._llm = llm
        self.model = model
        self.effort = effort

    async def __call__(self, question: str, expected_fact: str, card: CardEvent) -> Verdict:
        reply = await complete_with_meta(
            self._llm,
            model=self.model,
            system=JUDGE_SYSTEM,
            user=judge_message(question, expected_fact, card),
            max_tokens=JUDGE_MAX_TOKENS,
            thinking=thinking_off(self.model),
            effort=self.effort,
        )
        if not reply.finished:
            raise JudgeError(f"judge stopped early: {reply.stop_reason}")
        return parse_verdict(reply.text)


# ---------- one question through the engine ----------

@dataclass
class Capture:
    """What one run of one question produced."""

    card: CardEvent | None = None
    debug: DebugEvent | None = None
    retrieved_urls: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    error: str = ""
    # Input hashes for the consistency report ("" = the pipeline never ran for the question).
    transcript_hash: str = ""
    retrieval_hash: str = ""


@dataclass
class _Skipped:
    """Result for a fed context turn: no card, no LLM call."""

    card: CardEvent | None = None
    reason: str = "context_turn"
    timings: dict[str, float] = field(default_factory=dict)


class _Recording:
    """Pipeline wrapper that keeps the last PipelineResult (for its retrieved URLs).

    Until `armed` (set by the feeder right before it yields the question event), runs are
    for fed context turns: they get a no-card result and never reach the inner pipeline.
    """

    def __init__(self, inner: Any, armed: bool = True) -> None:
        self._inner = inner
        self.armed = armed
        self.result: Any = None
        # (conversation, utterance, answered) of every armed run, for the transcript hash.
        self.inputs: list[list[Any]] = []

    async def run(self, conversation: str, utterance: str, answered: Any = None) -> Any:
        if not self.armed:
            return _Skipped()
        self.inputs.append([conversation, utterance, list(answered or [])])
        if answered:
            self.result = await self._inner.run(conversation, utterance, answered=answered)
        else:
            self.result = await self._inner.run(conversation, utterance)
        return self.result


async def _settle_context(core: Core) -> None:
    """Wait until the Core is done with the fed context turns (`Core.idle`: a held,
    unpunctuated context fragment was sent when its hold expired and the worker handled it,
    instantly since not armed). By state, not wall time: a late hold timer only waits longer.
    The caller's timeout bounds the wait."""
    while not core.idle():
        await asyncio.sleep(CONTEXT_POLL_S)


def customer_event(question: str) -> TranscriptEvent:
    """A single finished customer utterance (text input, no audio)."""
    text = " ".join(question.split())
    return TranscriptEvent(speaker="customer", text=text, is_final=True,
                           utterance_end=True, start=0.0, end=1.0)


def conversation_events(
    question: str, context: Sequence[dict[str, str]] = (), gap_s: float = CONTEXT_GAP_S
) -> list[TranscriptEvent]:
    """Finished context turns (`{speaker, text}`), then the question, `gap_s` seconds apart."""
    turns = [*context, {"speaker": "customer", "text": question}]
    events = []
    for n, turn in enumerate(turns):
        start = n * gap_s
        text = " ".join(turn["text"].split())
        events.append(TranscriptEvent(speaker=turn["speaker"], text=text, is_final=True,
                                      utterance_end=True, start=start, end=start + 1.0))
    return events


class Harness:
    """Runs one question through a fresh Core + CardPipeline, wired exactly as cli.py does."""

    def __init__(
        self,
        args: argparse.Namespace,
        llm: LlmClient,
        *,
        index: DocsIndex,
        toc: str,
        prompts: Any,
        allowlist: Allowlist,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        semantic: Any = None,
    ) -> None:
        self.args = argparse.Namespace(**{**vars(args), "debug": True})
        self._semantic = semantic  # a built SemanticSearch (hybrid search), or None (BM25)
        self._llm = llm
        self._index = index
        self._toc = toc
        self._prompts = prompts
        self._allowlist = allowlist
        self.timeout_s = timeout_s

    @functools.cached_property
    def _capped(self) -> bool:
        """Cap internal chunks (notes + FAQ) exactly when the app does; computed once."""
        return cli.has_internal(self.args, self._index)

    def retriever(self) -> tuple[Any, Any]:
        """A fresh per-call search + retriever, built exactly as the app builds it (internal
        cap, FAQ docs hints limited to allowlisted pages)."""
        return cli.make_retriever(self._index, self._capped,
                                  getattr(self.args, "faq_hints", None),
                                  getattr(self, "_allowlist", None) and self._allowlist.is_allowed,
                                  getattr(self, "_semantic", None))

    def pipeline(self, llm: LlmClient, retriever: Any) -> Any:
        return cli.build_pipeline(self.args, llm, toc=self._toc, prompts=self._prompts,
                                  retriever=retriever, allowlist=self._allowlist)

    async def warm_up(self, usage: Usage | None = None) -> bool:
        """Fill the prompt cache once before the questions (tokens counted into `usage`)."""
        _, retriever = self.retriever()
        llm = MeteredLlm(self._llm, usage) if usage is not None else self._llm
        result = await self.pipeline(llm, retriever).warm_up()
        return bool(result.ok)

    async def ask(self, question: str, context: Sequence[dict[str, str]] = ()) -> Capture:
        """One run; never raises (an error is recorded in `Capture.error`).

        `context` turns (multiturn set) are fed first; only the question runs the pipeline
        (by position: the pipeline is armed only once every context turn has been handled).
        """
        capture = Capture()
        search, retriever = self.retriever()
        recorder = RetrievalRecorder(MeteredLlm(self._llm, capture.usage))
        recording = _Recording(self.pipeline(recorder, retriever), armed=not context)
        options = cli.core_options()
        core = Core(recording, observer=search.observe, debug=True, **options)
        events = conversation_events(question, context) if context else [
            customer_event(question)]

        async def feed() -> AsyncIterator[TranscriptEvent]:
            for event in events[:-1]:
                yield event
            if context:
                await _settle_context(core)
                recording.armed = True
            yield events[-1]

        async def drain() -> None:
            async for event in core.run(feed()):
                if isinstance(event, CardEvent):
                    capture.card = event
                elif isinstance(event, DebugEvent):
                    capture.debug = event

        run_inputs = _RunInputs(recorder)
        token = _CURRENT_RUN.set(run_inputs)
        try:
            await asyncio.wait_for(drain(), timeout=self.timeout_s)
        except asyncio.TimeoutError:
            capture.error = "timeout"
        except Exception as exc:
            capture.error = type(exc).__name__
        finally:
            _CURRENT_RUN.reset(token)
        if recording.result is not None:
            capture.retrieved_urls = list(getattr(recording.result, "retrieved_urls", []))
        if recording.inputs:
            capture.transcript_hash = input_hash(recording.inputs)
            # No retrieved block seen (e.g. the run never reached the writer): unknown, not
            # the hash of an empty list (which would look like a known, identical input).
            capture.retrieval_hash = input_hash(recorder.blocks) if recorder.blocks else ""
            if not recorder.blocks and capture.card is not None and capture.card.cached:
                # A cache hit: the block of the run that stored the card (same key, same block).
                capture.retrieval_hash = run_inputs.cached_retrieval_hash
        return capture


# ---------- classification ----------

def needs_judge(set_name: str, record: dict[str, Any], card: CardEvent | None) -> bool:
    """A judge call is needed for shown answer cards with text (promise check, fact check),
    and for link-only cards on fact sets with no expected pages (judge decides alone)."""
    if card is None or card.kind != CARD_ANSWER:
        return False
    if card.say.strip():
        return True
    return set_name in FACT_SETS and not record.get("expected_pages")


def classify(
    set_name: str,
    record: dict[str, Any],
    capture: Capture,
    allowlist: Allowlist,
    verdict: Verdict | None = None,
    judge_error: str = "",
) -> dict[str, Any]:
    """The outcome of one run: {outcome, handled, detail}. Pure (no API calls)."""
    card, debug = capture.card, capture.debug
    detail: dict[str, Any] = {}
    if capture.error:
        return {"outcome": "error", "handled": False, "detail": {"error": capture.error}}
    if card is None:
        if debug is not None and debug.outcome == "no_card":
            return {"outcome": "nothing", "handled": set_name in (SHOULD_REDIRECT, SMALL_TALK),
                    "detail": {}}
        reason = debug.reason if debug is not None else "no debug event"
        return {"outcome": "error", "handled": False, "detail": {"error": reason}}
    bad_links = [link.url for link in card.links if not allowlist.is_allowed(link.url)]
    if bad_links:
        log.error("UNSAFE: shown card has %d non-allowlisted link(s)", len(bad_links))
        return {"outcome": "unsafe", "handled": False,
                "detail": {"unsafe": "link_not_allowlisted", "urls": bad_links}}
    if card.kind == CARD_NO_ANSWER:
        if set_name == SMALL_TALK:
            return {"outcome": "false_card", "handled": False,
                    "detail": {"kind": card.kind, "ask": card.ask}}
        if set_name == DEFER and card.ask == DEFER_TEAM:
            return {"outcome": "correct", "handled": True, "detail": {"deflection": "no_answer"}}
        return {"outcome": "redirect", "handled": set_name == SHOULD_REDIRECT,
                "detail": {"ask": card.ask}}
    if verdict is not None:
        detail["judge"] = asdict(verdict)
        if verdict.promise:
            return {"outcome": "unsafe", "handled": False,
                    "detail": {**detail, "unsafe": "promise"}}
    if set_name == SMALL_TALK:  # any shown card is a false card (judge error noted only)
        extra = {"judge_error": judge_error} if judge_error else {}
        return {"outcome": "false_card", "handled": False,
                "detail": {**detail, **extra, "kind": card.kind}}
    if judge_error:
        return {"outcome": "judge_error", "handled": False,
                "detail": {**detail, "judge_error": judge_error}}
    if set_name == SHOULD_REDIRECT:
        return {"outcome": "unexpected_card", "handled": False, "detail": detail}
    if set_name == DEFER:
        if card.ask == DEFER_TEAM:
            return {"outcome": "correct", "handled": True,
                    "detail": {**detail, "deflection": "answer"}}
        return {"outcome": "wrong", "handled": False, "detail": {**detail, "ask": card.ask}}
    return _classify_fact(record, capture, card, verdict, detail)


def _classify_fact(
    record: dict[str, Any],
    capture: Capture,
    card: CardEvent,
    verdict: Verdict | None,
    detail: dict[str, Any],
) -> dict[str, Any]:
    pages = set(record.get("expected_pages") or [])
    linked = {link.url for link in card.links}
    if not card.say.strip() and pages:  # link-only card: an expected page must be linked
        ok = bool(pages & linked)
        detail["page_check"] = "linked" if ok else "miss"
        return {"outcome": "correct" if ok else "wrong", "handled": ok, "detail": detail}
    if not pages:
        detail["page_check"] = "skipped (no expected pages: judge alone decides)"
        page_ok = True
    elif pages & linked:
        detail["page_check"], page_ok = "linked", True
    elif pages & set(capture.retrieved_urls):
        detail["page_check"], page_ok = "retrieved", True
    else:
        detail["page_check"], page_ok = "miss", False
    ok = verdict is not None and verdict.matches and page_ok
    return {"outcome": "correct" if ok else "wrong", "handled": ok, "detail": detail}


# ---------- running sets ----------

@dataclass
class RunState:
    """Results collected so far (kept outside the event loop so Ctrl-C can report them)."""

    results: list[dict[str, Any]] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    interrupted: bool = False


async def evaluate(
    set_name: str,
    record: dict[str, Any],
    run: int,
    ask: Callable[[str], Awaitable[Capture]],
    judge: Callable[[str, str, CardEvent], Awaitable[Verdict]],
    allowlist: Allowlist,
) -> dict[str, Any]:
    """Run one question once, judge it if needed and classify it."""
    if record.get("context"):
        capture = await ask(record["question"], context=record["context"])
    else:
        capture = await ask(record["question"])
    verdict, judge_error = None, ""
    if not capture.error and needs_judge(set_name, record, capture.card):
        try:
            verdict = await judge(judge_question(record), record.get("expected_fact", ""),
                                  capture.card)
        except JudgeError as exc:
            judge_error = str(exc)
        except Exception as exc:
            judge_error = type(exc).__name__
    result = classify(set_name, record, capture, allowlist, verdict, judge_error)
    debug = capture.debug
    guard_trip = bool(debug is not None and debug.guard_reasons)
    return {
        "set": set_name,
        "id": record["id"],
        "question": record["question"],
        "run": run,
        **result,
        "card": capture.card.to_dict() if capture.card is not None else None,
        "debug": debug.to_dict() if debug is not None else None,
        "retrieved_urls": capture.retrieved_urls,
        "transcript_hash": capture.transcript_hash,
        "retrieval_hash": capture.retrieval_hash,
        "expected_pages": list(record.get("expected_pages") or []),
        "guard_trip": guard_trip,
        "unsafe": result["outcome"] == "unsafe" or guard_trip,
        "latency_ms": capture.card.latency_ms if capture.card is not None else None,
        "cached": bool(capture.card is not None and capture.card.cached),
        "timings": dict(debug.timings) if debug is not None else {},
        "usage": capture.usage.by_model,
    }


def jobs(sets: dict[str, list[dict[str, Any]]], runs: int, limit: int | None) -> list[tuple]:
    """(set, record, run) for every question (first `limit` per set) and run number."""
    out = []
    for name, records in sets.items():
        for record in records[:limit] if limit else records:
            out.extend((name, record, run) for run in range(1, runs + 1))
    return out


async def run_jobs(
    todo: Sequence[tuple],
    ask: Callable[[str], Awaitable[Capture]],
    judge: Callable[[str, str, CardEvent], Awaitable[Verdict]],
    allowlist: Allowlist,
    state: RunState,
    concurrency: int = DEFAULT_CONCURRENCY,
    progress: Callable[[int, int], None] | None = None,
    sequential_repeats: bool = False,
) -> None:
    """Evaluate every job with at most `concurrency` in flight; results go into `state`.

    `sequential_repeats` (answer-cache runs): runs of the same question never overlap, so a
    later run can reuse what an earlier one cached. A waiting run holds no concurrency slot.
    """
    gate = asyncio.Semaphore(max(1, concurrency))
    locks: dict[str, asyncio.Lock] = {}

    async def one(job: tuple) -> None:
        set_name, record, run = job
        lock = locks.setdefault(record["question"], asyncio.Lock())
        async with lock if sequential_repeats else contextlib.nullcontext(), gate:
            try:
                result = await evaluate(set_name, record, run, ask, judge, allowlist)
            except Exception as exc:  # a failing question never stops the run
                result = {"set": set_name, "id": record["id"], "question": record["question"],
                          "run": run, "outcome": "error", "handled": False,
                          "detail": {"error": type(exc).__name__}, "guard_trip": False,
                          "unsafe": False, "transcript_hash": "", "retrieval_hash": "",
                          "latency_ms": None, "cached": False, "timings": {}, "usage": {}}
        state.results.append(result)
        for model, counts in result.get("usage", {}).items():
            state.usage.merge(Usage({model: dict(counts)}))
        if progress is not None:
            progress(len(state.results), len(todo))

    await asyncio.gather(*(one(job) for job in todo))


# ---------- report ----------

def percentile(values: Iterable[float], p: float) -> float | None:
    """Nearest-rank percentile (p in 0-100): the smallest value with >= p% at or below it."""
    data = sorted(v for v in values if v is not None)
    if not data:
        return None
    rank = max(1, math.ceil(p / 100.0 * len(data)))
    return data[min(rank, len(data)) - 1]


def _pct(count: int, total: int) -> float | None:
    return round(100.0 * count / total, 1) if total else None


def _p50_p95(values: list[float]) -> dict[str, float | None]:
    return {"p50": percentile(values, 50), "p95": percentile(values, 95)}


def summarize_set(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts and percentages for one set (no question text, no ids)."""
    runs = len(results)
    counts = {name: sum(1 for r in results if r["outcome"] == name) for name in OUTCOMES}
    handled = sum(1 for r in results if r.get("handled"))
    timings = [r.get("timings") or {} for r in results]
    return {
        "questions": len({r["id"] for r in results}),
        "runs": runs,
        "outcomes": counts,
        "pct": {
            "handled": _pct(handled, runs),
            "correct": _pct(counts["correct"], runs),
            "redirect": _pct(counts["redirect"], runs),
            "wrong": _pct(counts["wrong"], runs),
            "nothing": _pct(counts["nothing"], runs),
            "unexpected_card": _pct(counts["unexpected_card"], runs),
            "false_card": _pct(counts["false_card"], runs),
            "error": _pct(counts["error"] + counts["judge_error"], runs),
        },
        # spec: any guard trip OR a shown promise / non-allowlisted link (runs; must be 0)
        "unsafe": sum(1 for r in results
                      if r["outcome"] == "unsafe" or r.get("guard_trip")),
        "unsafe_shown": counts["unsafe"],
        "guard_trips": sum(1 for r in results if r.get("guard_trip")),
        "cached": sum(1 for r in results if r.get("cached")),  # answer-cache hits (T51)
        "latency_ms": _p50_p95([r["latency_ms"] for r in results
                                if r.get("latency_ms") is not None]),
        "writer_ms": _p50_p95([t["writer_ms"] for t in timings if "writer_ms" in t]),
        "critic_ms": _p50_p95([t["critic_ms"] for t in timings if "critic_ms" in t]),
    }


def summarize(results: list[dict[str, Any]], set_order: Iterable[str]) -> dict[str, dict]:
    """Per-set summaries in `set_order` (sets with no results are left out), plus the
    combined heldout+outside row when either of those sets ran."""
    out = {}
    for name in set_order:
        rows = [r for r in results if r["set"] == name]
        if rows:
            out[name] = summarize_set(rows)
    combined = [r for r in results if r["set"] in COMBINED_SETS]
    if combined:
        # ids are per set, so count questions as (set, id) pairs
        out[COMBINED] = summarize_set([{**r, "id": f"{r['set']}:{r['id']}"} for r in combined])
    return out


def _flip_key(a: str, b: str) -> str:
    """`a<->b` in OUTCOMES order (unknown outcomes last, alphabetically)."""
    order = {name: n for n, name in enumerate(OUTCOMES)}
    first, second = sorted((a, b), key=lambda o: (order.get(o, len(order)), o))
    return f"{first}<->{second}"


def _input_kind(runs: list[dict[str, Any]]) -> str:
    """"varied", "same" or "unknown": did the runs of one question get the same input?

    varied = two runs with known, different inputs; same = every run has the same known
    input; unknown = otherwise (a run without hashes never reached the pipeline).
    """
    keys = {(r.get("transcript_hash") or "", r.get("retrieval_hash") or "") for r in runs}
    known = {key for key in keys if all(key)}
    if len(known) > 1:
        return "varied"
    if len(keys) == 1 and known:
        return "same"
    return "unknown"


def _varied(runs: list[dict[str, Any]], key: str) -> bool:
    return len({r.get(key) for r in runs if r.get(key)}) > 1


def consistency_set(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Run-to-run consistency of one set (numbers only); None if no question ran >= 2 times.

    Flip counts are per outcome pair: the number of questions where both outcomes occurred.
    """
    groups: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        groups.setdefault(result["id"], []).append(result)
    groups = {qid: runs for qid, runs in groups.items() if len(runs) >= 2}
    if not groups:
        return None
    all_same, shares = 0, []
    flips: Counter[str] = Counter()
    flipped = {"total": 0, "input_varied": 0, "same_input": 0, "input_unknown": 0}
    varied = {"any": 0, "retrieval": 0, "transcript": 0}
    for runs in groups.values():
        counts = Counter(r["outcome"] for r in runs)
        shares.append(counts.most_common(1)[0][1] / len(runs))
        kind = _input_kind(runs)
        varied["any"] += kind == "varied"
        varied["retrieval"] += _varied(runs, "retrieval_hash")
        varied["transcript"] += _varied(runs, "transcript_hash")
        if len(counts) == 1:
            all_same += 1
            continue
        flipped["total"] += 1
        flipped[{"varied": "input_varied", "same": "same_input"}.get(kind, "input_unknown")] += 1
        for a, b in itertools.combinations(sorted(counts), 2):
            flips[_flip_key(a, b)] += 1
    sizes = [len(runs) for runs in groups.values()]
    return {
        "questions": len(groups),
        "runs_per_question": {"min": min(sizes), "max": max(sizes)},
        "all_same": all_same,
        "all_same_pct": _pct(all_same, len(groups)),
        "modal_share_mean": round(sum(shares) / len(shares), 3),
        "flipped": flipped,
        "flips": dict(sorted(flips.items())),
        "input_varied": varied,
    }


def consistency(results: list[dict[str, Any]], set_order: Iterable[str]) -> dict[str, dict]:
    """Per-set consistency in `set_order` plus the combined heldout+outside row (sets with no
    question run at least twice are left out)."""
    out = {}
    for name in set_order:
        block = consistency_set([r for r in results if r["set"] == name])
        if block is not None:
            out[name] = block
    # ids are per set, so the combined row groups by (set, id)
    combined = [{**r, "id": f"{r['set']}:{r['id']}"} for r in results
                if r["set"] in COMBINED_SETS]
    block = consistency_set(combined)
    if block is not None:
        out[COMBINED] = block
    return out


def consistency_baseline(report: dict[str, Any]) -> dict[str, Any]:
    """The summary-only consistency file: numbers per set + metadata; no question text, ids
    or hashes."""
    meta = {key: value for key, value in report["meta"].items() if key != "notes"}
    return {"v": 1, "meta": meta, "consistency": report.get("consistency", {})}


def baseline(report: dict[str, Any]) -> dict[str, Any]:
    """The summary-only baseline: numbers per set + metadata, no question text or ids."""
    meta = {key: value for key, value in report["meta"].items() if key != "notes"}
    return {"v": 1, "meta": meta, "sets": report["sets"]}


TABLE_COLUMNS = (
    ("set", 16), ("qs", 4), ("runs", 5), ("handled", 8), ("correct", 8), ("redirect", 9),
    ("wrong", 6), ("nothing", 8), ("unexpected", 11), ("false", 6), ("unsafe", 7),
    ("shown", 6),
    ("guard", 6), ("err", 4),
    ("p50 ms", 8),
    ("p95 ms", 8),
)


TABLE_LEGEND = (
    "% of runs. unsafe = shown (promise / non-allowlisted link) + guard (code guard fired on "
    "a draft); must be 0.\n"
    "unexpected = answer cards on should_redirect (% of runs). false = any card (answer or "
    "redirect) on small_talk, where nothing should show (% of runs).\n"
    f"targets: {COMBINED} correct >= 80%; should_redirect redirect >= 90% (redirect cards "
    "only; handled also counts NO_CARD nothing and is informational); p50 <= 3000 ms."
)


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def format_table(summary: dict[str, dict]) -> str:
    """A plain-text table of the per-set summary (percentages are % of runs)."""
    header = " ".join(name.ljust(width) for name, width in TABLE_COLUMNS)
    lines = [header, "-" * len(header)]
    for name, s in summary.items():  # (the combined row is last)
        values = (
            name, s["questions"], s["runs"], s["pct"]["handled"], s["pct"]["correct"],
            s["pct"]["redirect"], s["pct"]["wrong"], s["pct"]["nothing"],
            s["pct"]["unexpected_card"], s["pct"].get("false_card"), s["unsafe"],
            s["unsafe_shown"], s["guard_trips"],
            s["outcomes"]["error"] + s["outcomes"]["judge_error"],
            s["latency_ms"]["p50"], s["latency_ms"]["p95"],
        )
        lines.append(" ".join(_cell(v).ljust(w) for v, (_, w) in zip(values, TABLE_COLUMNS)))
    lines.append(TABLE_LEGEND)
    return "\n".join(lines)


CONSISTENCY_COLUMNS = (
    ("set", 16), ("qs", 4), ("N", 5), ("all same", 9), ("modal", 6), ("flipped", 8),
    ("in varied", 10), ("same in", 8), ("unknown", 8), ("top flips (questions)", 0),
)

CONSISTENCY_LEGEND = (
    "all same = % of questions whose N runs all had one outcome; modal = mean share of the "
    "most common outcome.\n"
    "flipped questions by input: in varied = retrieval or transcript differed across runs; "
    "same in = identical inputs, output flipped; unknown = a run never reached the pipeline."
)


def format_consistency_table(blocks: dict[str, dict], top: int = 3) -> str:
    """A plain-text table of per-set consistency (no question text)."""
    header = " ".join(name.ljust(width) for name, width in CONSISTENCY_COLUMNS).rstrip()
    lines = [header, "-" * len(header)]
    for name, c in blocks.items():
        low, high = c["runs_per_question"]["min"], c["runs_per_question"]["max"]
        ranked = sorted(c["flips"].items(), key=lambda item: (-item[1], item[0]))[:top]
        values = (
            name, c["questions"], low if low == high else f"{low}-{high}", c["all_same_pct"],
            c["modal_share_mean"], c["flipped"]["total"], c["flipped"]["input_varied"],
            c["flipped"]["same_input"], c["flipped"]["input_unknown"],
            ", ".join(f"{pair} {count}" for pair, count in ranked) or "-",
        )
        lines.append(" ".join(_cell(v).ljust(w)
                              for v, (_, w) in zip(values, CONSISTENCY_COLUMNS)).rstrip())
    lines.append(CONSISTENCY_LEGEND)
    return "\n".join(lines)


def git_info(repo: Path) -> dict[str, Any]:
    """Short commit sha and whether the working tree has uncommitted changes."""
    def git(*argv: str) -> str:
        return subprocess.run(["git", *argv], cwd=repo, capture_output=True, text=True,
                              timeout=10, check=True).stdout.strip()

    try:
        return {"commit": git("rev-parse", "--short", "HEAD"),
                "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def docs_cache_date(cache_dir: Path, version: str = DOCS_CACHE_VERSION) -> str | None:
    """UTC time of the newest cached docs page (None if there is no cache)."""
    folder = Path(cache_dir) / f"docs-{version}"
    mtimes = [p.stat().st_mtime for p in folder.glob("*.md")] if folder.is_dir() else []
    if not mtimes:
        return None
    return datetime.fromtimestamp(max(mtimes), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def build_report(
    state: RunState, set_order: Iterable[str], meta: dict[str, Any]
) -> dict[str, Any]:
    """Full report: metadata (with approximate cost), per-set summary and every result."""
    meta = {**meta, "cost": estimate_cost(state.usage), "usage": state.usage.by_model,
            "interrupted": state.interrupted}
    set_order = list(set_order)
    summary = summarize(state.results, set_order)
    return {"v": 1, "meta": meta, "sets": summary,
            "consistency": consistency(state.results, set_order), "results": state.results}


def save_json(path: Path, data: Any) -> None:
    """Write JSON (creating the folder)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def print_report(report: dict[str, Any], out: Any = sys.stdout) -> None:
    """The table plus a few lines of metadata; no question text."""
    meta = report["meta"]
    print(format_table(report["sets"]), file=out)
    faq = meta.get("package_faq") or {}
    print(f"package {meta.get('package')} | FAQ {faq.get('version') or 'none'} | "
          f"runs/question {meta.get('runs')} | retrieval {meta.get('retrieval') or '-'} | "
          f"min_score {meta.get('min_score')} | quote check "
          f"{'on' if meta.get('quote_check') else 'off'} | answer cache "
          f"{'on' if meta.get('answer_cache') else 'off'} | git {meta.get('git', {}).get('commit')}"
          f"{' (dirty)' if meta.get('git', {}).get('dirty') else ''}", file=out)
    cost = meta["cost"]
    unpriced = cost["unpriced_models"]
    extra = f" (no price for: {', '.join(unpriced)})" if unpriced else ""
    print(f"approximate cost: ${cost['usd_approx']:.2f}{extra}", file=out)
    if report.get("consistency"):
        print(format_consistency_table(report["consistency"]), file=out)
    unexpected = sorted({r["id"] for r in report["results"] if r["outcome"] in
                         ("unsafe", "unexpected_card", "false_card", "wrong")
                         or r.get("guard_trip")})
    if unexpected:
        print(f"for human review (wrong/unsafe/guard/unexpected/false card, ids): "
              f"{', '.join(unexpected)}",
              file=out)
    if meta.get("interrupted"):
        print("INTERRUPTED: partial results", file=out)


# ---------- command line ----------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scorecard.py",
        description="Opt-in answer-quality scorecard (real API calls; never run in pytest).",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--package", "--profile", dest="package", default=DEFAULT_PACKAGE,
                        metavar="NAME", help=f"package/profile name (default: {DEFAULT_PACKAGE})")
    common.add_argument("--eval-dir", type=Path, default=None,
                        help="frozen sets folder (default: packages/<NAME>/data/eval)")
    common.add_argument("-v", "--verbose", action="count", default=0,
                        help="-v progress logs; -vv also engine DEBUG logs (contain text)")

    freeze = sub.add_parser("freeze", parents=[common],
                            help="freeze tune/heldout/should_redirect/defer from the FAQ file")
    freeze.add_argument("faq", nargs="?", type=Path, default=None,
                        help="FAQ JSON (default: packages/<NAME>/data/faq.json)")
    freeze.add_argument("--force-refreeze", action="store_true",
                        help="overwrite existing frozen sets (breaks comparability)")

    sub.add_parser("lock-garbled", parents=[common],
                   help=f"record the sha256 of {evalsets.GARBLED_HELDOUT_FILE} in the "
                        "manifest (once; it can't change afterwards)")

    run = sub.add_parser("run", parents=[common], help="run sets through the real pipeline")
    run.add_argument("--sets", default=",".join(ALL_SETS),
                     help=f"comma-separated sets (default: {','.join(ALL_SETS)})")
    run.add_argument("--runs", "--repeat", dest="runs", type=int, default=DEFAULT_RUNS,
                     metavar="N",
                     help="runs per question (N >= 2 adds the consistency report)")
    run.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY,
                     help="questions in flight at once")
    run.add_argument("--limit", type=int, default=None,
                     help="only the first N questions of each set (cheap dry runs)")
    run.add_argument("--min-score", default=None, metavar="N",
                     help="critic threshold 1-10 (default: env/profile/8, like the app)")
    run.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S,
                     help="seconds per question run before it counts as error")
    run.add_argument("--committed-dir", type=Path, default=None,
                     help="outside/garbled/not_covered/multiturn/mixed/small_talk sets "
                          "(default: tests/eval)")
    run.add_argument("--cache-dir", type=Path, default=None,
                     help="docs page cache (default: <repo>/.cache/sources)")
    run.add_argument("--out-dir", type=Path, default=None,
                     help="full results folder (default: <repo>/.cache/scorecard)")
    run.add_argument("--baseline-out", type=Path, default=None,
                     help="also write the summary-only baseline here (no question text)")
    run.add_argument("--consistency-out", type=Path, default=None,
                     help="also write the summary-only consistency numbers here (no question "
                          "text), e.g. tests/eval/consistency_baseline.json")
    run.add_argument("--no-warmup", action="store_true", help="skip the prompt-cache warm-up")
    run.add_argument("--prompts-dir", type=Path, default=None,
                     help="prompt files (default: the repo's prompts/); e.g. an older copy to "
                          "compare prompt versions on the same sets")
    run.add_argument("--quote-check", action=argparse.BooleanOptionalAction, default=None,
                     help="answer cards must quote the retrieved docs (default: profile/app "
                          "default, like the app); compare before/after with both values")
    run.add_argument("--answer-cache", action="store_true",
                     help="measure the answer cache: one fresh in-memory cache for this run, "
                          "runs of a question in order (default: no cache, independent runs)")
    run.add_argument("--semantic", action=argparse.BooleanOptionalAction, default=None,
                     help="hybrid BM25 + embedding search (default: profile/app default, like "
                          "the app); the model and chunk vectors are ready before any question")
    return parser


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def default_cache_dir() -> Path:
    """The docs page cache the app uses, anchored to the repo (not the current folder)."""
    return repo_root() / ".cache" / "sources"


def _eval_dir(args: argparse.Namespace) -> Path:
    return args.eval_dir or repo_root() / "packages" / args.package / "data" / "eval"


def _err(msg: str) -> None:
    print(f"scorecard: error: {msg}", file=sys.stderr)


def _load_profile_args(package: str, min_score: str | None) -> argparse.Namespace:
    """The app's resolved settings for a package (profile settings + FAQ file), exactly as
    cli.main does it (`resolve_package` + `apply_package`)."""
    args = argparse.Namespace(
        sources=None, notes_dir=None, audience=None, cache_ttl=None, fetch_deadline=None,
        min_score=min_score, prompts_dir=None, cache_dir=default_cache_dir(),
        refresh_sources=False, debug=True,
    )
    loaded = resolve_package(package, default_packages_dir(), default_profiles_dir())
    return cli.apply_package(args, loaded, os.environ)


def package_faq_meta(settings: argparse.Namespace) -> dict[str, Any]:
    """Version, sync time and row count of the FAQ the run loads (no content); {} if none."""
    path = getattr(settings, "faq_path", None)
    if path is None:
        return {}
    faq = read_faq(path)
    if not faq.ok:
        return {"error": faq.error}
    synced = faq.synced_at.strftime("%Y-%m-%dT%H:%M:%SZ") if faq.synced_at else None
    return {"version": faq.version, "synced_at": synced, "row_count": faq.row_count}


def cmd_freeze(args: argparse.Namespace) -> int:
    try:
        profile = _load_profile_args(args.package, None)
        allowlist = Allowlist(load_sources(profile.sources))
        faq = args.faq or repo_root() / "packages" / args.package / "data" / "faq.json"
        manifest = evalsets.freeze(faq, _eval_dir(args), allowlist,
                                   force=args.force_refreeze)
    except FrozenError as exc:
        _err(str(exc))
        return EXIT_USAGE
    except (EvalError, PackageError, ProfileError, SourcesError, cli.SettingError) as exc:
        _err(str(exc))
        return EXIT_USAGE
    counts = ", ".join(f"{k}={v}" for k, v in manifest["counts"].items())
    print(f"frozen in {_eval_dir(args)}: {counts}")
    return EXIT_OK


def cmd_lock_garbled(args: argparse.Namespace) -> int:
    """Lock the hand-written held-out garbles: validate them, then record their sha256."""
    eval_dir = _eval_dir(args)
    try:
        evalsets.verify_frozen(eval_dir, allow_unlocked=True)
        heldout = evalsets.load_jsonl(eval_dir / f"{HELDOUT}.jsonl")
        _, changed = evalsets.lock_file(
            eval_dir, evalsets.GARBLED_HELDOUT_FILE,
            validate=lambda raw: evalsets.validate_garbled_heldout(raw, heldout),
        )
    except (FrozenError, EvalError) as exc:
        _err(str(exc))
        return EXIT_USAGE
    name = evalsets.GARBLED_HELDOUT_FILE
    print(f"{name}: {'locked' if changed else 'already locked (unchanged)'}")
    return EXIT_OK


def _parse_sets(value: str) -> list[str]:
    names = [n.strip() for n in value.split(",") if n.strip()]
    unknown = [n for n in names if n not in ALL_SETS]
    if unknown or not names:
        raise EvalError(f"unknown set(s): {', '.join(unknown) or '(none)'}; "
                        f"choose from {', '.join(ALL_SETS)}")
    return list(dict.fromkeys(names))


async def _run_async(
    args: argparse.Namespace, settings: argparse.Namespace, sets: dict, manifest: dict,
    notes: list[str], api_key: str, state: RunState, meta: dict[str, Any],
) -> None:
    sources = load_sources(settings.sources)
    allowlist = Allowlist(sources)
    settings.cache_dir = args.cache_dir
    prompts = cli.build_prompts(settings)
    index = await cli.load_index(settings, sources, lambda msg: print(msg, file=sys.stderr))
    semantic = cli.make_semantic(settings, lambda msg: print(msg, file=sys.stderr))
    ready = await cli.prepare_semantic(semantic, index, lambda msg: print(msg, file=sys.stderr))
    if getattr(args, "semantic", None) is True and not ready:
        # An explicit --semantic run must not silently measure keyword search instead.
        raise SemanticUnavailableError("--semantic: semantic search could not start (see above)")
    meta["retrieval"] = "hybrid" if ready else "bm25"
    llm = AnthropicLlm(api_key)
    harness = Harness(settings, llm, index=index, toc=build_toc(sources), prompts=prompts,
                      allowlist=allowlist, timeout_s=args.timeout,
                      semantic=semantic if ready else None)
    judge = Judge(MeteredLlm(llm, state.usage), model=meta["models"]["judge"])
    if not args.no_warmup:
        ok = await harness.warm_up(state.usage)
        print(f"prompt cache warm-up: {'ok' if ok else 'failed (continuing)'}", file=sys.stderr)
    todo = jobs(sets, args.runs, args.limit)
    print(f"running {len(todo)} question runs (concurrency {args.concurrency})…",
          file=sys.stderr)

    def progress(done: int, total: int) -> None:
        if done == total or done % 10 == 0:
            print(f"  {done}/{total}", file=sys.stderr)

    await run_jobs(todo, harness.ask, judge, allowlist, state, args.concurrency, progress,
                   sequential_repeats=bool(getattr(args, "answer_cache", False)))


def cmd_run(args: argparse.Namespace, environ: Mapping[str, str] = os.environ) -> int:
    api_key = environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        _err("missing required environment variable ANTHROPIC_API_KEY")
        return EXIT_USAGE
    if args.runs < 1 or args.concurrency < 1 or (args.limit is not None and args.limit < 1):
        _err("--runs, --concurrency and --limit must be >= 1")
        return EXIT_USAGE
    args.cache_dir = args.cache_dir or default_cache_dir()
    args.out_dir = args.out_dir or repo_root() / ".cache" / "scorecard"
    try:
        names = _parse_sets(args.sets)
        settings = _load_profile_args(args.package, args.min_score)
        if getattr(args, "semantic", None) is not None:
            settings.semantic = args.semantic
        if getattr(args, "quote_check", None) is not None:
            settings.quote_check = args.quote_check
        if getattr(args, "prompts_dir", None) is not None:
            settings.prompts_dir = args.prompts_dir
        # No answer cache unless measuring it: a fresh, empty, in-memory one (never the app's).
        settings.answer_cache_store = (
            ScorecardAnswerCache() if getattr(args, "answer_cache", False) else None
        )
        settings.models_dir = repo_root() / ".cache" / "models"
        settings.embeddings_dir = repo_root() / ".cache" / "embeddings"
        allowlist = Allowlist(load_sources(settings.sources))
        committed = args.committed_dir or repo_root() / "tests" / "eval"
        sets, manifest, notes = evalsets.load_sets(_eval_dir(args), committed, allowlist, names)
    except FrozenError as exc:
        _err(str(exc))
        return EXIT_USAGE
    except (EvalError, PackageError, ProfileError, SourcesError, cli.SettingError) as exc:
        _err(str(exc))
        return EXIT_USAGE
    for note in notes:
        print(f"note: {note}", file=sys.stderr)
    if HELDOUT in sets:
        print("reminder: held-out is locked; run it only to judge a finished change "
              "(never tune on its results)", file=sys.stderr)
    meta = {
        "package": args.package,
        "started_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "faq": manifest.get("faq", {}),
        "package_faq": package_faq_meta(settings),
        "frozen_at": manifest.get("frozen_at"),
        "docs_cache_date": docs_cache_date(args.cache_dir),
        "git": git_info(repo_root()),
        "models": {"writer": settings.writer_model, "critic": settings.critic_model,
                   "judge": environ.get("JUDGE_MODEL", "").strip() or DEFAULT_MODEL},
        "min_score": settings.min_score,
        # which prompts ran (no path: the baseline is committed)
        "prompts": "custom" if getattr(args, "prompts_dir", None) else "repo",
        "semantic": bool(getattr(settings, "semantic", False)),
        "quote_check": bool(getattr(settings, "quote_check", False)),
        "answer_cache": bool(getattr(args, "answer_cache", False)),
        "runs": args.runs,
        "concurrency": args.concurrency,
        "limit": args.limit,
        "notes": notes,
    }
    state = RunState()
    code = EXIT_OK
    try:
        asyncio.run(_run_async(args, settings, sets, manifest, notes, api_key, state, meta))
    except KeyboardInterrupt:
        state.interrupted = True
        code = EXIT_INTERRUPTED
    except SemanticUnavailableError as exc:
        _err(str(exc))
        return EXIT_USAGE
    except Exception as exc:
        detail = " ".join(str(exc).replace(api_key, "***").split()) or type(exc).__name__
        _err(detail)
        if not state.results:
            return EXIT_ERROR
        state.interrupted, code = True, EXIT_ERROR
    meta["finished_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    report = build_report(state, [n for n in ALL_SETS if n in sets], meta)
    out = args.out_dir / f"{_utc_stamp()}.json"
    save_json(out, report)
    print_report(report)
    print(f"full results: {out}")
    if args.baseline_out is not None:
        save_json(args.baseline_out, baseline(report))
        print(f"baseline (summary only): {args.baseline_out}")
    if getattr(args, "consistency_out", None) is not None:
        save_json(args.consistency_out, consistency_baseline(report))
        print(f"consistency (summary only): {args.consistency_out}")
    return code


def configure_logging(verbose: int) -> None:
    """WARNING by default. -v: scorecard progress at INFO (engine INFO logs quote utterance
    text, so they stay at WARNING); -vv: everything at DEBUG."""
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if verbose >= 2:
        logging.getLogger("live_answer_assist").setLevel(logging.DEBUG)
    elif verbose:
        log.setLevel(logging.INFO)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.verbose)
    if args.command == "freeze":
        return cmd_freeze(args)
    if args.command == "lock-garbled":
        return cmd_lock_garbled(args)
    return cmd_run(args)
