"""Per-call docs search: narrows candidates while the customer talks and carries the call topic.

`CallSearch` wraps a `DocsIndex` for one call. The core feeds it every `TranscriptEvent`
(`observe`); the card pipeline uses it as its retriever (`search`).

- Interim narrowing: on customer interim / segment-final events, the growing utterance text
  (its last `MAX_INTERIM_WORDS` words) is searched (debounced, at most once per `debounce_s`;
  a search is sub-millisecond). The latest
  candidate scores are kept for that utterance and merged, with a small weight, into the final
  search when the utterance ends. No LLM calls, no tasks or timers.
- Topic carryover: each finished turn (customer: from its final search; rep: from a search of
  the rep's words) adds its top chunks' topics to a per-call score that decays every turn. The
  top topic(s) are passed to `DocsIndex` as boost hints, strongly for short follow-ups ("what's
  the limit on that?") and mildly for full questions. For a full question the hint only boosts
  chunks that are already lexically close to its best match, so a clearly different question
  ("how do I get word timestamps?" after an SDK question) is not pulled back to the old topic.

- Setting carryover (T43c, T43e): finished customer utterances are remembered (the last
  `SETTING_TURNS`). The customer's earlier statements (their model, deployment, language,
  ...) = the remembered ones without the question's own fragments and anything said after
  them (`earlier`).
  - BM25: each earlier statement not already in the recent-turns `context` (those are
    searched with the context weight) is scored as a secondary query, weighted
    `SETTING_CONTEXT_RATIO` x the query's context weight x `topic_decay` per newer customer
    statement, and added only to chunks the query (or its context) already scores;
  - hybrid: the semantic ranking of the newest `SETTING_EMBED_TURNS` earlier statements (in
    the context or not: the question's own semantic ranking embeds no context for full
    questions) + the query is fused in as a third RRF list with weight
    `SETTING_SEMANTIC_WEIGHT` (below the question's own two lists), keeping only chunks
    already in the question's own BM25 or semantic list. Its vector is prefetched on the
    question's segment final unless the utterance is cut (`max_interim_words`); a miss
    (e.g. a question the Core merged from fragments) is counted
    (`setting_prefetch_misses`) and embedded then.
  Invariant: the setting only reorders chunks the question's own search (BM25 with its
  context, or its semantic ranking) already returns as candidates; it never adds a chunk, so
  never a page, that the question's own candidates lack. A search with no earlier customer
  statement (a single question) is exactly what it was without it.

- Hybrid ranking (optional `semantic`, see `engine/semantic.py`): the final search also ranks
  chunks by embedding similarity and fuses both rankings by reciprocal rank fusion. The query
  is embedded on interim transcripts too (debounced like the BM25 narrowing, plus every
  segment final), so the final search usually reuses a cached vector. If the semantic index for
  the current docs index isn't ready (model still loading) or semantic search failed, the
  search is BM25 only, and interim queries aren't embedded (no work competing with the build).

- Index swap: `swap_index` replaces the index mid-call (background docs refresh). Every method
  reads `self.index` once and uses that object throughout, so a search sees the old or the new
  index, never a mix. Interim candidates are chunk positions, so they are kept with the index
  they came from and dropped if it changed; topic scores (topic names) carry over.

No env reads, no global state; one `CallSearch` per call.
"""

from __future__ import annotations

import logging
import time
from collections import OrderedDict, deque
from typing import Callable, Sequence

from live_answer_assist.engine.docs_index import (
    CONTEXT_WEIGHT,
    DEFAULT_K,
    SHORT_QUERY_CONTEXT_WEIGHT,
    SHORT_QUERY_TERMS,
    TOPIC_BOOST,
    Chunk,
    DocsIndex,
    tokenize,
)
from live_answer_assist.engine.semantic import SemanticSearch, rrf_merge
from live_answer_assist.engine.speculation import SPECULATIVE_EFFECTS
from live_answer_assist.events import TranscriptEvent

log = logging.getLogger(__name__)

DEBOUNCE_S = 0.25
# Each finished turn multiplies every topic score by TOPIC_DECAY before adding its own topics.
TOPIC_DECAY = 0.7
CUSTOMER_TURN_WEIGHT = 1.0
REP_TURN_WEIGHT = 0.6
# Topics come from this many top chunks of a turn, weighted by their share of the score.
TOPIC_TURN_CHUNKS = 3
MIN_TOPIC_SCORE = 0.3
# A second topic is hinted only if it is at least this fraction of the top topic's score.
SECOND_TOPIC_RATIO = 0.5
MAX_TOPIC_HINTS = 2
# Full questions get a milder topic boost than short follow-ups, so the call topic never
# overrides what the customer actually asked.
SHORT_QUERY_TOPIC_BOOST = TOPIC_BOOST
LONG_QUERY_TOPIC_BOOST = 1.2
# For full questions, only chunks scoring at least this fraction of the best match get the boost.
LONG_QUERY_TOPIC_MIN_RATIO = 0.75
# Interim candidates add up to this fraction of the best final score.
CANDIDATE_WEIGHT = 0.2
CANDIDATE_K = 12
# Interim searches use only the last this-many words of a long, still-growing utterance.
MAX_INTERIM_WORDS = 60
MAX_PREPARED = 4
# Setting carryover: earlier customer statements remembered, and the newest one's term weight
# as a fraction of the query's context weight (1.0: like the recent turns, below the question's
# own terms); each older statement weighs `topic_decay` times less.
SETTING_TURNS = 6
SETTING_CONTEXT_RATIO = 1.0
# Hybrid: the semantic ranking of "earlier statements + query" (the newest this-many
# statements) is fused with this weight (the question's own two rankings weigh 1 each).
SETTING_EMBED_TURNS = 3
SETTING_SEMANTIC_WEIGHT = 0.5
_DROP_TOPIC_SCORE = 0.01


class CallSearch:
    """Docs search for one call: interim candidates + decaying topic hints over a DocsIndex."""

    def __init__(
        self,
        index: DocsIndex,
        *,
        clock: Callable[[], float] = time.monotonic,
        debounce_s: float = DEBOUNCE_S,
        topic_decay: float = TOPIC_DECAY,
        short_topic_boost: float = SHORT_QUERY_TOPIC_BOOST,
        long_topic_boost: float = LONG_QUERY_TOPIC_BOOST,
        long_topic_min_ratio: float = LONG_QUERY_TOPIC_MIN_RATIO,
        candidate_weight: float = CANDIDATE_WEIGHT,
        max_interim_words: int = MAX_INTERIM_WORDS,
        semantic: SemanticSearch | None = None,
        setting_turns: int = SETTING_TURNS,
        setting_ratio: float = SETTING_CONTEXT_RATIO,
        setting_semantic_weight: float = SETTING_SEMANTIC_WEIGHT,
    ) -> None:
        self.index = index
        self.semantic = semantic
        self._clock = clock
        self.debounce_s = debounce_s
        self.topic_decay = topic_decay
        self.short_topic_boost = short_topic_boost
        self.long_topic_boost = long_topic_boost
        self.long_topic_min_ratio = long_topic_min_ratio
        self.candidate_weight = candidate_weight
        self.max_interim_words = max_interim_words
        self.setting_ratio = setting_ratio
        self.setting_semantic_weight = setting_semantic_weight
        self._topic_scores: dict[str, float] = {}
        # Finished customer utterances (single-spaced, oldest first): the call's stated setting.
        self._said: deque[str] = deque(maxlen=max(setting_turns, 0))
        # Current (unfinished) customer utterance.
        self._segments: list[str] = []
        self._interim = ""
        self._last_run: float | None = None
        self._last_text = ""
        self._candidates: dict[int, float] = {}
        self._candidates_index = index  # the index `_candidates` positions refer to
        # Finished customer utterance text -> (its index, its interim candidates), until searched.
        self._prepared: OrderedDict[str, tuple[DocsIndex, dict[int, float]]] = OrderedDict()
        # Diagnostic counters. They include searches of speculative runs (T46) that were later
        # wasted (cancelled or discarded); only call state is deferred, not these counts.
        self.interim_searches = 0
        self.hybrid_searches = 0
        self.setting_prefetch_misses = 0
        self.swaps = 0

    def swap_index(self, index: DocsIndex) -> None:
        """Use `index` from now on (one attribute assignment; in-flight searches keep theirs)."""
        self.index = index
        self.swaps += 1

    # ---------- state (read-only views) ----------

    @property
    def candidates(self) -> dict[int, float]:
        """Normalized candidate scores (chunk position -> 0..1) for the current utterance."""
        return dict(self._candidates)

    def candidate_chunks(self) -> list[Chunk]:
        """Candidate chunks for the current utterance, best first."""
        index, candidates = self._candidates_index, self._candidates
        if index is not self.index:  # the index was swapped: positions no longer apply
            return []
        return [chunk for chunk, _ in index.top(candidates, CANDIDATE_K)]

    def earlier(self, query: str) -> list[str]:
        """Customer statements remembered before `query` (oldest first).

        The query's own fragments (the newest remembered utterances contained in it) and
        anything remembered after them are not earlier.
        """
        said = list(self._said)
        padded = f" {_normalize(query)} "
        for n in range(len(said) - 1, -1, -1):
            if f" {_normalize(said[n])} " in padded:  # the query's last fragment ends here
                while n > 0 and f" {_normalize(said[n - 1])} " in padded:
                    n -= 1
                return said[:n]
        # No remembered utterance is part of the query: it isn't remembered yet (the prefetch
        # on its segment final, or a caller searching before its utterance end was observed)
        # or its text differs from what was observed. Everything remembered came before it.
        return said

    def setting(self, query: str, context: str = "") -> list[tuple[str, float]]:
        """Earlier customer statements for a search of `query` with their recency weights
        (newest first: 1, topic_decay, topic_decay^2, ...). Statements already in `context`
        are skipped: they are searched with the context weight already."""
        known = f" {_normalize(context)} "
        out: list[tuple[str, float]] = []
        weight = 1.0
        for text in reversed(self.earlier(query)):
            if f" {_normalize(text)} " not in known:
                out.append((text, weight))
            weight *= self.topic_decay
        return out

    def setting_query(self, query: str, earlier: Sequence[str] | None = None) -> str:
        """The secondary semantic query: the last `SETTING_EMBED_TURNS` earlier customer
        statements, then `query`; '' if there are none.

        Unlike the BM25 setting, statements still in the recent-turns context are kept: the
        question's own semantic ranking embeds no context for full questions (T43e: skipping
        them lost multiturn pages in the real pipeline)."""
        earlier = self.earlier(query) if earlier is None else earlier
        if not earlier or SETTING_EMBED_TURNS <= 0:
            return ""
        return " ".join([*earlier[-SETTING_EMBED_TURNS:], query])

    def topic_scores(self) -> dict[str, float]:
        """Current decayed topic scores."""
        return dict(self._topic_scores)

    def current_topics(self) -> list[str]:
        """Topic hints: the top topic (and a close second), if strong enough."""
        ranked = sorted(self._topic_scores.items(), key=lambda kv: (-kv[1], kv[0]))
        if not ranked or ranked[0][1] < MIN_TOPIC_SCORE:
            return []
        best = ranked[0][1]
        return [
            topic for topic, value in ranked[:MAX_TOPIC_HINTS]
            if value >= MIN_TOPIC_SCORE and value >= best * SECOND_TOPIC_RATIO
        ]

    # ---------- transcript intake ----------

    def observe(self, event: TranscriptEvent) -> None:
        """Update per-call state from one transcript event. Cheap; never calls an LLM."""
        text = event.text.strip()
        if event.utterance_end:
            if event.speaker == "customer":
                self._finish_customer(text)
                self._remember(text)
            elif text:
                index = self.index
                self._note_turn(index.top(index.score(text), TOPIC_TURN_CHUNKS),
                                REP_TURN_WEIGHT)
            return
        if event.speaker != "customer" or not text:
            return
        if event.is_final:
            self._segments.append(text)
            self._interim = ""
        else:
            self._interim = text
        self._maybe_narrow()
        if event.is_final:
            growing = self._growing_text()
            self._prefetch(growing)  # cached for the final search
            self._prefetch_setting(growing)

    def _prefetch_setting(self, growing: str) -> None:
        """Embed the setting query the final search will most likely use (the utterance so
        far as the query; no newer statement is remembered yet). Skipped when the key will
        differ for sure (the utterance is longer than `max_interim_words`, so `growing` is
        cut). A question the Core merges from fragments gets another key: the final search
        counts a miss and embeds it then."""
        if not self._said or self.semantic is None:
            return
        full = " ".join(self._segments + ([self._interim] if self._interim else []))
        if growing != full:
            return
        self._prefetch(self.setting_query(growing))

    def _commit_search(self, committed: str, ranked: Sequence[tuple[Chunk, float]]) -> None:
        """A used speculative search's state changes, as the normal search of the committed
        utterance makes them: its recorded candidates are consumed and the turn is noted."""
        self._prepared.pop(committed.strip(), None)
        self._note_turn(ranked, CUSTOMER_TURN_WEIGHT)

    def _in_progress(self, query: str) -> bool:
        """True if `query` is the customer utterance still in progress (no utterance end yet)."""
        current = " ".join(self._segments + ([self._interim] if self._interim else []))
        return bool(current.strip()) and _normalize(current) == _normalize(query)

    def _growing_text(self) -> str:
        """The current utterance so far, capped to its last `max_interim_words` words."""
        text = " ".join(self._segments + ([self._interim] if self._interim else []))
        words = text.split()
        if len(words) <= self.max_interim_words:
            return text
        return " ".join(words[-self.max_interim_words:]) if self.max_interim_words > 0 else ""

    def _maybe_narrow(self) -> None:
        """Search the growing utterance if the debounce interval has passed."""
        now = self._clock()
        if self._last_run is not None and now - self._last_run < self.debounce_s:
            return
        text = self._growing_text()
        if text == self._last_text:
            return
        self._last_run, self._last_text = now, text
        index = self.index
        scores = index.score(text, topics=self.current_topics(), **self._boost_for(text))
        ranked = index.rank(scores, CANDIDATE_K)
        best = ranked[0][1] if ranked else 0.0
        self._candidates = {i: value / best for i, value in ranked} if best > 0 else {}
        self._candidates_index = index
        self.interim_searches += 1
        self._prefetch(text)

    def _prefetch(self, text: str) -> None:
        """Embed interim `text` for the final search, once the current index is embedded."""
        semantic = self.semantic
        if text and semantic is not None and semantic.ready_for(self.index) is not None:
            semantic.prefetch(text)

    def _finish_customer(self, text: str) -> None:
        """Freeze the utterance's candidates for its final search; reset interim state."""
        if text and self._candidates:
            self._prepared[text] = (self._candidates_index, self._candidates)
            self._prepared.move_to_end(text)
            while len(self._prepared) > MAX_PREPARED:
                self._prepared.popitem(last=False)
        self._segments, self._interim = [], ""
        self._last_run, self._last_text = None, ""
        self._candidates = {}

    def _remember(self, text: str) -> None:
        """Keep a finished customer utterance with search terms as setting (bounded)."""
        if self._said.maxlen and tokenize(text):
            self._said.append(" ".join(text.split()))

    # ---------- topics ----------

    def _note_turn(self, ranked: Sequence[tuple[Chunk, float]], weight: float) -> None:
        """Decay every topic, then add this turn's topics (shares of its top chunks' scores)."""
        for topic in list(self._topic_scores):
            value = self._topic_scores[topic] * self.topic_decay
            if value < _DROP_TOPIC_SCORE:
                del self._topic_scores[topic]
            else:
                self._topic_scores[topic] = value
        top = [(c.topic, s) for c, s in ranked[:TOPIC_TURN_CHUNKS] if c.topic and s > 0]
        total = sum(s for _, s in top)
        for topic, value in top:
            self._topic_scores[topic] = self._topic_scores.get(topic, 0.0) + (
                weight * value / total
            )

    def _boost_for(self, query: str) -> dict[str, float]:
        """Topic boost arguments for `DocsIndex.score`: full boost for short follow-ups, a mild,
        gated boost for full questions."""
        if len(set(tokenize(query))) <= SHORT_QUERY_TERMS:
            return {"topic_boost": self.short_topic_boost, "topic_min_ratio": 0.0}
        return {"topic_boost": self.long_topic_boost,
                "topic_min_ratio": self.long_topic_min_ratio}

    # ---------- retriever interface (used by the card pipeline) ----------

    def search(
        self,
        query: str,
        k: int = DEFAULT_K,
        *,
        context: str = "",
        topics: Sequence[str] = (),
    ) -> list[Chunk]:
        """Final search for a finished customer utterance; updates the call topic.

        Topic hints come from earlier turns only (plus any `topics` given). Interim candidates
        recorded for this exact utterance are merged in with a small weight, but only if the
        final query itself matches something (candidates never stand in for a miss).

        Inside a speculative run (T46, `SPECULATIVE_EFFECTS` set) the search changes no call
        state: consuming the recorded candidates and updating the call topic are deferred
        until the core uses the run (then keyed by the committed utterance), and dropped if
        the run is wasted.
        """
        index = self.index  # read once: a concurrent swap never mixes two indexes
        deferred = SPECULATIVE_EFFECTS.get()
        hints = list(dict.fromkeys([*topics, *self.current_topics()]))
        scores = index.score(query, context=context, topics=hints, **self._boost_for(query))
        if deferred is None:
            prepared_index, candidates = self._prepared.pop(query.strip(), (None, None))
        else:
            prepared_index, candidates = self._prepared.get(query.strip(), (None, None))
        if prepared_index is None and self._in_progress(query):
            # A speculative search (T46) before the utterance end: the same candidates its
            # utterance end would have recorded.
            prepared_index, candidates = self._candidates_index, dict(self._candidates)
        if prepared_index is not index:  # recorded against a swapped-out index
            candidates = None
        if candidates and scores:
            best = max(scores.values())
            for i, value in candidates.items():
                scores[i] = scores.get(i, 0.0) + self.candidate_weight * best * value
        setting = self.setting(query, context) if scores else []
        if setting:
            self._add_setting(index, scores, query, setting)
        fused = self._fuse(index, scores, query, context)
        ranked = index.top(scores if fused is None else fused, k)
        if deferred is None:
            self._note_turn(ranked, CUSTOMER_TURN_WEIGHT)
        else:
            deferred.defer(lambda committed: self._commit_search(committed, ranked))
        log.debug("search: topics=%s candidates=%d setting=%d hybrid=%s results=%d",
                  hints, len(candidates or ()), len(setting), fused is not None, len(ranked))
        return [chunk for chunk, _ in ranked]

    def _add_setting(
        self,
        index: DocsIndex,
        scores: dict[int, float],
        query: str,
        setting: Sequence[tuple[str, float]],
    ) -> None:
        """Add the earlier statements' BM25 scores to the chunks `scores` already holds (in
        place), each weighted `setting_ratio` x the query's context weight x its recency
        weight. Only chunks the query (or its context) matches get it: the setting reorders
        them, it never brings in a page the question doesn't touch."""
        short = len(set(tokenize(query))) <= SHORT_QUERY_TERMS
        base = self.setting_ratio * (SHORT_QUERY_CONTEXT_WEIGHT if short else CONTEXT_WEIGHT)
        extra: dict[int, float] = {}
        for text, weight in setting:
            for i, value in index.score(text).items():
                if i in scores:
                    extra[i] = extra.get(i, 0.0) + base * weight * value
        for i, value in extra.items():
            scores[i] += value

    def _fuse(
        self, index: DocsIndex, scores: dict[int, float], query: str, context: str
    ) -> dict[int, float] | None:
        """BM25 scores fused with the semantic ranking (RRF); None if semantic isn't ready.

        A short follow-up ("what's the limit on that?") is embedded with its context, as BM25
        weighs context more for short queries. With earlier customer statements, the semantic
        ranking of `setting_query` (statements + query), limited to chunks the first two
        lists hold, is fused in too, with weight
        `SETTING_SEMANTIC_WEIGHT` (its vector is usually prefetched on the segment final).
        """
        if self.semantic is None:
            return None
        text = query
        if context.strip() and len(set(tokenize(query))) <= SHORT_QUERY_TERMS:
            text = f"{context} {query}"
        semantic = self.semantic.rank(index, text)
        if semantic is None:
            return None
        depth = self.semantic.depth
        lexical = [i for i, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:depth]]
        rankings, weights = [lexical, semantic], [1.0, 1.0]
        setting = self._setting_ranking(index, query, {*lexical, *semantic})
        if setting:
            rankings.append(setting)
            weights.append(self.setting_semantic_weight)
        self.hybrid_searches += 1
        return rrf_merge(rankings, self.semantic.rrf_k, weights)

    def _setting_ranking(self, index: DocsIndex, query: str, pool: set[int]) -> list[int]:
        """Semantic ranking of `setting_query`, keeping only chunks in `pool` (the question's
        own BM25 and semantic lists): it reorders them, it never adds one. [] without a
        setting or if semantic search fails."""
        semantic = self.semantic
        text = self.setting_query(query)
        if semantic is None or not text:
            return []
        if not semantic.is_cached(text):
            self.setting_prefetch_misses += 1
            log.debug("search: setting query was not prefetched")
        ranked = semantic.rank(index, text)
        return [i for i in ranked if i in pool] if ranked else []

    def neighbours(self, chunk: Chunk) -> list[Chunk]:
        """Same-page neighbours of a retrieved chunk (see `DocsIndex.neighbours`)."""
        return self.index.neighbours(chunk)


def _normalize(text: str) -> str:
    """Lowercase, single-spaced text (for matching remembered utterances)."""
    return " ".join(text.lower().split())
