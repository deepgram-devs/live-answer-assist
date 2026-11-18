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
from collections import OrderedDict
from typing import Callable, Sequence

from dg_link_helper.engine.docs_index import (
    DEFAULT_K,
    SHORT_QUERY_TERMS,
    TOPIC_BOOST,
    Chunk,
    DocsIndex,
    tokenize,
)
from dg_link_helper.engine.semantic import SemanticSearch, rrf_merge
from dg_link_helper.events import TranscriptEvent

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
        self._topic_scores: dict[str, float] = {}
        # Current (unfinished) customer utterance.
        self._segments: list[str] = []
        self._interim = ""
        self._last_run: float | None = None
        self._last_text = ""
        self._candidates: dict[int, float] = {}
        self._candidates_index = index  # the index `_candidates` positions refer to
        # Finished customer utterance text -> (its index, its interim candidates), until searched.
        self._prepared: OrderedDict[str, tuple[DocsIndex, dict[int, float]]] = OrderedDict()
        self.interim_searches = 0
        self.hybrid_searches = 0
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
            self._prefetch(self._growing_text())  # cached for the final search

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
        if semantic is not None and semantic.ready_for(self.index) is not None:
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
        """
        index = self.index  # read once: a concurrent swap never mixes two indexes
        hints = list(dict.fromkeys([*topics, *self.current_topics()]))
        scores = index.score(query, context=context, topics=hints, **self._boost_for(query))
        prepared_index, candidates = self._prepared.pop(query.strip(), (None, None))
        if prepared_index is not index:  # recorded against a swapped-out index
            candidates = None
        if candidates and scores:
            best = max(scores.values())
            for i, value in candidates.items():
                scores[i] = scores.get(i, 0.0) + self.candidate_weight * best * value
        fused = self._fuse(index, scores, query, context)
        ranked = index.top(scores if fused is None else fused, k)
        self._note_turn(ranked, CUSTOMER_TURN_WEIGHT)
        log.debug("search: topics=%s candidates=%d hybrid=%s results=%d",
                  hints, len(candidates or ()), fused is not None, len(ranked))
        return [chunk for chunk, _ in ranked]

    def _fuse(
        self, index: DocsIndex, scores: dict[int, float], query: str, context: str
    ) -> dict[int, float] | None:
        """BM25 scores fused with the semantic ranking (RRF); None if semantic isn't ready.

        A short follow-up ("what's the limit on that?") is embedded with its context, as BM25
        weighs context more for short queries.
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
        self.hybrid_searches += 1
        return rrf_merge([lexical, semantic], self.semantic.rrf_k)

    def neighbours(self, chunk: Chunk) -> list[Chunk]:
        """Same-page neighbours of a retrieved chunk (see `DocsIndex.neighbours`)."""
        return self.index.neighbours(chunk)
