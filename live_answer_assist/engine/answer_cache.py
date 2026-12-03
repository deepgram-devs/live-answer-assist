"""Answer cache (T51): reuse an approved answer card when the same question comes in with the
same inputs, so a question that was answered once is not redrafted (and possibly redirected)
by a new writer + critic sample.

What is cached: only answer cards that passed the code guards and the critic. Never no_answer
redirects, NO_CARD, errors or speculative runs. A hit re-runs the code guards (allowlist,
commitment guard) on the cached text, so a changed allowlist never lets an old link through.

Key (see `answer_key`): the normalized question + a hash of the retrieved knowledge block (the
retrieved chunks' content in order) + the pipeline scope (`scope_hash`: prompt and addenda
text, table of contents, team list, quote_check, writer/critic model and settings, min_score)
+ the cache's `namespace` (package, docs version, FAQ version; set by whoever builds the cache).
Entries made under another scope or namespace are cleared on the first lookup that sees the
change.

Context rule (`context_dependent`): a question is answered from the cache only if it reads
on its own. It is context-dependent, so never looked up or stored, when any of these hold:

1. it contains a word that refers back to something said earlier: a pronoun or demonstrative
   (it, this, that, these, those, they, them, one, same, ...; `REFERRING_WORDS`), even where
   the word is harmless ("is it possible ..."); a miss only costs the normal pipeline;
2. it starts like a continuation ("and ...", "also ...", "what about ...", "how about ...") or
   ends like a comparison with an earlier turn ("... too", "... as well", "... instead");
3. it has at most `SHORT_QUERY_TERMS` distinct search terms ("streaming?", "the rate limit?"):
   the docs search itself treats such queries as follow-ups (it weighs the recent turns more,
   embeds them with the query and boosts the call's topic), so their retrieval is driven by
   the conversation;
4. the rep's pre-call brief is set (call context the writer and critic see).

A longer, self-contained question can still be reordered by the call's earlier statements in
the docs search. That influence is part of the key: the retrieved block's hash differs from the
same question asked without it, so a card is only ever served for exactly the chunks it was
written from. The rule uses only general English function words and the search's own
short-query threshold, never words from any question set.

No file I/O here: `MemoryAnswerCache` keeps entries in memory; cli.py's file store (see
`live_answer_assist.answer_store`) persists them.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol

from live_answer_assist.engine.docs_index import SHORT_QUERY_TERMS, tokenize

# Bump when the key or entry format changes: every older entry stops matching.
KEY_VERSION = 1
TTL_S = 7 * 24 * 3600.0
MAX_ENTRIES = 500

# Pronouns and demonstratives that point at something said before. "there" is left out: it is
# almost always existential ("is there a limit on ...").
REFERRING_WORDS = frozenset("""
    it its it's itself this that that's these those they them their theirs themselves they're
    he him his she her hers one ones same such former latter aforementioned above
""".split())
# Openers that continue an earlier turn, and endings that compare with one.
CONTINUATION_STARTS = (
    ("and",), ("also",), ("plus",), ("or",), ("but",), ("what", "about"), ("how", "about"),
    ("what", "if"), ("same", "for"),
)
COMPARISON_ENDS = (("too",), ("either",), ("as", "well"), ("instead",))
# Fillers dropped from the start before the checks and from the normalized question.
FILLERS = frozenset({"um", "uh", "erm", "hmm", "so", "okay", "ok", "well", "yeah", "right",
                     "oh", "hey"})
_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
# confidence_level/confidence_note (T61) are absent from older entries (their defaults apply).
CARD_FIELDS = ("question", "say", "links", "confidence", "ask", "confidence_level",
               "confidence_note")


class AnswerCache(Protocol):
    """Where approved cards are kept. `get`/`put` never raise for storage problems."""

    def get(self, scope: str, key: str) -> dict[str, Any] | None: ...

    def put(self, scope: str, key: str, card: Mapping[str, Any]) -> None: ...


def _words(text: str) -> list[str]:
    words = _WORD_RE.findall(text.lower().replace("’", "'"))
    while words and words[0] in FILLERS:
        words.pop(0)
    return words


def normalize_question(text: str) -> str:
    """Lowercase words only (punctuation and leading fillers dropped), single-spaced."""
    return " ".join(_words(text))


def context_dependent(utterance: str, *, brief: str = "") -> bool:
    """True if the question needs the conversation to be understood (see the module rule)."""
    if brief.strip():
        return True
    words = _words(utterance)
    if not words or any(word in REFERRING_WORDS for word in words):
        return True
    if any(tuple(words[:len(start)]) == start for start in CONTINUATION_STARTS):
        return True
    if any(tuple(words[-len(end):]) == end for end in COMPARISON_ENDS):
        return True
    return len(set(tokenize(" ".join(words)))) <= SHORT_QUERY_TERMS


def _digest(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def scope_hash(parts: Mapping[str, Any]) -> str:
    """Hash of everything outside the question that shapes the card (prompts, models, ...)."""
    return _digest({"v": KEY_VERSION, **parts})


def answer_key(question: str, retrieved: str, scope: str) -> str:
    """The cache key: normalized question + retrieved block hash + pipeline scope."""
    return _digest({
        "v": KEY_VERSION,
        "question": normalize_question(question),
        "retrieved": hashlib.sha256(retrieved.encode("utf-8")).hexdigest(),
        "scope": scope,
    })


@dataclass
class AnswerCacheStats:
    """Per-run counts (no question text): hits, misses, cards stored, context bypasses."""

    hits: int = 0
    misses: int = 0
    stored: int = 0
    bypassed: int = 0

    def summary(self) -> str:
        return (f"answer cache: {self.hits} hit(s), {self.misses} miss(es), "
                f"{self.stored} stored, {self.bypassed} context-dependent (not cached)")


class MemoryAnswerCache:
    """In-memory `AnswerCache` with a TTL, a size cap and scope invalidation.

    `namespace` (e.g. package, docs version, FAQ version) is part of every entry's scope: a
    lookup or store under another effective scope clears all entries first. Expired entries
    are dropped on read; past `max_entries` the oldest are evicted. `entries` and `scope` let
    a persistent store start from what it loaded; `on_change` is called after every change.
    """

    def __init__(
        self,
        *,
        namespace: Mapping[str, str] | None = None,
        ttl_s: float = TTL_S,
        max_entries: int = MAX_ENTRIES,
        now: Callable[[], float] = time.time,
        entries: Mapping[str, Mapping[str, Any]] | None = None,
        scope: str = "",
    ) -> None:
        if max_entries < 1 or ttl_s <= 0:
            raise ValueError("max_entries must be >= 1 and ttl_s > 0")
        self.namespace = dict(namespace or {})
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self._now = now
        self.scope = scope
        self.entries: dict[str, dict[str, Any]] = {
            key: dict(value) for key, value in (entries or {}).items()
        }
        self.cleared = 0  # times entries were dropped for a changed scope

    def effective_scope(self, scope: str) -> str:
        """The pipeline scope combined with this cache's namespace."""
        return _digest({"namespace": self.namespace, "scope": scope})

    def get(self, scope: str, key: str) -> dict[str, Any] | None:
        self._adopt(self.effective_scope(scope))
        entry = self.entries.get(key)
        if entry is None:
            return None
        if not self._fresh(entry):
            del self.entries[key]
            self._changed()
            return None
        card = entry.get("card")
        return dict(card) if isinstance(card, dict) else None

    def put(self, scope: str, key: str, card: Mapping[str, Any]) -> None:
        self._adopt(self.effective_scope(scope))
        self.entries.pop(key, None)  # re-inserted last (newest)
        self.entries[key] = {
            "stored_at": self._now(),
            "card": {name: card[name] for name in CARD_FIELDS if name in card},
        }
        self._prune()
        self._changed()

    def __len__(self) -> int:
        return len(self.entries)

    def _fresh(self, entry: Mapping[str, Any]) -> bool:
        stored = entry.get("stored_at")
        if isinstance(stored, bool) or not isinstance(stored, (int, float)):
            return False
        age = self._now() - stored
        return 0 <= age <= self.ttl_s

    def _adopt(self, scope: str) -> None:
        if scope == self.scope:
            return
        if self.entries:
            self.cleared += 1
        self.scope, self.entries = scope, {}
        self._changed()

    def _prune(self) -> None:
        self.entries = {k: v for k, v in self.entries.items() if self._fresh(v)}
        while len(self.entries) > self.max_entries:
            oldest = min(self.entries, key=lambda k: self.entries[k]["stored_at"])
            del self.entries[oldest]

    def _changed(self) -> None:
        """Hook for persistent stores (called after every change); nothing in memory."""
