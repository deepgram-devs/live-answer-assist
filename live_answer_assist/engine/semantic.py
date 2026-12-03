"""Semantic (embedding) search, merged with BM25 by reciprocal rank fusion (hybrid retrieval).

BM25 misses rewordings ("bleep out swear words" vs "profanity filter"); a small embedding model
finds them. `CallSearch` ranks every final search both ways and fuses the two rankings with
reciprocal rank fusion (`rrf_merge`, standard k = 60: each list contributes 1 / (k + rank), so a
chunk near the top of either list rises, and neither list's raw scores need calibrating).

- `Embedder` is the injected interface (`FastEmbedder` wraps fastembed and imports it only when
  constructed, never at module import; tests use a fake). The CLI builds it.
- `SemanticSearch` owns one embedder, its chunk vectors and a small query-vector cache. `load()`
  and `build(index)` are slow and synchronous (model load, chunk embedding): the caller runs
  them in a background thread. Until `build` finished for the index being searched,
  `rank` returns None and the search is BM25 only, so a cold start never delays a card.
- Chunk vectors are cached on disk per package (`EmbeddingStore`), keyed by a hash of the model
  name and the chunk's embedded text, so a docs refresh re-embeds only changed chunks. The cache
  holds vectors of internal FAQ/notes chunks too: it is local (`.cache/`, gitignored, 0600) and
  stores only hashes and vectors, never text. A long first build saves its progress every
  `SAVE_EVERY_S` seconds (and when closed), so a short first run keeps what it embedded and the
  next run embeds only the rest.
- Query vectors are cached by text (LRU), so the embedding computed for an interim transcript is
  reused by the final search of the same words.

No env reads, no global state; any failure turns semantic search off (BM25 keeps working).
"""

from __future__ import annotations

import array
import hashlib
import json
import logging
import math
import os
import sys
import threading
import time
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

from live_answer_assist.engine.docs_index import Chunk, DocsIndex

log = logging.getLogger(__name__)

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# Reciprocal rank fusion constant (Cormack et al. 2009; the usual default).
RRF_K = 60
# Each ranking (BM25, semantic) contributes its top this-many chunks to the fusion.
FUSION_DEPTH = 50
# Chunk text sent to the embedder, cut to about the model's 512-token window.
MAX_EMBED_CHARS = 2000
EMBED_BATCH = 32
QUERY_CACHE_SIZE = 32
# Ready semantic indexes kept (the current one and the one before a docs refresh swap).
KEEP_INDEXES = 2
QUERY_TIMINGS_KEPT = 500
# A running build writes the vectors embedded so far to the store at most this often.
SAVE_EVERY_S = 30.0
STORE_MAGIC = b"DGEMB1\n"


class Embedder(Protocol):
    """Turns text into vectors (any length; vectors are normalized here)."""

    model: str

    def embed_documents(self, texts: Sequence[str]) -> list[Sequence[float]]: ...

    def embed_query(self, text: str) -> Sequence[float]: ...


class FastEmbedder:
    """`Embedder` on fastembed (ONNX, local, no key). Model files live in `cache_dir` only.

    Importing fastembed and loading the model take a few seconds (the first run also downloads
    ~65 MB): construct it in a background thread. Raises ImportError if fastembed is missing.
    """

    def __init__(
        self, cache_dir: Path, model: str = DEFAULT_EMBED_MODEL, *, threads: int | None = None
    ) -> None:
        from fastembed import TextEmbedding  # lazy: optional extra `semantic`

        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        self.model = model
        self._model = TextEmbedding(model, cache_dir=str(cache_dir), threads=threads)

    def embed_documents(self, texts: Sequence[str]) -> list[Sequence[float]]:
        return list(self._model.embed(list(texts), batch_size=EMBED_BATCH))

    def embed_query(self, text: str) -> Sequence[float]:
        return next(iter(self._model.query_embed(text)))


# ---------- fusion ----------

def rrf_merge(
    rankings: Iterable[Sequence[int]], k: int = RRF_K, weights: Sequence[float] | None = None
) -> dict[int, float]:
    """Reciprocal rank fusion: position -> sum over rankings of weight / (k + rank), rank from
    1 (every weight 1 when `weights` is None)."""
    fused: dict[int, float] = {}
    for n, ranking in enumerate(rankings):
        weight = 1.0 if weights is None else weights[n]
        for rank, i in enumerate(ranking, start=1):
            fused[i] = fused.get(i, 0.0) + weight / (k + rank)
    return fused


# ---------- vectors ----------

def chunk_embed_text(chunk: Chunk) -> str:
    """What is embedded for a chunk: title, heading path and text (cut to the model window)."""
    head = " > ".join(part for part in (chunk.title, chunk.heading) if part)
    return f"{head}\n{chunk.text}"[:MAX_EMBED_CHARS]


def content_key(model: str, text: str) -> str:
    """Cache key of one embedded text for one model (changes when either changes)."""
    return hashlib.sha256(f"{model}\0{text}".encode("utf-8")).hexdigest()[:32]


def _normalized(vector: Sequence[float]) -> array.array:
    values = array.array("f", (float(x) for x in vector))
    norm = math.sqrt(sum(x * x for x in values))
    if norm > 0:
        for j in range(len(values)):
            values[j] /= norm
    return values


def _numpy() -> Any:
    """numpy if installed (it comes with fastembed), else None (pure-Python fallback)."""
    try:
        import numpy
    except ImportError:
        return None
    return numpy


class SemanticIndex:
    """Normalized chunk vectors aligned with one `DocsIndex` (row i = index.chunks[i])."""

    def __init__(self, index: DocsIndex, vectors: Sequence[array.array]) -> None:
        self.index = index
        self.dim = len(vectors[0]) if vectors else 0
        self._rows = list(vectors)
        np = _numpy()
        self._matrix = (
            np.asarray(self._rows, dtype=np.float32) if np is not None and self._rows else None
        )

    def __len__(self) -> int:
        return len(self._rows)

    def _similarities(self, query: Sequence[float]) -> Any:
        q = _normalized(query)
        if len(q) != self.dim:
            raise ValueError(f"query vector has {len(q)} dimensions, index has {self.dim}")
        if self._matrix is not None:
            np = _numpy()
            return self._matrix @ np.asarray(q, dtype=np.float32)
        return [sum(a * b for a, b in zip(row, q)) for row in self._rows]

    def similarities(self, query: Sequence[float]) -> list[float]:
        """Cosine similarity of the (normalized) query to every chunk."""
        sims = self._similarities(query)
        return sims if isinstance(sims, list) else sims.tolist()

    def rank(self, query: Sequence[float], n: int = FUSION_DEPTH) -> list[int]:
        """The n chunk positions closest to the query, best first (ties by position)."""
        if n <= 0 or not self._rows:
            return []
        sims = self._similarities(query)
        if isinstance(sims, list):
            return sorted(range(len(sims)), key=lambda i: (-sims[i], i))[:n]
        np = _numpy()
        return [int(i) for i in np.argsort(-sims, kind="stable")[:n]]


class EmbeddingStore:
    """On-disk chunk vectors for one package: `<dir>/<package>.bin` (0600, dir 0700).

    Format: STORE_MAGIC, one JSON header line (model, dim, byte order, keys), then float32
    rows in key order. Written atomically; an unreadable or other-model file is ignored (all
    chunks are re-embedded). Holds hashes and vectors only, no text.
    """

    def __init__(self, directory: Path, package: str) -> None:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in package) or "default"
        self.path = Path(directory) / f"{safe}.bin"

    def load(self, model: str) -> dict[str, array.array]:
        try:
            data = self.path.read_bytes()
        except OSError:
            return {}
        try:
            if not data.startswith(STORE_MAGIC):
                raise ValueError("bad magic")
            end = data.index(b"\n", len(STORE_MAGIC))
            header = json.loads(data[len(STORE_MAGIC):end])
            if header.get("model") != model:
                return {}
            keys, dim = list(header["keys"]), int(header["dim"])
            values = array.array("f")
            values.frombytes(data[end + 1:])
            if header.get("byteorder") != sys.byteorder:
                values.byteswap()
            if len(values) != len(keys) * dim:
                raise ValueError("size mismatch")
        except (ValueError, KeyError, TypeError) as exc:
            log.warning("semantic: ignoring unreadable embedding cache (%s)", type(exc).__name__)
            return {}
        return {key: values[n * dim:(n + 1) * dim] for n, key in enumerate(keys)}

    def save(self, model: str, vectors: Mapping[str, array.array]) -> None:
        keys = list(vectors)
        dim = len(vectors[keys[0]]) if keys else 0
        header = {"model": model, "dim": dim, "byteorder": sys.byteorder, "keys": keys}
        body = array.array("f")
        for key in keys:
            body.extend(vectors[key])
        tmp = self.path.with_suffix(".bin.tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            os.chmod(self.path.parent, 0o700)
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as out:
                out.write(STORE_MAGIC + json.dumps(header).encode("utf-8") + b"\n")
                out.write(body.tobytes())
            tmp.replace(self.path)
        except OSError as exc:
            log.warning("semantic: could not write embedding cache: %s", type(exc).__name__)


# ---------- per-run semantic search ----------

class SemanticSearch:
    """One embedder, its chunk vectors and a query cache, shared by every call of a run.

    `load` and `build` are slow and synchronous (run them in a background thread); `rank` and
    `prefetch` are fast and never raise. Any failure sets `error` and turns semantic search off.
    """

    def __init__(
        self,
        load_embedder: Callable[[], Embedder],
        *,
        store: EmbeddingStore | None = None,
        depth: int = FUSION_DEPTH,
        rrf_k: int = RRF_K,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._load_embedder = load_embedder
        self.store = store
        self.depth = depth
        self.rrf_k = rrf_k
        self._clock = clock
        self.embedder: Embedder | None = None
        self.error = ""
        self._vectors: dict[str, array.array] = {}
        self._store_loaded = False
        self._ready: list[SemanticIndex] = []
        self._queries: OrderedDict[str, array.array] = OrderedDict()
        self._lock = threading.Lock()  # builds (vector map + store); queries never wait on it
        self._closed = False
        self.query_ms: deque[float] = deque(maxlen=QUERY_TIMINGS_KEPT)
        self.last_build: dict[str, float] = {}

    @property
    def enabled(self) -> bool:
        return not self.error and not self._closed

    def close(self) -> None:
        """Stop a running build at the next batch (shutdown)."""
        self._closed = True

    def _fail(self, what: str, exc: BaseException) -> None:
        self.error = f"{what} ({type(exc).__name__})"
        log.warning("semantic search off: %s", self.error)

    # ---------- slow: background thread ----------

    def load(self) -> bool:
        """Load the embedder (model files, ONNX session). False (and `error`) on failure."""
        if self.embedder is not None:
            return True
        if not self.enabled:
            return False
        try:
            self.embedder = self._load_embedder()
        except ImportError as exc:
            self._fail("fastembed is not installed", exc)
            return False
        except Exception as exc:  # download, ONNX or file errors: keyword search only
            self._fail("model could not load", exc)
            return False
        return True

    def _load_store(self, model: str) -> None:
        """Read the on-disk vectors once (caller holds the lock)."""
        if not self._store_loaded and self.store is not None:
            self._vectors.update(self.store.load(model))
        self._store_loaded = True

    def _save(self, model: str, keys: Sequence[str]) -> None:
        """Write the vectors of `keys` embedded so far (caller holds the lock)."""
        if self.store is None:
            return
        done = {k: self._vectors[k] for k in dict.fromkeys(keys) if k in self._vectors}
        if done:
            self.store.save(model, done)

    def missing_count(self, index: DocsIndex) -> int:
        """How many of `index`'s chunks `build` still has to embed (0 if off or not loaded).

        Reads the on-disk cache once (slow on the first call: run it in a background thread).
        """
        if self.embedder is None or not self.enabled or self.ready_for(index) is not None:
            return 0
        model = self.embedder.model
        with self._lock:
            try:
                self._load_store(model)
            except Exception as exc:
                self._fail("reading the embedding cache failed", exc)
                return 0
            keys = {content_key(model, chunk_embed_text(c)) for c in index.chunks}
            return sum(1 for k in keys if k not in self._vectors)

    def build(self, index: DocsIndex) -> SemanticIndex | None:
        """Embed `index`'s chunks (cached ones are reused) and make it searchable.

        Progress is saved to the store every `SAVE_EVERY_S` seconds and when the build is
        closed early, so the next build embeds only what is still missing.
        """
        if self.embedder is None or not self.enabled:
            return None
        found = self.ready_for(index)
        if found is not None:
            return found
        started = self._clock()
        model = self.embedder.model
        with self._lock:
            keys: list[str] = []
            try:
                self._load_store(model)
                texts = [chunk_embed_text(c) for c in index.chunks]
                keys = [content_key(model, t) for t in texts]
                missing = list({k: t for k, t in zip(keys, texts) if k not in self._vectors}.items())
                last_save, unsaved = started, False
                for start in range(0, len(missing), EMBED_BATCH):
                    if self._closed:
                        if unsaved:
                            self._save(model, keys)  # keep the partial work for next time
                        return None
                    batch = missing[start:start + EMBED_BATCH]
                    vectors = self.embedder.embed_documents([t for _, t in batch])
                    if len(vectors) != len(batch):
                        raise ValueError("embedder returned the wrong number of vectors")
                    for (key, _), vector in zip(batch, vectors):
                        self._vectors[key] = _normalized(vector)
                    unsaved = True
                    if self._clock() - last_save >= SAVE_EVERY_S:
                        self._save(model, keys)
                        last_save, unsaved = self._clock(), False
                semantic = SemanticIndex(index, [self._vectors[k] for k in keys])
                if missing and self.store is not None:
                    self.store.save(model, {k: self._vectors[k] for k in dict.fromkeys(keys)})
            except Exception as exc:
                self._fail("embedding the docs failed", exc)
                if keys:
                    self._save(model, keys)  # vectors embedded before the error are good
                return None
            self._ready = [*self._ready[-(KEEP_INDEXES - 1):], semantic]  # one assignment
        self.last_build = {"chunks": float(len(keys)), "embedded": float(len(missing)),
                           "seconds": self._clock() - started}
        log.info("semantic: %d chunks ready (%d embedded) in %.1fs",
                 len(keys), len(missing), self.last_build["seconds"])
        return semantic

    # ---------- fast: per query ----------

    def ready_for(self, index: DocsIndex) -> SemanticIndex | None:
        """The built semantic index for exactly this `DocsIndex`, else None."""
        for semantic in reversed(self._ready):
            if semantic.index is index:
                return semantic
        return None

    def query_vector(self, text: str) -> array.array | None:
        """The (cached) query vector for `text`; None if not loaded, off or on error."""
        text = " ".join(text.split())
        embedder = self.embedder
        if not text or embedder is None or not self.enabled:
            return None
        # The query cache and `query_ms` also see queries of wasted speculative runs (T46):
        # a cached vector is harmless and the timings are diagnostics only.
        cached = self._queries.get(text)
        if cached is not None:
            self._queries.move_to_end(text)
            return cached
        started = self._clock()
        try:
            vector = _normalized(embedder.embed_query(text))
        except Exception as exc:
            self._fail("query embedding failed", exc)
            return None
        self.query_ms.append((self._clock() - started) * 1000)
        self._queries[text] = vector
        while len(self._queries) > QUERY_CACHE_SIZE:
            self._queries.popitem(last=False)
        return vector

    def is_cached(self, text: str) -> bool:
        """Whether the query vector for `text` is cached (e.g. prefetched)."""
        return " ".join(text.split()) in self._queries

    def prefetch(self, text: str) -> None:
        """Embed `text` now (interim transcript) so the final search can reuse the vector."""
        self.query_vector(text)

    def rank(self, index: DocsIndex, text: str) -> list[int] | None:
        """Top `depth` chunk positions of `index` for `text`; None = BM25 only this time."""
        semantic = self.ready_for(index)
        if semantic is None:
            return None
        vector = self.query_vector(text)
        if vector is None:
            return None
        try:
            return semantic.rank(vector, self.depth)
        except Exception as exc:
            self._fail("semantic ranking failed", exc)
            return None
