"""Offline retrieval eval: realistic customer questions -> acceptable allowlisted pages.

Cases live in `tests/fixtures/retrieval_eval.json` (the TUNED set). Each case runs through a
fresh `CallSearch` the way a live call does: prior turns first (customer turns with word-by-word
interims and a final search, rep turns as finished utterances), then the question with interims
and the final search (k chunks, context from the last turns). A case is a hit if any acceptable
URL is among the pages of the retrieved chunks (hit@k).

Case sets:
- TUNED (`retrieval_eval.json`): search changes (synonyms, weights) were made while looking at
  these cases, so their hit rate overstates real-world recall.
- HELD-OUT (`retrieval_heldout.json`, `retrieval_heldout2.json`): questions written after
  tuning and never used to tune search or to build the snapshot. Their hit rates are the honest
  generalization numbers. They are scored only against the real docs cache: the trimmed
  snapshot lacks most real competitors, so a held-out score on it would be meaningless.
- MULTITURN (`tests/eval/multiturn.jsonl`, the scorecard's multiturn set; T43c): the customer
  states their setting (model, deployment, language, ...) before the question. Measures the
  retrieval effect of setting carryover without LLM calls. Real cache only, like held-out.
- TOPIC-SWITCH (`retrieval_topic_switch.json`, T43e): tuned / held-out questions (unchanged
  question and acceptable pages, by `base` id) asked after UNRELATED earlier customer
  statements or questions (company facts, or another docs topic). Setting carryover must not
  cost hits there: each run is compared with the same questions asked with no prior
  (`without_prior`). Real cache only.

Two corpora:
- the committed fixture snapshot (`tests/fixtures/retrieval_docs.json`: trimmed pages) plus
  fallback chunks for every other approved source (used by tests/test_retrieval_eval.py).
  The fixture hit rate is OPTIMISTIC BY CONSTRUCTION: the snapshot keeps, for every tuned
  question, its best acceptable chunks and only its top competitors, so most distractors of the
  full docs are missing. Use it to catch regressions, not to measure recall;
- the real docs cache (`.cache/sources/docs-v1/`, read-only) for a manual report (both sets):

    .venv/bin/python -m tests.retrieval_eval            # real cache: tuned + both held-out
    .venv/bin/python -m tests.retrieval_eval --fixture  # committed snapshot: tuned only

  or as opt-in tests: DG_RETRIEVAL_REAL=1 .venv/bin/python -m pytest tests/test_retrieval_eval.py
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from live_answer_assist.engine.docs_index import (
    DocsCache,
    DocsIndex,
    build_chunks,
    retrieval_context,
)
from live_answer_assist.engine.search import CallSearch
from live_answer_assist.engine.semantic import EmbeddingStore, FastEmbedder, SemanticSearch
from live_answer_assist.engine.sources import Source, load_sources
from live_answer_assist.events import TranscriptEvent

REPO = Path(__file__).resolve().parent.parent
EVAL_FILE = REPO / "tests" / "fixtures" / "retrieval_eval.json"
HELDOUT_FILE = REPO / "tests" / "fixtures" / "retrieval_heldout.json"
HELDOUT2_FILE = REPO / "tests" / "fixtures" / "retrieval_heldout2.json"
MULTITURN_FILE = REPO / "tests" / "eval" / "multiturn.jsonl"
MULTITURN_K = 6
TOPIC_SWITCH_FILE = REPO / "tests" / "fixtures" / "retrieval_topic_switch.json"
SNAPSHOT_FILE = REPO / "tests" / "fixtures" / "retrieval_docs.json"
REAL_CACHE_DIR = REPO / ".cache" / "sources"
SOURCES_FILE = REPO / "sources.csv"
INTERIM_STEP_S = 0.1
# Snapshot trimming: chunks kept per eval query, best acceptable chunks per case, chars/chunk.
SNAPSHOT_TOP = 6
SNAPSHOT_ACCEPTABLE = 2
SNAPSHOT_CHUNK_CHARS = 1600
_HASH_LINE_RE = re.compile(r"^(#)", re.M)
LABELS = {"customer": "[Customer]", "rep": "[Deepgram - Rep]"}


@dataclass(frozen=True)
class CaseResult:
    id: str
    hit: bool
    pages: list[str]


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def load_eval(path: Path = EVAL_FILE) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_multiturn(path: Path = MULTITURN_FILE) -> dict[str, Any]:
    """The scorecard's multiturn set as retrieval cases: context turns -> `prior`, expected
    pages -> `acceptable` (the setting is stated before the question)."""
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        cases.append({"id": record["id"], "prior": record["context"],
                      "question": record["question"], "acceptable": record["expected_pages"]})
    return {"k": MULTITURN_K, "cases": cases}


def load_topic_switch(path: Path = TOPIC_SWITCH_FILE) -> dict[str, Any]:
    """Topic-switch cases: each `base` question (tuned or held-out, question and acceptable
    pages unchanged) with its unrelated `prior` turns."""
    data = json.loads(path.read_text(encoding="utf-8"))
    bases = {case["id"]: case
             for source in (EVAL_FILE, HELDOUT_FILE, HELDOUT2_FILE)
             for case in load_eval(source)["cases"]}
    cases = []
    for case in data["cases"]:
        base = bases[case["base"]]
        cases.append({"id": case["id"], "base": case["base"], "kind": case["kind"],
                      "prior": case["prior"], "question": base["question"],
                      "acceptable": base["acceptable"]})
    return {"k": int(data["k"]), "cases": cases}


def without_prior(data: Mapping[str, Any]) -> dict[str, Any]:
    """The same cases with no prior turns (the no-setting reference run)."""
    return {"k": data["k"],
            "cases": [{key: value for key, value in case.items() if key != "prior"}
                      for case in data["cases"]]}


def build_index(sources: Sequence[Source], pages: Mapping[str, str]) -> DocsIndex:
    """Index like `load_docs_index`: page chunks where markdown is known, else fallback."""
    chunks = []
    for source in dict((s.url, s) for s in sources).values():
        chunks.extend(build_chunks(source, pages.get(source.url), 400))
    return DocsIndex(chunks)


def snapshot_index() -> DocsIndex:
    """Index over the committed snapshot pages + fallback chunks for all other sources."""
    pages = json.loads(SNAPSHOT_FILE.read_text(encoding="utf-8"))["pages"]
    return build_index(load_sources(SOURCES_FILE), pages)


def real_cache_pages(cache_dir: Path = REAL_CACHE_DIR) -> dict[str, str]:
    """Cached markdown per approved URL (read-only; empty if there is no cache)."""
    cache = DocsCache(cache_dir)
    pages = {}
    for source in load_sources(SOURCES_FILE):
        text = cache.read(source.url)
        if text is not None:
            pages[source.url] = text
    return pages


def real_cache_index(cache_dir: Path = REAL_CACHE_DIR) -> DocsIndex:
    return build_index(load_sources(SOURCES_FILE), real_cache_pages(cache_dir))


def _customer_turn(search: CallSearch, clock: _Clock, text: str) -> None:
    words = text.split()
    for n in range(1, len(words)):
        clock.now += INTERIM_STEP_S
        search.observe(TranscriptEvent(speaker="customer", text=" ".join(words[:n]),
                                       is_final=False, utterance_end=False))
    clock.now += INTERIM_STEP_S
    search.observe(TranscriptEvent(speaker="customer", text=text, is_final=True,
                                   utterance_end=False))
    clock.now += 1.0
    search.observe(TranscriptEvent(speaker="customer", text=text, is_final=True,
                                   utterance_end=True))


def run_case(
    index: DocsIndex, case: Mapping[str, Any], k: int, semantic: SemanticSearch | None = None
) -> CaseResult:
    clock = _Clock()
    search = CallSearch(index, clock=clock, semantic=semantic)
    lines: list[str] = []
    for turn in case.get("prior", []):
        text = turn["text"]
        lines.append(f"{LABELS[turn['speaker']]} {text}")
        if turn["speaker"] == "customer":
            _customer_turn(search, clock, text)
            search.search(text, k, context=retrieval_context("\n".join(lines), text))
        else:
            clock.now += 1.0
            search.observe(TranscriptEvent(speaker="rep", text=text, is_final=True,
                                           utterance_end=True))
    question = case["question"]
    lines.append(f"{LABELS['customer']} {question}")
    _customer_turn(search, clock, question)
    chunks = search.search(question, k, context=retrieval_context("\n".join(lines), question))
    pages = list(dict.fromkeys(c.url for c in chunks))
    return CaseResult(case["id"], bool(set(pages) & set(case["acceptable"])), pages)


def run_eval(
    index: DocsIndex, data: Mapping[str, Any] | None = None,
    semantic: SemanticSearch | None = None,
) -> list[CaseResult]:
    """hit@k per case; with a built `semantic`, the search is hybrid (BM25 + embeddings)."""
    data = data if data is not None else load_eval()
    return [run_case(index, case, int(data["k"]), semantic) for case in data["cases"]]


def real_semantic(
    index: DocsIndex, models_dir: Path, embeddings_dir: Path
) -> SemanticSearch | None:
    """The real fastembed model over `index` (built now); None if it can't load."""
    semantic = SemanticSearch(lambda: FastEmbedder(models_dir),
                              store=EmbeddingStore(embeddings_dir, "retrieval-eval"))
    if not semantic.load() or semantic.build(index) is None:
        print(f"semantic search unavailable: {semantic.error}")
        return None
    return semantic


def hit_rate(results: Sequence[CaseResult]) -> float:
    return sum(r.hit for r in results) / len(results) if results else 0.0


def _case_queries(case: Mapping[str, Any]) -> list[str]:
    return [t["text"] for t in case.get("prior", []) if t["speaker"] == "customer"] + [
        case["question"]
    ]


def _inert(text: str) -> str:
    """Neutralize code fences and '#' lines so a trimmed chunk cannot change the page's
    heading structure when it is re-chunked."""
    text = text.replace("```", "'''").replace("~~~", "---")
    return _HASH_LINE_RE.sub(r"  \1", text)


def snapshot_pages(
    index: DocsIndex, data: Mapping[str, Any], *, top: int = SNAPSHOT_TOP,
    acceptable_per_case: int = SNAPSHOT_ACCEPTABLE, max_chars: int = SNAPSHOT_CHUNK_CHARS,
) -> dict[str, str]:
    """Trimmed pages for the committed snapshot: per eval query, its `top` best chunks with and
    without query synonyms (the real competitors) plus the best `acceptable_per_case` chunks
    from acceptable pages, each cut to `max_chars`, rebuilt as Markdown with heading paths."""
    keep: set[int] = set()
    plain = DocsIndex(index.chunks, synonyms={})
    for case in data["cases"]:
        for query in _case_queries(case):
            for variant in (index, plain):
                scores = variant.score(query)
                keep.update(i for i, _ in variant.rank(scores, top))
            scores = index.score(query)
            ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
            wanted = [i for i, _ in ranked if index.chunks[i].url in case["acceptable"]]
            keep.update(wanted[:acceptable_per_case])
    by_url: dict[str, list[int]] = {}
    for i in sorted(keep):
        by_url.setdefault(index.chunks[i].url, []).append(i)
    pages: dict[str, str] = {}
    for url in sorted(by_url):
        first = index.chunks[by_url[url][0]]
        parts = [f"# {first.title}"]
        for i in by_url[url]:
            chunk = index.chunks[i]
            for depth, name in enumerate(filter(None, chunk.heading.split(" > "))):
                parts.append(f"{'#' * min(depth + 2, 6)} {name}")
            text = chunk.text if len(chunk.text) <= max_chars else (
                chunk.text[:max_chars].rsplit(" ", 1)[0]
            )
            parts.append(_inert(text))
        pages[url] = "\n\n".join(parts) + "\n"
    return pages


def write_snapshot(path: Path = SNAPSHOT_FILE) -> int:
    """Rebuild the committed snapshot from the real cache; returns the number of pages.

    Built from the TUNED cases only: held-out cases must never shape the snapshot.
    """
    pages = snapshot_pages(real_cache_index(), load_eval(EVAL_FILE))
    payload = {
        "note": "Trimmed copies of Deepgram docs pages for the offline retrieval eval. "
                "Regenerate with: .venv/bin/python -m tests.retrieval_eval --write-snapshot",
        "pages": pages,
    }
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return len(pages)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report retrieval hit@k on the eval cases.")
    parser.add_argument("--fixture", action="store_true",
                        help="use the committed snapshot instead of the real .cache docs")
    parser.add_argument("--write-snapshot", action="store_true",
                        help="rebuild the committed snapshot from the real .cache docs")
    parser.add_argument("--semantic", action="store_true",
                        help="hybrid search: BM25 + the real embedding model (fastembed)")
    parser.add_argument("--cache-dir", type=Path, default=REAL_CACHE_DIR,
                        help="docs page cache to read (read-only)")
    parser.add_argument("--models-dir", type=Path, default=REPO / ".cache" / "models",
                        help="embedding model files (--semantic)")
    parser.add_argument("--embeddings-dir", type=Path, default=REPO / ".cache" / "embeddings",
                        help="chunk embedding cache (--semantic)")
    args = parser.parse_args(argv)
    if args.write_snapshot:
        if not real_cache_pages():
            print(f"no cached docs under {REAL_CACHE_DIR}")
            return 1
        print(f"wrote {write_snapshot()} pages to {SNAPSHOT_FILE}")
        return 0
    if args.fixture:
        index = snapshot_index()
    else:
        if not real_cache_pages(args.cache_dir):
            print(f"no cached docs under {args.cache_dir}; run the app once to fill the cache")
            return 1
        index = real_cache_index(args.cache_dir)
    semantic = None
    if args.semantic:
        semantic = real_semantic(index, args.models_dir, args.embeddings_dir)
        if semantic is None:
            return 1
    sets = [("tuned", EVAL_FILE)] + ([] if args.fixture else [
        ("held-out", HELDOUT_FILE), ("held-out-2", HELDOUT2_FILE),
        ("multiturn", MULTITURN_FILE), ("topic-switch", TOPIC_SWITCH_FILE),
        ("topic-switch-no-prior", TOPIC_SWITCH_FILE)])
    for name, path in sets:
        if path == MULTITURN_FILE:
            data = load_multiturn(path)
        elif path == TOPIC_SWITCH_FILE:
            data = load_topic_switch(path)
            data = without_prior(data) if name.endswith("no-prior") else data
        else:
            data = load_eval(path)
        results = run_eval(index, data, semantic)
        print(f"== {name} ({path.name}){' [hybrid]' if semantic else ''}")
        for r in results:
            print(f"{'HIT ' if r.hit else 'MISS'} {r.id}: {', '.join(r.pages)}")
        print(f"{name} hit@{data['k']}: {sum(r.hit for r in results)}/{len(results)} "
              f"= {hit_rate(results):.3f} ({index.page_count} pages, {len(index)} chunks)")
    if args.fixture:
        print("held-out: not scored on the snapshot (real cache only)")
    if semantic is not None and semantic.query_ms:
        times = sorted(semantic.query_ms)
        print(f"query embedding: {len(times)} queries, p50 {times[len(times) // 2]:.1f} ms, "
              f"p95 {times[int(len(times) * 0.95)]:.1f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
