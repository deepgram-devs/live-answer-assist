"""Pipeline-faithful retrieval check (T43e): which pages the WRITER would see, no LLM calls.

`tests/retrieval_eval.py` measures `CallSearch` alone (hit@6 over plain search results). The
app retrieves differently: the Core builds the conversation and context, the package's FAQ rows
share the k=`DEFAULT_RETRIEVAL_K` slots (`NoteCappedRetriever`, `FaqHintRetriever`) and the
card pipeline formats what it retrieved. This check runs each case through the scorecard's
`Harness` (Core with `cli.core_options`, `cli.make_retriever`, `cli.build_pipeline`, semantic
search as the package sets it) with a fake LLM that answers NO_CARD, and counts cases whose
expected page is among the pipeline's `retrieved_urls` (what the scorecard checks first).

Differences from a real scorecard run, both on purpose: the docs index is built from the page
cache only (never fetched; a page missing from the cache gets its fallback chunk), and the
writer never runs (no card, no critic, no network).

    .venv/bin/python -m tests.pipeline_retrieval            # multiturn + topic-switch
    DG_RETRIEVAL_REAL=1 .venv/bin/python -m pytest -q tests/test_retrieval_eval.py

Needs the real docs cache (.cache/sources), the appeng package data (packages/appeng/data,
gitignored) and, for hybrid search, the local embedding model (.cache/models).
"""

from __future__ import annotations

import argparse
import asyncio
import functools
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from unittest import mock

from live_answer_assist import cli
from live_answer_assist.engine.docs_index import DocsCache, DocsIndex
from live_answer_assist.engine.llm import LlmResult
from live_answer_assist.engine.notes import load_notes, with_notes
from live_answer_assist.engine.search import CallSearch
from live_answer_assist.engine.sources import Allowlist, load_sources
from live_answer_assist.engine.toc import build_toc
from live_answer_assist.eval import scorecard
from tests import retrieval_eval as harness

PACKAGE = "appeng"
REPO = harness.REPO
# Read explicitly (the test suite points package lookups at a data-free copy by default).
PACKAGES_DIR = REPO / "packages"


class PipelineUnavailable(Exception):
    """The check can't run here (no docs cache, no package data); the message says why."""


class NoCardLlm:
    """LLM stand-in: every call answers NO_CARD (the writer stops; no critic, no network)."""

    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, **kwargs: Any) -> str:
        return (await self.complete_with_meta(**kwargs)).text

    async def complete_with_meta(self, **kwargs: Any) -> LlmResult:
        self.calls += 1
        return LlmResult(text="NO_CARD")


@dataclass(frozen=True)
class PipelineResult:
    id: str
    hit: bool
    urls: list[str]


@dataclass
class Setup:
    harness: scorecard.Harness
    llm: NoCardLlm
    semantic: bool


def _cache_index(sources: Sequence[Any], cache_dir: Path) -> DocsIndex:
    """The app's docs index from cached pages only (read-only, no fetch)."""
    cache = DocsCache(cache_dir)
    pages = {}
    for source in sources:
        text = cache.read(source.url)
        if text is not None:
            pages[source.url] = text
    if not pages:
        raise PipelineUnavailable(f"no cached docs under {cache_dir}")
    return harness.build_index(sources, pages)


async def build_setup(
    package: str = PACKAGE, *, semantic: bool | None = None,
    cache_dir: Path = harness.REAL_CACHE_DIR, packages_dir: Path = PACKAGES_DIR,
    status: Callable[[str], None] = lambda msg: None,
) -> Setup:
    """The scorecard's Harness for `package` (from `packages_dir`), over the cached docs +
    the package's FAQ.

    `semantic`: None = the package's setting; True/False forces it (True needs the model)."""
    with mock.patch.object(scorecard, "default_packages_dir", lambda: packages_dir):
        settings = scorecard._load_profile_args(package, None)
    faq_path = getattr(settings, "faq_path", None)
    if faq_path is None or not Path(faq_path).exists():
        raise PipelineUnavailable(f"no FAQ data for package {package!r} (packages/*/data is "
                                  "gitignored; sync or build the package first)")
    if semantic is not None:
        settings.semantic = semantic
    settings.cache_dir = cache_dir
    settings.models_dir = REPO / ".cache" / "models"
    settings.embeddings_dir = REPO / ".cache" / "embeddings"
    sources = load_sources(settings.sources)
    allowlist = Allowlist(sources)
    index = _cache_index(sources, cache_dir)
    internal = []
    if settings.notes_dir is not None:
        internal.extend(load_notes(settings.notes_dir).chunks)
    internal.extend(await cli.load_faq(settings, status))
    if internal:
        index = with_notes(index, internal)
    search = cli.make_semantic(settings, status)
    ready = await cli.prepare_semantic(search, index, status)
    if semantic and not ready:
        raise PipelineUnavailable("semantic search could not start (fastembed / .cache/models)")
    llm = NoCardLlm()
    built = scorecard.Harness(settings, llm, index=index, toc=build_toc(sources),
                              prompts=cli.build_prompts(settings), allowlist=allowlist,
                              semantic=search if ready else None)
    return Setup(built, llm, ready)


async def run_cases(
    setup: Setup, cases: Sequence[Mapping[str, Any]],
    search_class: Callable[..., Any] = CallSearch,
) -> list[PipelineResult]:
    """Each case through the app's pipeline (`prior` turns as conversation context);
    `search_class` replaces `CallSearch` (e.g. setting memory off, or an older version)."""
    results = []
    with mock.patch.object(cli, "CallSearch", search_class):
        for case in cases:
            capture = await setup.harness.ask(case["question"], case.get("prior", ()))
            if capture.error:
                raise RuntimeError(f"{case['id']}: {capture.error}")
            urls = list(capture.retrieved_urls)
            results.append(PipelineResult(case["id"], bool(set(urls) & set(case["acceptable"])),
                                          urls))
    return results


def setting_off() -> Callable[..., Any]:
    return functools.partial(CallSearch, setting_turns=0)


def hits(results: Sequence[PipelineResult]) -> set[str]:
    return {r.id for r in results if r.hit}


async def report(setup: Setup, search_class: Callable[..., Any] = CallSearch) -> dict:
    """Multiturn and topic-switch (with prior, no prior, setting off) hit sets."""
    multiturn = harness.load_multiturn()["cases"]
    topic = harness.load_topic_switch()
    return {
        "multiturn": await run_cases(setup, multiturn, search_class),
        "topic-switch": await run_cases(setup, topic["cases"], search_class),
        "topic-switch-no-prior": await run_cases(
            setup, harness.without_prior(topic)["cases"], search_class),
        "topic-switch-setting-off": await run_cases(setup, topic["cases"], setting_off()),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Expected page in the pipeline's retrieval.")
    parser.add_argument("--bm25", action="store_true", help="force keyword search only")
    args = parser.parse_args(argv)

    async def run() -> int:
        try:
            setup = await build_setup(semantic=False if args.bm25 else None, status=print)
        except PipelineUnavailable as exc:
            print(f"skipped: {exc}")
            return 1
        results = await report(setup)
        mode = "hybrid" if setup.semantic else "bm25"
        for name, rows in results.items():
            print(f"== {name} [{mode}]")
            for r in rows:
                print(f"{'HIT ' if r.hit else 'MISS'} {r.id}: {', '.join(r.urls)}")
            print(f"{name}: {len(hits(rows))}/{len(rows)}")
        print(f"LLM calls: {setup.llm.calls} (fake, NO_CARD)")
        return 0

    return asyncio.run(run())


if __name__ == "__main__":
    raise SystemExit(main())
