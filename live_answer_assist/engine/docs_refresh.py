"""Background docs refresh: a stale page cache is refetched after startup and the index swapped.

The app starts on the cached pages right away. `refresh_docs` then checks the cache's age (its
manifest, else its oldest docs page; see `DocsCache.refreshed_at`); if it is older than
`stale_after_s` it refetches every docs page with the normal loader (`load_docs_index` with
`refresh=True`: same fetch code, bounded concurrency and failure cache), builds the new index off
the event loop and hands it to `swap` in one call. Readers keep whichever index they started with
(see `CallSearch.swap_index`). Chunks of the current index that don't come from the sources
(internal notes, FAQ rows) are carried over unchanged. Nothing waits on the refresh, so it gets
its own, longer fetch deadline (`REFRESH_DEADLINE_S`); a refresh cut by the deadline, or one
where fewer than 80% of the pages could be fetched, doesn't reset the cache age, so the next
start tries again (`refresh_complete`). A complete check also records in the manifest how many
docs pages changed and when the docs content last changed (`changed`, `changed_at`; see
`DocsCache.note_check`), so "last checked" survives restarts. Any error is reported as a status line and
the old index stays in use; the coroutine never raises except on cancellation (Ctrl-C), which
returns promptly because fetches run in daemon threads.

Extra sources (package `[[extra_sources]]`, see `engine/extra_sources.py`) live in the same page
cache. With `load_extra`, a refresh refetches them too (a failed refetch keeps the last good
copy) and the index is swapped if a docs page or an extra section changed; without it, or if
no extra section could be loaded, the current extra chunks are carried over unchanged.

No env reads, no global state: cache dir, loader, fetcher, clock and callbacks are arguments.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable, Sequence

from live_answer_assist.engine.docs_index import (
    DOC_FETCH_FAILED,
    DOC_FETCH_FAILED_CACHED,
    DOC_FETCH_TIMEOUT,
    DOC_FETCHED,
    DOC_STALE,
    DOCS_CACHE_VERSION,
    DocsCache,
    DocsIndex,
    LoadedDocs,
    load_docs_index,
    refresh_complete,
    run_in_daemon_thread,
)
from live_answer_assist.engine.extra_sources import LoadedExtras, is_extra_chunk
from live_answer_assist.engine.knowledge import DOCS_HOSTS, SourceLike, is_docs_url
from live_answer_assist.engine.notes import is_internal_chunk, with_notes

log = logging.getLogger(__name__)

DAY_S = 24 * 3600.0
STALE_AFTER_S = 7 * DAY_S
# Background fetch budget: nothing waits on it, so it is much longer than the startup deadline.
REFRESH_DEADLINE_S = 300.0
# Fewer parallel fetches than at startup: this runs during a call.
REFRESH_CONCURRENCY = 4
FAILED_STATUSES = frozenset({DOC_STALE, DOC_FETCH_FAILED, DOC_FETCH_FAILED_CACHED,
                             DOC_FETCH_TIMEOUT})
# Wording of the result lines (`check_error` reads them back).
REFRESHED = "docs refreshed"
REFRESH_FAILED = "docs refresh failed"
RETRY_NOTE = "too many pages failed, retried next start"
DEADLINE_NOTE = "not refreshed (deadline)"


@dataclass(frozen=True)
class RefreshOutcome:
    """What a background refresh did: pages fetched, changed, failed, cut by the deadline."""

    pages: int
    changed: int
    failed: int
    swapped: bool
    timed_out: int = 0


def _page_hashes(cache: DocsCache, urls: Sequence[str]) -> dict[str, str | None]:
    """url -> sha256 of its cached page (None if not cached). Disk only."""
    hashes: dict[str, str | None] = {}
    for url in urls:
        text = cache.read(url)
        hashes[url] = None if text is None else hashlib.sha256(text.encode()).hexdigest()
    return hashes


def _docs_only(index: DocsIndex) -> DocsIndex:
    """`index` without its extra-source and internal chunks (same search settings)."""
    return DocsIndex(
        [c for c in index.chunks if not is_extra_chunk(c) and not is_internal_chunk(c)],
        topic_boost=index.topic_boost, max_per_page=index.max_per_page,
        synonyms=index.synonyms,
    )


def check_error(line: str) -> str | None:
    """A check's error from its status line: None if `line` isn't a result line, "" if the
    check finished (the cache age was reset), else a short reason (the old cache stays)."""
    if line.startswith(REFRESH_FAILED):
        reason = line[len(REFRESH_FAILED):].lstrip(": ").split("; using cache from")[0]
        return reason.strip() or "failed"
    if not line.startswith(REFRESHED):
        return None
    if RETRY_NOTE in line:
        return "too many pages failed"
    if DEADLINE_NOTE in line:
        return "some pages not fetched in time"
    return ""


def _cache_date(refreshed_at: float) -> str:
    return datetime.fromtimestamp(refreshed_at).strftime("%Y-%m-%d")


def _counts(failed: int, timed_out: int) -> str:
    deadline = f", {timed_out} {DEADLINE_NOTE}" if timed_out else ""
    return f"{failed} failed{deadline}"


async def refresh_docs(
    sources: Sequence[SourceLike],
    *,
    cache_dir: Path,
    current: DocsIndex,
    swap: Callable[[DocsIndex], None],
    status: Callable[[str], None],
    deadline_s: float | None = REFRESH_DEADLINE_S,
    stale_after_s: float = STALE_AFTER_S,
    load: Callable[..., Awaitable[LoadedDocs]] = load_docs_index,
    fetch: Callable[[str], Any] | None = None,
    clock: Callable[[], float] = time.time,
    cache_version: str = DOCS_CACHE_VERSION,
    concurrency: int = REFRESH_CONCURRENCY,
    docs_hosts: Sequence[str] = DOCS_HOSTS,
    load_extra: Callable[[], Awaitable[LoadedExtras]] | None = None,
) -> RefreshOutcome | None:
    """Refresh the docs cache if it is stale and swap in the new index (None if fresh/empty).

    Status lines: "docs cache is N days old — refreshing in background…" (or "checking the
    docs for changed pages in background…" when it is less than a day old), then
    "docs refreshed: X pages (Y changed | no changes, Z failed[, N not refreshed (deadline)])" or
    "docs refresh failed: <reason>; using cache from <date>". The index is swapped only if a
    page changed. `clock` is wall-clock time (age check and failure cache). `load_extra()`
    reloads the extra sources with refresh on (see module docstring).
    """
    cache = DocsCache(cache_dir, version=cache_version, clock=clock)
    # The age fallback (no manifest) looks at the docs pages only, never extra-source files.
    docs_urls = [s.url for s in sources if is_docs_url(s.url, docs_hosts)]
    try:
        refreshed_at = await run_in_daemon_thread(cache.refreshed_at, docs_urls)
    except Exception as exc:
        log.warning("docs cache age check failed: %s", type(exc).__name__)
        return None
    if refreshed_at is None:
        return None  # empty cache: startup already fetched what it could
    age_s = clock() - refreshed_at
    if age_s < stale_after_s:
        return None
    since = _cache_date(refreshed_at)
    days = int(age_s // DAY_S)
    status(f"docs cache is {days} days old — refreshing in background…" if days
           else "checking the docs for changed pages in background…")
    try:
        return await _refresh(
            sources, cache, current=current, swap=swap, status=status, since=since,
            deadline_s=deadline_s, load=load, fetch=fetch, clock=clock,
            cache_version=cache_version, concurrency=concurrency, docs_hosts=docs_hosts,
            cache_dir=cache_dir, load_extra=load_extra,
        )
    except Exception as exc:  # never crash the call: keep the old index
        log.warning("docs refresh failed: %s", type(exc).__name__)
        status(f"{REFRESH_FAILED}: {type(exc).__name__}; using cache from {since}")
        return None


async def _note_check(cache: DocsCache, changed: int, previous: dict[str, Any]) -> None:
    """Record the check's result in the manifest the loader just wrote: changed pages and when
    the docs content last changed (now if a page changed, else carried over from the previous
    manifest; left unset if that has none, e.g. an older manifest or none at all, so the UI
    omits "docs from" rather than show an approximate date). Never raises."""
    try:
        entry = await run_in_daemon_thread(cache.manifest)
        if entry is None or entry.get("refreshed_at") == previous.get("refreshed_at"):
            return  # the loader wrote no new manifest
        checked_at = entry.get("refreshed_at")
        changed_at = checked_at if changed else previous.get("changed_at")
        await run_in_daemon_thread(cache.note_check, checked_at, changed,
                                   float(changed_at) if changed_at is not None else None)
    except Exception as exc:
        log.warning("docs check result not recorded: %s", type(exc).__name__)


async def _reload_extra(
    load_extra: Callable[[], Awaitable[LoadedExtras]] | None,
) -> tuple[LoadedExtras | None, str]:
    """The reloaded extra sources (None if not configured or failed) and the error type name
    ("" if none). A failure never stops the docs refresh: the current extras are kept."""
    if load_extra is None:
        return None, ""
    try:
        return await load_extra(), ""
    except Exception as exc:
        log.warning("extra sources refresh failed: %s", type(exc).__name__)
        return None, type(exc).__name__


async def _refresh(
    sources: Sequence[SourceLike],
    cache: DocsCache,
    *,
    current: DocsIndex,
    swap: Callable[[DocsIndex], None],
    status: Callable[[str], None],
    since: str,
    deadline_s: float | None,
    load: Callable[..., Awaitable[LoadedDocs]],
    fetch: Callable[[str], Any] | None,
    clock: Callable[[], float],
    cache_version: str,
    concurrency: int,
    docs_hosts: Sequence[str],
    cache_dir: Path,
    load_extra: Callable[[], Awaitable[LoadedExtras]] | None = None,
) -> RefreshOutcome:
    urls = list(dict.fromkeys(s.url for s in sources if is_docs_url(s.url, docs_hosts)))
    before = await run_in_daemon_thread(_page_hashes, cache, urls)
    previous = await run_in_daemon_thread(cache.manifest) or {}
    loaded = await load(
        sources, cache_dir=cache_dir, refresh=True, fetch=fetch, concurrency=concurrency,
        cache_version=cache_version, clock=clock, deadline_s=deadline_s,
        docs_hosts=docs_hosts,
    )
    old_extra = [chunk for chunk in current.chunks if is_extra_chunk(chunk)]
    extra, extra_error = await _reload_extra(load_extra)
    new_extra = extra.chunks if extra is not None and extra.chunks else old_extra
    extra_changed = new_extra != old_extra
    timed_out = len(loaded.timed_out)
    fetched = [url for url, value in loaded.statuses.items() if value == DOC_FETCHED]
    failed = sum(1 for url, value in loaded.statuses.items()
                 if value in FAILED_STATUSES and url not in loaded.timed_out)
    if not fetched and not extra_changed:
        status(f"{REFRESH_FAILED}: no page could be fetched ({_counts(failed, timed_out)}); "
               f"using cache from {since}")
        return RefreshOutcome(pages=0, changed=0, failed=failed, swapped=False,
                              timed_out=timed_out)
    after = await run_in_daemon_thread(_page_hashes, cache, fetched)
    changed = sum(1 for url in fetched if after.get(url) != before.get(url))
    if changed or extra_changed:
        # No docs page refetched (only extra sources changed): keep the current docs chunks.
        index = loaded.index if fetched else await run_in_daemon_thread(_docs_only, current)
        # Extra sources, then internal knowledge (notes, FAQ rows): not part of the docs pages.
        carried = [*new_extra, *(c for c in current.chunks if is_internal_chunk(c))]
        if carried:
            index = await run_in_daemon_thread(with_notes, index, carried)
        swap(index)  # one call on the event loop: readers see the old or the new index
    summary = f"{changed} changed" if changed else "no changes"
    if extra is not None:
        summary += (f"; extra sources: {len(new_extra)} sections"
                    f"{' changed' if extra_changed else ', no changes'}")
    elif extra_error:
        summary += (f"; extra sources: refresh failed ({extra_error}), "
                    f"kept {len(old_extra)} sections")
    complete = refresh_complete(loaded.statuses, loaded.timed_out)
    if complete:
        await _note_check(cache, changed, previous)
    retry = "" if timed_out or complete else f"; {RETRY_NOTE}"
    status(f"{REFRESHED}: {len(fetched)} pages ({summary}, {_counts(failed, timed_out)})"
           f"{retry}")
    return RefreshOutcome(pages=len(fetched), changed=changed, failed=failed,
                          swapped=bool(changed or extra_changed), timed_out=timed_out)
