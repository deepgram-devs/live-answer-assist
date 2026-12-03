"""On-disk answer cache (T51): approved answer cards kept per package in `.cache/answers/`.

One JSON file per package, `<dir>/<package>.json`: `{"version", "scope", "entries"}`, where each
entry is `{"stored_at": <epoch s>, "card": {question, say, links, confidence, ask,
confidence_level, confidence_note}}` under a
sha256 key (no raw utterance, no draft text of rejected cards, no keys). Mode 0600 in a 0700
folder, written atomically after every change. An unreadable, corrupt or other-version file is
ignored (the cache starts empty and the file is replaced on the next store). A write failure
never affects the call: one warning, then the store keeps working in memory only.

TTL, size cap and invalidation (a changed package, docs version, FAQ version, prompt, model or
threshold clears all entries) are `MemoryAnswerCache`'s; this module only loads and saves.

Only cli.py uses this module (the engine never touches files).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Callable, Mapping

from live_answer_assist.engine.answer_cache import MAX_ENTRIES, TTL_S, MemoryAnswerCache

DEFAULT_DIR = Path(".cache") / "answers"
FILE_VERSION = 1
DIR_MODE, FILE_MODE = 0o700, 0o600

log = logging.getLogger("live_answer_assist.answer_store")


def store_path(folder: Path, package: str) -> Path:
    """`<folder>/<package>.json` with a filesystem-safe package name."""
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in package) or "default"
    return Path(folder) / f"{safe}.json"


def read_store(path: Path) -> tuple[str, dict[str, dict[str, Any]]]:
    """(scope, entries) from `path`; ("", {}) if it is missing, unreadable or corrupt."""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return "", {}
    try:
        data = json.loads(raw)
        if not isinstance(data, dict) or data.get("version") != FILE_VERSION:
            raise ValueError("unknown format")
        scope, entries = data.get("scope"), data.get("entries")
        if not isinstance(scope, str) or not isinstance(entries, dict):
            raise ValueError("bad fields")
    except (ValueError, TypeError) as exc:  # json.JSONDecodeError is a ValueError
        log.warning("answer cache: ignoring unreadable file %s (%s)", path.name,
                    type(exc).__name__)
        return "", {}
    good = {key: value for key, value in entries.items()
            if isinstance(key, str) and isinstance(value, dict)
            and isinstance(value.get("card"), dict)}
    return scope, good


class FileAnswerCache(MemoryAnswerCache):
    """`MemoryAnswerCache` loaded from and saved to one per-package JSON file."""

    def __init__(
        self,
        path: Path,
        *,
        namespace: Mapping[str, str] | None = None,
        ttl_s: float = TTL_S,
        max_entries: int = MAX_ENTRIES,
        now: Callable[[], float] | None = None,
        warn: Callable[[str], None] | None = None,
    ) -> None:
        self.path = Path(path)
        self.persist = True
        self._warn = warn
        scope, entries = read_store(self.path)
        extra = {"now": now} if now is not None else {}
        super().__init__(namespace=namespace, ttl_s=ttl_s, max_entries=max_entries,
                         entries=entries, scope=scope, **extra)
        self.loaded = len(self.fresh_entries())

    def fresh_entries(self) -> dict[str, dict[str, Any]]:
        """Entries still within the TTL (for the startup status line)."""
        return {k: v for k, v in self.entries.items() if self._fresh(v)}

    def _changed(self) -> None:
        if self.persist:
            self.save()

    def save(self) -> None:
        """Write the file atomically (0600 in a 0700 folder); a failure disables saving."""
        data = {"version": FILE_VERSION, "scope": self.scope, "entries": self.entries}
        tmp = self.path.with_suffix(".json.tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=DIR_MODE)
            os.chmod(self.path.parent, DIR_MODE)
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, FILE_MODE)
            with os.fdopen(fd, "w", encoding="utf-8") as out:
                os.fchmod(out.fileno(), FILE_MODE)
                json.dump(data, out, ensure_ascii=False)
            tmp.replace(self.path)
        except OSError as exc:
            self.persist = False
            message = (f"answer cache: could not write {self.path.parent} "
                       f"({type(exc).__name__}); keeping answers in memory for this run")
            if self._warn is None:
                log.warning("%s", message)
                return
            with contextlib.suppress(Exception):
                self._warn(message)
