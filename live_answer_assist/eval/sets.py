"""Scorecard question sets: freezing them from the FAQ, verifying the freeze, and loading them.

Frozen sets (`packages/<name>/data/eval/`, gitignored, internal FAQ text):
- `tune.jsonl` / `heldout.jsonl`: Verified FAQ rows, split ~50/50 by the sha256 of the
  normalized question text (even -> tune, odd -> held-out). Deterministic: the same question
  always lands in the same set.
- `should_redirect.jsonl`: Unanswered rows (the expected outcome is a redirect).
- `defer.jsonl`: Defer to Sales rows (expected: the account-team deflection).
- `garbled_heldout.jsonl` (optional, hand-written, not made by `freeze`):
  `{id, question, source_id, source_set: "heldout"}` STT-style variants of held-out questions.
  `lock-garbled` records its sha256 in the manifest once; it can't change afterwards.
- `manifest.json`: counts, the FAQ's source/date, the freeze time, a sha256 per frozen file and
  (`locked`) per locked file.

Frozen means frozen: `freeze` refuses to overwrite existing files (unless forced) and every run
checks the manifest hashes first.

Committed sets (`tests/eval/`, no internal text):
- `outside.jsonl` `{id, question, expected_pages, expected_fact}`: questions not in the FAQ.
- `garbled.jsonl` `{id, question, source_id, source_set: "outside"}`: STT-style variants of
  outside questions only (held-out variants would leak held-out text, so they are rejected).
  The expected fact/pages come from the source record at run time.
- `not_covered.jsonl` `{id, question}` (optional): questions the docs don't cover, merged into
  the should-redirect set.
- `multiturn.jsonl` `{id, context, question, expected_pages, expected_fact}`: a few earlier
  turns (`context`: `[{speaker: "customer"|"rep", text}]`, at least one customer turn) then a
  question that is ambiguous on its own; the expected fact depends on what the customer said
  earlier (their model, deployment, language, ...). Same rules as outside otherwise.
- `mixed.jsonl` (optional) `{id, question, expected_pages, expected_fact}`: a product question
  mixed with small talk in one utterance, or opening with a referring word ("it") that has no
  earlier line. Same rules and scoring as outside.
- `small_talk.jsonl` (optional) `{id, question}`: pure small talk (incl. small-talk questions);
  the expected outcome is no card at all (any answer or redirect card is a false card).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlsplit, urlunsplit

from live_answer_assist.engine.sources import Allowlist

TUNE, HELDOUT, OUTSIDE, GARBLED = "tune", "heldout", "outside", "garbled"
MULTITURN = "multiturn"
MIXED, SMALL_TALK = "mixed", "small_talk"
SHOULD_REDIRECT, DEFER = "should_redirect", "defer"
FROZEN_SETS = (TUNE, HELDOUT, SHOULD_REDIRECT, DEFER)
COMMITTED_FILES = {OUTSIDE: "outside.jsonl", GARBLED: "garbled.jsonl",
                   MULTITURN: "multiturn.jsonl", MIXED: "mixed.jsonl",
                   SMALL_TALK: "small_talk.jsonl"}
CONTEXT_SPEAKERS = ("customer", "rep")
NOT_COVERED_FILE = "not_covered.jsonl"
# Hand-written held-out garbles (gitignored, next to the frozen sets); locked separately.
GARBLED_HELDOUT_FILE = "garbled_heldout.jsonl"
LOCKABLE_FILES = (GARBLED_HELDOUT_FILE,)
MANIFEST = "manifest.json"
MANIFEST_VERSION = 1
# Expected outcome per record.
EXPECT_ANSWER, EXPECT_REDIRECT, EXPECT_ACCOUNT_TEAM = "answer", "redirect", "account_team"
EXPECT_NOTHING = "nothing"
# FAQ "Answer status" values (compared case-insensitively). Anything else is not used.
STATUS_VERIFIED, STATUS_UNANSWERED, STATUS_DEFER = "verified", "unanswered", "defer to sales"
# Rows merged into another one in Notion; never a real question.
DUPLICATE_PREFIX = "duplicate"
# Only public docs pages can be expected pages (Slack, Avoma, Notion, ... never are).
DOCS_HOST = "developers.deepgram.com"
ID_CHARS = 10
_URL_RE = re.compile(r"https?://[^\s<>\"'\]\[(){}|,]+")
_URL_TRAILING = ".,;:!?*_`)]"
# FAQ fields read from a row; every other column (e.g. Accounts) is ignored, never stored.
FAQ_FIELDS = ("question", "current_answer", "sources", "answer_status", "topic",
              "time_sensitive")
# FAQ file metadata kept in the manifest (raw Notion read or T35 package file).
FAQ_META_KEYS = ("source", "fetched_at", "version", "synced_at", "row_count")


class EvalError(ValueError):
    """An eval file is missing, malformed or inconsistent."""


class FrozenError(EvalError):
    """The frozen sets exist (refusing to overwrite) or don't match their manifest."""


@dataclass
class FaqFile:
    """A loaded FAQ: file metadata plus rows with only the allowed fields."""

    meta: dict[str, Any] = field(default_factory=dict)
    rows: list[dict[str, Any]] = field(default_factory=list)


# ---------- ids and split ----------

def normalize_question(question: str) -> str:
    """Lowercase, whitespace collapsed: the text that is hashed."""
    return " ".join(str(question).lower().split())


def question_hash(question: str) -> str:
    """sha256 hex of the normalized question."""
    return hashlib.sha256(normalize_question(question).encode("utf-8")).hexdigest()


def question_id(question: str) -> str:
    """Short stable id of a question (a hash prefix; reveals no text)."""
    return question_hash(question)[:ID_CHARS]


def split_of(question: str) -> str:
    """`tune` if the question's hash is even, else `heldout` (~50/50, deterministic)."""
    return TUNE if int(question_hash(question), 16) % 2 == 0 else HELDOUT


# ---------- FAQ ----------

def _faq_row(row: Any) -> dict[str, Any] | None:
    if not isinstance(row, dict):
        return None
    out = {key: row.get(key) for key in FAQ_FIELDS}
    if out["sources"] is None and "doc_hints" in row:  # a package faq.json (T35)
        out["sources"] = row.get("doc_hints")
    return out


def load_faq(path: Path) -> FaqFile:
    """Load the raw Notion read or a package `faq.json` (both have a `rows` list)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise EvalError(f"FAQ file not found: {path}") from None
    except (OSError, json.JSONDecodeError) as exc:
        raise EvalError(f"cannot read FAQ file {path}: {type(exc).__name__}") from None
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
        raise EvalError(f"FAQ file {path} has no 'rows' list")
    rows = [r for r in (_faq_row(row) for row in data["rows"]) if r is not None]
    meta = {key: data[key] for key in FAQ_META_KEYS if data.get(key) is not None}
    return FaqFile(meta=meta, rows=rows)


def _clean_url(url: str) -> str:
    return url.rstrip(_URL_TRAILING)


def _without_fragment(url: str) -> str:
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, parts.query, ""))


def expected_pages(sources: Any, allowlist: Allowlist) -> list[str]:
    """Public docs URLs from a row's Sources that are exactly on the allowlist.

    A `#fragment` is dropped before the check. Non-docs links (Slack, Avoma, Notion, ...) and
    docs URLs not in sources.csv are never expected pages.
    """
    if isinstance(sources, (list, tuple)):
        text = " ".join(str(s) for s in sources)
    else:
        text = str(sources or "")
    pages: list[str] = []
    for raw in _URL_RE.findall(text):
        url = _clean_url(raw)
        if urlsplit(url).netloc.lower() != DOCS_HOST:
            continue
        for candidate in (url, _without_fragment(url)):
            if allowlist.is_allowed(candidate):
                if candidate not in pages:
                    pages.append(candidate)
                break
    return pages


def _status(row: dict[str, Any]) -> str:
    return " ".join(str(row.get("answer_status") or "").lower().split())


def _record(
    question: str, row: dict[str, Any], expected: str, allowlist: Allowlist
) -> dict[str, Any]:
    verified = expected == EXPECT_ANSWER
    return {
        "id": question_id(question),
        "question": question,
        "expected": expected,
        "expected_fact": str(row.get("current_answer") or "").strip() if verified else "",
        "expected_pages": expected_pages(row.get("sources"), allowlist) if verified else [],
        "topic": str(row.get("topic") or ""),
        "time_sensitive": bool(row.get("time_sensitive")),
    }


def build_sets(
    faq: FaqFile, allowlist: Allowlist
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int]]:
    """The four frozen sets from FAQ rows, plus counts of skipped rows by reason."""
    sets: dict[str, list[dict[str, Any]]] = {name: [] for name in FROZEN_SETS}
    skipped = {"duplicate": 0, "no_question": 0, "no_answer": 0, "other_status": 0,
               "repeated_question": 0}
    seen: set[str] = set()
    for row in faq.rows:
        question = " ".join(str(row.get("question") or "").split())
        if not question:
            skipped["no_question"] += 1
            continue
        if question.lower().startswith(DUPLICATE_PREFIX):
            skipped["duplicate"] += 1
            continue
        status = _status(row)
        if status == STATUS_VERIFIED:
            if not str(row.get("current_answer") or "").strip():
                skipped["no_answer"] += 1
                continue
            name, expected = split_of(question), EXPECT_ANSWER
        elif status == STATUS_UNANSWERED:
            name, expected = SHOULD_REDIRECT, EXPECT_REDIRECT
        elif status == STATUS_DEFER:
            name, expected = DEFER, EXPECT_ACCOUNT_TEAM
        else:
            skipped["other_status"] += 1
            continue
        qid = question_id(question)
        if qid in seen:
            skipped["repeated_question"] += 1
            continue
        seen.add(qid)
        sets[name].append(_record(question, row, expected, allowlist))
    return sets, skipped


# ---------- files ----------

def file_sha256(path: Path) -> str:
    """sha256 hex of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def dump_jsonl(records: Iterable[dict[str, Any]]) -> str:
    """One JSON object per line (sorted keys, so the bytes are deterministic)."""
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Records of a JSONL file; blank lines are skipped. EvalError names the bad line."""
    records = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        raise EvalError(f"eval file not found: {path}") from None
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            raise EvalError(f"{path}:{number}: not valid JSON") from None
        if not isinstance(record, dict):
            raise EvalError(f"{path}:{number}: expected a JSON object")
        records.append(record)
    return records


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def freeze(
    faq_path: Path,
    eval_dir: Path,
    allowlist: Allowlist,
    *,
    force: bool = False,
    now: str | None = None,
) -> dict[str, Any]:
    """Write the frozen sets + manifest from the FAQ file; return the manifest.

    Raises FrozenError if any frozen file already exists and `force` is not set. Files are
    written to a temp folder first and moved in at the end, manifest last, so a failure never
    leaves a half-written set that matches the manifest. A forced refreeze drops `locked`
    entries (lock the held-out garbles again afterwards).
    """
    eval_dir = Path(eval_dir)
    targets = [eval_dir / f"{name}.jsonl" for name in FROZEN_SETS] + [eval_dir / MANIFEST]
    existing = [p.name for p in targets if p.exists()]
    if existing and not force:
        raise FrozenError(
            f"eval sets are already frozen in {eval_dir} ({', '.join(existing)}); "
            "refusing to overwrite (pass --force-refreeze to replace them)"
        )
    faq = load_faq(faq_path)
    sets, skipped = build_sets(faq, allowlist)
    eval_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=eval_dir, prefix=".freeze-") as tmp:
        staged = Path(tmp)
        files: dict[str, str] = {}
        for name in FROZEN_SETS:
            path = staged / f"{name}.jsonl"
            path.write_text(dump_jsonl(sets[name]), encoding="utf-8")
            files[path.name] = file_sha256(path)
        manifest = {
            "v": MANIFEST_VERSION,
            "frozen_at": now or _now_utc(),
            "faq": faq.meta,
            "split": "sha256(lowercased, whitespace-collapsed question): even -> tune, "
                     "odd -> heldout",
            "counts": {name: len(sets[name]) for name in FROZEN_SETS},
            "skipped": skipped,
            "files": files,
        }
        (staged / MANIFEST).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        for name in files:
            os.replace(staged / name, eval_dir / name)
        os.replace(staged / MANIFEST, eval_dir / MANIFEST)
    return manifest


def _read_manifest(eval_dir: Path) -> dict[str, Any]:
    path = Path(eval_dir) / MANIFEST
    if not path.is_file():
        raise FrozenError(f"no frozen eval sets in {eval_dir}: run `freeze` first")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise FrozenError(f"{path} is not valid JSON") from None
    if not isinstance(manifest, dict):
        raise FrozenError(f"{path} is not a JSON object")
    return manifest


def _check_hash(file: Path, digest: str) -> None:
    if not file.is_file():
        raise FrozenError(f"frozen file missing: {file}")
    if file_sha256(file) != digest:
        raise FrozenError(
            f"frozen file changed since freeze: {file} (sha256 mismatch); restore it, or "
            "refreeze deliberately with `freeze --force-refreeze` (breaks comparability)"
        )


def verify_frozen(eval_dir: Path, *, allow_unlocked: bool = False) -> dict[str, Any]:
    """Return the manifest if every frozen and locked file matches its sha256; else FrozenError.

    A lockable file that exists but isn't locked yet is an error too, unless `allow_unlocked`
    (used by `lock-garbled` itself).
    """
    eval_dir = Path(eval_dir)
    manifest = _read_manifest(eval_dir)
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise FrozenError(f"{eval_dir / MANIFEST} has no 'files' table")
    expected = {f"{name}.jsonl" for name in FROZEN_SETS}
    if set(files) != expected:
        raise FrozenError(f"{eval_dir / MANIFEST} does not list exactly the frozen set files")
    locked = manifest.get("locked", {})
    if not isinstance(locked, dict) or not set(locked) <= set(LOCKABLE_FILES):
        raise FrozenError(f"{eval_dir / MANIFEST} has an invalid 'locked' table")
    for name, digest in sorted({**files, **locked}.items()):
        _check_hash(eval_dir / name, digest)
    unlocked = [name for name in LOCKABLE_FILES
                if name not in locked and (eval_dir / name).exists()]
    if unlocked and not allow_unlocked:
        raise FrozenError(
            f"{eval_dir / unlocked[0]} exists but is not locked: run `lock-garbled` first"
        )
    return manifest


def lock_file(
    eval_dir: Path,
    name: str,
    validate: Any = None,
    now: str | None = None,
) -> tuple[dict[str, Any], bool]:
    """Record the sha256 of a hand-written eval file in the manifest, once.

    `validate(records)` (optional) must accept the file's records first. Returns (manifest,
    changed): locking the same content again is a no-op; different content -> FrozenError.
    The frozen sets are verified first and never rewritten.
    """
    if name not in LOCKABLE_FILES:
        raise EvalError(f"not a lockable file: {name}")
    eval_dir = Path(eval_dir)
    manifest = _read_manifest(eval_dir)
    locked = dict(manifest.get("locked") or {})
    path = eval_dir / name
    if not path.is_file():
        raise EvalError(f"nothing to lock: {path} not found")
    digest = file_sha256(path)
    if name in locked:
        if locked[name] != digest:
            raise FrozenError(f"{path} is already locked with different content; "
                              "restore it (a locked file never changes)")
        verify_frozen(eval_dir)
        return manifest, False
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise FrozenError(f"{eval_dir / MANIFEST} has no 'files' table")
    # Every other frozen/locked file must still match before the manifest is touched.
    for fname, fdigest in sorted({**files, **locked}.items()):
        _check_hash(eval_dir / fname, fdigest)
    if validate is not None:
        validate(load_jsonl(path))
    manifest = {
        **manifest,
        "locked": {**locked, name: digest},
        "locked_at": {**(manifest.get("locked_at") or {}), name: now or _now_utc()},
    }
    _atomic_write(eval_dir / MANIFEST, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest, True


# ---------- validation of committed sets ----------

def _str_field(record: dict[str, Any], key: str, where: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise EvalError(f"{where}: '{key}' must be a non-empty string")
    return value.strip()


def _unique_ids(records: list[dict[str, Any]], where: str) -> None:
    seen: set[str] = set()
    for record in records:
        if record["id"] in seen:
            raise EvalError(f"{where}: duplicate id {record['id']!r}")
        seen.add(record["id"])


def _not_faq(question: str, faq: set[str], at: str, what: str) -> None:
    if question_hash(question) in faq:
        raise EvalError(f"{at}: question is an FAQ question ({what} must not be)")


def validate_outside(
    raw: list[dict[str, Any]],
    allowlist: Allowlist,
    faq_hashes: Iterable[str] = (),
    where: str = OUTSIDE,
) -> list[dict[str, Any]]:
    """Outside records: non-empty question/fact, >= 1 expected page, all allowlisted public
    docs pages, and no question that is also an FAQ question."""
    faq = set(faq_hashes)
    records = []
    for n, record in enumerate(raw, 1):
        at = f"{where} record {n}"
        qid = _str_field(record, "id", at)
        question = _str_field(record, "question", at)
        fact = _str_field(record, "expected_fact", at)
        pages = record.get("expected_pages")
        if not isinstance(pages, list) or not pages:
            raise EvalError(f"{at}: 'expected_pages' must be a non-empty list of URLs")
        for url in pages:
            if not isinstance(url, str) or not allowlist.is_allowed(url):
                raise EvalError(f"{at}: expected page is not an approved URL: {url!r}")
            if urlsplit(url.strip()).netloc.lower() != DOCS_HOST:
                raise EvalError(f"{at}: expected page is not a {DOCS_HOST} page: {url!r}")
        _not_faq(question, faq, at, "outside")
        records.append({"id": qid, "question": question, "expected": EXPECT_ANSWER,
                        "expected_fact": fact, "expected_pages": [u.strip() for u in pages]})
    _unique_ids(records, where)
    return records


def _context_turns(value: Any, question: str, at: str) -> list[dict[str, str]]:
    """A multiturn record's context: >= 1 turn, speakers customer/rep, non-empty text, at
    least one customer turn, and no customer turn that repeats the question."""
    if not isinstance(value, list) or not value:
        raise EvalError(f"{at}: 'context' must be a non-empty list of turns")
    turns = []
    for n, turn in enumerate(value, 1):
        where = f"{at} context turn {n}"
        if not isinstance(turn, dict):
            raise EvalError(f"{where}: expected an object")
        speaker = _str_field(turn, "speaker", where)
        if speaker not in CONTEXT_SPEAKERS:
            raise EvalError(f"{where}: 'speaker' must be one of {', '.join(CONTEXT_SPEAKERS)}")
        turns.append({"speaker": speaker, "text": _str_field(turn, "text", where)})
    customer = [t["text"] for t in turns if t["speaker"] == "customer"]
    if not customer:
        raise EvalError(f"{at}: 'context' needs at least one customer turn")
    if normalize_question(question) in {normalize_question(t) for t in customer}:
        raise EvalError(f"{at}: the question repeats a context turn")
    return turns


def validate_multiturn(
    raw: list[dict[str, Any]],
    allowlist: Allowlist,
    faq_hashes: Iterable[str] = (),
    where: str = MULTITURN,
) -> list[dict[str, Any]]:
    """Multiturn records: outside rules for the question/fact/pages, plus valid context turns."""
    records = validate_outside(raw, allowlist, faq_hashes, where=where)
    for n, (record, source) in enumerate(zip(records, raw), 1):
        record["context"] = _context_turns(source.get("context"), record["question"],
                                           f"{where} record {n}")
    return records


def validate_not_covered(
    raw: list[dict[str, Any]], faq_hashes: Iterable[str] = (), where: str = "not_covered"
) -> list[dict[str, Any]]:
    """Not-covered records: `{id, question}`, not an FAQ question; expected outcome redirect."""
    faq = set(faq_hashes)
    records = []
    for n, record in enumerate(raw, 1):
        at = f"{where} record {n}"
        question = _str_field(record, "question", at)
        _not_faq(question, faq, at, "not_covered")
        records.append({"id": _str_field(record, "id", at), "question": question,
                        "expected": EXPECT_REDIRECT, "expected_fact": "",
                        "expected_pages": []})
    _unique_ids(records, where)
    return records


def validate_small_talk(
    raw: list[dict[str, Any]], faq_hashes: Iterable[str] = (), where: str = SMALL_TALK
) -> list[dict[str, Any]]:
    """Small-talk records: `{id, question}`, not an FAQ question; expected outcome no card."""
    faq = set(faq_hashes)
    records = []
    for n, record in enumerate(raw, 1):
        at = f"{where} record {n}"
        question = _str_field(record, "question", at)
        _not_faq(question, faq, at, "small_talk")
        records.append({"id": _str_field(record, "id", at), "question": question,
                        "expected": EXPECT_NOTHING, "expected_fact": "",
                        "expected_pages": []})
    _unique_ids(records, where)
    return records


def validate_garbled(
    raw: list[dict[str, Any]],
    sources: dict[str, list[dict[str, Any]]],
    where: str = GARBLED,
    allowed_sets: tuple[str, ...] = (OUTSIDE,),
) -> list[dict[str, Any]]:
    """Garbled records resolved against their source set.

    `sources` maps a set name to its loaded records; `allowed_sets` are the source sets this
    file may use (committed `garbled.jsonl`: outside only; `garbled_heldout.jsonl`: heldout
    only). The expected fact and pages are copied from the source record at run time.
    """
    records = []
    for n, record in enumerate(raw, 1):
        at = f"{where} record {n}"
        qid = _str_field(record, "id", at)
        question = _str_field(record, "question", at)
        source_id = _str_field(record, "source_id", at)
        source_set = _str_field(record, "source_set", at)
        if source_set not in allowed_sets:
            raise EvalError(
                f"{at}: 'source_set' must be {' or '.join(map(repr, allowed_sets))} in this "
                "file (held-out garbles go in the gitignored garbled_heldout.jsonl)"
            )
        by_id = {r["id"]: r for r in sources.get(source_set, [])}
        source = by_id.get(source_id)
        if source is None:
            raise EvalError(f"{at}: source_id {source_id!r} not found in {source_set}")
        records.append({
            "id": qid,
            "question": question,
            "expected": EXPECT_ANSWER,
            "expected_fact": source["expected_fact"],
            "expected_pages": list(source["expected_pages"]),
            "source_id": source_id,
            "source_set": source_set,
        })
    _unique_ids(records, where)
    return records


def validate_garbled_heldout(
    raw: list[dict[str, Any]], heldout: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Held-out garbles (gitignored file): source_set must be heldout."""
    return validate_garbled(raw, {HELDOUT: heldout}, where=GARBLED_HELDOUT_FILE,
                            allowed_sets=(HELDOUT,))


# ---------- loading everything for a run ----------

def _load_garbled(
    eval_dir: Path,
    committed_dir: Path,
    heldout: list[dict[str, Any]],
    outside: list[dict[str, Any]] | None,
    notes: list[str],
) -> list[dict[str, Any]] | None:
    """Committed outside garbles + locked held-out garbles (each part optional, with a note)."""
    records: list[dict[str, Any]] = []
    found = False
    path = Path(committed_dir) / COMMITTED_FILES[GARBLED]
    if path.is_file():
        found = True
        records += validate_garbled(load_jsonl(path), {OUTSIDE: outside or []})
    else:
        notes.append(f"{path} not found; no outside garbles")
    private = Path(eval_dir) / GARBLED_HELDOUT_FILE
    if private.is_file():  # verify_frozen already checked it is locked and unchanged
        found = True
        records += validate_garbled_heldout(load_jsonl(private), heldout)
    else:
        notes.append(f"{private} not found; garbled runs outside-only")
    if not found:
        notes.append("no garbled files; garbled set skipped")
        return None
    _unique_ids(records, GARBLED)
    return records


def load_sets(
    eval_dir: Path,
    committed_dir: Path,
    allowlist: Allowlist,
    names: Iterable[str],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], list[str]]:
    """Verify the freeze and load the requested sets.

    Returns (sets, manifest, notes). A committed or optional set whose file doesn't exist yet
    is skipped with a note; a malformed one raises EvalError.
    """
    manifest = verify_frozen(eval_dir)
    frozen = {name: load_jsonl(Path(eval_dir) / f"{name}.jsonl") for name in FROZEN_SETS}
    faq_hashes = {question_hash(r["question"]) for records in frozen.values() for r in records}
    names = list(names)
    notes: list[str] = []
    sets: dict[str, list[dict[str, Any]]] = {}
    outside: list[dict[str, Any]] | None = None
    outside_path = Path(committed_dir) / COMMITTED_FILES[OUTSIDE]
    if OUTSIDE in names or GARBLED in names:
        if outside_path.is_file():
            outside = validate_outside(load_jsonl(outside_path), allowlist, faq_hashes)
    for name in names:
        if name in FROZEN_SETS:
            sets[name] = list(frozen[name])
        elif name == OUTSIDE:
            if outside is None:
                notes.append(f"{outside_path} not found; outside set skipped")
                continue
            sets[name] = outside
        elif name == GARBLED:
            garbled = _load_garbled(eval_dir, committed_dir, frozen[HELDOUT], outside, notes)
            if garbled is not None:
                sets[name] = garbled
        elif name == MULTITURN:
            path = Path(committed_dir) / COMMITTED_FILES[MULTITURN]
            if not path.is_file():
                notes.append(f"{path} not found; multiturn set skipped")
                continue
            sets[name] = validate_multiturn(load_jsonl(path), allowlist, faq_hashes)
        elif name in (MIXED, SMALL_TALK):
            path = Path(committed_dir) / COMMITTED_FILES[name]
            if not path.is_file():
                notes.append(f"{path} not found; {name} set skipped")
                continue
            raw = load_jsonl(path)
            sets[name] = (validate_outside(raw, allowlist, faq_hashes, where=MIXED)
                          if name == MIXED else validate_small_talk(raw, faq_hashes))
        else:
            raise EvalError(f"unknown set: {name}")
    if SHOULD_REDIRECT in sets:
        path = Path(committed_dir) / NOT_COVERED_FILE
        if path.is_file():
            extra = validate_not_covered(load_jsonl(path), faq_hashes)
            ids = {r["id"] for r in sets[SHOULD_REDIRECT]}
            clash = [r["id"] for r in extra if r["id"] in ids]
            if clash:
                raise EvalError(f"{path}: id(s) also used by FAQ rows: {', '.join(clash)}")
            sets[SHOULD_REDIRECT] = sets[SHOULD_REDIRECT] + extra
    return sets, manifest, notes
