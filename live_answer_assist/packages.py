"""Knowledge packages: `packages/<name>/package.toml` + `packages/<name>/data/` (gitignored).

A package names a role profile (`profile = "<name>"` -> `profiles/<name>/profile.toml`: audience
prompt, sources, settings, routing) and adds internal knowledge on top of the public docs, which
are always the base layer (a package can't remove them). Today that is an optional internal FAQ,
`data/faq.json`, written by `scripts/build_package.py` from the central FAQ sync.

A package may also list extra public Markdown sources (`[[extra_sources]]`: llms.txt,
llms-full.txt or single `.md` URLs; off unless listed). They are retrieval only: the engine
indexes them with the docs but never links them (see `engine/extra_sources.py`); the user
decides which sources are fit to use.

In-app FAQ sync (T66): a `[faq_sync]` table says the package's FAQ comes from Notion. The
Notion data source id is internal, so it is normally supplied locally, never committed:
`data/faq_sync.toml` (gitignored, `notion_data_source = "<id>"`) wins over the table's own
`notion_data_source`, which a package owner may still set (the shipped packages leave it empty).

`--profile NAME` is an alias: a name with a package loads the package; a name with only a
profile loads that profile as a docs-only package.

Only cli.py (and the scorecard, which wires the app the same way) use this module. FAQ rows reach
the engine as plain data (`engine.faq.faq_chunks`); the engine never reads package files.
`read_faq` never raises: a missing or invalid file means "FAQ unavailable, docs only".
"""

from __future__ import annotations

import json
import re
import tomllib
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from live_answer_assist.engine.extra_sources import (
    DEFAULT_MAX_PAGES,
    KINDS,
    MAX_PAGES_LIMIT,
    ExtraSource,
    infer_kind,
    one_line,
)
from live_answer_assist.profiles import Profile, ProfileError, available_profiles, load_profile

PACKAGE_FILE = "package.toml"
DATA_DIR = "data"
FAQ_FILE = "faq.json"
DEFAULT_PACKAGE = "appeng"
STALE_AFTER = timedelta(days=7)
TOP_LEVEL_KEYS = frozenset(
    {"name", "version", "description", "audience", "profile", "faq", "extra_sources", "faq_sync"}
)
# `[faq_sync]`: where the app's "Sync FAQ now" (T66) reads the FAQ (a Notion data source id).
FAQ_SYNC_KEYS = frozenset({"notion_data_source"})
# The locally supplied id (gitignored, in the package's data/): same key as `[faq_sync]`.
LOCAL_FAQ_SYNC_FILE = "faq_sync.toml"
MAX_LOCAL_FAQ_SYNC_BYTES = 4_000
_NOTION_ID_RE = re.compile(r"^[0-9a-f]{8}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{12}$")
EXTRA_SOURCE_KEYS = frozenset({"url", "kind", "title", "topic", "max_pages"})
REQUIRED_KEYS = ("name", "version", "description", "audience", "profile")
# Fields of one faq.json row (written by scripts/build_package.py).
FAQ_ROW_KEYS = ("id", "question", "current_answer", "doc_hints", "answer_status", "topic",
                "segment", "last_verified", "time_sensitive")
# A faq.json bigger than this is not loaded (the FAQ is a few hundred rows at most).
MAX_FAQ_BYTES = 5_000_000


class PackageError(ValueError):
    """A package is unknown, unreadable or invalid."""


@dataclass(frozen=True)
class Package:
    """A loaded package: its profile plus where its internal FAQ lives (None = docs only)."""

    name: str
    version: str
    description: str
    audience: str
    profile: Profile
    faq_path: Path | None = None
    # True when `--profile NAME` named a profile with no package (docs only).
    from_profile: bool = False
    # Extra public Markdown sources (retrieval only, never linked); empty = docs only.
    extra_sources: tuple[ExtraSource, ...] = ()
    # Notion data source id named in package.toml (`[faq_sync]`); "" = none committed.
    notion_data_source: str = ""
    # `data/faq_sync.toml` (the locally supplied id) if the package has a `[faq_sync]` table;
    # None = no in-app sync.
    faq_sync_file: Path | None = None


@dataclass
class LoadedFaq:
    """The FAQ file's rows and metadata; `error` is set (and rows empty) if it isn't usable."""

    rows: list[dict[str, Any]] = field(default_factory=list)
    version: str = ""
    synced_at: datetime | None = None
    row_count: int = 0
    skipped: int = 0
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error


def default_packages_dir() -> Path:
    """The repo's packages/ next to the package, falling back to ./packages."""
    repo_packages = Path(__file__).resolve().parent.parent / "packages"
    return repo_packages if repo_packages.is_dir() else Path("packages")


def available_packages(packages_dir: Path) -> list[str]:
    """Names of subdirectories that contain a package.toml, sorted."""
    if not packages_dir.is_dir():
        return []
    return sorted(p.name for p in packages_dir.iterdir() if (p / PACKAGE_FILE).is_file())


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except OSError as exc:
        raise PackageError(f"cannot read {path}: {exc.strerror}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise PackageError(f"invalid TOML in {path}: {exc}") from exc


def resolve_faq_path(package_dir: Path, value: Any, where: str) -> Path | None:
    """The optional FAQ file; it must stay inside the package directory."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise PackageError(f"{where}: faq must be a non-empty string")
    root = package_dir.resolve()
    path = (root / value.strip()).resolve()
    if not path.is_relative_to(root):
        raise PackageError(f"{where}: faq must be inside the package directory")
    return path


def _optional_str(entry: dict[str, Any], key: str, where: str) -> str:
    value = entry.get(key, "")
    if not isinstance(value, str):
        raise PackageError(f"{where}: {key} must be a string")
    return value.strip()


def parse_extra_source(entry: Any, where: str) -> ExtraSource:
    """One `[[extra_sources]]` table: an https URL, a kind (inferred from the URL if left
    out), optional title, topic and max_pages."""
    if not isinstance(entry, dict):
        raise PackageError(f"{where}: each extra source must be a table")
    extra = sorted(set(entry) - EXTRA_SOURCE_KEYS)
    if extra:
        raise PackageError(f"{where}: unknown key(s) {', '.join(extra)}; "
                           f"allowed: {', '.join(sorted(EXTRA_SOURCE_KEYS))}")
    url = entry.get("url")
    if not isinstance(url, str) or not url.strip():
        raise PackageError(f"{where}: url must be a non-empty string")
    url = url.strip()
    parts = urlparse(url)
    if parts.scheme != "https" or not parts.hostname or any(c.isspace() for c in url):
        raise PackageError(f"{where}: url must be an https:// URL")
    kind = _optional_str(entry, "kind", where) or infer_kind(url)
    if kind not in KINDS:
        raise PackageError(f"{where}: kind must be one of {', '.join(KINDS)} "
                           "(or leave it out for llms.txt, llms-full.txt and .md URLs)")
    max_pages = entry.get("max_pages", DEFAULT_MAX_PAGES)
    if (not isinstance(max_pages, int) or isinstance(max_pages, bool)
            or not 1 <= max_pages <= MAX_PAGES_LIMIT):
        raise PackageError(f"{where}: max_pages must be an integer from 1 to {MAX_PAGES_LIMIT}")
    # Title and topic are shown as one header line each: newlines can't start a new line.
    return ExtraSource(url=url, kind=kind, title=one_line(_optional_str(entry, "title", where)),
                       topic=one_line(_optional_str(entry, "topic", where)),
                       max_pages=max_pages)


def parse_extra_sources(value: Any, where: str) -> tuple[ExtraSource, ...]:
    """The package's extra sources (none if the key is absent); duplicate URLs are an error."""
    if value is None:
        return ()
    if not isinstance(value, list):
        raise PackageError(f"{where}: extra_sources must be an array of tables "
                           "([[extra_sources]])")
    sources = tuple(parse_extra_source(entry, f"{where}: extra_sources[{i}]")
                    for i, entry in enumerate(value))
    urls = [source.url for source in sources]
    if len(set(urls)) != len(urls):
        raise PackageError(f"{where}: extra_sources lists the same url twice")
    return sources


def _notion_id(value: Any) -> str | None:
    """A Notion id (UUID, dashes optional) lowercased, "" for an empty string, else None."""
    if not isinstance(value, str):
        return None
    value = value.strip().lower()
    if not value:
        return ""
    return value if _NOTION_ID_RE.match(value) else None


def parse_faq_sync(value: Any, has_faq: bool, where: str) -> str:
    """The `[faq_sync]` table's Notion data source id (a UUID, lowercased), "" if absent or
    left empty (then the id comes from the package's local `data/faq_sync.toml`)."""
    if value is None:
        return ""
    if not isinstance(value, dict):
        raise PackageError(f"{where}: faq_sync must be a table ([faq_sync])")
    extra = sorted(set(value) - FAQ_SYNC_KEYS)
    if extra:
        raise PackageError(f"{where}: unknown key(s) in faq_sync: {', '.join(extra)}; "
                           f"allowed: {', '.join(sorted(FAQ_SYNC_KEYS))}")
    source = _notion_id(value.get("notion_data_source", ""))
    if source is None:
        raise PackageError(f"{where}: faq_sync.notion_data_source must be a Notion id "
                           "(32 hex digits, dashes optional) or empty")
    if not has_faq:
        raise PackageError(f"{where}: faq_sync needs a `faq` file to write")
    return source


def local_faq_sync_hint(package: Package) -> str:
    """The one-line "where to enter the id" message for a package with `[faq_sync]`."""
    return (f"set the Notion FAQ id: put notion_data_source = \"<id>\" in packages/"
            f"{package.name}/{DATA_DIR}/{LOCAL_FAQ_SYNC_FILE} (see README, FAQ sync from the app)")


def read_local_faq_source(path: Path, shown: str) -> str:
    """The id in a local `faq_sync.toml` ("" if the file is missing or leaves it empty).

    Raises PackageError with a short message naming `shown` (the file), never its content.
    """
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_LOCAL_FAQ_SYNC_BYTES + 1)
    except FileNotFoundError:
        return ""
    except OSError as exc:
        raise PackageError(f"cannot read {shown} ({type(exc).__name__})") from None
    if len(raw) > MAX_LOCAL_FAQ_SYNC_BYTES:
        raise PackageError(f"{shown} is too large")
    try:
        data = tomllib.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError):
        raise PackageError(f"{shown} is not valid TOML") from None
    # The form copied from package.toml (a [faq_sync] table) works too.
    if set(data) == {"faq_sync"} and isinstance(data["faq_sync"], dict):
        data = data["faq_sync"]
    if set(data) - FAQ_SYNC_KEYS:  # never echo key names: an id typed as a key would leak
        raise PackageError(f"{shown}: unknown key(s) (only notion_data_source is allowed, "
                           "top-level or under one [faq_sync] header)")
    source = _notion_id(data.get("notion_data_source", ""))
    if source is None:
        raise PackageError(f"{shown}: notion_data_source must be a Notion id "
                           "(32 hex digits, dashes optional)")
    return source


def faq_sync_source(package: Package) -> tuple[str, str]:
    """(Notion data source id, why there is none) for "Sync FAQ now". Blocking (reads the
    local file). The local `data/faq_sync.toml` wins over package.toml's `[faq_sync]`.

    ("", "") = the package has no Notion FAQ. Never raises; never returns the id in the
    message.
    """
    if package.faq_sync_file is None:
        return "", ""
    shown = f"packages/{package.name}/{DATA_DIR}/{LOCAL_FAQ_SYNC_FILE}"
    try:
        source = read_local_faq_source(package.faq_sync_file, shown)
    except PackageError as exc:
        return "", str(exc)
    source = source or package.notion_data_source
    return (source, "") if source else ("", local_faq_sync_hint(package))


def parse_package(
    name: str, package_dir: Path, data: dict[str, Any], profiles_dir: Path
) -> Package:
    """Validate a package.toml mapping and load the profile it names."""
    where = str(package_dir / PACKAGE_FILE)
    extra = sorted(set(data) - TOP_LEVEL_KEYS)
    if extra:
        raise PackageError(f"unknown key(s) in {where}: {', '.join(extra)}; "
                           f"allowed: {', '.join(sorted(TOP_LEVEL_KEYS))}")
    for key in REQUIRED_KEYS:
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise PackageError(f"{where}: {key} must be a non-empty string")
    if data["name"].strip() != name:
        raise PackageError(f"{where}: name {data['name']!r} must match the folder name {name!r}")
    try:
        profile = load_profile(data["profile"].strip(), profiles_dir)
    except ProfileError as exc:
        raise PackageError(f"{where}: profile: {exc}") from None
    return Package(
        name=name,
        version=data["version"].strip(),
        description=data["description"].strip(),
        audience=data["audience"].strip(),
        profile=profile,
        faq_path=resolve_faq_path(package_dir, data.get("faq"), where),
        extra_sources=parse_extra_sources(data.get("extra_sources"), where),
        notion_data_source=parse_faq_sync(data.get("faq_sync"), data.get("faq") is not None,
                                          where),
        faq_sync_file=(package_dir / DATA_DIR / LOCAL_FAQ_SYNC_FILE
                       if data.get("faq_sync") is not None else None),
    )


def load_package(name: str, packages_dir: Path, profiles_dir: Path) -> Package:
    """Load `packages_dir/<name>/package.toml`; unknown names list the available packages.

    Only names of existing package folders are accepted, so "..", "/etc" or "a/../b" never
    reach the file system.
    """
    names = available_packages(packages_dir)
    if name not in names:
        raise PackageError(f"unknown package {name!r}; available: {', '.join(names) or 'none'}")
    package_dir = packages_dir / name
    return parse_package(name, package_dir, _read_toml(package_dir / PACKAGE_FILE),
                         profiles_dir)


def package_from_profile(profile: Profile) -> Package:
    """A docs-only package for a profile that has no package of its own."""
    return Package(name=profile.name, version="profile", description=profile.description,
                   audience="", profile=profile, from_profile=True)


def resolve_package(name: str, packages_dir: Path, profiles_dir: Path) -> Package:
    """The package called `name`, else the profile called `name` (docs only), else an error
    listing both."""
    if name in available_packages(packages_dir):
        return load_package(name, packages_dir, profiles_dir)
    if name in available_profiles(profiles_dir):
        try:
            return package_from_profile(load_profile(name, profiles_dir))
        except ProfileError as exc:
            raise PackageError(str(exc)) from None
    packages = ", ".join(available_packages(packages_dir)) or "none"
    raise PackageError(f"unknown package {name!r}; available: {packages}")


# ---------- the FAQ file ----------

def parse_time(value: Any) -> datetime | None:
    """An ISO date or date-time (`2026-11-17`, `2026-11-17T10:00:00Z`) as aware UTC."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        try:
            parsed = datetime.combine(date.fromisoformat(text), datetime.min.time())
        except ValueError:
            return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _row(raw: Any) -> dict[str, Any] | None:
    """A usable row (only the known keys), or None."""
    if not isinstance(raw, dict):
        return None
    question, answer = raw.get("question"), raw.get("current_answer")
    if not isinstance(question, str) or not question.strip():
        return None
    if not isinstance(answer, str) or not answer.strip():
        return None
    status = raw.get("answer_status")
    if not isinstance(status, str) or " ".join(status.split()).lower() != "verified":
        return None  # only explicitly Verified rows are knowledge
    return {key: raw.get(key) for key in FAQ_ROW_KEYS}


def read_faq(path: Path) -> LoadedFaq:
    """Load and validate a package faq.json; never raises (see `LoadedFaq.error`).

    Shape: `{version, synced_at, row_count, rows}`, `row_count == len(rows)`. Rows without a
    question or answer, or not explicitly `answer_status: Verified`, are skipped and counted.
    """
    try:
        if Path(path).stat().st_size > MAX_FAQ_BYTES:
            return LoadedFaq(error=f"{FAQ_FILE} is over {MAX_FAQ_BYTES} bytes")
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return LoadedFaq(error=f"{FAQ_FILE} not found")
    except (OSError, UnicodeDecodeError) as exc:
        return LoadedFaq(error=f"cannot read {FAQ_FILE}: {type(exc).__name__}")
    except json.JSONDecodeError:
        return LoadedFaq(error=f"{FAQ_FILE} is not valid JSON")
    if not isinstance(data, dict):
        return LoadedFaq(error=f"{FAQ_FILE} is not a JSON object")
    version, rows = data.get("version"), data.get("rows")
    synced_at = parse_time(data.get("synced_at"))
    if not isinstance(version, str) or not version.strip():
        return LoadedFaq(error=f"{FAQ_FILE} has no version")
    if synced_at is None:
        return LoadedFaq(error=f"{FAQ_FILE} has no valid synced_at")
    if not isinstance(rows, list) or data.get("row_count") != len(rows):
        return LoadedFaq(error=f"{FAQ_FILE} rows do not match row_count")
    usable = [r for r in (_row(raw) for raw in rows) if r is not None]
    if not usable:
        return LoadedFaq(error=f"{FAQ_FILE} has no usable rows")
    return LoadedFaq(rows=usable, version=version.strip(), synced_at=synced_at,
                     row_count=len(usable), skipped=len(rows) - len(usable))


def format_age(age: timedelta) -> str:
    """`just now`, `12 min ago`, `5 h ago`, `3 d ago`."""
    seconds = age.total_seconds()
    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{int(seconds // 60)} min ago"
    if seconds < 48 * 3600:
        return f"{int(seconds // 3600)} h ago"
    return f"{int(seconds // 86400)} d ago"


def faq_status(
    package: Package, faq: LoadedFaq | None, now: datetime | None = None
) -> list[str]:
    """Startup status lines for the package and its FAQ.

    `faq` is None when the package has no FAQ. A missing or invalid file is reported as
    "FAQ unavailable, docs only"; a FAQ older than 7 days adds a warning line.
    """
    head = f"package {package.name}"
    if not package.from_profile:
        head += f" v{package.version}"
    if package.faq_path is None or faq is None:
        return [f"{head}: docs only (no internal FAQ)"]
    if not faq.ok:
        return [f"{head}: FAQ unavailable ({faq.error}), docs only"]
    now = now or datetime.now(timezone.utc)
    assert faq.synced_at is not None  # set whenever ok
    age = now - faq.synced_at
    skipped = f", {faq.skipped} skipped" if faq.skipped else ""
    lines = [
        f"{head}: FAQ v{faq.version} synced {format_age(max(age, timedelta(0)))}, "
        f"{faq.row_count} rows{skipped}; docs + internal FAQ (FAQ never linked)"
    ]
    if age > STALE_AFTER:
        lines.append(
            f"warning: the FAQ is {age.days} days old (over {STALE_AFTER.days}); refresh it "
            "with Sync FAQ now (Home → Knowledge). Using this copy for now."
        )
    return lines
