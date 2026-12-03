"""User settings (T62): a small JSON file at user level, edited from the Home view.

File: ``~/Library/Application Support/live-answer-assist/settings.json`` (env
``LIVE_ANSWER_ASSIST_SETTINGS`` or the ``path`` argument override it; cli.py passes the environment
in, this module never reads ``os.environ`` itself). Never in the repo. The old env var name and
folder still work (see "Old name" below).

Format: ``{"v": 1, "model_preset": "best", "strictness": "strict", ...}``. A key that is missing
(or ``null``) is "not set": the profile/package setting or the built-in default applies. Unknown
keys are ignored; an invalid value is ignored with a warning naming the key (never its value);
an unreadable or corrupt file or another schema version means "nothing set" (warning, never a
crash). Writes are atomic (temp file + rename), the file 0600 in a 0700 folder.

Precedence (resolved in cli.py): CLI flag > env var > this file > profile/package > default.

Each setting either applies now (to the running call) or on the next call; see ``APPLIES``.
In the window / browser page the next call is the next press of Start (T64: settings are read
again at every Start); in the terminal UI it is the next app start.
Only the window look applies now: model, strictness, debug, package and session log are fixed
when a call starts (the engine gets them as constructor arguments; the answer cache key
includes the threshold, and the engine builds DebugEvents only when constructed with debug).

Stdlib only; imports nothing from the engine, capture or display. Only cli.py uses it; the web
display reaches it through the ``SettingsService`` object cli.py injects into the server.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
ENV_PATH = "LIVE_ANSWER_ASSIST_SETTINGS"
APP_DIR = Path("~/Library/Application Support/live-answer-assist")
SETTINGS_FILE = "settings.json"
DEFAULT_PATH = APP_DIR / SETTINGS_FILE
DIR_MODE, FILE_MODE = 0o700, 0o600
MAX_BYTES = 64_000

APPLIES_NOW, NEXT_CALL = "now", "next_call"


@dataclass(frozen=True)
class ModelPreset:
    label: str
    writer_model: str
    critic_model: str


MODEL_PRESETS: dict[str, ModelPreset] = {
    "best": ModelPreset("Best answers (recommended)", "claude-sonnet-5-5", "claude-sonnet-5-5"),
    "fast": ModelPreset("Cheapest / fastest", "claude-haiku-5-5", "claude-haiku-5-5"),
}
# Strictness -> critic score threshold (min_score).
STRICTNESS: dict[str, tuple[str, int]] = {"strict": ("Strict", 9), "balanced": ("Balanced", 8)}
WINDOW_MODES = ("solid", "see-through")
MIN_OPACITY, MAX_OPACITY = 20, 100  # mirrors the web display's see-through slider
DEFAULT_OPACITY = 35
# Package names as package/profile folders use them (cli.py checks the package exists).
PACKAGE_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

APPLIES: dict[str, str] = {
    "model_preset": NEXT_CALL,
    "strictness": NEXT_CALL,
    "debug": NEXT_CALL,
    "package": NEXT_CALL,
    "window_mode": APPLIES_NOW,
    "window_opacity": APPLIES_NOW,
    "session_log": NEXT_CALL,
}

log = logging.getLogger("live_answer_assist.settings_store")


class InvalidSettingError(ValueError):
    """A value sent to `update` is not allowed (the message names keys, never values)."""


@dataclass(frozen=True)
class UserSettings:
    """What the settings file sets; None = not set (profile/package or default applies)."""

    model_preset: str | None = None
    strictness: str | None = None
    debug: bool | None = None
    package: str | None = None
    window_mode: str | None = None
    window_opacity: int | None = None
    session_log: bool | None = None

    @property
    def writer_model(self) -> str | None:
        preset = MODEL_PRESETS.get(self.model_preset or "")
        return preset.writer_model if preset else None

    @property
    def critic_model(self) -> str | None:
        preset = MODEL_PRESETS.get(self.model_preset or "")
        return preset.critic_model if preset else None

    @property
    def min_score(self) -> int | None:
        level = STRICTNESS.get(self.strictness or "")
        return level[1] if level else None

    @property
    def window_look(self) -> tuple[str, int] | None:
        """(mode, opacity) if a window mode is set (opacity defaults to 35)."""
        if self.window_mode is None:
            return None
        return self.window_mode, self.window_opacity or DEFAULT_OPACITY

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


KEYS = tuple(f.name for f in fields(UserSettings))


def check_value(key: str, value: Any, packages: Sequence[str] | None = None) -> bool:
    """True if `value` is allowed for `key` (None, meaning "not set", always is).

    `packages`, if given, is the list of package names that exist.
    """
    if value is None:
        return key in APPLIES
    if key == "model_preset":
        return isinstance(value, str) and value in MODEL_PRESETS
    if key == "strictness":
        return isinstance(value, str) and value in STRICTNESS
    if key in ("debug", "session_log"):
        return isinstance(value, bool)
    if key == "package":
        if not isinstance(value, str) or not PACKAGE_RE.match(value):
            return False
        return packages is None or value in packages
    if key == "window_mode":
        return isinstance(value, str) and value in WINDOW_MODES
    if key == "window_opacity":
        return (isinstance(value, int) and not isinstance(value, bool)
                and MIN_OPACITY <= value <= MAX_OPACITY)
    return False


# ---------- old name (dg-link-helper) ----------
# The project was renamed to live-answer-assist. Env vars ``LIVE_ANSWER_ASSIST_*`` are read first,
# the old ``DG_LINK_HELPER_*`` name when the new one isn't set (cli.py prints a deprecation note).
# At startup cli.py moves the old user folder to the new name (``migrate_app_dir``); if that fails
# the old folder stays and is used in place. The Keychain service and the web page's localStorage
# keys migrate in keychain.py and display/web/static/app.js.

NEW_ENV_PREFIX, OLD_ENV_PREFIX = "LIVE_ANSWER_ASSIST_", "DG_LINK_HELPER_"
LEGACY_APP_DIR = Path("~/Library/Application Support/dg-link-helper")


def legacy_env_name(name: str) -> str:
    """The old name of a ``LIVE_ANSWER_ASSIST_*`` env var ("" for any other name)."""
    return OLD_ENV_PREFIX + name[len(NEW_ENV_PREFIX):] if name.startswith(NEW_ENV_PREFIX) else ""


def env_value(environ: Mapping[str, str], name: str) -> str:
    """The stripped value of env var `name`, else of its old ``DG_LINK_HELPER_*`` name, else ""."""
    value = environ.get(name, "").strip()
    old = legacy_env_name(name)
    if not value and old:
        value = environ.get(old, "").strip()
    return value


def legacy_env_notes(environ: Mapping[str, str]) -> list[str]:
    """One deprecation note per old ``DG_LINK_HELPER_*`` var that is set (names only)."""
    notes = []
    for old in sorted(name for name in environ if name.startswith(OLD_ENV_PREFIX)):
        if not environ.get(old, "").strip():
            continue
        new = NEW_ENV_PREFIX + old[len(OLD_ENV_PREFIX):]
        used = "" if environ.get(new, "").strip() else " (still used for now)"
        notes.append(f"{old} is deprecated{used}; rename it to {new}")
    return notes


MIGRATE_TEMP_PREFIX = ".live-answer-assist-migrate-"
# Files macOS (Finder) drops into folders; they don't make a folder "hold data".
MAC_METADATA = frozenset({".DS_Store", ".localized"})


def _is_metadata(entry: Path) -> bool:
    return (entry.name in MAC_METADATA or entry.name.startswith("._")) and not entry.is_dir()


def _has_data(folder: Path) -> bool:
    """Whether `folder` exists and holds more than macOS metadata files (an empty folder, or one
    with only .DS_Store / ._* files, counts as absent)."""
    if not folder.exists():
        return False
    if not folder.is_dir():
        return True
    try:
        return any(not _is_metadata(entry) for entry in folder.iterdir())
    except OSError:
        return True


def _clear_metadata(folder: Path) -> None:
    """Remove macOS metadata files from a folder without data, so a rename can replace it."""
    if not folder.is_dir():
        return
    for entry in folder.iterdir():
        if _is_metadata(entry):
            with contextlib.suppress(OSError):
                entry.unlink()


def _report(status: Callable[[str], None], line: str) -> None:
    """Call `status`, ignoring any failure (e.g. a closed stderr): migration never raises."""
    with contextlib.suppress(Exception):
        status(line)


def migrate_app_dir(
    status: Callable[[str], None],
    *,
    new_dir: Path | None = None,
    old_dir: Path | None = None,
) -> Path:
    """Move the old user folder to the new name if the new one is absent or empty; never raises.

    "Empty" ignores macOS metadata files (.DS_Store, ._*). Tries an atomic rename. If that
    fails, copies the old folder into a fresh temp folder next to the target and renames that
    into place, leaving the old folder untouched; a failed copy only ever removes its own temp
    folder (never the target, which another launch may have just migrated). If the copy fails,
    the old folder keeps being used. Reports what happened through `status` (one line; a failing
    `status` is ignored). Returns the folder to use.
    """
    new = Path(new_dir or APP_DIR).expanduser()
    old = Path(old_dir or LEGACY_APP_DIR).expanduser()
    try:
        if _has_data(new) or not old.is_dir():
            return new
        new.parent.mkdir(parents=True, exist_ok=True)
        _clear_metadata(new)
        try:
            old.rename(new)  # also replaces an empty new folder
            _report(status, f"moved your settings folder from {old} to {new}")
            return new
        except OSError:
            pass
        if _has_data(new):  # another launch migrated it meanwhile
            return new
        return _copy_app_dir(old, new, status)
    except OSError:
        _report(status, f"could not move your settings folder; still using {old}")
        return old


def _copy_app_dir(old: Path, new: Path, status: Callable[[str], None]) -> Path:
    """Copy `old` to `new` through a private temp folder (see migrate_app_dir)."""
    temp: Path | None = None
    try:
        temp = Path(tempfile.mkdtemp(prefix=MIGRATE_TEMP_PREFIX, dir=new.parent))
        shutil.copytree(old, temp, symlinks=True, dirs_exist_ok=True)
        _clear_metadata(new)
        os.rename(temp, new)  # fails if `new` now holds data: that copy wins
    except (OSError, shutil.Error):
        if temp is not None:
            shutil.rmtree(temp, ignore_errors=True)
        if _has_data(new):
            return new
        _report(status, f"could not move your settings folder; still using {old}")
        return old
    _report(status, f"copied your settings folder from {old} to {new} (the old folder was left "
            "in place)")
    return new


def default_path(environ: Mapping[str, str], app_dir: Path | None = None) -> Path:
    """$LIVE_ANSWER_ASSIST_SETTINGS (or its old name) if set, else settings.json in `app_dir`
    (default: the user-level folder), ~ expanded."""
    override = env_value(environ, ENV_PATH)
    if override:
        return Path(override).expanduser()
    return (Path(app_dir) / SETTINGS_FILE if app_dir is not None else DEFAULT_PATH).expanduser()


def parse(data: Any, warn: Callable[[str], None]) -> UserSettings:
    """UserSettings from decoded JSON; invalid parts are dropped with a warning."""
    if not isinstance(data, dict):
        warn("settings file is not a JSON object; using defaults")
        return UserSettings()
    if data.get("v") != SCHEMA_VERSION:
        warn(f"settings file has an unsupported version (expected v={SCHEMA_VERSION}); "
             "using defaults")
        return UserSettings()
    values: dict[str, Any] = {}
    for key in KEYS:
        value = data.get(key)
        if value is None:
            continue
        if check_value(key, value):
            values[key] = value
        else:
            warn(f"settings file: invalid value for {key}; using the default")
    return UserSettings(**values)


class SettingsStore:
    """Reads and atomically writes the settings file (see module docstring)."""

    def __init__(
        self,
        path: Path | None = None,
        *,
        environ: Mapping[str, str] | None = None,
        warn: Callable[[str], None] | None = None,
    ) -> None:
        self.path = Path(path) if path is not None else default_path(environ or {})
        self._warn = warn or log.warning

    def load(self) -> UserSettings:
        """The saved settings; never raises (a missing file is simply "nothing set")."""
        try:
            with self.path.open("rb") as handle:
                raw = handle.read(MAX_BYTES + 1)
        except FileNotFoundError:
            return UserSettings()
        except OSError as exc:
            self._warn(f"can't read settings file ({type(exc).__name__}); using defaults")
            return UserSettings()
        if len(raw) > MAX_BYTES:
            self._warn("settings file is too large; using defaults")
            return UserSettings()
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            self._warn("settings file is not valid JSON; using defaults")
            return UserSettings()
        return parse(data, self._warn)

    def save(self, settings: UserSettings) -> None:
        """Write atomically (temp file in the same folder, then rename); raises OSError."""
        folder = self.path.parent
        folder.mkdir(mode=DIR_MODE, parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(folder, DIR_MODE)
        data = {"v": SCHEMA_VERSION}
        data.update({k: v for k, v in settings.to_dict().items() if v is not None})
        body = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8")
        fd, tmp = tempfile.mkstemp(dir=folder, prefix=f".{self.path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as handle:
                os.fchmod(handle.fileno(), FILE_MODE)
                handle.write(body)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise

    def update(
        self, changes: Any, packages: Sequence[str] | None = None
    ) -> tuple[UserSettings, dict[str, Any]]:
        """Validate `changes` (a dict of setting -> value, None = unset), merge, save.

        All or nothing: any unknown key or invalid value raises InvalidSettingError and nothing
        is written. Returns (new settings, the changes that actually differ).
        """
        if not isinstance(changes, dict) or not changes:
            raise InvalidSettingError("settings update must be a non-empty object")
        unknown = sorted(str(k)[:40] for k in changes if k not in APPLIES)
        if unknown:
            raise InvalidSettingError(f"unknown setting(s): {', '.join(unknown)}")
        bad = sorted(k for k, v in changes.items() if not check_value(k, v, packages))
        if bad:
            raise InvalidSettingError(f"invalid value for {', '.join(bad)}")
        current = self.load()
        changed = {k: v for k, v in changes.items() if getattr(current, k) != v}
        new = replace(current, **changes)
        if changed:
            self.save(new)
        return new, changed


@dataclass(frozen=True)
class PackageInfo:
    """What the Home view shows for a package (plain data built by cli.py)."""

    name: str
    description: str = ""
    audience: str = ""
    teams: tuple[str, ...] = ()
    default_team: str = ""


class SettingsService:
    """The settings contract the web display uses (injected by cli.py).

    `snapshot()` is the page's view (JSON-able dict); `update(values)` validates in Python
    against the allowed enums/ranges and the existing packages, saves, and returns the
    applies-now values that changed (the full window look when either look key changed).
    `current` is what this call is running with; `overridden` maps a setting to the flag or
    env var name that wins over the file (names only, never values); `defaults` maps
    model_preset / strictness to the option that applies when nothing is saved (None if the
    package's own value matches no option). cli.py updates these at every Start.
    """

    def __init__(
        self,
        store: SettingsStore,
        *,
        packages: Sequence[PackageInfo] = (),
        current: Mapping[str, Any] | None = None,
        overridden: Mapping[str, str] | None = None,
        defaults: Mapping[str, str | None] | None = None,
    ) -> None:
        self.store = store
        self.packages = tuple(packages)
        self.current = dict(current or {})
        self.overridden = dict(overridden or {})
        self.defaults = dict(defaults or {})

    def snapshot(self) -> dict[str, Any]:
        settings = self.store.load()
        return {
            "values": settings.to_dict(),
            "applies": dict(APPLIES),
            "options": {
                "model_preset": [{"value": k, "label": p.label, "writer_model": p.writer_model,
                                  "critic_model": p.critic_model}
                                 for k, p in MODEL_PRESETS.items()],
                "strictness": [{"value": k, "label": label, "min_score": score}
                               for k, (label, score) in STRICTNESS.items()],
                "window_mode": list(WINDOW_MODES),
                "window_opacity": {"min": MIN_OPACITY, "max": MAX_OPACITY,
                                   "default": DEFAULT_OPACITY},
            },
            "packages": [asdict(p) | {"teams": list(p.teams)} for p in self.packages],
            "current": dict(self.current),
            "overridden": dict(self.overridden),
            "defaults": dict(self.defaults),
            "path": str(self.store.path),
        }

    def update(self, values: Any) -> dict[str, Any]:
        names = [p.name for p in self.packages] if self.packages else None
        new, changed = self.store.update(values, packages=names)
        now = {k: v for k, v in changed.items() if APPLIES[k] == APPLIES_NOW}
        if now and new.window_look is not None:
            mode, opacity = new.window_look
            now = {"window_mode": mode, "window_opacity": opacity}
        return now
