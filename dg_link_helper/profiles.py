"""Role profiles: `profiles/<name>/profile.toml` picks the audience prompt, sources and settings.

Only cli.py uses this module. The engine never sees a profile; cli.py resolves it into plain
constructor arguments (precedence: CLI flag > env var > profile setting > built-in default).
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dg_link_helper.engine.answer import CACHE_TTLS
from dg_link_helper.engine.stt import normalize_keyterms

PROFILE_FILE = "profile.toml"
DEFAULT_PROFILE = "appeng"
# Thinking is disabled for writer/critic, which the API allows only at effort "high" or below.
EFFORT_LEVELS = ("low", "medium", "high")
TOP_LEVEL_KEYS = frozenset(
    {"description", "audience_prompt", "sources", "notes_dir", "settings"}
)
REQUIRED_KEYS = ("description", "audience_prompt", "sources")
STRING_SETTINGS = frozenset({"writer_model", "critic_model"})
CHOICE_SETTINGS = {
    "writer_effort": EFFORT_LEVELS,
    "critic_effort": EFFORT_LEVELS,
    "cache_ttl": CACHE_TTLS,
}
NUMBER_SETTINGS = frozenset({"fetch_deadline"})
# Lists of strings (Deepgram keyterm prompting); validated by the STT adapter's own rules.
LIST_SETTINGS = frozenset({"keyterms"})
SETTING_KEYS = STRING_SETTINGS | set(CHOICE_SETTINGS) | NUMBER_SETTINGS | LIST_SETTINGS


class ProfileError(ValueError):
    """A profile is unknown, unreadable or invalid."""


@dataclass(frozen=True)
class Profile:
    """A loaded profile; paths are resolved against the profile directory."""

    name: str
    description: str
    audience_prompt: Path
    sources: Path
    settings: dict[str, Any] = field(default_factory=dict)
    # Optional internal notes folder (knowledge only, never linked); None = feature off.
    notes_dir: Path | None = None


def default_profiles_dir() -> Path:
    """The repo's profiles/ next to the package, falling back to ./profiles."""
    repo_profiles = Path(__file__).resolve().parent.parent / "profiles"
    return repo_profiles if repo_profiles.is_dir() else Path("profiles")


def available_profiles(profiles_dir: Path) -> list[str]:
    """Names of subdirectories that contain a profile.toml, sorted."""
    if not profiles_dir.is_dir():
        return []
    return sorted(p.name for p in profiles_dir.iterdir() if (p / PROFILE_FILE).is_file())


def _unknown(keys: set[str], allowed: set[str] | frozenset[str], where: str) -> None:
    extra = sorted(keys - set(allowed))
    if extra:
        raise ProfileError(
            f"unknown key(s) in {where}: {', '.join(extra)}; "
            f"allowed: {', '.join(sorted(allowed))}"
        )


def _check_setting(key: str, value: Any, where: str) -> Any:
    if key in STRING_SETTINGS:
        if not isinstance(value, str) or not value.strip():
            raise ProfileError(f"{where}: settings.{key} must be a non-empty string")
        return value.strip()
    if key in CHOICE_SETTINGS:
        choices = CHOICE_SETTINGS[key]
        if value not in choices:
            raise ProfileError(f"{where}: settings.{key} must be one of {', '.join(choices)}")
        return value
    if key in LIST_SETTINGS:
        if not isinstance(value, list):
            raise ProfileError(f"{where}: settings.{key} must be a list of strings")
        try:
            return tuple(normalize_keyterms(value))
        except ValueError as exc:
            raise ProfileError(f"{where}: settings.{key}: {exc}") from None
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if not is_number or not value > 0 or math.isinf(value):
        raise ProfileError(f"{where}: settings.{key} must be a positive number of seconds")
    return float(value)


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except OSError as exc:
        raise ProfileError(f"cannot read {path}: {exc.strerror}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ProfileError(f"invalid TOML in {path}: {exc}") from exc


def _existing_file(profile_dir: Path, key: str, value: str, where: str) -> Path:
    path = (profile_dir / value.strip()).resolve()
    if not path.is_file():
        raise ProfileError(f"{where}: {key} file not found: {path}")
    return path


def _notes_dir(profile_dir: Path, value: Any, where: str) -> Path | None:
    """Resolve the optional notes_dir; existence is checked when the CLI starts."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ProfileError(f"{where}: notes_dir must be a non-empty string")
    return (profile_dir / value.strip()).resolve()


def parse_profile(name: str, profile_dir: Path, data: dict[str, Any]) -> Profile:
    """Validate a profile.toml mapping; raise ProfileError on unknown keys, bad values or a
    missing audience_prompt / sources file."""
    where = str(profile_dir / PROFILE_FILE)
    _unknown(set(data), TOP_LEVEL_KEYS, where)
    for key in REQUIRED_KEYS:
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ProfileError(f"{where}: {key} must be a non-empty string")
    settings = data.get("settings", {})
    if not isinstance(settings, dict):
        raise ProfileError(f"{where}: settings must be a table")
    _unknown(set(settings), SETTING_KEYS, f"{where} [settings]")
    checked = {k: _check_setting(k, v, where) for k, v in settings.items()}
    return Profile(
        name=name,
        description=data["description"].strip(),
        audience_prompt=_existing_file(profile_dir, "audience_prompt", data["audience_prompt"],
                                       where),
        sources=_existing_file(profile_dir, "sources", data["sources"], where),
        settings=checked,
        notes_dir=_notes_dir(profile_dir, data.get("notes_dir"), where),
    )


def load_profile(name: str, profiles_dir: Path) -> Profile:
    """Load `profiles_dir/<name>/profile.toml`; unknown names list the available profiles."""
    names = available_profiles(profiles_dir)
    if name not in names:
        listed = ", ".join(names) or "none"
        raise ProfileError(f"unknown profile {name!r}; available: {listed}")
    profile_dir = profiles_dir / name
    return parse_profile(name, profile_dir, _read_toml(profile_dir / PROFILE_FILE))
