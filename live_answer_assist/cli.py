"""Command-line entry point. The only module that wires capture, engine and display.

It is also the only place that reads environment variables: API keys and optional model names
are read here and passed to the engine as constructor arguments.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import copy
import hashlib
import importlib.util
import json
import logging
import os
import subprocess
import sys
import time
import traceback
import warnings
import webbrowser
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable, Protocol

# The Deepgram SDK imports websockets.legacy, which warns on import. Silence only that warning.
warnings.filterwarnings(
    "ignore", message=r"websockets\.legacy is deprecated", category=DeprecationWarning
)

from live_answer_assist.call_control import FAILED, STOPPED, CallController  # noqa: E402
from live_answer_assist.capture.live import LiveCapture, list_input_devices  # noqa: E402
from live_answer_assist.capture.replay import ReplayCapture  # noqa: E402
from live_answer_assist.display.terminal import TerminalDisplay  # noqa: E402
from live_answer_assist.display.web.server import EventServer, WebDisplay  # noqa: E402
from live_answer_assist.display.web.window import FloatingWindow, import_webview  # noqa: E402
from live_answer_assist.engine.answer import (  # noqa: E402
    AUDIENCES,
    CACHE_TTLS,
    DEFAULT_AUDIENCE,
    DEFAULT_CACHE_TTL,
    DEFAULT_EFFORT,
    DEFAULT_MIN_SCORE,
    DEFAULT_MODEL,
    CardPipeline,
    Prompts,
    Retriever,
    check_min_score,
    load_prompts,
)
from live_answer_assist.engine.brief import (  # noqa: E402
    BRIEF_MAX_LINES,
    BriefEdits,
    clean_brief_counted,
)
from live_answer_assist.engine.core import (  # noqa: E402
    DEFAULT_HOLD_S,
    DEFAULT_MERGE_GAP_S,
    CallContext,
    Core,
)
from live_answer_assist.engine.docs_index import (  # noqa: E402
    DEFAULT_FETCH_DEADLINE_S,
    DOCS_CACHE_VERSION,
    DOC_CACHED,
    DOC_FETCH_TIMEOUT,
    DOC_FETCHED,
    DOC_LINK_ONLY,
    DOC_STALE,
    Chunk,
    DocsCache,
    DocsIndex,
    LoadedDocs,
    estimate_tokens,
    load_docs_index,
    run_in_daemon_thread,
)
from live_answer_assist.engine.docs_refresh import (  # noqa: E402
    REFRESH_DEADLINE_S,
    REFRESH_FAILED,
    STALE_AFTER_S,
    RefreshOutcome,
    check_error,
    refresh_docs,
)
from live_answer_assist.engine.extra_sources import (  # noqa: E402
    LoadedExtras,
    extras_status,
    is_extra_chunk,
    load_extra_sources,
)
from live_answer_assist.engine.faq import FaqHintRetriever, faq_chunks, faq_hints  # noqa: E402
from live_answer_assist.engine.guards import check_card  # noqa: E402
from live_answer_assist.engine.knowledge import is_docs_url  # noqa: E402
from live_answer_assist.engine.llm import AnthropicLlm, LlmClient  # noqa: E402
from live_answer_assist.engine.notes import (  # noqa: E402
    DEFAULT_MAX_FILES as NOTES_MAX_FILES,
    LoadedNotes,
    NoteCappedRetriever,
    is_internal_chunk,
    load_notes,
    with_notes,
)
from live_answer_assist.engine.search import CallSearch  # noqa: E402
from live_answer_assist.engine.semantic import (  # noqa: E402
    EmbeddingStore,
    FastEmbedder,
    SemanticSearch,
)
from live_answer_assist.engine.sources import (  # noqa: E402
    Allowlist,
    Source,
    SourcesError,
    load_sources,
    load_unsafe_urls,
)
from live_answer_assist.engine.flux import (  # noqa: E402
    DEFAULT_EAGER_EOT_THRESHOLD,
    FLUX_MODEL,
    FLUX_MODEL_PREFIX,
    FluxStt,
)
from live_answer_assist.engine.stt import DEFAULT_MODEL as DEFAULT_STT_MODEL  # noqa: E402
from live_answer_assist.engine.stt import DEFAULT_STT, STT_ENGINES, DeepgramStt  # noqa: E402
from live_answer_assist.engine.toc import build_toc, toc_page_count  # noqa: E402
from live_answer_assist.events import CardEvent, DebugEvent, TranscriptEvent  # noqa: E402
from live_answer_assist.knowledge_overlay import ENV_DIR as KNOWLEDGE_ENV  # noqa: E402
from live_answer_assist.knowledge_overlay import (  # noqa: E402
    UPLOAD_KEY_PREFIX,
    KnowledgeService,
    OverlayError,
    UrlOverlay,
    knowledge_root,
    merge_sources,
    quartz_pdf_extractor,
    uploads_path,
    urls_path,
)
from live_answer_assist.notion_faq import TOKEN_NAME as NOTION_TOKEN_NAME  # noqa: E402
from live_answer_assist.notion_faq import FaqSyncService, SyncTarget  # noqa: E402
from live_answer_assist.packages import (  # noqa: E402
    DEFAULT_PACKAGE,
    LoadedFaq,
    Package,
    PackageError,
    available_packages,
    default_packages_dir,
    faq_status,
    faq_sync_source,
    load_package,
    read_faq,
    resolve_package,
)
from live_answer_assist.profiles import (  # noqa: E402
    EFFORT_LEVELS,
    Profile,
    ProfileError,
    available_profiles,
    default_profiles_dir,
    load_profile,
)
from live_answer_assist.redirect_log import LogContext, RedirectLog, docs_cache_date  # noqa: E402
from live_answer_assist.session_log import SessionLog  # noqa: E402
from live_answer_assist.session_view import SessionsService  # noqa: E402
from live_answer_assist.settings_store import (  # noqa: E402
    MODEL_PRESETS,
    STRICTNESS,
    PackageInfo,
    SettingsService,
    SettingsStore,
    UserSettings,
    env_value,
    legacy_env_notes,
    migrate_app_dir,
)
from live_answer_assist.settings_store import ENV_PATH as SETTINGS_ENV  # noqa: E402
from live_answer_assist.settings_store import default_path as settings_path  # noqa: E402
from live_answer_assist.answer_store import FileAnswerCache, store_path  # noqa: E402
from live_answer_assist.keychain import (  # noqa: E402
    KEY_LABELS,
    KeyStore,
    KeysService,
    NoKeychain,
    SecurityKeychain,
    read_key,
)

PROG = "live-answer-assist"
UI_CHOICES = ("terminal", "window", "browser")
UI_INSTALL_HINT = "--ui window needs pywebview: .venv/bin/pip install -e '.[ui]'"
KEY_VARS = ("DEEPGRAM_API_KEY", "ANTHROPIC_API_KEY")
# The floating window's see-through choice, kept across runs (each run is a new page origin).
WINDOW_PREFS = Path(".cache") / "window.json"
# Redirect log (questions with no approved answer), one JSONL file per local day.
REDIRECTS_DIR = Path(".cache") / "redirects"
# Session log (--session-log, opt-in): one JSONL file per run with the whole call.
SESSIONS_DIR = Path(".cache") / "sessions"
DEFAULT_SESSION_LOG = False
# Semantic search: embedding model files (downloaded once) and per-package chunk vectors.
MODELS_DIR = Path(".cache") / "models"
EMBEDDINGS_DIR = Path(".cache") / "embeddings"
# Hybrid BM25 + embedding search by default? (--semantic/--no-semantic and the profile setting
# `semantic` win.) On since T40: the T39 scorecard improved held-out + outside. Without the
# `semantic` extra installed it is one status line and keyword search, never an error.
DEFAULT_SEMANTIC = True
SEMANTIC_INSTALL_HINT = "pip install -e '.[semantic]'"
# engine.semantic's error text when the fastembed import fails at model load.
FASTEMBED_MISSING_ERROR = "fastembed is not installed"
# Quote-backed answers (T50): a fact card needs a QUOTE copied from the retrieved docs, checked
# in code. --quote-check/--no-quote-check and the profile setting `quote_check` win. Experimental
# and off: the T50 scorecard gate failed (fewer correct answers on held-out + outside).
DEFAULT_QUOTE_CHECK = False
# Answer cache (T51): approved answer cards reused for the same self-contained question with
# the same inputs, kept per package in ANSWERS_DIR (7 days). --answer-cache/--no-answer-cache
# and the profile setting `answer_cache` win. On since the T51 scorecard gate passed (more
# correct and consistent cards, lower p50).
DEFAULT_ANSWER_CACHE = True
ANSWERS_DIR = Path(".cache") / "answers"
# ONNX threads for the embedding model: half the cores, so a first-run build (minutes of
# embedding during a call) leaves CPU for audio, STT and the UI.
EMBED_THREADS = max(1, (os.cpu_count() or 2) // 2)
EXIT_OK, EXIT_ERROR, EXIT_USAGE = 0, 1, 2
# Docs fetch progress: first line after this many seconds, then at most this often.
PROGRESS_FIRST_S = 2.0
PROGRESS_EVERY_S = 5.0
# Pre-call brief (--brief FILE / --brief-text): a few short lines, context only (T43b).
BRIEF_MAX_BYTES = 2048
# Window / browser page: at every Start, check the docs for changed pages in the background
# unless the last full check is younger than this (rapid restarts don't refetch every page).
START_CHECK_AFTER_S = 3600.0
# Every launch checks the docs for changed pages in the background, whatever the cache age
# (window / browser page: `UiCalls.check_docs_at_launch`; terminal UI with --live: the one
# call's check; terminal --replay keeps STALE_AFTER_S).
LAUNCH_CHECK_AFTER_S = 0.0

log = logging.getLogger("live_answer_assist.cli")


class Display(Protocol):
    """What `run` needs from a display (TerminalDisplay or WebDisplay)."""

    def show(self, event: CardEvent | DebugEvent) -> None: ...

    def status(self, msg: str, state: str = "info") -> None: ...


class SettingError(ValueError):
    """A flag or env var value is invalid (exit 2 with a one-line message naming the source)."""


class BriefError(ValueError):
    """The pre-call brief can't be used (exit 2 with a one-line message; never its content)."""


class MissingKeysError(RuntimeError):
    """Raised when a required API key is in neither the environment nor the Keychain."""

    def __init__(self, names: list[str]) -> None:
        self.names = names
        super().__init__(
            f"missing required API key(s): {', '.join(names)}. Export the environment "
            "variable(s), or add the key(s) in Settings → Keys (gear in --ui window/browser; "
            "used from the next Start) (see README, API keys)."
        )


def default_prompts_dir() -> Path:
    """The repo's prompts/ next to the package, falling back to ./prompts."""
    repo_prompts = Path(__file__).resolve().parent.parent / "prompts"
    return repo_prompts if repo_prompts.is_dir() else Path("prompts")


def positive_seconds(value: str) -> float:
    """A number of seconds > 0 (argparse type)."""
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {value!r}") from None
    if not seconds > 0 or seconds == float("inf"):
        raise argparse.ArgumentTypeError(f"must be a positive number of seconds: {value!r}")
    return seconds


def device_spec(value: str) -> int | str:
    """Device index (digit string -> int) or a name substring."""
    stripped = value.strip()
    return int(stripped) if stripped.isdigit() else stripped


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser (flags are documented in README.md, Usage)."""
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Private in-call copilot: shows answer/link cards to the Deepgram rep.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", metavar="FILE", type=Path,
                      help="stream a 16-bit PCM WAV at real-time speed (ch0 = rep, ch1 = customer)")
    mode.add_argument("--live", action="store_true",
                      help="capture mic (rep) + system audio (customer)")
    mode.add_argument("--list-devices", action="store_true",
                      help="list audio input devices and exit")
    mode.add_argument("--list-profiles", action="store_true",
                      help="list available profiles and exit")
    mode.add_argument("--list-packages", action="store_true",
                      help="list available knowledge packages and exit")
    parser.add_argument("--package", metavar="NAME", default=None,
                        help="knowledge package from packages/<NAME>/ (profile settings plus "
                             f"internal FAQ on top of the docs; default: {DEFAULT_PACKAGE})")
    parser.add_argument("--profile", metavar="NAME", default=None,
                        help="alias of --package; a profile with no package runs docs only")
    parser.add_argument("--sources", metavar="PATH", type=Path, default=None,
                        help="approved sources CSV (default: the profile's sources)")
    parser.add_argument("--notes-dir", metavar="PATH", type=Path, default=None,
                        help="internal notes folder (e.g. a Notion Markdown export) used as "
                             "knowledge for answers, never linked (default: the profile's "
                             "notes_dir, else off)")
    brief = parser.add_mutually_exclusive_group()
    brief.add_argument("--brief", metavar="FILE", type=Path, default=None,
                       help="rep's pre-call notes, UTF-8 text, a few short lines (max "
                            f"{BRIEF_MAX_LINES} lines, {BRIEF_MAX_BYTES} bytes): context for "
                            "answers only, never a source of facts, never logged")
    brief.add_argument("--brief-text", metavar="TEXT", default=None,
                       help="the same notes given inline instead of a file")
    parser.add_argument("--audience", choices=AUDIENCES, default=None,
                        help="reader of the card; uses prompts/audience_<NAME>.md instead of "
                             "the profile's audience prompt (default: from the profile)")
    parser.add_argument("--mic-device", metavar="NAME|IDX", type=device_spec, default=None,
                        help="rep microphone (default: system default input)")
    parser.add_argument("--system-device", metavar="NAME|IDX", type=device_spec, default=None,
                        help='customer/system audio (default: first "BlackHole" device)')
    parser.add_argument("--mic-as-customer", action="store_true",
                        help="solo test mode (--live only): the mic is the customer channel, "
                             "the rep channel is silent, no system audio needed")
    parser.add_argument("--cache-dir", metavar="PATH", type=Path,
                        default=Path(".cache") / "sources",
                        help="docs page cache (default: ./.cache/sources)")
    parser.add_argument("--refresh-sources", action="store_true",
                        help="refetch every docs page instead of using the cache")
    parser.add_argument("--no-auto-refresh", dest="auto_refresh", action="store_false",
                        default=None,
                        help="don't check the docs for changed pages in the background at "
                             "launch and Start "
                             "(default: profile setting auto_refresh, else on)")
    parser.add_argument("--fetch-deadline", metavar="SECONDS", type=positive_seconds,
                        default=None,
                        help="stop fetching docs pages after this long at startup; pages not "
                             "loaded use their short description "
                             f"(default: profile setting, else {DEFAULT_FETCH_DEADLINE_S:g})")
    parser.add_argument("--prompts-dir", metavar="PATH", type=Path, default=None,
                        help="prompt files (default: the repo's prompts/)")
    parser.add_argument("--stt", choices=STT_ENGINES, default=None,
                        help="speech-to-text: nova (streaming with endpointing) or flux "
                             "(opt-in: Deepgram Flux turn detection, one connection per "
                             f"speaker); default: profile setting stt, else {DEFAULT_STT}")
    parser.add_argument("--model", metavar="NAME", default=None,
                        help=f"Deepgram model (default: {DEFAULT_STT_MODEL}, or {FLUX_MODEL} "
                             "with --stt flux)")
    parser.add_argument("--no-warmup", action="store_true",
                        help="skip the startup writer + critic call that fills the prompt cache")
    parser.add_argument("--cache-ttl", choices=CACHE_TTLS, default=None,
                        help="prompt cache lifetime; 1h costs more per cache write but survives "
                             "long gaps between questions "
                             f"(default: profile setting, else {DEFAULT_CACHE_TTL})")
    parser.add_argument("--ui", choices=UI_CHOICES, default="terminal",
                        help="where cards appear: terminal (default), window (floating card "
                             "window, needs the ui extra) or browser (the same page in your "
                             "default browser)")
    parser.add_argument("--autostart", action="store_true",
                        help="--ui window/browser: skip the start screen and start the call "
                             "right away; the app exits when that call ends on its own (replay "
                             "finished, capture ended or an error); for scripted runs")
    parser.add_argument("--debug", action=argparse.BooleanOptionalAction, default=None,
                        help="testing only: also show each draft card (not approved) with its "
                             "critic score, threshold and outcome; --no-debug turns off a "
                             "debug panel saved in Settings (default: settings file, else off)")
    parser.add_argument("--session-log", action=argparse.BooleanOptionalAction, default=None,
                        help="write this call to ./.cache/sessions/<UTC time>.jsonl (transcript, "
                             "cards, drafts and critic results; local only, kept 30 days; "
                             "review with scripts/session_report.py); default: profile setting "
                             f"session_log, else {'on' if DEFAULT_SESSION_LOG else 'off'}")
    parser.add_argument("--no-redirect-log", dest="redirect_log", action="store_false",
                        help="don't log unanswered questions to ./.cache/redirects/ (local, "
                             "kept 30 days; see README, Reviewing redirects)")
    parser.add_argument("--semantic", action=argparse.BooleanOptionalAction, default=None,
                        help="hybrid docs search: keywords + a local embedding model (needs "
                             f"the semantic extra: {SEMANTIC_INSTALL_HINT}); default: profile "
                             f"setting semantic, else {'on' if DEFAULT_SEMANTIC else 'off'} "
                             "(keyword search only if the extra isn't installed)")
    parser.add_argument("--speculative", action=argparse.BooleanOptionalAction, default=None,
                        help="experimental, needs --stt flux: start the card on Flux's early "
                             "end-of-turn signal (shown only once the turn is committed; "
                             "extra LLM calls when the customer keeps talking); default: "
                             "profile setting speculative, else off")
    parser.add_argument("--quote-check", action=argparse.BooleanOptionalAction, default=None,
                        help="answer cards must quote the retrieved docs text that supports "
                             "them (checked in code; no quote found -> redirect card); "
                             "default: profile setting quote_check, else "
                             f"{'on' if DEFAULT_QUOTE_CHECK else 'off'}")
    parser.add_argument("--answer-cache", action=argparse.BooleanOptionalAction, default=None,
                        help="reuse an approved answer card when the same self-contained "
                             "question comes in with the same docs, FAQ, prompts and models "
                             f"(kept per package in ./{ANSWERS_DIR}/, 7 days); default: profile "
                             "setting answer_cache, else "
                             f"{'on' if DEFAULT_ANSWER_CACHE else 'off'}")
    parser.add_argument("--min-score", metavar="N", default=None,
                        help="critic score a card needs, 1-10 (default: env MIN_CRITIC_SCORE, "
                             f"else profile setting, else {DEFAULT_MIN_SCORE})")
    parser.add_argument("-v", "--verbose", action="count", default=0,
                        help="log per-card timings and pipeline decisions; -vv also logs "
                             "raw writer/critic output")
    return parser


def read_keys(environ: Mapping[str, str], store: KeyStore | None = None) -> dict[str, str]:
    """Return the API keys, each from its env var or else the Keychain `store` (env wins).

    Raise MissingKeysError naming every key found in neither (never a value).
    """
    found = {name: read_key(name, environ, store)[0] for name in KEY_VARS}
    missing = [name for name, value in found.items() if not value]
    if missing:
        raise MissingKeysError(missing)
    return found


def make_keychain() -> KeyStore:
    """The macOS login Keychain via `security`, or a no-op store where it isn't available."""
    keychain = SecurityKeychain()
    return keychain if keychain.available() else NoKeychain()


def _env_model(environ: Mapping[str, str], name: str, fallback: str = DEFAULT_MODEL) -> str:
    return environ.get(name, "").strip() or fallback


def _env_effort(environ: Mapping[str, str], name: str, fallback: str = DEFAULT_EFFORT) -> str:
    value = environ.get(name, "").strip().lower()
    if not value:
        return fallback
    if value not in EFFORT_LEVELS:
        log.warning("%s must be one of %s; using %s", name, ", ".join(EFFORT_LEVELS), fallback)
        return fallback
    return value


def _score(value: Any, source: str, shown: str = "") -> int:
    """Parse a 1-10 integer critic threshold; SettingError naming `source` otherwise."""
    try:
        return check_min_score(int(str(value).strip()))
    except ValueError:
        raise SettingError(f"{source} must be an integer from 1 to 10{shown}") from None


def resolve_min_score(
    flag: str | None,
    environ: Mapping[str, str],
    profile_value: int | None,
    user_value: int | None = None,
) -> int:
    """Critic threshold: --min-score > env MIN_CRITIC_SCORE > settings strictness > profile
    min_score > 8."""
    if flag is not None:
        return _score(flag, "--min-score", f" (got {flag!r})")
    env = environ.get("MIN_CRITIC_SCORE", "").strip()
    if env:
        return _score(env, "MIN_CRITIC_SCORE")  # never echo env values
    if user_value is not None:
        return _score(user_value, "settings strictness")
    if profile_value is not None:
        return _score(profile_value, "profile setting min_score")
    return DEFAULT_MIN_SCORE


def apply_profile(
    args: argparse.Namespace,
    profile: Profile,
    environ: Mapping[str, str],
    user: UserSettings | None = None,
) -> argparse.Namespace:
    """Resolve settings in place: CLI flag > env var > settings file (`user`) > profile setting
    > built-in default."""
    user = user or UserSettings()
    settings = profile.settings
    if args.sources is None:
        args.sources = profile.sources
    if args.notes_dir is None:
        args.notes_dir = profile.notes_dir
    # --audience picks prompts/audience_<NAME>.md; otherwise the profile's audience prompt.
    args.audience_file = None if args.audience is not None else profile.audience_prompt
    if args.cache_ttl is None:
        args.cache_ttl = settings.get("cache_ttl", DEFAULT_CACHE_TTL)
    if args.fetch_deadline is None:
        args.fetch_deadline = settings.get("fetch_deadline", DEFAULT_FETCH_DEADLINE_S)
    if getattr(args, "auto_refresh", None) is None:
        args.auto_refresh = settings.get("auto_refresh", True)
    if getattr(args, "semantic", None) is None:
        args.semantic = settings.get("semantic", DEFAULT_SEMANTIC)
    if getattr(args, "quote_check", None) is None:
        args.quote_check = settings.get("quote_check", DEFAULT_QUOTE_CHECK)
    if getattr(args, "answer_cache", None) is None:
        args.answer_cache = settings.get("answer_cache", DEFAULT_ANSWER_CACHE)
    if getattr(args, "session_log", None) is None:
        args.session_log = (user.session_log if user.session_log is not None
                            else settings.get("session_log", DEFAULT_SESSION_LOG))
    args.keyterms = list(settings.get("keyterms", ()))
    args.routing = profile.routing  # team list for no_answer cards (engine gets it as an arg)
    args.writer_model = _env_model(
        environ, "WRITER_MODEL", user.writer_model or settings.get("writer_model", DEFAULT_MODEL)
    )
    args.critic_model = _env_model(
        environ, "CRITIC_MODEL", user.critic_model or settings.get("critic_model", DEFAULT_MODEL)
    )
    args.writer_effort = _env_effort(
        environ, "WRITER_EFFORT", settings.get("writer_effort", DEFAULT_EFFORT)
    )
    args.critic_effort = _env_effort(
        environ, "CRITIC_EFFORT", settings.get("critic_effort", DEFAULT_EFFORT)
    )
    args.min_score = resolve_min_score(args.min_score, environ, settings.get("min_score"),
                                       user.min_score)
    # --debug / --no-debug win; else the settings file; else off. `debug_source` says which
    # (for the status line): "flag", "settings" or "" (the default).
    flag = getattr(args, "debug", None)
    if flag is not None:
        args.debug, args.debug_source = bool(flag), "flag"
    elif user.debug is not None:
        args.debug, args.debug_source = bool(user.debug), "settings"
    else:
        args.debug, args.debug_source = False, ""
    args.stt, args.model = resolve_stt(
        getattr(args, "stt", None), getattr(args, "model", None), settings.get("stt")
    )
    args.speculative = resolve_speculative(
        getattr(args, "speculative", None), settings.get("speculative"), args.stt
    )
    args.eager_eot_threshold = resolve_eager_eot_threshold(
        settings.get("flux_eager_eot_threshold"), args.stt
    )
    return args


def resolve_eager_eot_threshold(setting: float | None, stt: str) -> float:
    """Flux's EagerEndOfTurn threshold: profile flux_eager_eot_threshold > 0.5 (profile only,
    no flag; validated by the profile loader). Ignored (logged) with another STT engine."""
    if setting is not None and stt != "flux":
        log.warning("profile setting flux_eager_eot_threshold ignored: it needs --stt flux")
    return DEFAULT_EAGER_EOT_THRESHOLD if setting is None else float(setting)


def resolve_speculative(flag: bool | None, setting: bool | None, stt: str) -> bool:
    """--speculative > profile speculative > off. Only Flux has the eager signal it needs:
    `--speculative` with another engine raises SettingError; a profile setting is ignored
    there (logged), so `--stt nova` still works with a Flux profile."""
    if flag is not None:
        if flag and stt != "flux":
            raise SettingError("--speculative needs --stt flux (Nova has no early "
                               "end-of-turn signal)")
        return flag
    if setting and stt != "flux":
        log.warning("profile setting speculative ignored: it needs --stt flux")
        return False
    return bool(setting)


def resolve_stt(stt: str | None, model: str | None, setting: str | None) -> tuple[str, str]:
    """(engine, model): --stt > profile stt > nova; --model > the engine's default model.

    Raises SettingError when the model doesn't fit the engine (Flux needs a flux-* model).
    """
    engine = stt or setting or DEFAULT_STT
    if model is None:
        return engine, FLUX_MODEL if engine == "flux" else DEFAULT_STT_MODEL
    is_flux_model = model.startswith(FLUX_MODEL_PREFIX)
    if engine == "flux" and not is_flux_model:
        raise SettingError(f"--model {model} is not a Flux model; with --stt flux use "
                           f"{FLUX_MODEL} (or leave --model out)")
    if engine != "flux" and is_flux_model:
        raise SettingError(f"--model {model} is a Flux model; it needs --stt flux")
    return engine, model


def package_name(args: argparse.Namespace, user: UserSettings | None = None) -> str:
    """The package to load: --package, else its alias --profile, else the settings file's
    package, else the default.

    Raises SettingError if both flags are given with different names.
    """
    if args.package and args.profile and args.package != args.profile:
        raise SettingError(f"--package {args.package} and --profile {args.profile} disagree; "
                           "use one (--profile is an alias of --package)")
    saved = user.package if user is not None else None
    return args.package or args.profile or saved or DEFAULT_PACKAGE


def resolve_user_package(
    args: argparse.Namespace, user: UserSettings, packages_dir: Path, profiles_dir: Path
) -> Package:
    """`resolve_package` for `package_name(args, user)`. A package from the settings file that
    no longer loads is a warning and the default package, never an error (flags still are)."""
    name = package_name(args, user)
    if args.package or args.profile or not user.package:
        return resolve_package(name, packages_dir, profiles_dir)
    try:
        return resolve_package(name, packages_dir, profiles_dir)
    except (PackageError, ProfileError):
        log.warning("settings package %r is not available; using %s", name, DEFAULT_PACKAGE)
        return resolve_package(DEFAULT_PACKAGE, packages_dir, profiles_dir)


def settings_overrides(args: argparse.Namespace, environ: Mapping[str, str]) -> dict[str, str]:
    """Settings a flag or env var overrides this run: setting -> flag/env NAME (never values).

    Call before `apply_package` (it fills in the unset flags)."""
    found: dict[str, str] = {}
    model_env = [n for n in ("WRITER_MODEL", "CRITIC_MODEL") if environ.get(n, "").strip()]
    if model_env:
        found["model_preset"] = " / ".join(model_env)
    if getattr(args, "min_score", None) is not None:
        found["strictness"] = "--min-score"
    elif environ.get("MIN_CRITIC_SCORE", "").strip():
        found["strictness"] = "MIN_CRITIC_SCORE"
    if getattr(args, "debug", None) is not None:
        found["debug"] = "--debug" if args.debug else "--no-debug"
    if getattr(args, "package", None) or getattr(args, "profile", None):
        found["package"] = "--package" if args.package else "--profile"
    if getattr(args, "session_log", None) is not None:
        found["session_log"] = "--session-log" if args.session_log else "--no-session-log"
    return found


def package_infos(packages_dir: Path, profiles_dir: Path) -> list[PackageInfo]:
    """Every loadable package with its routing teams, for the Home view (invalid ones skipped)."""
    infos: list[PackageInfo] = []
    for name in available_packages(packages_dir):
        try:
            package = load_package(name, packages_dir, profiles_dir)
        except (PackageError, ProfileError):
            continue
        routing = package.profile.routing
        infos.append(PackageInfo(name=name, description=package.description,
                                 audience=package.audience, teams=tuple(routing.names),
                                 default_team=routing.default))
    return infos


def current_settings(args: argparse.Namespace) -> dict[str, Any]:
    """What a call resolved from `args` runs with (the Home view's "This call" lines)."""
    package = getattr(args, "knowledge_package", None)
    return {
        "writer_model": args.writer_model,
        "critic_model": args.critic_model,
        "min_score": args.min_score,
        "debug": bool(args.debug),
        "package": package.name if package is not None else "",
        "session_log": bool(getattr(args, "session_log", False)),
    }


def setting_defaults(profile: Profile) -> dict[str, str | None]:
    """The model preset and strictness that apply when the settings file sets neither: the
    package's own values, else the built-in defaults (None if no option matches them)."""
    settings = profile.settings
    writer = settings.get("writer_model", DEFAULT_MODEL)
    critic = settings.get("critic_model", DEFAULT_MODEL)
    min_score = settings.get("min_score")
    score = DEFAULT_MIN_SCORE if min_score is None else min_score
    preset = next((name for name, p in MODEL_PRESETS.items()
                   if p.writer_model == writer and p.critic_model == critic), None)
    strictness = next((name for name, (_, value) in STRICTNESS.items() if value == score), None)
    return {"model_preset": preset, "strictness": strictness}


def make_settings_service(
    args: argparse.Namespace,
    store: SettingsStore,
    overridden: Mapping[str, str],
    packages: list[PackageInfo],
) -> SettingsService:
    """The Home view's settings contract: the store, packages, and what this call runs with."""
    package = getattr(args, "knowledge_package", None)
    defaults = setting_defaults(package.profile) if package is not None else {}
    return SettingsService(store, packages=packages, current=current_settings(args),
                           overridden=overridden, defaults=defaults)


def apply_package(
    args: argparse.Namespace,
    package: Package,
    environ: Mapping[str, str],
    user: UserSettings | None = None,
) -> argparse.Namespace:
    """`apply_profile` for the package's profile, plus the package's FAQ file (or None)."""
    apply_profile(args, package.profile, environ, user)
    args.knowledge_package = package
    args.faq_path = package.faq_path
    args.extra_sources = package.extra_sources
    return args


def configure_logging(verbose: int) -> None:
    """WARNING by default; -v INFO, -vv DEBUG for live_answer_assist.* (logs go to stderr)."""
    logging.basicConfig(
        level=logging.WARNING,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if verbose:
        level = logging.DEBUG if verbose >= 2 else logging.INFO
        logging.getLogger("live_answer_assist").setLevel(level)


def _redact(text: str, secrets: Mapping[str, str]) -> str:
    """Remove any key value from a message before printing it."""
    for value in secrets.values():
        if value:
            text = text.replace(value, "***")
    return text


def _error(exc: BaseException, secrets: Mapping[str, str], verbose: bool) -> None:
    """Print a one-line error to stderr (plus a traceback with -v)."""
    detail = " ".join(str(exc).split()) or type(exc).__name__
    print(f"{PROG}: error: {_redact(detail, secrets)}", file=sys.stderr)
    if verbose:
        tb = "".join(traceback.format_exception(exc))
        print(_redact(tb, secrets), file=sys.stderr, end="")


def list_devices() -> int:
    """Print input devices (index, name, channels)."""
    devices = list_input_devices()
    if not devices:
        print("no audio input devices found")
    for index, name, channels in devices:
        print(f"{index:>3}  {name}  ({channels} ch)")
    return EXIT_OK


def list_profiles(profiles_dir: Path) -> int:
    """Print each profile name with its description; an invalid profile shows its error."""
    names = available_profiles(profiles_dir)
    if not names:
        print(f"no profiles found in {profiles_dir}")
    for name in names:
        try:
            description = load_profile(name, profiles_dir).description
        except ProfileError as exc:
            description = f"(invalid: {exc})"
        print(f"{name:<12}  {description}")
    return EXIT_OK


def list_packages(packages_dir: Path, profiles_dir: Path) -> int:
    """Print each package with its version, description and FAQ state (no FAQ content)."""
    names = available_packages(packages_dir)
    if not names:
        print(f"no packages found in {packages_dir}")
    for name in names:
        try:
            package = load_package(name, packages_dir, profiles_dir)
        except PackageError as exc:
            print(f"{name:<12}  (invalid: {exc})")
            continue
        faq = "docs only" if package.faq_path is None else (
            "docs + FAQ" if package.faq_path.is_file() else "docs + FAQ (not synced yet)")
        if package.extra_sources:
            faq += f" + {len(package.extra_sources)} extra source(s)"
        print(f"{name:<12}  v{package.version}  {package.description}  [{faq}]")
    return EXIT_OK


def _knowledge_status(docs: LoadedDocs) -> str:
    statuses = list(docs.statuses.values())
    cached = statuses.count(DOC_CACHED) + statuses.count(DOC_STALE)
    fetched = statuses.count(DOC_FETCHED)
    link_only = statuses.count(DOC_LINK_ONLY)
    failed = len(statuses) - cached - fetched - link_only
    return (
        f"knowledge ready in {docs.elapsed_s:.1f}s "
        f"({cached} cached, {fetched} fetched, {failed} failed, {link_only} link-only; "
        f"{len(docs.index)} docs chunks)"
    )


def _notes_status(notes: LoadedNotes) -> str:
    skipped = f", {len(notes.skipped)} skipped (see log)" if notes.skipped else ""
    return (
        f"internal notes: {notes.files} file(s), {len(notes.chunks)} chunks{skipped}; "
        "used for answers, never linked"
    )


def _timeout_status(docs: LoadedDocs, deadline_s: float) -> str | None:
    timed_out = list(docs.statuses.values()).count(DOC_FETCH_TIMEOUT)
    if not timed_out:
        return None
    return (
        f"docs fetch deadline of {deadline_s:g}s reached: {timed_out} page(s) use their short "
        "description (they are fetched again next start)"
    )


def progress_printer(
    status: Callable[[str], None],
    *,
    clock: Callable[[], float] = time.monotonic,
    first_after_s: float = PROGRESS_FIRST_S,
    every_s: float = PROGRESS_EVERY_S,
) -> Callable[[int, int], None]:
    """A `progress(done, total)` callback that prints a status line only on slow startups."""
    started = clock()
    last: list[float | None] = [None]

    def progress(done: int, total: int) -> None:
        now = clock()
        if now - started < first_after_s:
            return
        if last[0] is not None and now - last[0] < every_s and done < total:
            return
        last[0] = now
        status(f"fetching docs pages: {done}/{total}")

    return progress


async def _warm_up(pipeline: CardPipeline, display: Display) -> bool:
    """Fill the prompt cache before listening; a failure only means a slower first card.
    True if the cache is warm."""
    display.status("warming up the prompt cache…")
    try:
        result = await pipeline.warm_up()
    except Exception as exc:  # warm_up never raises, but startup must not depend on it
        log.warning("warm-up failed: %s", type(exc).__name__)
        result = None
    if result is not None and result.ok:
        display.status(f"prompt cache warm in {result.timings.get('total_ms', 0.0) / 1000:.1f}s")
        return True
    display.status("prompt cache warm-up failed; continuing (first card may be slower)")
    return False


def make_redirect_log(
    args: argparse.Namespace, status: Callable[[str], None]
) -> RedirectLog | None:
    """The redirect log for this run (None with --no-redirect-log); prunes old files now.

    Records only the card's question line, reason codes, team, critic numbers and versions
    (the draft SAY only with --debug); a write failure shows one status line and stops logging.
    """
    if not getattr(args, "redirect_log", True):
        return None
    package = getattr(args, "knowledge_package", None)
    context = LogContext(
        package=package.name if package is not None else "",
        package_version=package.version if package is not None else "",
        faq_version=getattr(args, "faq_version", ""),
        docs_cache_date=docs_cache_date(Path(args.cache_dir) / f"docs-{DOCS_CACHE_VERSION}"),
        threshold=args.min_score,
    )
    redirects = RedirectLog(REDIRECTS_DIR, context=context, debug=args.debug, warn=status)
    redirects.start()
    if not redirects.enabled:
        return None
    status(f"unanswered questions are logged locally to {REDIRECTS_DIR}/ (kept "
           f"{redirects.keep_days} days; --no-redirect-log to turn off)")
    return redirects


def git_commit(repo: Path | None = None) -> str:
    """The repo's short HEAD commit, or "" if git isn't available (never raises)."""
    repo = repo or Path(__file__).resolve().parent.parent
    try:
        done = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo,
                              capture_output=True, text=True, timeout=2, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def session_header(args: argparse.Namespace, commit: str = "") -> dict[str, Any]:
    """The session log's first record: settings only (never keys, env values or the brief)."""
    package = getattr(args, "knowledge_package", None)
    return {
        "package": package.name if package is not None else "",
        "package_version": package.version if package is not None else "",
        "mode": "replay" if args.replay is not None else "live",
        "ui": getattr(args, "ui", "terminal"),
        "debug": bool(args.debug),
        "writer_model": args.writer_model,
        "critic_model": args.critic_model,
        "writer_effort": args.writer_effort,
        "critic_effort": args.critic_effort,
        "min_score": args.min_score,
        "stt": getattr(args, "stt", DEFAULT_STT),
        "stt_model": getattr(args, "model", ""),
        "retrieval": {
            "semantic": bool(getattr(args, "semantic", False)),
            "quote_check": bool(getattr(args, "quote_check", False)),
            "answer_cache": bool(getattr(args, "answer_cache", False)),
            "notes": args.notes_dir is not None,
            "speculative": bool(getattr(args, "speculative", False)),
        },
        "git_commit": commit,
    }


async def make_session_log(
    args: argparse.Namespace, keys: Mapping[str, str], status: Callable[[str], None]
) -> SessionLog | None:
    """The session log for this run (None unless --session-log / profile session_log); prunes
    files older than 30 days and writes the header now. A write failure is one status line.
    The git lookup runs in a thread, before the call starts."""
    if not getattr(args, "session_log", False):
        return None
    commit = await asyncio.to_thread(git_commit)
    session = SessionLog(SESSIONS_DIR, secrets=keys.values(), warn=status)
    session.start(session_header(args, commit))
    if not session.enabled:
        return None
    status(f"session log on: {session.path} (local only; stores what both sides say; kept "
           f"{session.keep_days} days)")
    return session


class SessionStatusTee:
    """Wraps a display so every status line also goes to the session log (other calls pass
    through unchanged)."""

    def __init__(self, display: Display, session: SessionLog) -> None:
        self._display = display
        self._session = session

    def show(self, event: CardEvent | DebugEvent) -> None:
        self._display.show(event)

    def status(self, msg: str, state: str = "info") -> None:
        self._session.status(msg, state)
        self._display.status(msg, state)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._display, name)


def allowlist_hash(allowlist: Allowlist) -> str:
    """Short sha256 of the approved links (URL + title, sorted) as loaded from sources.csv."""
    pairs = sorted((url, allowlist.title_for(url) or "") for url in allowlist.urls)
    data = json.dumps(pairs, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()[:16]


def make_answer_cache(
    args: argparse.Namespace, status: Callable[[str], None], allowlist: Allowlist
) -> FileAnswerCache | None:
    """The run's answer cache (None when off), loaded from `ANSWERS_DIR/<package>.json`.

    Its namespace (package, package version, docs version, FAQ version, approved links)
    joins the pipeline's own key parts; when any of them changed since the file was written,
    the first lookup clears it. An unreadable file is ignored; a write failure keeps answers
    in memory only.
    """
    if not getattr(args, "answer_cache", False):
        return None
    package = getattr(args, "knowledge_package", None)
    name = package.name if package is not None else DEFAULT_PACKAGE
    docs_dir = Path(args.cache_dir) / f"docs-{DOCS_CACHE_VERSION}"
    namespace = {
        "package": name,
        "package_version": package.version if package is not None else "",
        "docs_version": f"{DOCS_CACHE_VERSION}:{docs_cache_date(docs_dir) or ''}",
        "faq_version": getattr(args, "faq_version", ""),
        "allowlist": allowlist_hash(allowlist),
    }
    cache = FileAnswerCache(store_path(ANSWERS_DIR, name), namespace=namespace, warn=status)
    status(f"answer cache on: {cache.loaded} saved answer(s) in {ANSWERS_DIR}/ (kept 7 days; "
           "cleared when docs, FAQ, approved links, prompts or models change; "
           "--no-answer-cache to turn off)")
    return cache


def _make_capture(args: argparse.Namespace) -> Any:
    if args.replay is not None:
        return ReplayCapture(args.replay)
    return LiveCapture(
        mic_device=args.mic_device,
        system_device=args.system_device,
        mic_as_customer=args.mic_as_customer,
    )


def _brief_bytes(path: Path) -> bytes:
    """The brief file's bytes; BriefError if missing, not a file or over the size cap."""
    if not path.is_file():
        raise BriefError(f"brief file not found: {path}")
    try:
        with path.open("rb") as handle:
            data = handle.read(BRIEF_MAX_BYTES + 1)
    except OSError as exc:
        raise BriefError(f"can't read brief file {path}: {type(exc).__name__}") from None
    if len(data) > BRIEF_MAX_BYTES:
        raise BriefError(
            f"brief file is too large: {path} (max {BRIEF_MAX_BYTES} bytes; keep it to a few "
            "short lines)"
        )
    return data


def load_brief(args: argparse.Namespace) -> str:
    """The pre-call brief from --brief FILE or --brief-text, cleaned ('' if neither is given).

    Control characters are dropped, lines collapsed and header-like prefixes removed (see
    engine.brief.clean_brief). BriefError (exit 2) for a missing, oversized, binary or empty
    brief or too many lines. Error messages name the file, never the brief's content.
    """
    return load_brief_counted(args)[0]


def load_brief_counted(args: argparse.Namespace) -> tuple[str, BriefEdits]:
    """`load_brief` plus how many lines were shortened or neutralized (for the status line)."""
    path, text = getattr(args, "brief", None), getattr(args, "brief_text", None)
    if path is None and text is None:
        return "", BriefEdits()
    source = f"brief file {path}" if path is not None else "--brief-text"
    if path is not None:
        data = _brief_bytes(Path(path))
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise BriefError(f"{source} is not UTF-8 text") from None
        if "\x00" in text:
            raise BriefError(f"{source} is not UTF-8 text (binary data)")
    elif len(text.encode("utf-8")) > BRIEF_MAX_BYTES:
        raise BriefError(f"--brief-text is too long (max {BRIEF_MAX_BYTES} bytes)")
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) > BRIEF_MAX_LINES:
        raise BriefError(f"{source} has {len(lines)} lines (max {BRIEF_MAX_LINES}); keep it short")
    brief, edits = clean_brief_counted(text)
    if not brief:
        raise BriefError(f"{source} is empty")
    return brief, edits


def brief_status(brief: str, edits: BriefEdits) -> str:
    """The count-only status line for a loaded brief (never its content)."""
    lines = brief.count("\n") + 1
    parts = [f"{lines} line(s)"]
    if edits.shortened:
        parts.append(f"{edits.shortened} shortened")
    if edits.neutralized:
        parts.append(f"{edits.neutralized} header-like line(s) neutralized")
    return f"pre-call brief: {', '.join(parts)}, context only"


def check_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Reject flag combinations argparse can't express (exits 2 via parser.error)."""
    if args.mic_as_customer and not args.live:
        parser.error("--mic-as-customer requires --live")
    if args.mic_as_customer and args.system_device is not None:
        parser.error("--mic-as-customer cannot be combined with --system-device")


async def tee_finals(
    events: AsyncIterator[TranscriptEvent], sink: Callable[[TranscriptEvent], None]
) -> AsyncIterator[TranscriptEvent]:
    """Pass every event through; also hand each finished utterance (both speakers) to `sink`.

    Only `utterance_end` events go to the sink: they are final and carry the whole utterance,
    so a transcript pane shows each turn once. A failing sink never breaks the call.
    """
    async for event in events:
        if event.utterance_end and event.text.strip():
            try:
                sink(event)
            except Exception as exc:
                log.warning("transcript display error: %s", type(exc).__name__)
        yield event


def build_prompts(args: argparse.Namespace) -> Prompts:
    """The writer/critic prompts for the resolved args (profile audience or --audience)."""
    return load_prompts(
        args.prompts_dir or default_prompts_dir(),
        args.audience or DEFAULT_AUDIENCE,  # used only when there is no audience_file
        audience_file=args.audience_file,
    )


async def load_index(
    args: argparse.Namespace, sources: list[Source], status: Callable[[str], None]
) -> DocsIndex:
    """Load the docs index from the page cache (fetching as needed), plus the package's extra
    sources (after the docs: they share the page cache) and notes if set."""
    status(f"loading {len(sources)} approved sources…")
    docs = await load_docs_index(
        sources,
        cache_dir=args.cache_dir,
        refresh=args.refresh_sources,
        deadline_s=args.fetch_deadline,
        progress=progress_printer(status),
    )
    status(_knowledge_status(docs))
    timeout_line = _timeout_status(docs, args.fetch_deadline)
    if timeout_line:
        status(timeout_line)
    index = docs.index
    added: list[Chunk] = []  # extra sources, then internal notes and FAQ rows
    load_extra = extra_sources_loader(args, sources, refresh=args.refresh_sources)
    if load_extra is not None:
        added.extend(await extra_chunks(load_extra, status))
    if args.notes_dir is not None:
        notes = await asyncio.to_thread(load_notes, args.notes_dir)
        status(_notes_status(notes))
        added.extend(notes.chunks)
    added.extend(await load_uploads(args, status))
    added.extend(await load_faq(args, status))
    if added:
        index = await asyncio.to_thread(with_notes, index, added)
    return index


async def extra_chunks(
    load: Callable[[], Awaitable[LoadedExtras]], status: Callable[[str], None]
) -> list[Chunk]:
    """The extra sources' chunks (retrieval only, never linked) with one status line; an
    unexpected error is one status line and no extra chunks, never a failed start."""
    try:
        loaded = await load()
    except Exception as exc:
        log.warning("extra sources failed: %s", type(exc).__name__)
        status(f"extra sources unavailable ({type(exc).__name__}); docs only")
        return []
    status(extras_status(loaded))
    return loaded.chunks


def extra_sources_loader(
    args: argparse.Namespace,
    sources: list[Source],
    *,
    refresh: bool,
    deadline_s: float | None = None,
) -> Callable[[], Awaitable[LoadedExtras]] | None:
    """`load()` for the package's extra sources (same cache and deadline as the docs), or
    None when the package lists none (the default: nothing changes).

    Pages listed in the sources file with customer_safe other than yes are excluded (read when
    `load()` runs; if that read fails, `load()` raises and the caller runs on the docs only).
    """
    extra = tuple(getattr(args, "extra_sources", ()) or ())
    if not extra:
        return None
    known = [source.url for source in sources]
    deadline = args.fetch_deadline if deadline_s is None else deadline_s
    sources_path = getattr(args, "sources", None)

    async def load() -> LoadedExtras:
        blocked = (await asyncio.to_thread(load_unsafe_urls, sources_path)
                   if sources_path is not None else [])
        return await load_extra_sources(extra, cache_dir=args.cache_dir, known_urls=known,
                                        blocked_urls=blocked, refresh=refresh,
                                        deadline_s=deadline)

    return load


async def load_faq(
    args: argparse.Namespace, status: Callable[[str], None]
) -> list[Chunk]:
    """The package's internal FAQ as chunks, with its status line(s); [] if there is none.

    A missing or invalid faq.json never stops the app: it runs on the docs only. The rows'
    docs page hints are kept in `args.faq_hints`.
    """
    args.faq_hints = {}
    args.faq_version = ""
    package = getattr(args, "knowledge_package", None)
    if package is None:
        return []
    faq: LoadedFaq | None = None
    if package.faq_path is not None:
        faq = await asyncio.to_thread(read_faq, package.faq_path)
    for line in faq_status(package, faq):
        status(line)
    if faq is None or not faq.ok:
        return []
    args.faq_version = faq.version
    args.faq_hints = faq_hints(faq.rows)  # docs pages each row is based on (see make_retriever)
    return faq_chunks(faq.rows)


def has_internal(args: argparse.Namespace, index: DocsIndex) -> bool:
    """True if retrieval must cap internal chunks (notes on, or FAQ rows or uploaded files in
    the index)."""
    return args.notes_dir is not None or any(is_internal_chunk(c) for c in index.chunks)


# ---------- the user's own knowledge (T65): uploaded files, added approved URLs ----------


def user_uploads_dir(args: argparse.Namespace) -> Path | None:
    """`<user knowledge>/<package>/` for this run's package, or None without a user knowledge
    folder (`args.user_knowledge_dir`, set by main / UiCalls)."""
    root = getattr(args, "user_knowledge_dir", None)
    if root is None:
        return None
    package = getattr(args, "knowledge_package", None)
    try:
        return uploads_path(Path(root), package.name if package is not None else DEFAULT_PACKAGE)
    except OverlayError:
        return None


def user_urls_file(args: argparse.Namespace) -> Path | None:
    """The user's approved-URLs overlay file, or None without a user knowledge folder."""
    root = getattr(args, "user_knowledge_dir", None)
    return urls_path(Path(root)) if root is not None else None


async def load_uploads(
    args: argparse.Namespace, status: Callable[[str], None]
) -> list[Chunk]:
    """The user's uploaded files for this package, loaded exactly like internal notes (URLs
    neutralized, "internal note: <title>", never linked); [] if there are none."""
    folder = user_uploads_dir(args)
    if folder is None or not folder.is_dir():
        return []
    loaded = await asyncio.to_thread(load_notes, folder, key_prefix=UPLOAD_KEY_PREFIX)
    if loaded.files or loaded.skipped:
        status(f"your files: {loaded.files} loaded ({len(loaded.chunks)} chunks, knowledge "
               f"only){_skipped_suffix(loaded)}")
    return loaded.chunks


def _skipped_suffix(notes: LoadedNotes) -> str:
    return f", {len(notes.skipped)} skipped" if notes.skipped else ""


def start_docs_refresh(
    args: argparse.Namespace,
    sources: list[Source],
    index: DocsIndex,
    swap: Callable[[DocsIndex], None],
    status: Callable[[str], None],
) -> asyncio.Task[Any] | None:
    """Refresh a stale docs cache in the background, then `swap(new_index)`, unless off.

    Skipped with --refresh-sources (already refreshed at startup) or --no-auto-refresh. Nothing
    waits on it, so its fetch deadline is REFRESH_DEADLINE_S (or --fetch-deadline if longer).
    The cache counts as stale after `args.docs_check_after_s` (window / browser page:
    START_CHECK_AFTER_S at every Start; terminal UI: LAUNCH_CHECK_AFTER_S, i.e. every launch,
    with --live; STALE_AFTER_S with --replay), else STALE_AFTER_S.
    """
    if args.refresh_sources or not getattr(args, "auto_refresh", True):
        return None
    return asyncio.create_task(refresh_docs(
        sources, cache_dir=args.cache_dir, current=index, swap=swap, status=status,
        deadline_s=max(args.fetch_deadline, REFRESH_DEADLINE_S), load=load_docs_index,
        stale_after_s=float(getattr(args, "docs_check_after_s", STALE_AFTER_S)),
        load_extra=extra_sources_loader(
            args, sources, refresh=True,
            deadline_s=max(args.fetch_deadline, REFRESH_DEADLINE_S),
        ),
    ))


def index_swapper(*targets: Any) -> Callable[[DocsIndex], None]:
    """A `swap(index)` that calls `swap_index` on every target that has one (each once).

    All targets swap in one synchronous call on the event loop, so no search runs in between.
    """
    unique = list({id(t): t for t in targets if hasattr(t, "swap_index")}.values())

    def swap(index: DocsIndex) -> None:
        for target in unique:
            target.swap_index(index)

    return swap


async def stop_task(task: asyncio.Task[Any] | None) -> None:
    """Cancel a background task and wait for it (it never waits on a slow fetch)."""
    if task is None:
        return
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await task


def make_semantic(
    args: argparse.Namespace, status: Callable[[str], None]
) -> SemanticSearch | None:
    """The run's semantic search (model not loaded yet), or None if off or not installed.

    Model files go to MODELS_DIR only; chunk vectors are cached per package in EMBEDDINGS_DIR.
    The model runs on `EMBED_THREADS` ONNX threads (builds and queries).
    """
    if not getattr(args, "semantic", False):
        return None
    if importlib.util.find_spec("fastembed") is None:
        status(f"semantic search off: install with {SEMANTIC_INSTALL_HINT} (keyword search only)")
        return None
    models_dir = Path(getattr(args, "models_dir", MODELS_DIR))
    package = getattr(args, "knowledge_package", None)
    store = EmbeddingStore(Path(getattr(args, "embeddings_dir", EMBEDDINGS_DIR)),
                           package.name if package is not None else "default")
    threads = EMBED_THREADS
    return SemanticSearch(lambda: FastEmbedder(models_dir, threads=threads), store=store)


def _chunk_counts(index: DocsIndex) -> str:
    """`N docs chunks`, or `N docs + M FAQ/notes chunks` (what the semantic index covers);
    extra-source chunks, if any, are counted on their own (`+ E extra-source`)."""
    internal = sum(1 for chunk in index.chunks if is_internal_chunk(chunk))
    extra = sum(1 for chunk in index.chunks if is_extra_chunk(chunk))
    docs = len(index.chunks) - internal - extra
    parts = [f"{docs} docs"]
    if extra:
        parts.append(f"{extra} extra-source")
    if internal:
        parts.append(f"{internal} FAQ/notes")
    return " + ".join(parts) + " chunks"


def _extra_chunks(index: DocsIndex) -> list[Chunk]:
    """The extra-source chunks of `index`, in order."""
    return [chunk for chunk in index.chunks if is_extra_chunk(chunk)]


async def prepare_semantic(
    semantic: SemanticSearch | None, index: DocsIndex, status: Callable[[str], None]
) -> bool:
    """Load the model and embed `index` in a daemon thread; one status line when done.

    Runs alongside the prompt-cache warm-up; until it finishes, searches are BM25 only. A
    failure leaves semantic search off (one status line), never stops the app.
    """
    if semantic is None:
        return False
    started = time.monotonic()
    ready = await run_in_daemon_thread(semantic.load)
    if ready:
        missing = await run_in_daemon_thread(semantic.missing_count, index)
        if missing:
            status(_loading_status(missing, len(index.chunks)))
        ready = await run_in_daemon_thread(semantic.build, index) is not None
    if not ready:
        if semantic.error:
            status(f"semantic search off: {semantic.error}; keyword search only")
        return False
    built = semantic.last_build
    status(f"semantic search ready in {time.monotonic() - started:.1f}s "
           f"({_chunk_counts(index)}, {int(built.get('embedded', 0))} newly embedded)")
    return True


def _loading_status(missing: int, total: int) -> str:
    """The line shown when a build has chunks to embed (all of them = first run)."""
    if missing >= total:
        work = f"{missing} chunks to embed, first run takes a few minutes"
    else:
        work = f"{missing} of {total} chunks to embed"
    return f"semantic search loading in background ({work}; keyword search until then)"


def semantic_swapper(
    semantic: SemanticSearch | None,
    prepared: asyncio.Task[Any] | None,
    swap: Callable[[DocsIndex], None],
    pending: set[asyncio.Task[Any]],
) -> Callable[[DocsIndex], None]:
    """A `swap(index)` that embeds the refreshed index first (only changed chunks), then swaps.

    So searches never fall back to BM25 only after a docs refresh. Waits for the startup
    embedding if it is still running. The swap itself is still one call on the event loop.
    Without semantic search, `swap` is returned unchanged.
    """
    if semantic is None:
        return swap

    async def embed_then_swap(index: DocsIndex) -> None:
        if prepared is not None and not prepared.done():
            await asyncio.wait([prepared])  # never cancels the startup task
        if semantic.embedder is not None:
            await run_in_daemon_thread(semantic.build, index)  # never raises
        swap(index)

    def swap_when_embedded(index: DocsIndex) -> None:
        task = asyncio.get_running_loop().create_task(embed_then_swap(index))
        pending.add(task)
        task.add_done_callback(pending.discard)

    return swap_when_embedded


# ---------- knowledge reused across Starts (T64) ----------

# A warm-up is skipped at Start when the same prompt was warmed less than this long ago
# (per --cache-ttl; a margin below the cache lifetime, so the first card still hits the cache).
WARM_REUSE_S = {"5m": 240.0, "1h": 3300.0}


def _stamp(path: Path | str | None) -> tuple[int, int] | None:
    """(mtime_ns, size) of a file or folder, or None if it can't be read."""
    if path is None:
        return None
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


def _notes_stamp(
    notes_dir: Path | str | None, max_files: int = NOTES_MAX_FILES
) -> tuple[int, int, int, str] | None:
    """(count, max mtime_ns, total size, hash of the relative paths) of the `.md` notes the
    loader would read (same walk and order as `load_notes`: no hidden files/folders or
    symlinks, at most `max_files`), so editing, adding, removing or renaming a note changes
    it. A folder's own stamp doesn't change when a note is edited in place. None if the
    folder can't be read."""
    if notes_dir is None:
        return None
    root = Path(notes_dir)
    if not root.is_dir():
        return None
    count = newest = total = 0
    names = hashlib.sha256()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in sorted(filenames):
            if name.startswith(".") or not name.lower().endswith(".md"):
                continue
            path = Path(dirpath) / name
            try:
                stat = os.lstat(path)
            except OSError:
                continue
            if not os.path.isfile(path) or os.path.islink(path):
                continue
            count += 1
            newest = max(newest, stat.st_mtime_ns)
            total += stat.st_size
            names.update(path.relative_to(root).as_posix().encode("utf-8", "replace") + b"\0")
            if count >= max_files:
                return count, newest, total, names.hexdigest()
    return count, newest, total, names.hexdigest()


def knowledge_key(args: argparse.Namespace) -> tuple[Any, ...]:
    """What the loaded knowledge depends on: the sources file (path + mtime/size), the docs
    cache folder's path, the notes (the files inside: count, newest mtime, total size,
    names), the package (name, version, FAQ file path + mtime/size), the extra sources'
    paths, semantic search on/off, the fetch deadline, and the user's own knowledge (the
    approved-URLs overlay file's mtime/size, the uploaded files like the notes). Same key at
    the next Start = the knowledge is reused as is. Docs pages changed in the cache folder are
    not part of it: the background docs refresh swaps those into the kept index."""
    package = getattr(args, "knowledge_package", None)
    faq_path = getattr(args, "faq_path", None)
    uploads, urls = user_uploads_dir(args), user_urls_file(args)
    return (
        str(urls) if urls is not None else None, _stamp(urls),
        str(uploads) if uploads is not None else None, _notes_stamp(uploads),
        str(args.sources), _stamp(args.sources), str(args.cache_dir),
        str(args.notes_dir) if args.notes_dir is not None else None,
        _notes_stamp(args.notes_dir),
        package.name if package is not None else "",
        package.version if package is not None else "",
        str(faq_path) if faq_path is not None else None, _stamp(faq_path),
        tuple(str(s) for s in (getattr(args, "extra_sources", ()) or ())),
        bool(getattr(args, "semantic", False)), args.fetch_deadline,
    )


def warm_key(args: argparse.Namespace, prompts: Prompts, toc: str) -> str:
    """What a prompt-cache warm-up depends on (models, efforts, TTL, prompts, teams, TOC)."""
    parts = (args.writer_model, args.critic_model, args.writer_effort, args.critic_effort,
             args.cache_ttl, repr(prompts), repr(args.routing), toc,
             bool(getattr(args, "quote_check", False)))
    return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()


@dataclass
class Knowledge:
    """Sources, docs index (+ FAQ, notes, extra sources) and semantic search loaded for one
    key; reused by the next Start while the key is the same. A background docs refresh swaps
    its index too (`swap_index`), so the next call starts on the refreshed docs."""

    key: tuple[Any, ...]
    sources: list[Source]
    allowlist: Allowlist
    index: DocsIndex
    faq_hints: dict[str, Any]
    faq_version: str
    semantic: SemanticSearch | None
    # fastembed can't be imported: semantic search stays off for this knowledge (not built
    # again, and its status line not printed again, at every Start).
    semantic_missing: bool = False
    warm: str = ""  # warm_key of the last successful warm-up
    warm_at: float = 0.0  # time.monotonic() of it

    def swap_index(self, index: DocsIndex) -> None:
        self.index = index

    def is_warm(self, key: str, ttl: str, now: float) -> bool:
        return bool(self.warm) and self.warm == key and now - self.warm_at < WARM_REUSE_S.get(
            ttl, WARM_REUSE_S["5m"])


class DocsRefreshState:
    """The docs check the Knowledge section and start screen show (window / browser page):
    which one is running ("launch" for the check at app launch, "manual" for Refresh docs,
    "start" for the check at Start, "" for none), its last status line and the last check's
    error ("" if it finished). Changed on the loop thread only; `on_change` (also on the loop
    thread) tells the page."""

    def __init__(self) -> None:
        self.running = ""
        self.line = ""
        self.at = 0.0  # time.time() of `line`
        self.error = ""  # short reason the last check failed ("" = finished or none yet)
        self.task: asyncio.Task[Any] | None = None
        self.on_change: Callable[[], None] | None = None

    def changed(self) -> None:
        if self.on_change is not None:
            try:
                self.on_change()
            except Exception as exc:
                log.warning("docs status update failed: %s", type(exc).__name__)

    def status(self, show: Callable[[str], None]) -> Callable[[str], None]:
        """A status callback that records the line, then shows it with `show`."""
        def status(line: str) -> None:
            self.line, self.at = line, time.time()
            error = check_error(line)
            if error is not None:
                self.error = error
            show(line)
            self.changed()

        return status

    def track(self, task: asyncio.Task[Any], kind: str) -> None:
        """Mark `task` as the running docs check until it ends (or is cancelled)."""
        self.running, self.task = kind, task

        def done(finished: asyncio.Task[Any]) -> None:
            if self.task is finished:
                self.running, self.task = "", None
                self.changed()

        task.add_done_callback(done)
        self.changed()

    def view(self) -> dict[str, Any]:
        when = (datetime.fromtimestamp(self.at).strftime("%Y-%m-%d %H:%M") if self.at else "")
        return {"running": self.running, "last": self.line, "last_at": when,
                "check_error": self.error}


class KnowledgeCache:
    """Keeps the last call's Knowledge for the next Start (window / browser page only).

    Only what doesn't depend on the call is kept: per-call state (search history, capture, STT,
    pipeline, answer cache, logs) is built fresh at every Start. When the key changes (another
    package, a changed FAQ or sources file, an uploaded file or added URL…) everything is loaded
    again and the old semantic search is closed. `docs` tracks the background docs checks.
    """

    def __init__(self) -> None:
        self.current: Knowledge | None = None
        self.docs = DocsRefreshState()
        # A docs check that started before `current` was loaded changed pages it can't swap
        # into `current`: the next Start loads the knowledge again.
        self.outdated = False

    def matches(self, args: argparse.Namespace) -> bool:
        return (self.current is not None and not self.outdated
                and self.current.key == knowledge_key(args))

    async def get(
        self, args: argparse.Namespace, status: Callable[[str], None]
    ) -> tuple[Knowledge, bool]:
        """(knowledge for `args`, reused?): the kept one if its key matches, else loaded now
        (its semantic search is set by the caller). Sets `args.faq_hints` / `args.faq_version`
        like `load_index`."""
        key = knowledge_key(args)
        kept = self.current
        if kept is not None and not self.outdated and kept.key == key:
            args.faq_hints, args.faq_version = dict(kept.faq_hints), kept.faq_version
            status(f"knowledge reused from the last call ({_chunk_counts(kept.index)})")
            return kept, True
        self.close()
        self.outdated = False  # before loading: a check finishing during the load marks it
        knowledge = await load_knowledge(args, status, key=key)
        self.current = knowledge
        return knowledge, False

    def close(self) -> None:
        """Drop the kept knowledge (stops a running embedding build at its next batch)."""
        kept, self.current = self.current, None
        if kept is not None and kept.semantic is not None:
            kept.semantic.close()


def fastembed_missing(args: argparse.Namespace, semantic: SemanticSearch | None) -> bool:
    """True if semantic search is on but fastembed isn't installed (`make_semantic` found no
    module) or its import failed at model load. Rebuilding can't help until the app restarts."""
    if not getattr(args, "semantic", False):
        return False
    if semantic is None:
        return importlib.util.find_spec("fastembed") is None
    return semantic.error.startswith(FASTEMBED_MISSING_ERROR)


def semantic_needs_rebuild(knowledge: Knowledge) -> bool:
    """On a reused Knowledge: make a new semantic search when there is none (e.g. the first
    call failed before creating it) or the kept one failed (its error turned it off for good),
    unless fastembed is missing (that won't change while the app runs). With semantic search
    off, `make_semantic` just returns None again."""
    if knowledge.semantic_missing:
        return False
    return knowledge.semantic is None or bool(knowledge.semantic.error)


def note_semantic_missing(knowledge: Knowledge, args: argparse.Namespace) -> None:
    """After a call: mark fastembed as missing on the kept knowledge (and drop an errored
    semantic search), so the next Start neither rebuilds it nor repeats its status line."""
    if knowledge.semantic_missing or not fastembed_missing(args, knowledge.semantic):
        return
    if knowledge.semantic is not None:
        knowledge.semantic.close()
        knowledge.semantic = None
    knowledge.semantic_missing = True


def approved_sources(args: argparse.Namespace) -> list[Source]:
    """The customer_safe=yes sources (SourcesError if there are none), plus the user's added
    approved URLs (T65 overlay: approved Deepgram hosts only, checked again here; never a page
    the sources file marks not customer-safe, never removing one)."""
    sources = load_sources(args.sources)
    if not sources:
        raise SourcesError(f"no customer_safe=yes sources in {args.sources}")
    urls = user_urls_file(args)
    added = UrlOverlay(urls).rows() if urls is not None else []
    if added:
        sources = merge_sources(sources, added, load_unsafe_urls(args.sources))
    return sources


async def load_knowledge(
    args: argparse.Namespace,
    status: Callable[[str], None],
    *,
    sources: list[Source] | None = None,
    key: tuple[Any, ...] | None = None,
) -> Knowledge:
    """Load the sources (unless given) and the docs index (+ extras, notes, FAQ) for `args`.
    Semantic search is left None: the caller creates it (`make_semantic`)."""
    if sources is None:
        sources = approved_sources(args)
    index = await load_index(args, sources, status)
    return Knowledge(
        key=knowledge_key(args) if key is None else key, sources=sources,
        allowlist=Allowlist(sources), index=index,
        faq_hints=dict(getattr(args, "faq_hints", {}) or {}),
        faq_version=getattr(args, "faq_version", ""), semantic=None,
    )


def core_options() -> dict[str, float]:
    """Split-question settings for the Core (hold unpunctuated fragments, merge a customer's
    consecutive fragments); shared with the scorecard so both build the Core the same way."""
    return {"hold_s": DEFAULT_HOLD_S, "merge_gap_s": DEFAULT_MERGE_GAP_S}


def stt_core_options(stt: str, speculative: bool = False) -> dict[str, float | bool]:
    """`core_options` for the STT engine. Flux's EndOfTurn is already a semantic end of turn,
    so a fragment without closing punctuation isn't held (hold_s 0); merging consecutive
    customer turns stays on as a safety net for a turn Flux splits. With `speculative`
    (opt-in, Flux only: Nova has no eager signal) the card starts on Flux's EagerEndOfTurn
    (T46; measured: no p50 gain on the test calls, so it stays an experiment)."""
    options: dict[str, float | bool] = dict(core_options())
    if stt == "flux":
        options["hold_s"] = 0.0
        if speculative:
            options["speculative"] = True
    return options


def make_stt(args: argparse.Namespace, keys: Mapping[str, str], capture: Any) -> Any:
    """The STT adapter for `args.stt` (Nova: one multichannel connection; Flux: one per channel)."""
    if getattr(args, "stt", DEFAULT_STT) == "flux":
        return FluxStt(
            api_key=keys["DEEPGRAM_API_KEY"],
            sample_rate=capture.sample_rate,
            channels=capture.channels,
            model=args.model,
            keyterms=args.keyterms,
            eager_eot_threshold=getattr(args, "eager_eot_threshold", DEFAULT_EAGER_EOT_THRESHOLD),
        )
    return DeepgramStt(
        api_key=keys["DEEPGRAM_API_KEY"],
        sample_rate=capture.sample_rate,
        channels=capture.channels,
        model=args.model,
        keyterms=args.keyterms,
    )


def make_retriever(
    index: DocsIndex,
    notes: bool,
    hints: Mapping[str, Any] | None = None,
    allowed: Callable[[str], bool] | None = None,
    semantic: SemanticSearch | None = None,
) -> tuple[CallSearch, Retriever]:
    """A per-call search over `index` and the retriever the pipeline uses.

    With notes or an FAQ on, at most 2 retrieved chunks are internal (notes + FAQ together),
    so docs are never crowded out. With FAQ `hints` (chunk key -> docs pages), a retrieved FAQ
    row also brings its best-matching hinted docs chunk (pages passing `allowed` only). With
    `semantic`, the search is hybrid (BM25 + embeddings) once its vectors are ready.
    """
    search = CallSearch(index, semantic=semantic)
    retriever: Retriever = NoteCappedRetriever(search) if notes else search
    if hints:
        retriever = FaqHintRetriever(retriever, index, hints, allowed=allowed)
    return search, retriever


def build_pipeline(
    args: argparse.Namespace,
    llm: LlmClient,
    *,
    toc: str,
    prompts: Prompts,
    retriever: Retriever,
    allowlist: Allowlist,
    debug: bool | None = None,
) -> CardPipeline:
    """The card pipeline exactly as a call uses it (models, routing, threshold, guards).

    `debug` (default: args.debug) makes the pipeline build DebugEvents. Full drop reasons in
    the logs follow args.debug only (never the session log), so `-v` shows reason codes.
    """
    return CardPipeline(
        llm,
        knowledge_text=toc,
        prompts=prompts,
        retriever=retriever,
        checker=lambda say, links: check_card(say, links, allowlist),
        writer_model=args.writer_model,
        critic_model=args.critic_model,
        writer_effort=args.writer_effort,
        critic_effort=args.critic_effort,
        cache_ttl=args.cache_ttl,
        routing=args.routing,
        min_score=args.min_score,
        debug=args.debug if debug is None else debug,
        verbose_reasons=bool(args.debug),
        quote_check=bool(getattr(args, "quote_check", False)),
        answer_cache=getattr(args, "answer_cache_store", None),
    )


async def run(
    args: argparse.Namespace,
    keys: Mapping[str, str],
    display: Display,
    on_transcript: Callable[[TranscriptEvent], None] | None = None,
    knowledge: KnowledgeCache | None = None,
) -> None:
    """Start up (sources, docs index, prompts) and stream capture -> engine -> display.

    `on_transcript`, if given, also receives each finished utterance (the core never sees it).
    With --session-log, status lines, transcript turns, cards and DebugEvents also go to the
    session log (see `_run`). With `knowledge` (the window / browser page, one call per
    Start), the sources, docs index and semantic search of the last call are reused when
    nothing they depend on changed, and a warm-up is skipped while the same prompt is warm.
    """
    session = await make_session_log(args, keys, display.status)
    if session is None:
        await _run(args, keys, display, on_transcript, knowledge=knowledge)
        return
    try:
        await _run(args, keys, SessionStatusTee(display, session), on_transcript, session,
                   knowledge=knowledge)
    except Exception as exc:  # the details go to stderr; the log gets the type only
        session.status(f"error: {type(exc).__name__}", "error")
        raise
    finally:
        session.close()


def _transcript_sink(
    on_transcript: Callable[[TranscriptEvent], None] | None, session: SessionLog | None
) -> Callable[[TranscriptEvent], None] | None:
    """One sink for finished utterances: the display's transcript pane and/or the session log."""
    if session is None:
        return on_transcript

    def sink(event: TranscriptEvent) -> None:
        session.observe(event)
        if on_transcript is not None:
            on_transcript(event)

    return sink


async def _run(
    args: argparse.Namespace,
    keys: Mapping[str, str],
    display: Display,
    on_transcript: Callable[[TranscriptEvent], None] | None = None,
    session: SessionLog | None = None,
    *,
    knowledge: KnowledgeCache | None = None,
) -> None:
    """`run` without the session log setup.

    With a `session` log the engine always builds DebugEvents (the log records drafts and
    critic results), but only --debug shows them: without it they go to the log and nowhere
    else (not to the display, not to the redirect log, which keeps its non-debug records).
    """
    engine_debug = bool(args.debug or session is not None)
    # Without a knowledge cache the sources are checked before the capture (as always).
    sources = approved_sources(args) if knowledge is None else None
    prompts = build_prompts(args)
    capture = _make_capture(args)  # validates the WAV / devices before any network work
    if args.mic_as_customer:
        display.status("solo test mode: mic → customer channel (rep channel silent)")
    refresh_task: asyncio.Task[Any] | None = None
    redirects: RedirectLog | None = None
    pipeline: CardPipeline | None = None
    semantic: SemanticSearch | None = None
    semantic_task: asyncio.Task[Any] | None = None
    pending_swaps: set[asyncio.Task[Any]] = set()
    loaded: Knowledge | None = None
    reused = False
    try:
        if knowledge is not None:
            loaded, reused = await knowledge.get(args, display.status)
        else:
            loaded = await load_knowledge(args, display.status, sources=sources)
        sources, allowlist, index = loaded.sources, loaded.allowlist, loaded.index
        if session is not None:
            session.knowledge(
                faq_version=getattr(args, "faq_version", ""),
                docs_cache_date=docs_cache_date(
                    Path(args.cache_dir) / f"docs-{DOCS_CACHE_VERSION}"),
            )
        redirects = make_redirect_log(args, display.status)
        args.answer_cache_store = make_answer_cache(args, display.status, allowlist)
        if not reused or semantic_needs_rebuild(loaded):
            if loaded.semantic is not None:
                loaded.semantic.close()  # errored: its embedder is unusable
            loaded.semantic = make_semantic(args, display.status)
            if loaded.semantic is None and fastembed_missing(args, None):
                loaded.semantic_missing = True  # one status line, not one per Start
        semantic = loaded.semantic
        if semantic is not None:  # model load + embedding run alongside the warm-up
            semantic_task = asyncio.create_task(
                prepare_semantic(semantic, index, display.status)
            )
        search, retriever = make_retriever(
            index, has_internal(args, index), getattr(args, "faq_hints", None),
            allowlist.is_allowed, semantic,
        )
        toc = build_toc(sources)  # every approved page, in the prompt-cached block
        log.info(
            "table of contents: %d pages, ~%d tokens", toc_page_count(toc), estimate_tokens(toc)
        )
        llm = AnthropicLlm(keys["ANTHROPIC_API_KEY"])
        pipeline = build_pipeline(
            args, llm, toc=toc, prompts=prompts, retriever=retriever, allowlist=allowlist,
            debug=engine_debug,
        )
        warm = warm_key(args, prompts, toc)
        if knowledge is not None and loaded.is_warm(warm, args.cache_ttl, time.monotonic()):
            display.status("prompt cache still warm from the last call; warm-up skipped")
        elif not args.no_warmup and await _warm_up(pipeline, display):
            loaded.warm, loaded.warm_at = warm, time.monotonic()
        brief = getattr(args, "brief_notes", "")
        core = Core(pipeline, observer=search.observe, debug=engine_debug,
                    verbose_reasons=bool(args.debug),
                    context=CallContext(brief=brief) if brief else None,
                    **stt_core_options(getattr(args, "stt", DEFAULT_STT),
                                       getattr(args, "speculative", False)))
        if brief:  # only counts: the brief itself is never logged or displayed
            log.info("brief: %d lines", brief.count("\n") + 1)
            display.status(brief_status(brief, getattr(args, "brief_edits", BriefEdits())))
        if args.debug:
            source = (" (from the settings file; --no-debug turns it off)"
                      if getattr(args, "debug_source", "") == "settings" else "")
            display.status(f"debug mode{source}: drafts shown, not approved "
                           f"(min score {args.min_score})")
        stt = make_stt(args, keys, capture)
        if getattr(args, "stt", DEFAULT_STT) == "flux":
            display.status(f"speech-to-text: Flux ({args.model}), one connection per speaker")
        if core.speculative:
            display.status("speculative cards on (experimental): cards start on Flux's early "
                           "end-of-turn signal")
        source = f"replaying {args.replay}" if args.replay is not None else "listening"
        display.status(f"{source} (Ctrl-C to stop)", state="listening")
        swap = semantic_swapper(
            semantic, semantic_task, index_swapper(search, retriever, loaded), pending_swaps
        )
        docs_state = knowledge.docs if knowledge is not None else None
        if docs_state is not None and docs_state.running:
            display.status("docs refresh still running; this call uses the current docs")
        else:
            refresh_task = start_docs_refresh(
                args, sources, index, swap,
                docs_state.status(display.status) if docs_state is not None else display.status,
            )
            if refresh_task is not None and docs_state is not None:
                docs_state.track(refresh_task, "start")
        async with contextlib.aclosing(stt.stream(capture.chunks())) as transcripts:
            sink = _transcript_sink(on_transcript, session)
            if sink is not None:
                transcripts = tee_finals(transcripts, sink)
            async with contextlib.aclosing(transcripts), \
                    contextlib.aclosing(core.run(transcripts)) as cards:
                async for event in cards:
                    if session is not None:
                        session.observe(event)  # never raises
                    if isinstance(event, DebugEvent) and not args.debug:
                        continue  # built only for the session log: never displayed
                    display.show(event)  # a card, or a DebugEvent with --debug
                    if redirects is not None:
                        redirects.observe(event)  # never raises
        if core.speculative:  # counts and token totals only
            display.status(core.spec_stats().summary())
    except asyncio.CancelledError:  # Ctrl-C: shutdown may still wait on network/threads
        display.status("stopping…", state="stopping")
        raise
    finally:
        capture.close()
        if redirects is not None:
            redirects.close()
        if pipeline is not None and pipeline.answer_cache is not None:
            with contextlib.suppress(Exception):  # counts only, never question text
                display.status(pipeline.answer_cache_stats.summary())
        await stop_task(refresh_task)
        if semantic is not None and knowledge is None:
            semantic.close()  # a running chunk embedding stops at its next batch
        for task in [semantic_task, *pending_swaps]:
            await stop_task(task)
        if knowledge is not None and loaded is not None and knowledge.current is loaded:
            note_semantic_missing(loaded, args)  # fastembed import failed during this call
    display.status(_finished_status(args), state="stopped")


def _finished_status(args: argparse.Namespace) -> str:
    """The status line for a pipeline that ended on its own."""
    return "replay finished" if args.replay is not None else "capture ended"


# Errors whose message is our own wording (no secrets) and useful on the start screen; any
# other error shows its type there, with the details in the terminal.
SHOWN_ERRORS = (SettingError, BriefError, PackageError, ProfileError, SourcesError)
START_HINT = "press Start for a new call"


def audio_label(args: argparse.Namespace) -> str:
    """The start screen's audio line: the replay file or the selected devices."""
    if args.replay is not None:
        return f"replay: {Path(args.replay).name}"
    mic = f"mic {args.mic_device}" if args.mic_device is not None else "default mic"
    if args.mic_as_customer:
        return f"solo test: {mic} → Customer (rep channel silent)"
    system = (str(args.system_device) if args.system_device is not None
              else 'first "BlackHole" device')
    return f"{mic} → You · {system} → Customer"


def model_label(args: argparse.Namespace) -> str:
    """The preset's label when the models match one, else the model names."""
    for preset in MODEL_PRESETS.values():
        if (preset.writer_model, preset.critic_model) == (args.writer_model, args.critic_model):
            return f"{preset.label} ({args.writer_model})"
    return f"writer {args.writer_model} · critic {args.critic_model}"


# Key of `UiCalls.info`'s Home view data (overrides, defaults), taken out on the loop thread.
SETTINGS_VIEW_KEY = "_settings_view"
# Key of `UiCalls.info`'s docs check data (`docs_check_meta`), combined on the loop thread with
# the running check (`docs_line`).
DOCS_VIEW_KEY = "_docs_view"


def _local_time(at: Any, fmt: str) -> str:
    try:
        return datetime.fromtimestamp(float(at)).strftime(fmt)
    except (TypeError, ValueError, OverflowError, OSError):
        return ""


def docs_check_meta(cache_dir: Path) -> dict[str, Any]:
    """The docs cache's last finished check, from its manifest (blocking: reads files):
    `checked` (local date + time, "" if never), `changed` (docs pages changed by it, None if
    unknown), `docs_from` (date the docs content last changed, "" if unknown) and `date` (the
    newest cached page's date, "" if nothing is cached)."""
    folder = Path(cache_dir) / f"docs-{DOCS_CACHE_VERSION}"
    entry = DocsCache(Path(cache_dir)).manifest() or {}
    changed = entry.get("changed")
    return {
        "checked": _local_time(entry.get("refreshed_at"), "%Y-%m-%d %H:%M"),
        "changed": changed if isinstance(changed, int) and not isinstance(changed, bool)
        else None,
        "docs_from": _local_time(entry.get("changed_at"), "%Y-%m-%d"),
        "date": docs_cache_date(folder) or "",
    }


def docs_line(
    meta: Mapping[str, Any], running: str = "", error: str = ""
) -> tuple[str, str]:
    """(the start screen's Docs line, its warning or ""): checking…, last checked + pages
    changed + docs from, else the cache date; the last check's error while none runs."""
    parts = ["checking for changed pages…"] if running else []
    if meta.get("checked"):
        parts.append(f"last checked {meta['checked']}")
        changed = meta.get("changed")
        if changed is not None:
            parts.append("no pages changed" if changed == 0 else
                         f"{changed} page{'' if changed == 1 else 's'} changed")
        if meta.get("docs_from"):
            parts.append(f"docs from {meta['docs_from']}")
    elif meta.get("date"):
        parts.append(f"docs cache from {meta['date']}, not checked yet")
    else:
        parts.append("docs not cached yet: fetched at Start")
    warning = f"last docs check failed: {error}" if error and not running else ""
    return " · ".join(parts), warning


def brief_label(args: argparse.Namespace) -> str:
    """The start screen's brief line ('' without a brief). A `--brief` file is read again at
    every Start; `--brief-text` can only be the text given at launch."""
    if getattr(args, "brief", None) is not None:
        return f"{Path(args.brief).name}, read again at each Start"
    if getattr(args, "brief_text", None) is not None:
        return "brief from launch (--brief-text), same for every call"
    return ""


def strictness_label(min_score: int) -> str:
    for label, score in STRICTNESS.values():
        if score == min_score:
            return f"{label} (critic score ≥ {min_score})"
    return f"critic score ≥ {min_score}"


class UiCalls:
    """The calls of the card window / browser page (T64): one call per Start.

    Every Start re-reads the settings file and the keys (env first, then Keychain) and
    resolves the flags again from the launch arguments (`base`, as parsed, before any
    settings were applied), then runs `run` with a KnowledgeCache shared by all Starts. The
    `controller` (CallController) guards Start/Stop and turns a failed call into a start-screen
    error. `display` (WebDisplay) is set before `run_app`.
    """

    def __init__(
        self,
        base: argparse.Namespace,
        *,
        environ: Mapping[str, str],
        store: SettingsStore,
        keystore: KeyStore,
        settings: SettingsService | None = None,
        keys_service: KeysService | None = None,
        autostart: bool = False,
        pdf_loader: Callable[[], Any] = quartz_pdf_extractor,
        user_dir: Path | None = None,
    ) -> None:
        self.base = base
        self.environ = environ
        self.store = store
        self.keystore = keystore
        self.settings = settings
        self.keys_service = keys_service or KeysService(keystore, environ)
        self.autostart = autostart
        self.display: WebDisplay | None = None
        self.knowledge = KnowledgeCache()
        self.keys: dict[str, str] = {}  # the last call's keys, only to redact errors
        self.first_end: asyncio.Future[str] | None = None  # --autostart: the first call ended
        self.controller = CallController(self.start_call, info=self.info,
                                         apply_info=self.apply_info,
                                         describe_error=self.describe_error,
                                         on_end=self._on_end)
        # The user's own knowledge (T65): uploaded files and added approved URLs, user level.
        self.knowledge_root = knowledge_root(environ, user_dir)
        # "Sync FAQ now" (T66): the next Start's package FAQ from Notion, read-only token.
        self.faq_sync = FaqSyncService(target=self.faq_target, token=self.notion_token,
                                       token_set=self.notion_token_set)
        self.knowledge_service = KnowledgeService(
            self.knowledge_root, package=self.upload_package, docs_status=self.docs_status,
            refresh=self.refresh_docs, known_urls=self.known_urls, write_page=self.cache_page,
            pdf_loader=pdf_loader, faq=self.faq_sync,
        )
        self.knowledge.docs.on_change = self._docs_changed
        # Recent sessions (T67): the folder the session log writes to; links clickable only
        # if on the allowlist the next Start would use; no deletes while a call runs.
        self.sessions_service = SessionsService(
            Path(SESSIONS_DIR), allowlist=self.current_allowlist,
            busy=lambda: self.controller.running,
        )
        self.faq_sync.on_change = self.knowledge_service.changed
        self.faq_sync.show = self._faq_status

    # ---------- per Start ----------

    def resolve(
        self, *, brief: bool = True
    ) -> tuple[argparse.Namespace, dict[str, str], dict[str, Any]]:
        """(the call's args, overrides, setting defaults) from the launch flags + the settings
        file as saved now (blocking file reads: run in a thread). With `brief`, a `--brief`
        file is read again (BriefError if it can't be used now); `--brief-text` is the launch
        text. Assigns nothing shared: the caller applies the overrides and defaults to the
        Home view on the loop thread (`apply_settings_view`)."""
        args = copy.deepcopy(self.base)
        args.user_knowledge_dir = self.knowledge_root
        args.docs_check_after_s = START_CHECK_AFTER_S  # check for changed pages per Start
        user = self.store.load()
        overridden = settings_overrides(args, self.environ)
        package = resolve_user_package(args, user, default_packages_dir(),
                                       default_profiles_dir())
        apply_package(args, package, self.environ, user)
        if args.notes_dir is not None and not Path(args.notes_dir).is_dir():
            raise SettingError(f"notes directory not found: {args.notes_dir}")
        if brief and getattr(args, "brief", None) is not None:
            args.brief_notes, args.brief_edits = load_brief_counted(args)
        return args, overridden, dict(setting_defaults(package.profile))

    def apply_settings_view(
        self, overridden: Mapping[str, str], defaults: Mapping[str, Any]
    ) -> None:
        """Update the Home view's overrides and defaults (on the loop thread only)."""
        if self.settings is not None:
            self.settings.overridden = dict(overridden)
            self.settings.defaults = dict(defaults)

    async def start_call(self) -> None:
        """One call (the controller runs it as a task; Stop cancels it)."""
        display = self.display
        assert display is not None, "set UiCalls.display before starting a call"
        display.new_call()
        args, overridden, defaults = await asyncio.to_thread(self.resolve)
        self.apply_settings_view(overridden, defaults)
        if self.settings is not None:
            self.settings.current = current_settings(args)
        self.keys = {}
        self.keys = await asyncio.to_thread(read_keys, self.environ, self.keystore)
        await run(args, self.keys, display, on_transcript=display.transcript,
                  knowledge=self.knowledge)

    def describe_error(self, exc: BaseException) -> str:
        """Print the error (redacted) to stderr; the start screen's one-line message."""
        _error(exc, self.keys, bool(getattr(self.base, "verbose", 0)))
        if self.display is not None:
            self.display.status(f"error: {type(exc).__name__}", state="error")
        if isinstance(exc, MissingKeysError):
            labels = ", ".join(KEY_LABELS.get(name, name) for name in exc.names)
            return f"missing API key: {labels} — add it in Settings → Keys (gear), then Start"
        return self.shown_message(exc)

    def shown_message(self, exc: BaseException) -> str:
        if isinstance(exc, SHOWN_ERRORS):
            return _redact(" ".join(str(exc).split()), self.keys)[:200]
        return f"{type(exc).__name__} (details in the terminal)"

    def _on_end(self, result: str) -> None:
        first = self.first_end
        if first is not None and not first.done():
            first.set_result(result)
            if result != STOPPED:
                return  # --autostart: the app exits now
        if self.display is not None and result != FAILED:
            ended = "call stopped" if result == STOPPED else _finished_status(self.base)
            self.display.status(f"{ended} — {START_HINT}", state="stopped")

    # ---------- start screen ----------

    def info(self) -> dict[str, Any]:
        """The start screen's status (blocking: the controller runs it in a thread). Key
        presence only, never a value. Shares nothing with the loop thread: the Home view's
        overrides and defaults come back under SETTINGS_VIEW_KEY for `apply_info`."""
        try:
            args, overridden, defaults = self.resolve(brief=False)
        except Exception as exc:
            return {"error": self.shown_message(exc)}
        package = args.knowledge_package
        faq = read_faq(package.faq_path) if package.faq_path is not None else None
        faq_lines = faq_status(package, faq)
        self.keys_service.refresh()
        rows = self.keys_service.snapshot()["keys"]
        missing = [row["label"] for row in rows if row["name"] in KEY_VARS and not row["set"]]
        docs = docs_check_meta(Path(args.cache_dir))
        return {
            "package": package.name,
            "faq": faq_lines[0],
            "faq_warning": " ".join(faq_lines[1:]),
            "docs": docs_line(docs)[0],
            DOCS_VIEW_KEY: docs,
            "knowledge": ("loaded, reused at Start" if self.knowledge.matches(args)
                          else "loaded at Start"),
            "keys": [{"name": row["name"], "label": row["label"], "set": row["set"],
                      "source": row["source"], "required": row["name"] in KEY_VARS}
                     for row in rows],
            "keys_missing": missing,
            "audio": audio_label(args),
            "model": model_label(args),
            "strictness": strictness_label(args.min_score),
            "debug": bool(args.debug),
            "session_log": bool(getattr(args, "session_log", False)),
            "brief": brief_label(self.base),
            "overridden": overridden,
            SETTINGS_VIEW_KEY: {"overridden": overridden, "defaults": defaults},
        }

    def apply_info(self, info: dict[str, Any]) -> dict[str, Any]:
        """On the loop thread, with `info`'s result: update the Home view's overrides and
        defaults, and return the start screen's status without them."""
        info = dict(info)
        view = info.pop(SETTINGS_VIEW_KEY, None)
        if isinstance(view, dict):
            self.apply_settings_view(view["overridden"], view["defaults"])
        docs = info.pop(DOCS_VIEW_KEY, None)
        if isinstance(docs, dict):
            state = self.knowledge.docs
            info["docs"], info["docs_warning"] = docs_line(docs, state.running, state.error)
        return info

    def _docs_changed(self) -> None:
        """A docs check started, printed a line or ended (loop thread): update the Knowledge
        section and the start screen's Docs line."""
        self.knowledge_service.changed()
        self.controller.refresh()

    # ---------- Knowledge section (T65) ----------

    def upload_package(self) -> str:
        """The package the next Start uses (its uploaded files folder). Blocking."""
        return resolve_user_package(self.base, self.store.load(), default_packages_dir(),
                                    default_profiles_dir()).name

    def faq_target(self) -> SyncTarget:
        """The package the next Start uses, its Notion FAQ data source (the local
        data/faq_sync.toml, else package.toml) and faq.json. Blocking."""
        package = resolve_user_package(self.base, self.store.load(), default_packages_dir(),
                                       default_profiles_dir())
        source, missing = faq_sync_source(package)
        return SyncTarget(package.name, source, package.faq_path, missing)

    def notion_token(self) -> str:
        """NOTION_TOKEN at sync time: env first, then Keychain ("" if neither). Blocking."""
        return read_key(NOTION_TOKEN_NAME, self.environ, self.keystore)[0]

    def notion_token_set(self) -> bool:
        """Whether a Notion token is set (presence only, never the value). Blocking."""
        return any(row["name"] == NOTION_TOKEN_NAME and row["set"]
                   for row in self.keys_service.snapshot()["keys"])

    def _faq_status(self, line: str) -> None:
        if self.display is not None:
            self.display.status(line)

    def known_urls(self) -> tuple[set[str], set[str]]:
        """(approved, not customer-safe) URLs of the sources file the next Start uses. Blocking."""
        args = self.resolve(brief=False)[0]
        return ({source.url for source in load_sources(args.sources)},
                set(load_unsafe_urls(args.sources)))

    def current_allowlist(self) -> Callable[[str], bool]:
        """The approved-URL check of the sources the next Start uses (sources.csv + the
        user's added URLs). Blocking."""
        return Allowlist(approved_sources(self.resolve(brief=False)[0])).is_allowed

    def cache_page(self, url: str, text: str) -> None:
        """Keep an added docs page in the docs cache (the next Start needn't fetch it)."""
        DocsCache(Path(self.base.cache_dir)).write(url, text)

    def docs_status(self) -> dict[str, Any]:
        """The Knowledge section's docs lines (blocking: reads the docs cache folder): cache
        version and date, docs pages (+ how many are cached), when the last full check
        finished, and the running / last background check."""
        view: dict[str, Any] = {"version": DOCS_CACHE_VERSION, **self.knowledge.docs.view()}
        try:
            args = self.resolve(brief=False)[0]
            sources = approved_sources(args)
        except Exception as exc:
            view["error"] = self.shown_message(exc)
            return view
        cache = DocsCache(Path(args.cache_dir))
        urls = list(dict.fromkeys(s.url for s in sources if is_docs_url(s.url)))
        view.update({
            "pages": len(urls),
            "cached": sum(1 for url in urls if cache.page_path(url).is_file()),
            **docs_check_meta(Path(args.cache_dir)),
        })
        return view

    def refresh_docs(self, kind: str = "manual") -> str:
        """Refresh docs (the Knowledge section's button, or `check_docs_at_launch`; loop
        thread): refetch every docs page in the background. "" when started, else why not.
        Never blocks Start or a call: the running call keeps its index; the next Start uses
        the refreshed pages."""
        docs = self.knowledge.docs
        if docs.running:
            return "a docs check is already running"
        docs.track(asyncio.create_task(self._refresh_docs(kind)), kind)
        return ""

    def check_docs_at_launch(self) -> str:
        """The check at app launch (loop thread): every launch, whatever the cache age, in the
        background (Start stays usable). Off with --no-auto-refresh / `auto_refresh = false`
        and with --refresh-sources (the first Start refetches every page anyway)."""
        return self.refresh_docs("launch")

    def _swap_docs(
        self, kept: Knowledge | None, unswapped: list[DocsIndex]
    ) -> Callable[[DocsIndex], None]:
        """The check's `swap`: into `kept` (the knowledge loaded when the check started) if it
        is still the current one; else the index goes to `unswapped` and `_mark_outdated`
        decides, once the check is done, whether the next Start loads the knowledge again."""
        def swap(index: DocsIndex) -> None:
            if kept is not None and self.knowledge.current is kept:
                kept.swap_index(index)
            else:
                unswapped.append(index)

        return swap

    def _mark_outdated(self, index: DocsIndex, outcome: RefreshOutcome | None) -> None:
        """A check that couldn't swap its index into the knowledge: mark it outdated only if
        docs pages changed (unknown counts as changed) or its extra sources differ from the
        knowledge loaded now. A check started with no knowledge loaded sees every extra section
        as changed; with 0 changed pages and the same extras, nothing is outdated. With no
        knowledge loaded now, marking is harmless (the next Start loads anyway) and covers a
        load still running."""
        now = self.knowledge.current
        pages_changed = outcome is None or outcome.changed > 0
        if pages_changed or now is None or _extra_chunks(index) != _extra_chunks(now.index):
            self.knowledge.outdated = True

    async def _refresh_docs(self, kind: str = "manual") -> None:
        display = self.display
        docs = self.knowledge.docs
        status = docs.status(display.status if display is not None else (lambda line: None))
        started = time.time()
        try:
            args = (await asyncio.to_thread(self.resolve, brief=False))[0]
            if kind == "launch" and (args.refresh_sources
                                     or not getattr(args, "auto_refresh", True)):
                return
            sources = await asyncio.to_thread(approved_sources, args)
            kept = self.knowledge.current
            current = kept.index if kept is not None else DocsIndex([])
            unswapped: list[DocsIndex] = []
            swap = self._swap_docs(kept, unswapped)
            deadline = max(args.fetch_deadline, REFRESH_DEADLINE_S)
            outcome = await refresh_docs(
                sources, cache_dir=args.cache_dir, current=current, swap=swap, status=status,
                deadline_s=deadline, stale_after_s=LAUNCH_CHECK_AFTER_S, load=load_docs_index,
                load_extra=extra_sources_loader(args, sources, refresh=True,
                                                deadline_s=deadline),
            )
            if unswapped:
                self._mark_outdated(unswapped[-1], outcome)
            if outcome is None and docs.at < started:  # nothing cached yet: no line
                status("docs not cached yet: they are fetched at the next Start")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("docs refresh failed: %s", type(exc).__name__)
            status(f"{REFRESH_FAILED}: {self.shown_message(exc)}")

    async def close(self) -> None:
        """The app is closing: stop a running call, docs refresh and FAQ sync, then drop the kept
        knowledge."""
        await self.controller.shutdown()
        await stop_task(self.knowledge.docs.task)
        await self.faq_sync.close()
        self.knowledge.close()


async def run_app(
    calls: UiCalls,
    open_page: Callable[[str], Any] | None = None,
    autostart: bool = False,
) -> None:
    """--ui browser/window: start the local card page server, open the page on the start
    screen, and run calls on Start / Stop until the page or window is closed (or Ctrl-C).

    The server starts first so the page can connect at once; it is closed on exit, Ctrl-C or
    error, after any running call has stopped. `open_page(url)` shows the page (default: the
    default browser). With `autostart` the first call starts right away and the app returns
    when that call ends on its own or fails (a Stop pressed during it keeps the app open).
    """
    display = calls.display
    assert display is not None, "set UiCalls.display before run_app"
    server = display.server
    calls.controller.on_change = server.broadcast_app
    service = getattr(calls, "knowledge_service", None)
    if service is not None:
        service.on_change = server.broadcast_knowledge
        service.preload()  # PDFKit import in a worker thread, never on the loop
    await server.start()
    try:
        calls.controller.refresh()
        launch_check = getattr(calls, "check_docs_at_launch", None)
        if launch_check is not None:
            launch_check()  # background: the start screen and Start stay usable
        print(f"card page: {server.url}", flush=True)  # local only; the token is per run
        await asyncio.to_thread(open_page or webbrowser.open, server.url)
        if autostart:
            calls.first_end = asyncio.get_running_loop().create_future()
            calls.controller.start()
            if await calls.first_end != STOPPED:
                return
        else:
            display.status("ready — press Start when the call begins")
        await asyncio.Future()  # until the page/window is closed or Ctrl-C
    finally:
        # Nested, so a second cancel arriving while the call stops still closes the server.
        try:
            await calls.close()
        finally:
            await server.close()


def check_ui(ui: str) -> str | None:
    """A one-line usage error if the chosen UI can't run here, else None."""
    if ui != "window":
        return None
    if importlib.util.find_spec("webview") is None:
        return UI_INSTALL_HINT
    try:
        import_webview()
    except ImportError:  # installed but broken (e.g. a missing pyobjc framework)
        return UI_INSTALL_HINT
    return None


def run_window(
    args: argparse.Namespace, calls: UiCalls, terminal: TerminalDisplay
) -> tuple[WebDisplay, bool]:
    """--ui window: the floating window on this (main) thread, the app (page server + calls)
    in a background thread with its own event loop (see `run_app`).

    Returns the display and True if the user stopped the app (window/close button/Ctrl-C).
    The window look set in the Home view (applies now) is mirrored to WINDOW_PREFS, which the
    window reads for its page URL at the next start. The Home view's settings and keys
    services, if any, are `args.settings_service` / `args.keys_service` (set by `main`).
    """
    window = FloatingWindow(prefs_path=WINDOW_PREFS)
    settings = getattr(args, "settings_service", None)

    def on_settings(changed: dict[str, Any]) -> None:
        mode, opacity = changed.get("window_mode"), changed.get("window_opacity")
        if mode is not None and opacity is not None:
            window.save_prefs(mode, opacity)

    server = EventServer(
        on_close=window.close, on_collapse=window.collapse, on_prefs=window.save_prefs,
        settings=settings, on_settings=on_settings, keys=getattr(args, "keys_service", None),
        calls=calls.controller, knowledge=calls.knowledge_service,
        sessions=getattr(calls, "sessions_service", None),
    )
    display = WebDisplay(server, echo=terminal.status)
    calls.display = display
    stopped = window.run(
        lambda: run_app(calls, open_page=window.page_ready,
                        autostart=bool(getattr(args, "autostart", False)))
    )
    return display, stopped


def run_browser(args: argparse.Namespace, calls: UiCalls, terminal: TerminalDisplay) -> WebDisplay:
    """--ui browser: the card page in the default browser; the page's close button (or
    Ctrl-C) stops the app. Raises KeyboardInterrupt on Ctrl-C."""
    closed: list[bool] = []

    async def main() -> None:
        task = asyncio.current_task()
        assert task is not None

        def close() -> None:  # the page's close button
            # Once only, like FloatingWindow.request_stop: a second cancel would interrupt
            # the running call's cleanup while the app shuts down.
            if closed:
                return
            closed.append(True)
            task.cancel()

        server = EventServer(on_close=close, settings=getattr(args, "settings_service", None),
                             keys=getattr(args, "keys_service", None), calls=calls.controller,
                             knowledge=calls.knowledge_service,
                             sessions=getattr(calls, "sessions_service", None))
        calls.display = WebDisplay(server, echo=terminal.status)
        try:
            await run_app(calls, autostart=bool(getattr(args, "autostart", False)))
        except asyncio.CancelledError:
            if not closed:
                raise  # Ctrl-C: asyncio.run turns it into KeyboardInterrupt

    asyncio.run(main())
    if calls.display is None:  # never started
        return WebDisplay(EventServer(), echo=terminal.status)
    if closed:
        calls.display.status("stopped")
    return calls.display


def run_terminal(args: argparse.Namespace, keystore: KeyStore) -> int:
    """--ui terminal: read the keys, run one call now, exit (unchanged by the start screen)."""
    try:
        keys = read_keys(os.environ, keystore)
    except MissingKeysError as exc:
        print(f"{PROG}: error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    display = TerminalDisplay()
    # --live: the one call checks the docs for changed pages in the background once it is
    # listening, at every launch. --replay keeps the 7-day rule (no full refetch per replay
    # run, so replay latency checks stay clean).
    args.docs_check_after_s = (STALE_AFTER_S if args.replay is not None
                               else LAUNCH_CHECK_AFTER_S)
    try:
        asyncio.run(run(args, keys, display))
    except KeyboardInterrupt:
        display.status("stopped")
        return EXIT_OK
    except Exception as exc:
        _error(exc, keys, args.verbose)
        return EXIT_ERROR
    return EXIT_OK


def run_ui(
    args: argparse.Namespace,
    base: argparse.Namespace,
    store: SettingsStore,
    keystore: KeyStore,
    overridden: Mapping[str, str],
) -> int:
    """--ui window/browser: the start screen app. Keys are not needed to open it (Start is
    disabled until they are set). Exit 0 when the user closes it (or Ctrl-C), 1 if the last
    call failed (or the app itself could not run)."""
    terminal = TerminalDisplay()
    args.settings_service = make_settings_service(
        args, store, overridden, package_infos(default_packages_dir(), default_profiles_dir())
    )
    args.keys_service = KeysService(keystore, os.environ)
    calls = UiCalls(base, environ=os.environ, store=store, keystore=keystore,
                    settings=args.settings_service, keys_service=args.keys_service,
                    autostart=bool(args.autostart), user_dir=getattr(args, "user_dir", None))
    display: Display = terminal
    try:
        if args.ui == "browser":
            display = run_browser(args, calls, terminal)
        else:
            display, stopped = run_window(args, calls, terminal)
            if stopped:
                display.status("stopped")
    except KeyboardInterrupt:
        display.status("stopped")
    except Exception as exc:
        _error(exc, calls.keys, args.verbose)
        return EXIT_ERROR
    return EXIT_ERROR if calls.controller.last == FAILED else EXIT_OK


def user_folder(environ: Mapping[str, str]) -> Path | None:
    """The user-level folder (settings, own knowledge), after the old-name checks.

    Prints a deprecation note per old ``DG_LINK_HELPER_*`` env var that is set. When the
    settings or knowledge folder isn't overridden by env, moves the folder saved under the old
    name to the new one (one status line); never fails. None = both are overridden by env.
    """
    for note in legacy_env_notes(environ):
        print(f"{PROG}: note: {note}", file=sys.stderr)
    if env_value(environ, SETTINGS_ENV) and env_value(environ, KNOWLEDGE_ENV):
        return None
    return migrate_app_dir(lambda line: print(f"{PROG}: {line}", file=sys.stderr))


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run. Exit 0 ok/Ctrl-C/window closed, 1 runtime error (or, with
    --ui window/browser, the last call failed), 2 usage error or (terminal UI) missing keys."""
    parser = build_parser()
    args = parser.parse_args(argv)
    check_args(parser, args)
    configure_logging(args.verbose)
    if args.list_devices:
        try:
            return list_devices()
        except Exception as exc:
            _error(exc, {}, args.verbose)
            return EXIT_ERROR
    if args.list_profiles:
        return list_profiles(default_profiles_dir())
    if args.list_packages:
        return list_packages(default_packages_dir(), default_profiles_dir())
    args.user_dir = user_folder(os.environ)
    store = SettingsStore(settings_path(os.environ, args.user_dir), environ=os.environ)
    user = store.load()  # never raises; bad values are warnings
    # uploaded files, added URLs (T65)
    args.user_knowledge_dir = knowledge_root(os.environ, args.user_dir)
    base = copy.deepcopy(args)  # the launch flags; each Start applies the settings again
    overridden = settings_overrides(args, os.environ)
    try:
        package = resolve_user_package(args, user, default_packages_dir(),
                                       default_profiles_dir())
        apply_package(args, package, os.environ, user)
    except (PackageError, ProfileError, SettingError) as exc:
        _error(exc, {}, False)
        return EXIT_USAGE
    if args.notes_dir is not None and not Path(args.notes_dir).is_dir():
        print(f"{PROG}: error: notes directory not found: {args.notes_dir}", file=sys.stderr)
        return EXIT_USAGE
    try:
        args.brief_notes, args.brief_edits = load_brief_counted(args)
    except BriefError as exc:
        print(f"{PROG}: error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    base.brief_notes, base.brief_edits = args.brief_notes, args.brief_edits
    ui_error = check_ui(args.ui)
    if ui_error is not None:
        print(f"{PROG}: error: {ui_error}", file=sys.stderr)
        return EXIT_USAGE
    keystore = make_keychain()
    if args.ui == "terminal":
        return run_terminal(args, keystore)
    return run_ui(args, base, store, keystore, overridden)
