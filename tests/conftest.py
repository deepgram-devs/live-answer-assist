"""Shared pytest fixtures.

Knowledge packages: the real `packages/<name>/data/` holds internal FAQ content (gitignored) once
the FAQ is synced. Tests must never read it, and their output must not depend on whether it
exists, so every test sees a copy of the committed `package.toml` files with no data.
Tests that need FAQ data build their own fixture package.

Background docs refresh (at Start, and at app launch): no test starts it unless it requests
`allow_auto_refresh`, so a docs cache can never make a test fetch pages over the network.
"""

from __future__ import annotations

import os
import shutil
import wave
from pathlib import Path
from typing import Any

import pytest

from live_answer_assist import cli, keychain, packages, settings_store
from live_answer_assist.engine.docs_index import Chunk, DocsIndex, LoadedDocs
from live_answer_assist.eval import scorecard
from live_answer_assist.events import TranscriptEvent
from tests.fakes import FakeKeychain, FakeLlm, critic_json

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def committed_packages_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A packages/ folder with only the committed package.toml files (no data/)."""
    root = tmp_path_factory.mktemp("packages")
    for toml in sorted((REPO / "packages").glob(f"*/{packages.PACKAGE_FILE}")):
        (root / toml.parent.name).mkdir()
        shutil.copy(toml, root / toml.parent.name / packages.PACKAGE_FILE)
    return root


@pytest.fixture(autouse=True)
def _no_real_package_data(monkeypatch: pytest.MonkeyPatch, committed_packages_dir: Path) -> None:
    """Point every packages-dir lookup at the data-free copy."""
    for module in (cli, packages, scorecard):
        monkeypatch.setattr(module, "default_packages_dir", lambda: committed_packages_dir)


@pytest.fixture(autouse=True)
def _redirect_log_in_tmp(monkeypatch: pytest.MonkeyPatch, tmp_path_factory) -> Path:
    """Every test's redirect log goes to a fresh temp folder, never the repo's .cache/."""
    folder = tmp_path_factory.mktemp("redirects") / "redirects"
    monkeypatch.setattr(cli, "REDIRECTS_DIR", folder)
    return folder


@pytest.fixture(autouse=True)
def _session_log_in_tmp(monkeypatch: pytest.MonkeyPatch, tmp_path_factory) -> Path:
    """Every test's session log (--session-log) goes to a fresh temp folder, never .cache/."""
    folder = tmp_path_factory.mktemp("sessions") / "sessions"
    monkeypatch.setattr(cli, "SESSIONS_DIR", folder)
    return folder


@pytest.fixture(autouse=True)
def _settings_in_tmp(monkeypatch: pytest.MonkeyPatch, tmp_path_factory) -> Path:
    """Every test's user settings file (T62) is a fresh temp path, never the real
    ~/Library/Application Support/live-answer-assist/settings.json."""
    path = tmp_path_factory.mktemp("settings") / "live-answer-assist" / "settings.json"
    monkeypatch.setenv("LIVE_ANSWER_ASSIST_SETTINGS", str(path))
    return path


@pytest.fixture(autouse=True)
def _user_knowledge_in_tmp(monkeypatch: pytest.MonkeyPatch, tmp_path_factory) -> Path:
    """Every test's user knowledge folder (T65: uploaded files, added approved URLs) is a fresh
    temp folder, never the real ~/Library/Application Support/live-answer-assist/knowledge."""
    folder = tmp_path_factory.mktemp("user-knowledge") / "knowledge"
    monkeypatch.setenv("LIVE_ANSWER_ASSIST_KNOWLEDGE", str(folder))
    return folder


@pytest.fixture(autouse=True)
def _user_folders_in_tmp(monkeypatch: pytest.MonkeyPatch, tmp_path_factory) -> Path:
    """The old-name folder migration never sees the real ~/Library/Application Support
    folders, and no old-name env var from the shell leaks into a test."""
    root = tmp_path_factory.mktemp("app-support")
    monkeypatch.setattr(settings_store, "APP_DIR", root / "live-answer-assist")
    monkeypatch.setattr(settings_store, "LEGACY_APP_DIR", root / "dg-link-helper")
    for name in list(os.environ):
        if name.startswith(settings_store.OLD_ENV_PREFIX):
            monkeypatch.delenv(name)
    return root


@pytest.fixture(autouse=True)
def _answer_cache_in_tmp(monkeypatch: pytest.MonkeyPatch, tmp_path_factory) -> Path:
    """Every test's answer cache goes to a fresh temp folder, never the repo's .cache/."""
    folder = tmp_path_factory.mktemp("answers") / "answers"
    monkeypatch.setattr(cli, "ANSWERS_DIR", folder)
    return folder


@pytest.fixture(autouse=True)
def fake_keychain(monkeypatch: pytest.MonkeyPatch) -> FakeKeychain:
    """Tests never touch the real macOS Keychain or run `security` (T63): `cli.make_keychain`
    returns an empty in-memory FakeKeychain (this fixture, so tests can fill it), and the real
    adapter's default subprocess runner fails loudly. Tests of `SecurityKeychain` inject a fake
    `runner`."""
    store = FakeKeychain()

    def no_subprocess(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("tests must not run the real security tool")

    monkeypatch.setattr(cli, "make_keychain", lambda: store)
    monkeypatch.setattr(keychain, "_run", no_subprocess)
    return store


# ---------- background docs refresh (T36) ----------

@pytest.fixture(autouse=True)
def _no_background_docs_refresh(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replace `cli.start_docs_refresh` and the window/page's check at launch
    (`UiCalls.check_docs_at_launch`) with no-ops unless the test requests `allow_auto_refresh`."""
    if "allow_auto_refresh" not in request.fixturenames:
        monkeypatch.setattr(cli, "start_docs_refresh", lambda *args, **kwargs: None)
        monkeypatch.setattr(cli.UiCalls, "check_docs_at_launch", lambda self: "")


@pytest.fixture
def allow_auto_refresh() -> None:
    """Opt in to the real `cli.start_docs_refresh` and launch check (use with a fake
    loader/fetcher)."""


# ---------- semantic search (T39) ----------

class _NoRealEmbedder:
    """Stands in for `cli.FastEmbedder`: tests never load or download the real model."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("the real embedding model is not used in tests")


@pytest.fixture(autouse=True)
def _no_real_semantic(monkeypatch: pytest.MonkeyPatch, tmp_path_factory) -> None:
    """Semantic search is off by default in tests, never loads the real model, and its caches
    go to a temp folder. Tests opt in with --semantic and a fake `cli.FastEmbedder`."""
    folder = tmp_path_factory.mktemp("semantic")
    monkeypatch.setattr(cli, "DEFAULT_SEMANTIC", False)
    monkeypatch.setattr(cli, "FastEmbedder", _NoRealEmbedder)
    monkeypatch.setattr(cli, "MODELS_DIR", folder / "models")
    monkeypatch.setattr(cli, "EMBEDDINGS_DIR", folder / "embeddings")


class ScriptedStt:
    """Stands in for DeepgramStt: drains the audio, awaits `action` (if set), yields `events`."""

    events: list[TranscriptEvent] = []
    action: Any = None

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    async def stream(self, audio):
        async for _ in audio:
            pass
        if ScriptedStt.action is not None:
            await ScriptedStt.action()
        for event in ScriptedStt.events:
            yield event


CLI_DIAR = "https://developers.deepgram.com/docs/diarization"
CLI_QUESTION = "Can you send me the diarization docs?"
CLI_CARD = (f"QUESTION: {CLI_QUESTION}\nSAY THIS: Turn on diarization with diarize=true.\n"
            f"DETAILS:\nLINKS:\n- Speaker Diarization — {CLI_DIAR}\nCONFIDENCE: High — none")


@pytest.fixture
def cli_replay(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """A `cli.main` replay with fake keys, LLM, STT and docs loader (no network, no audio).

    State: `argv(*extra)` builds replay args, `index_kwargs` records the docs loader call,
    `stt` is the STT class (set `.action` / `.events`), `question` is the scripted question.
    """
    monkeypatch.setenv("DEEPGRAM_API_KEY", "dg-test-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "an-test-key")
    for name in ("WRITER_MODEL", "CRITIC_MODEL", "WRITER_EFFORT", "CRITIC_EFFORT",
                 "MIN_CRITIC_SCORE"):
        monkeypatch.delenv(name, raising=False)
    llm = FakeLlm(handler=lambda call: (
        critic_json() if "# Card to review" in call.user else CLI_CARD))
    state: dict[str, Any] = {"question": CLI_QUESTION, "stt": ScriptedStt}

    async def fake_load_docs_index(sources, **kw):
        state["index_kwargs"] = kw
        chunk = Chunk(url=CLI_DIAR, title="Speaker Diarization", text="Set diarize=true.",
                      topic="Speech-to-text")
        return LoadedDocs(index=DocsIndex([chunk]),
                          statuses={s.url: "cached" for s in sources}, elapsed_s=0.0)

    ScriptedStt.action = None
    ScriptedStt.events = [TranscriptEvent(speaker="customer", text=CLI_QUESTION,
                                          is_final=True, utterance_end=True)]
    monkeypatch.setattr(cli, "AnthropicLlm", lambda api_key, **kw: llm)
    monkeypatch.setattr(cli, "load_docs_index", fake_load_docs_index)
    monkeypatch.setattr(cli, "DeepgramStt", ScriptedStt)
    wav = tmp_path / "call.wav"
    with wave.open(str(wav), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 3200)  # 0.2 s
    state["argv"] = lambda *extra: [
        "--replay", str(wav), "--sources", str(REPO / "sources.csv"),
        "--cache-dir", str(tmp_path / "cache"), "--no-warmup", *extra,
    ]
    return state
