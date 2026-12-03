"""API keys in the macOS login Keychain (T63), entered from the Home view's Keys section.

Each key is a generic password: service ``live-answer-assist``, account = the key name
(``ANTHROPIC_API_KEY``, ``DEEPGRAM_API_KEY``, ``NOTION_TOKEN``). Stored and read with the
``security`` command-line tool that ships with macOS (no new dependency).

Keeping values off argv: ``security add-generic-password -w VALUE`` would put the key on the
command line, where ``ps`` shows it to every local user. Instead ``SecurityKeychain.set`` runs
``security -i`` (interactive mode, which reads commands from stdin) and writes the
``add-generic-password ... -X <hex>`` command to its stdin: the value never appears in any
process's argv. ``security -i`` exits 0 even when a command fails, so every write is read back
and compared. Reading (``find-generic-password -w``) prints the value on stdout, captured by a
pipe; only its account and service names are on argv. The Keys section only needs set / not set,
so `has` runs ``find-generic-password`` WITHOUT ``-w`` (exit 0 = present, 44 = not found): the
value is never pulled into this process just to show a status.

Old name: keys saved before the rename live under service ``dg-link-helper``. ``get`` falls back
to that service when the new one has no such key, copies the value to the new service, and only
after the copy is read back and verified deletes the old entry. The migration never overwrites
(it writes without ``-U``) or deletes an existing new-service entry: the user may have saved a key
there meanwhile, and if so that key is used and the old entry is kept. If the copy fails or reads
back wrong, the old entry stays and its value is used for this read; a mismatched copy is left
in place and wins on later reads: re-enter the key in Settings to fix it. ``has`` sees both
services; ``delete`` removes both.

Never log, print or raise a key value: every error here names the key at most, never the value,
and is raised without the underlying subprocess exception (which can carry its output).

Precedence (resolved in cli.py): an environment variable wins over the Keychain. Keys are read
again at every Start (window / browser page), so a key saved mid-call is used from the next
Start (the engine gets keys as constructor arguments when a call starts).

Stdlib only; imports nothing from the engine, capture or display. The web display reaches it
through the ``KeysService`` object cli.py injects into the server.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

SERVICE = "live-answer-assist"
LEGACY_SERVICE = "dg-link-helper"  # before the rename; read, migrated, then removed
KEY_LABELS: dict[str, str] = {
    "ANTHROPIC_API_KEY": "Anthropic",
    "DEEPGRAM_API_KEY": "Deepgram",
    "NOTION_TOKEN": "Notion",
}
KEY_NAMES = tuple(KEY_LABELS)
MAX_KEY_LENGTH = 512
TIMEOUT_S = 10.0
SOURCE_ENV, SOURCE_KEYCHAIN = "env", "keychain"
APPLIES = "next_call"  # keys are read again at every Start (constructor args of the call)
# `security find-generic-password` exit status when there is no such item.
NOT_FOUND = 44
# `security add-generic-password` (without -U) exit status when the item already exists.
DUPLICATE = 45

log = logging.getLogger("live_answer_assist.keychain")
# The subprocess runner; tests replace it (or inject `runner`) so nothing ever runs `security`.
_run = subprocess.run


class KeychainError(RuntimeError):
    """The Keychain can't be used or a read/write failed (message never contains a value)."""


class InvalidKeyError(ValueError):
    """A key name or value is not allowed (message never contains the value)."""


class KeyStore(Protocol):
    """What cli.py and KeysService need from a key store (tests inject a fake)."""

    def available(self) -> bool: ...

    def get(self, name: str) -> str | None: ...

    def has(self, name: str) -> bool: ...

    def set(self, name: str, value: str) -> None: ...

    def delete(self, name: str) -> None: ...


def check_name(name: Any) -> str:
    """`name` if it is one of KEY_NAMES; InvalidKeyError otherwise (never echoes it)."""
    if not isinstance(name, str) or name not in KEY_LABELS:
        raise InvalidKeyError("unknown key")
    return name


def check_value(value: Any) -> str:
    """The key with surrounding whitespace removed, if its shape is plausible.

    Non-empty, at most MAX_KEY_LENGTH characters, printable ASCII with no spaces or control
    characters. InvalidKeyError (never echoing the value) otherwise.
    """
    if not isinstance(value, str):
        raise InvalidKeyError("key must be text")
    value = value.strip()
    if not value:
        raise InvalidKeyError("key is empty")
    if len(value) > MAX_KEY_LENGTH:
        raise InvalidKeyError(f"key is too long (max {MAX_KEY_LENGTH} characters)")
    if not all("\x21" <= ch <= "\x7e" for ch in value):
        raise InvalidKeyError("key contains spaces, control or non-ASCII characters")
    return value


class SecurityKeychain:
    """The login Keychain through ``/usr/bin/security`` (see module docstring)."""

    def __init__(
        self,
        *,
        service: str = SERVICE,
        legacy_service: str | None = LEGACY_SERVICE,
        runner: Callable[..., Any] | None = None,
        which: Callable[[str], str | None] | None = None,
        platform: str = sys.platform,
    ) -> None:
        self.service = service
        self.legacy_service = legacy_service if legacy_service != service else None
        self._runner = runner
        self._which = which
        self._platform = platform

    def _security(self) -> str | None:
        if self._platform != "darwin":
            return None
        return (self._which or shutil.which)("security")

    def available(self) -> bool:
        return self._security() is not None

    def _call(self, args: Sequence[str], stdin: str | None = None) -> Any:
        """Run security with `args`; KeychainError (no subprocess details) if it can't run."""
        tool = self._security()
        if tool is None:
            raise KeychainError("macOS Keychain not available")
        runner = self._runner or _run
        try:
            return runner([tool, *args], input=stdin, capture_output=True, text=True,
                          timeout=TIMEOUT_S, check=False)
        except (OSError, subprocess.SubprocessError):
            raise KeychainError("could not run the security tool") from None

    def _get(self, service: str, name: str) -> str | None:
        done = self._call(["find-generic-password", "-s", service, "-a", name, "-w"])
        if done.returncode == NOT_FOUND:
            return None
        if done.returncode != 0:
            raise KeychainError(f"could not read {name} from the Keychain")
        value = (done.stdout or "").rstrip("\n")
        return value or None

    def get(self, name: str) -> str | None:
        """The stored value, or None if there is none (KeychainError if the read fails).

        Falls back to the old service name and migrates the key (see module docstring).
        """
        check_name(name)
        value = self._get(self.service, name)
        if value is not None or not self.legacy_service:
            return value
        old = self._get(self.legacy_service, name)
        return self._migrate(name, old) if old is not None else None

    def _migrate(self, name: str, value: str) -> str:
        """Copy a key from the old service to the new one; delete the old entry once verified.

        Returns the value to use. Never overwrites or deletes anything under the new service:
        the user may have saved a key there meanwhile. On any failure the old entry stays.
        """
        failed = "could not move %s to the new Keychain entry; using the old one"
        try:
            checked = check_value(value)
        except InvalidKeyError:  # nothing written
            log.warning(failed, name)
            return value
        try:
            code = self._write(name, checked, update=False)  # no -U: never replace
            if code == DUPLICATE:
                current = self._get(self.service, name)
                log.warning("%s was saved under the new Keychain entry meanwhile; using it and "
                            "keeping the old entry", name)
                return current if current is not None else value
            if code != 0 or self._get(self.service, name) != checked:
                log.warning(failed, name)
                return value
        except KeychainError:
            log.warning(failed, name)
            return value
        try:
            self._delete(self.legacy_service or "", name)
        except KeychainError:
            log.warning("moved %s to the new Keychain entry; could not remove the old one", name)
            return value
        log.info("moved %s to the new Keychain entry", name)
        return value

    def _has(self, service: str, name: str) -> bool:
        done = self._call(["find-generic-password", "-s", service, "-a", name])
        if done.returncode == NOT_FOUND:
            return False
        if done.returncode != 0:
            raise KeychainError(f"could not check {name} in the Keychain")
        return True

    def has(self, name: str) -> bool:
        """Whether a key is stored (new or old service), without reading its value (no ``-w``:
        exit 0 / 44)."""
        check_name(name)
        if self._has(self.service, name):
            return True
        return bool(self.legacy_service) and self._has(self.legacy_service or "", name)

    def set(self, name: str, value: str) -> None:
        """Store (or replace) a key; the value goes to `security -i` on stdin, never argv."""
        check_name(name)
        value = check_value(value)
        if self._write(name, value) != 0 or self._get(self.service, name) != value:
            raise KeychainError(f"could not save {name} in the Keychain")

    def _write(self, name: str, value: str, *, update: bool = True) -> int:
        """Run the add command for a checked value; `security`'s exit status.

        `update` adds ``-U`` (replace an existing entry); without it an existing entry is kept
        (exit DUPLICATE).
        """
        flag = "-U " if update else ""
        command = (f"add-generic-password {flag}-s {self.service} -a {name} "
                   f"-X {value.encode('ascii').hex()}\n")
        return self._call(["-i"], stdin=command).returncode

    def _delete(self, service: str, name: str) -> None:
        done = self._call(["delete-generic-password", "-s", service, "-a", name])
        if done.returncode not in (0, NOT_FOUND):
            raise KeychainError(f"could not remove {name} from the Keychain")

    def delete(self, name: str) -> None:
        """Remove a key, under the old service name too (no error if it isn't there)."""
        check_name(name)
        self._delete(self.service, name)
        if self.legacy_service:
            self._delete(self.legacy_service, name)


class NoKeychain:
    """A key store for systems without the Keychain: nothing stored, writes refused."""

    def available(self) -> bool:
        return False

    def get(self, name: str) -> str | None:
        return None

    def has(self, name: str) -> bool:
        return False

    def set(self, name: str, value: str) -> None:
        raise KeychainError("macOS Keychain not available")

    def delete(self, name: str) -> None:
        raise KeychainError("macOS Keychain not available")


def read_key(name: str, environ: Mapping[str, str], store: KeyStore | None) -> tuple[str, str]:
    """(value, source) for a key: env var first, then the Keychain; ("", "") if neither.

    A Keychain read failure is a warning (naming the key only), never an exception.
    """
    value = environ.get(name, "").strip()
    if value:
        return value, SOURCE_ENV
    if store is None or not store.available():
        return "", ""
    try:
        stored = store.get(name)
    except KeychainError as exc:
        log.warning("%s", exc)
        return "", ""
    return (stored.strip(), SOURCE_KEYCHAIN) if stored and stored.strip() else ("", "")


class KeysService:
    """The Keys section the web display uses (injected by cli.py).

    `snapshot()` reports each key as set / not set and where it comes from, never a value;
    `set`/`clear` validate and write the Keychain. Values are never kept here. `environ` is
    the run's environment (only checked for non-empty names, values are never read out).
    """

    def __init__(self, store: KeyStore, environ: Mapping[str, str]) -> None:
        self.store = store
        self._env_set = {name for name in KEY_NAMES if environ.get(name, "").strip()}
        self._in_keychain: dict[str, bool] | None = None  # filled on first snapshot

    def _load(self) -> dict[str, bool]:
        if self._in_keychain is None:
            found: dict[str, bool] = {}
            available = self.store.available()
            for name in KEY_NAMES:
                try:
                    found[name] = available and self.store.has(name)
                except KeychainError as exc:
                    log.warning("%s", exc)
                    found[name] = False
            self._in_keychain = found
        return self._in_keychain

    def refresh(self) -> None:
        """Forget the cached Keychain status (re-checked on the next snapshot, e.g. at Start)."""
        self._in_keychain = None

    def snapshot(self) -> dict[str, Any]:
        in_keychain = self._load()
        keys = []
        for name, label in KEY_LABELS.items():
            env = name in self._env_set
            source = SOURCE_ENV if env else (SOURCE_KEYCHAIN if in_keychain[name] else "")
            keys.append({"name": name, "label": label, "set": bool(source), "source": source,
                         "in_keychain": in_keychain[name]})
        return {"available": self.store.available(), "applies": APPLIES, "keys": keys}

    def set(self, name: Any, value: Any) -> None:
        """Validate and store; InvalidKeyError / KeychainError name the key at most."""
        name = check_name(name)
        value = check_value(value)
        if not self.store.available():
            raise KeychainError("macOS Keychain not available")
        self.store.set(name, value)
        self._load()[name] = True

    def clear(self, name: Any) -> None:
        name = check_name(name)
        if not self.store.available():
            raise KeychainError("macOS Keychain not available")
        self.store.delete(name)
        self._load()[name] = False
