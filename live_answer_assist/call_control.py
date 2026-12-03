"""Start / Stop of calls for the card window and page (T64).

The window and the browser page open on a start screen; the rep presses Start for each call and
Stop to end it, without quitting the app. `CallController` is the small state machine behind
those buttons: it runs one call at a time as an asyncio task, guards against double Start,
Start while a call is still stopping and Stop when idle, turns a failed call into an error
message for the start screen (never an exception that ends the app), and keeps a cached status
`info` dict for the start screen, refreshed in a worker thread (it may run `security` or read
files).

Generic on purpose: the call itself (`start_call`), the status (`info`) and error wording
(`describe_error`) are injected by cli.py, so this module imports only the stdlib (no engine,
capture or display). The web display reaches it through the `calls` object cli.py injects into
the server (`snapshot`, `start`, `stop`, `refresh`).

Threading: create it anywhere, but call `start`, `stop`, `refresh` and `shutdown` on the event
loop thread that runs the calls.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable
from typing import Any

IDLE, RUNNING, STOPPING = "idle", "running", "stopping"
# How the last call ended ("" before the first call).
FINISHED, STOPPED, FAILED = "finished", "stopped", "error"
BUSY_MESSAGE = "a call is already running"
STOPPING_MESSAGE = "the last call is still stopping; try again in a moment"
IDLE_MESSAGE = "no call is running"

log = logging.getLogger("live_answer_assist.call_control")


def _plain_error(exc: BaseException) -> str:
    return type(exc).__name__


class CallController:
    """Runs one call at a time (see module docstring)."""

    def __init__(
        self,
        start_call: Callable[[], Awaitable[None]],
        *,
        info: Callable[[], dict[str, Any]] | None = None,
        apply_info: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        describe_error: Callable[[BaseException], str] = _plain_error,
        on_change: Callable[[], None] | None = None,
        on_end: Callable[[str], None] | None = None,
    ) -> None:
        self._start_call = start_call
        self._info_fn = info
        # Called on the loop thread with what `info` returned (in its worker thread); returns
        # the dict to keep. Lets the caller update its own state without sharing it across
        # threads.
        self._apply_info = apply_info
        self._describe_error = describe_error
        # Called (on the loop thread) after every state or info change, e.g. to push the new
        # snapshot to the page. Set later by cli.py once the server exists.
        self.on_change = on_change
        # Called with FINISHED / STOPPED / FAILED when a call ends (never during shutdown).
        self.on_end = on_end
        self.state = IDLE
        self.calls = 0  # Starts so far; the page clears its cards when this changes
        self.last = ""
        self.error = ""
        self.info: dict[str, Any] = {}
        self._task: asyncio.Task[None] | None = None
        self._refresh_task: asyncio.Task[None] | None = None
        self._refresh_again = False
        self._closing = False

    # ---------- page contract ----------

    def snapshot(self) -> dict[str, Any]:
        """The start screen's view (cheap: no I/O, the info is cached)."""
        return {"state": self.state, "calls": self.calls, "last": self.last,
                "error": self.error, "info": dict(self.info)}

    def start(self) -> str:
        """Start a call; "" if started, else why not (nothing changes then)."""
        if self._closing:
            return "the app is closing"
        if self.state == RUNNING:
            return BUSY_MESSAGE
        if self.state == STOPPING:
            return STOPPING_MESSAGE
        self.state = RUNNING
        self.calls += 1
        self.error = ""
        task = asyncio.get_running_loop().create_task(self._run_call())
        self._task = task
        # The end of a call is handled in a done callback, not in the coroutine: a Stop that
        # cancels the task before its first step never runs the coroutine body at all.
        task.add_done_callback(self._call_done)
        self._notify()
        return ""

    def stop(self) -> str:
        """Stop the running call; "" if stopping, else why not. The task is cancelled once
        (a second cancel would interrupt its cleanup)."""
        if self.state == STOPPING:
            return ""  # already stopping: nothing more to do
        if self.state != RUNNING or self._task is None:
            return IDLE_MESSAGE
        self.state = STOPPING
        self._task.cancel()
        self._notify()
        return ""

    def refresh(self) -> None:
        """Re-read the start screen's info in a worker thread (settings or keys changed)."""
        if self._info_fn is None or self._closing:
            return
        if self._refresh_task is not None and not self._refresh_task.done():
            self._refresh_again = True  # one more pass once the running one is done
            return
        self._refresh_again = False
        self._refresh_task = asyncio.get_running_loop().create_task(self._refresh_loop())

    @property
    def running(self) -> bool:
        return self.state != IDLE

    # ---------- lifecycle ----------

    async def shutdown(self) -> None:
        """Stop a running call and wait for its cleanup (the app is closing)."""
        self._closing = True
        if self._refresh_task is not None:
            self._refresh_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._refresh_task
        task = self._task
        if task is None:
            return
        if self.state == RUNNING:
            self.state = STOPPING
            task.cancel()
        await self._until_done(task)

    async def wait(self) -> None:
        """Wait until no call is running (tests, autostart)."""
        while self._task is not None:
            await self._until_done(self._task)

    @staticmethod
    async def _until_done(task: asyncio.Task[Any]) -> None:
        """Wait for `task` without cancelling it; always yields to the loop at least once, so
        its done callback (which clears `_task`) can run."""
        if task.done():
            await asyncio.sleep(0)
        else:
            await asyncio.wait({task})

    # ---------- internals ----------

    async def _run_call(self) -> str:
        """The call; returns how it ended (the done callback records it)."""
        try:
            await self._start_call()
        except asyncio.CancelledError:
            return STOPPED  # Stop or app shutdown: the call's own cleanup has run
        except Exception as exc:
            try:
                self.error = self._describe_error(exc) or type(exc).__name__
            except Exception:
                self.error = type(exc).__name__
            return FAILED
        return FINISHED

    def _call_done(self, task: asyncio.Task[str]) -> None:
        """The call task ended, however it ended (also cancelled before it ever ran)."""
        if task.cancelled():
            result = STOPPED
        elif task.exception() is not None:  # BaseException other than cancel: unexpected
            result = FAILED
            self.error = self.error or type(task.exception()).__name__
        else:
            result = task.result()
        self.state = IDLE
        self.last = result
        if self._task is task:
            self._task = None
        if self._closing:
            return
        self._notify()
        if self.on_end is not None:
            try:
                self.on_end(result)
            except Exception as exc:
                log.warning("call end callback failed (%s)", type(exc).__name__)
        self.refresh()  # e.g. knowledge now loaded, docs cache date

    async def _refresh_loop(self) -> None:
        assert self._info_fn is not None
        while True:
            try:
                info = await asyncio.to_thread(self._info_fn)
                self.info = self._apply_info(info) if self._apply_info is not None else info
            except Exception as exc:
                log.warning("start screen status unavailable (%s)", type(exc).__name__)
                self.info = {"error": "status unavailable"}
            self._notify()
            if not self._refresh_again:
                return
            self._refresh_again = False

    def _notify(self) -> None:
        if self.on_change is None:
            return
        try:
            self.on_change()
        except Exception as exc:
            log.warning("call state callback failed (%s)", type(exc).__name__)
