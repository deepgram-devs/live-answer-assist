"""Floating card window (``--ui window``): the card page from ``server.py`` in a frameless,
always-on-top, transparent pywebview window at the top right of the primary screen.

Threading: on macOS ``webview.start()`` must own the main thread, so the asyncio pipeline (the
card page server + engine, given as a coroutine factory) runs in a background thread with its
own event loop. The pipeline reports the page URL through ``page_ready`` once its server is up;
only then is the window created.

Shutdown, whichever side ends first:
- window closed, page close button (server ``on_close`` -> ``close``), Ctrl-C or Quit -> the
  window is hidden right away (so it doesn't look stuck during cleanup) and ``request_stop``
  cancels the pipeline task in its loop; the pipeline thread then destroys the window.
  A watchdog destroys the hidden window anyway if the pipeline hasn't stopped within
  ``STOP_TIMEOUT_S``, so a hung cleanup can't leave an invisible app running.
  Ctrl-C while the window is up arrives as a Cocoa terminate request (pywebview installs a Mach
  SIGINT handler), which fires the window's ``closing`` event: the first one is turned into a
  clean stop (terminate cancelled), a second one is allowed through as a force quit.
- pipeline finished or failed -> the window is destroyed, ``webview.start()`` returns, and
  ``run`` re-raises the pipeline's error in the main thread. If the window has not been shown
  yet, it is destroyed as soon as it is shown (pywebview's ``destroy``/``hide``/``resize`` wait
  up to 20 s for the first show, so they are only called once the window is shown).

Screen sharing: the NSWindow's ``sharingType`` is set to none (``NSWindowSharingNone``) on the
main thread before the window is first shown, when pywebview exposes the native window. Not every
capture path honors it, so the README still says to share a single window, never the screen.

pywebview is an optional dependency (extra ``ui``), imported lazily. Imports only the stdlib,
``live_answer_assist.events`` (via the server module) and the web server module.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import threading
from collections.abc import Callable, Coroutine
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from live_answer_assist.display.web.server import valid_prefs

TITLE = "live-answer-assist"
WIDTH, HEIGHT = 380, 560
MIN_WIDTH = 300  # app.css body min-width
PILL_HEIGHT = 52  # collapsed to the header only
MARGIN = 16  # from the right edge of the screen
TOP = 40  # from the top of the screen: clears the macOS menu bar plus a margin
BACKGROUND = "#0B0B0C"  # shown only before the page paints (the window is transparent)
NS_WINDOW_SHARING_NONE = 0  # AppKit NSWindowSharingNone
START_TIMEOUT_S = 15.0  # the page server starts before any slow startup work
STOP_TIMEOUT_S = 10.0  # max wait for the pipeline to stop after a close / the window is gone

log = logging.getLogger("live_answer_assist.display.web.window")


class WindowError(RuntimeError):
    """The floating window could not be shown."""


def import_webview() -> ModuleType:
    """Import pywebview (optional extra ``ui``); raises ImportError when it isn't installed."""
    import webview

    return webview


def disable_screen_sharing(native: Any) -> bool:
    """Set ``sharingType = NSWindowSharingNone`` on a Cocoa NSWindow; True if it was applied.

    Must run on the main thread. Never raises: other platforms (or no native window) skip it.
    """
    setter = getattr(native, "setSharingType_", None)
    if setter is None:
        log.info("screen-sharing protection not available for this window")
        return False
    try:
        setter(NS_WINDOW_SHARING_NONE)
    except Exception as exc:
        log.info("screen-sharing protection not applied (%s)", type(exc).__name__)
        return False
    log.info("screen-sharing protection applied (NSWindowSharingNone)")
    return True


def load_prefs(path: Path | None) -> tuple[str, int] | None:
    """The saved (mode, opacity) see-through preference, or None if absent/invalid."""
    if path is None:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return valid_prefs(data.get("mode"), data.get("opacity"))


def save_prefs(path: Path | None, mode: str, opacity: int) -> None:
    """Remember the see-through preference for the next run (a failure only logs).

    Never follows a symlink at ``path`` (``O_NOFOLLOW``): the write fails and is logged.
    """
    if path is None or valid_prefs(mode, opacity) is None:
        return
    data = (json.dumps({"mode": mode, "opacity": opacity}) + "\n").encode("utf-8")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as file:
            file.write(data)
    except OSError as exc:
        log.warning("could not save window preferences (%s)", type(exc).__name__)


class FloatingWindow:
    """Runs the pipeline in a background thread and the window on the calling (main) thread."""

    def __init__(
        self,
        *,
        webview: Any = None,
        prefs_path: Path | None = None,
        start_timeout_s: float = START_TIMEOUT_S,
        stop_timeout_s: float = STOP_TIMEOUT_S,
    ) -> None:
        self._webview = webview  # injected in tests; else imported in run()
        self._prefs_path = prefs_path
        self._start_timeout_s = start_timeout_s
        self._stop_timeout_s = stop_timeout_s
        self._lock = threading.Lock()
        self._url: str | None = None
        self._url_ready = threading.Event()
        self._done = threading.Event()  # the pipeline thread has finished
        self._stop = threading.Event()  # a stop was requested
        self._stopped_at_done = False  # whether a stop had been requested when the pipeline ended
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task[Any] | None = None
        self._window: Any = None
        self._window_closed = threading.Event()
        self._shown = False  # the window has been shown (guarded by _lock)
        self._destroy_claimed = False  # someone is destroying the window (guarded by _lock)
        self._watchdog_started = False  # guarded by _lock
        self._closing_seen = False
        self._error: BaseException | None = None
        self._expanded = (WIDTH, HEIGHT)  # cached: reading the size can block off the main thread
        self._collapsed = False

    # ---------- called from any thread ----------

    def page_ready(self, url: str) -> None:
        """The pipeline's page server is up at ``url`` (the window can load it now)."""
        self._url = url
        self._url_ready.set()

    def request_stop(self) -> None:
        """Stop the pipeline (thread-safe, idempotent); the window closes when it has stopped.

        The task is cancelled once: a second cancel would interrupt the pipeline's cleanup.
        """
        with self._lock:
            if self._stop.is_set():
                return
            self._stop.set()
            loop, task = self._loop, self._task
        if loop is not None and task is not None:
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:  # the loop already closed: the pipeline is done
                pass

    def close(self) -> None:
        """The page's close button: hide the window now, then stop (thread-safe)."""
        self._hide()
        self.request_stop()
        self._start_watchdog()

    def collapse(self, collapsed: bool) -> None:
        """Shrink the window to the header pill (or restore it), keeping its top-right corner.

        A repeat of the current state is ignored. Never reads the window size (that can block
        off the main thread); the expanded size is cached from creation and resize events.
        """
        with self._lock:
            window = self._window
            if window is None or not self._shown or self._window_closed.is_set():
                return
            if collapsed == self._collapsed:
                return
            previous = self._collapsed
            self._collapsed = collapsed
            width, height = self._expanded
        if collapsed:
            height = PILL_HEIGHT
        try:
            fix = self._webview.window.FixPoint
            window.resize(width, height, fix_point=fix.NORTH | fix.EAST)
        except Exception as exc:
            log.warning("could not resize the window (%s)", type(exc).__name__)
            with self._lock:  # the size didn't change: keep the state in step with it
                self._collapsed = previous

    def save_prefs(self, mode: str, opacity: int) -> None:
        """Remember the page's see-through choice for the next run."""
        save_prefs(self._prefs_path, mode, opacity)

    # ---------- main thread ----------

    def run(self, pipeline: Callable[[], Coroutine[Any, Any, None]]) -> bool:
        """Show the window and run ``pipeline`` until either ends; True if stopped on request.

        Must be called on the main thread. Re-raises the pipeline's error. Raises ImportError
        if pywebview isn't installed.
        """
        if self._webview is None:
            self._webview = import_webview()
        thread = threading.Thread(
            target=self._pipeline_thread, args=(pipeline,), name="live-answer-assist-pipeline",
            daemon=True,
        )
        thread.start()
        try:
            self._show()
        except KeyboardInterrupt:
            self.request_stop()
        except BaseException:
            self.request_stop()
            self._join(thread)
            raise
        finally:
            _restore_sigint()
        # Stopped = a stop was requested (window, page, Ctrl-C) before the pipeline ended, or
        # the window went away while it was still running. A stop requested after it ended on
        # its own (e.g. the closed event of the window it destroyed) doesn't count.
        with self._lock:
            stopped = self._stopped_at_done if self._done.is_set() else True
        self.request_stop()  # the window is gone: the pipeline must stop too
        self._join(thread)
        if self._error is not None:
            raise self._error
        return stopped

    def _show(self) -> None:
        """Wait for the page URL, create the window and run the GUI loop until it closes."""
        if not self._url_ready.wait(self._start_timeout_s):
            raise WindowError("the card page server did not start in time")
        if self._url is None or self._done.is_set():
            return  # the pipeline ended (or failed) before the page was up
        webview = self._webview
        x, y, screen = self._placement(webview)
        window = webview.create_window(
            TITLE,
            url=self._page_url(),
            width=WIDTH,
            height=HEIGHT,
            x=x,
            y=y,
            screen=screen,
            min_size=(MIN_WIDTH, PILL_HEIGHT),
            frameless=True,
            # easy_drag on Cocoa moves the window on ANY drag (opacity slider, text selection);
            # the page marks its header status area as the drag region instead.
            easy_drag=False,
            on_top=True,
            transparent=True,
            background_color=BACKGROUND,
            # True: pywebview's text_select=False injects an inline <style>, which the page's
            # CSP blocks; and the rep may want to copy an answer.
            text_select=True,
        )
        window.events.before_show += self._on_before_show
        window.events.shown += self._on_shown
        window.events.resized += self._on_resized
        window.events.closing += self._on_closing
        window.events.closed += self._on_closed
        with self._lock:
            self._window = window
        if self._done.is_set():
            return  # the pipeline ended while the window was being created
        # private_mode (default): website data from earlier runs is cleared at start.
        webview.start(private_mode=True)

    def _placement(self, webview: Any) -> tuple[int | None, int | None, Any]:
        """(x, y, screen) for the top-right corner of the primary screen; centered if unknown."""
        try:
            screens = list(webview.screens)
        except Exception as exc:
            log.info("screen size unknown (%s); centering the window", type(exc).__name__)
            return None, None, None
        if not screens:
            return None, None, None
        primary = screens[0]
        return max(0, int(primary.width) - WIDTH - MARGIN), TOP, primary

    def _page_url(self) -> str:
        """The server's page URL plus ``ui=window`` and the saved see-through preference."""
        parts = urlsplit(self._url or "")
        query = parse_qsl(parts.query, keep_blank_values=True)
        query.append(("ui", "window"))
        prefs = load_prefs(self._prefs_path)
        if prefs is not None:
            query += [("mode", prefs[0]), ("opacity", str(prefs[1]))]
        return urlunsplit(parts._replace(query=urlencode(query)))

    def _join(self, thread: threading.Thread) -> None:
        try:
            thread.join(self._stop_timeout_s)
        except KeyboardInterrupt:  # a second Ctrl-C: stop waiting
            return
        if thread.is_alive():
            log.warning("the pipeline did not stop within %.0fs", self._stop_timeout_s)

    # ---------- window events ----------

    def _on_before_show(self, window: Any) -> None:
        """Runs on the main thread before the window is first shown (pywebview locks it)."""
        disable_screen_sharing(getattr(window, "native", None))

    def _on_shown(self) -> None:
        """The window is on screen (any thread). Destroy it now if the pipeline already ended."""
        with self._lock:
            self._shown = True
            destroy = self._done.is_set() and self._claim_destroy()
            window = self._window
        if destroy and window is not None:
            _destroy(window)

    def _on_resized(self, width: float, height: float) -> None:
        """Cache the expanded size (any thread); resizes while collapsed are the pill's."""
        with self._lock:
            if not self._collapsed and height > PILL_HEIGHT:
                self._expanded = (int(width), int(height))

    def _on_closing(self) -> bool:
        """Window close / Quit / Ctrl-C: stop the pipeline first, then let the window close.

        Returning False cancels this close and hides the window; the pipeline thread destroys
        it once the pipeline has stopped. A second request (e.g. Ctrl-C again) closes right away.
        """
        if self._done.is_set() or self._closing_seen:
            return True
        self._closing_seen = True
        log.info("window closing: stopping")
        self._hide()
        self.request_stop()
        self._start_watchdog()
        return False

    def _on_closed(self) -> None:
        self._window_closed.set()
        self.request_stop()

    def _hide(self) -> None:
        """Hide the window if it is shown (thread-safe: pywebview posts it to the main thread)."""
        with self._lock:
            window = self._window if self._shown else None
        if window is None or self._window_closed.is_set():
            return
        try:
            window.hide()
        except Exception as exc:
            log.warning("could not hide the window (%s)", type(exc).__name__)

    def _claim_destroy(self) -> bool:
        """True for the one caller that may destroy the window (call with ``_lock`` held)."""
        if self._destroy_claimed or self._window_closed.is_set():
            return False
        self._destroy_claimed = True
        return True

    def _start_watchdog(self) -> None:
        """After a close hid the window: destroy it if the pipeline doesn't stop in time."""
        with self._lock:
            if self._watchdog_started or self._done.is_set():
                return
            self._watchdog_started = True
        threading.Thread(target=self._watchdog, name="live-answer-assist-watchdog",
                         daemon=True).start()

    def _watchdog(self) -> None:
        if self._done.wait(self._stop_timeout_s):
            return  # stopped in time: the pipeline thread closes the window
        with self._lock:
            window = self._window if self._shown and self._claim_destroy() else None
        if window is None:
            return
        log.warning("the pipeline did not stop within %.0fs; closing the window anyway",
                    self._stop_timeout_s)
        _destroy(window)

    # ---------- pipeline thread ----------

    def _pipeline_thread(self, pipeline: Callable[[], Coroutine[Any, Any, None]]) -> None:
        try:
            asyncio.run(self._main(pipeline))
        except asyncio.CancelledError:
            pass  # stopped on request
        except BaseException as exc:  # handed to the main thread
            self._error = exc
        finally:
            with self._lock:
                self._loop = self._task = None
                window = self._window
                self._done.set()
                self._stopped_at_done = self._stop.is_set()
                # Not shown yet: _on_shown destroys it (destroy() would wait for the show).
                destroy = window is not None and self._shown and self._claim_destroy()
            self._url_ready.set()  # unblock a main thread still waiting for the page
            if destroy:
                _destroy(window)

    async def _main(self, pipeline: Callable[[], Coroutine[Any, Any, None]]) -> None:
        task = asyncio.current_task()
        with self._lock:
            self._loop, self._task = asyncio.get_running_loop(), task
            stopped_early = self._stop.is_set()
        if stopped_early and task is not None:
            task.cancel()  # stopped before the pipeline even started
        await pipeline()


def _destroy(window: Any) -> None:
    """Close a shown window (thread-safe in pywebview); never raises."""
    try:
        window.destroy()
    except Exception as exc:
        log.warning("could not close the window (%s)", type(exc).__name__)


def _restore_sigint() -> None:
    """Give Ctrl-C back to Python after the GUI loop (pywebview routes it to Cocoa)."""
    if threading.current_thread() is threading.main_thread():
        try:
            signal.signal(signal.SIGINT, signal.default_int_handler)
        except (ValueError, OSError):
            pass
