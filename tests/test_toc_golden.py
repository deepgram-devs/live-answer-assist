"""Golden reference for the T23 table of contents built from the real sources.csv, plus
DoD checks with the TOC wired in (small talk -> no card) and a Ctrl-C-during-startup check.

Regenerating sources.csv shows up as a visible diff in tests/golden/toc/toc.txt.
Regenerate intentionally with: UPDATE_GOLDEN=1 python -m pytest tests/test_toc_golden.py
No network, no real keys.
"""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import textwrap
import time
import wave
from pathlib import Path

from live_answer_assist.engine.answer import CardPipeline, load_prompts
from live_answer_assist.engine.guards import check_card
from live_answer_assist.engine.sources import Allowlist, load_sources
from live_answer_assist.engine.toc import build_toc
from tests.fakes import FakeLlm, LlmCall, critic_json

REPO = Path(__file__).resolve().parent.parent
GOLDEN = Path(__file__).parent / "golden" / "toc" / "toc.txt"


def test_toc_from_real_sources_matches_golden() -> None:
    toc = build_toc(load_sources(REPO / "sources.csv"))
    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(toc + "\n", encoding="utf-8")
    assert toc + "\n" == GOLDEN.read_text(encoding="utf-8")


def test_small_talk_with_toc_gives_no_card_and_no_critic_call() -> None:
    approved = load_sources(REPO / "sources.csv")
    allowlist = Allowlist(approved)

    def handler(call: LlmCall) -> str:
        return critic_json() if "# Card to review" in call.user else "NO_CARD"

    llm = FakeLlm(handler=handler)
    pipe = CardPipeline(
        llm, knowledge_text=build_toc(approved), prompts=load_prompts(REPO / "prompts"),
        checker=lambda say, links: check_card(say, links, allowlist),
    )
    utterance = "Ha, yeah the weather has been great this week."
    result = asyncio.run(pipe.run(f"[Customer] {utterance}", utterance))
    assert result.card is None
    assert len(llm.calls) == 1  # writer only


_DRIVER = textwrap.dedent(
    """
    import sys, time
    from live_answer_assist import cli
    from live_answer_assist.engine import docs_index

    def hung_fetch(url, **kw):
        time.sleep(120)  # a request that never returns
        raise RuntimeError("unreachable")

    docs_index.fetch_page = hung_fetch
    sys.exit(cli.main(sys.argv[1:]))
    """
)


def test_ctrl_c_during_docs_fetch_exits_promptly(tmp_path) -> None:
    wav = tmp_path / "call.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 2 * 1600)
    driver = tmp_path / "driver.py"
    driver.write_text(_DRIVER, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("DEEPGRAM_API_KEY", "ANTHROPIC_API_KEY")}
    env.update(DEEPGRAM_API_KEY="fake-dg", ANTHROPIC_API_KEY="fake-an",
               PYTHONPATH=str(REPO), PYTHONUNBUFFERED="1")
    proc = subprocess.Popen(
        [sys.executable, str(driver), "--replay", str(wav),
         "--sources", str(REPO / "sources.csv"), "--cache-dir", str(tmp_path / "cache"),
         "--fetch-deadline", "300"],
        cwd=str(tmp_path), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline()
        assert "loading" in line, line
        time.sleep(0.5)  # fetch threads are now blocked
        proc.send_signal(signal.SIGINT)
        started = time.monotonic()
        out, err = proc.communicate(timeout=10)
        elapsed = time.monotonic() - started
    finally:
        if proc.poll() is None:
            proc.kill()
    assert elapsed < 5, elapsed
    assert proc.returncode == 0, err
    assert "stopped" in out
    assert "fake-dg" not in out + err and "fake-an" not in out + err
