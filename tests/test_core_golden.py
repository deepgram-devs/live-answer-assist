"""Golden reference: 3 fixtures through Core + REAL checker (sources.csv allowlist + guards).

Writer answers only the last customer turn of each fixture (else NO_CARD); critic always passes.
Regenerate intentionally with: UPDATE_GOLDEN=1 pytest tests/test_core_golden.py
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

from live_answer_assist.engine import guards, sources
from live_answer_assist.engine.answer import CardPipeline, load_prompts
from live_answer_assist.engine.core import Core, aiter_events, transcript_events_from_text
from tests.fakes import FakeLlm, LlmCall, instructions_text
from tests.test_pipeline_golden import PASS_JSON, WRITER

REPO = Path(__file__).resolve().parent.parent
FIXTURES = REPO / "tests" / "fixtures" / "transcripts"
GOLDEN = REPO / "tests" / "golden" / "core"
NAMES = ["sample_1", "sample_2", "sample_3"]


def _run(name: str) -> dict:
    text = (FIXTURES / f"{name}.txt").read_text(encoding="utf-8")
    last = [l for l in text.strip().splitlines() if l.startswith("[Customer")][-1]
    last = last.split("] ", 1)[1]
    prompts = load_prompts(REPO / "prompts")
    writer_calls: list[str] = []

    def handler(call: LlmCall) -> str:
        if instructions_text(call.system) == prompts.writer:
            writer_calls.append(call.user)
            turns = [l for l in call.user.splitlines() if l.startswith("[")]
            return WRITER[name] if turns and last in turns[-1] else "NO_CARD"
        return PASS_JSON

    allowlist = guards.Allowlist(sources.load_sources(REPO / "sources.csv"))
    pipe = CardPipeline(FakeLlm(handler=handler), knowledge_text="(knowledge)", prompts=prompts,
                        checker=lambda say, links: guards.check_card(say, links, allowlist))

    async def collect():
        events = transcript_events_from_text(text)
        return [c async for c in Core(pipe).run(aiter_events(events))]

    cards = asyncio.run(asyncio.wait_for(collect(), timeout=5))
    out = []
    for c in cards:
        d = json.loads(c.to_json())
        d.pop("id"), d.pop("latency_ms")
        out.append(d)
    return {"writer_calls": len(writer_calls), "cards": out}


@pytest.mark.parametrize("name", NAMES)
def test_core_golden(name: str) -> None:
    actual = _run(name)
    path = GOLDEN / f"{name}.json"
    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(actual, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    assert path.exists(), f"missing golden {path}; run with UPDATE_GOLDEN=1"
    assert actual == json.loads(path.read_text(encoding="utf-8"))
