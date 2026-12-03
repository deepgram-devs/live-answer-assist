"""Golden reference for the T22 retriever path: 3 fixture transcripts through Core + CallSearch
(observer + retriever) over the fixture docs corpus, with a fake LLM and the REAL checker
(sources.csv allowlist + guards).

Each customer line is preceded by word-by-word interim events (fake clock, 0.1 s apart, so the
250 ms debounce is exercised). The feeder waits for each customer utterance's pipeline run to
finish, so every utterance reaches the writer (no coalescing). Recorded: for each writer call,
the utterance, the topic hints in effect and the exact retrieved block the writer receives;
the resulting CardEvents (minus id/latency); interim search count; final topic scores.

Regenerate intentionally with: UPDATE_GOLDEN=1 pytest tests/test_search_golden.py
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

from live_answer_assist.engine import guards, sources
from live_answer_assist.engine.answer import CardPipeline, Prompts
from live_answer_assist.engine.core import Core, transcript_events_from_text
from live_answer_assist.engine.docs_index import load_docs_index
from live_answer_assist.engine.search import CallSearch
from live_answer_assist.events import TranscriptEvent
from tests.fakes import FakeLlm, LlmCall, instructions_text
from tests.test_dod_retriever import PAGES, _fake_fetch
from tests.test_pipeline_golden import PASS_JSON, WRITER

REPO = Path(__file__).resolve().parent.parent
FIXTURES = REPO / "tests" / "fixtures" / "transcripts"
GOLDEN = REPO / "tests" / "golden" / "search"
NAMES = ["sample_1", "sample_2", "sample_3"]
WRITER_SYS, CRITIC_SYS = "WRITER INSTRUCTIONS", "CRITIC INSTRUCTIONS"
INTERIM_STEP_S = 0.1


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    approved = sources.load_sources(REPO / "sources.csv")
    subset = [s for s in approved if s.url in PAGES]
    assert len(subset) == len(PAGES)
    loaded = asyncio.run(load_docs_index(
        subset, cache_dir=tmp_path_factory.mktemp("docs"), fetch=_fake_fetch))
    return loaded.index


def _with_interims(events: list[TranscriptEvent]) -> list[TranscriptEvent]:
    out: list[TranscriptEvent] = []
    for ev in events:
        if ev.speaker == "customer":
            words = ev.text.split()
            for n in range(1, len(words)):
                out.append(TranscriptEvent(speaker="customer", text=" ".join(words[:n]),
                                           is_final=False, utterance_end=False,
                                           start=ev.start, end=ev.start))
        out.append(ev)
    return out


def _run(name: str, index) -> dict:
    text = (FIXTURES / f"{name}.txt").read_text(encoding="utf-8")
    last = [l for l in text.strip().splitlines() if l.startswith("[Customer")][-1]
    last = last.split("] ", 1)[1]
    clock = Clock()
    search = CallSearch(index, clock=clock)
    retrieved: list[str] = []

    def handler(call: LlmCall) -> str:
        if instructions_text(call.system) == WRITER_SYS:
            retrieved.append(call.system[-1]["text"])
            turns = [l for l in call.user.splitlines() if l.startswith("[")]
            return WRITER[name] if turns and last in turns[-1] else "NO_CARD"
        return PASS_JSON

    llm = FakeLlm(handler=handler)
    allowlist = guards.Allowlist(sources.load_sources(REPO / "sources.csv"))
    pipeline = CardPipeline(llm, prompts=Prompts(writer=WRITER_SYS, critic=CRITIC_SYS),
                            checker=lambda say, links: guards.check_card(say, links, allowlist),
                            retriever=search)

    class Gate:
        """Wraps the pipeline so the feeder can wait for each run to finish."""

        def __init__(self) -> None:
            self.done: asyncio.Event | None = None
            self.runs: list[dict] = []

        async def run(self, conversation, utterance, answered=None):
            self.runs.append({"utterance": utterance, "topic_hints": search.current_topics()})
            try:
                return await pipeline.run(conversation, utterance, answered)
            finally:
                assert self.done is not None
                self.done.set()

    gate = Gate()
    interim_llm_violations: list[str] = []

    async def feed():
        gate.done = asyncio.Event()
        settled = 0
        for ev in _with_interims(transcript_events_from_text(text)):
            if not ev.utterance_end:
                clock.now += INTERIM_STEP_S
                yield ev
                await asyncio.sleep(0)
                if len(llm.calls) != settled:
                    interim_llm_violations.append(ev.text)
                continue
            clock.now += 1.0
            if ev.speaker == "customer":
                gate.done.clear()
                yield ev
                await asyncio.wait_for(gate.done.wait(), timeout=5)
                settled = len(llm.calls)
            else:
                yield ev

    async def collect():
        return [c async for c in Core(gate, observer=search.observe).run(feed())]

    cards = asyncio.run(asyncio.wait_for(collect(), timeout=10))
    assert interim_llm_violations == []  # interims never trigger an LLM call
    assert len(retrieved) == len(gate.runs)  # one writer call per customer utterance
    out_cards = []
    for c in cards:
        d = json.loads(c.to_json())
        d.pop("id"), d.pop("latency_ms")
        out_cards.append(d)
    writer_calls = [{**run, "retrieved": block} for run, block in zip(gate.runs, retrieved)]
    return {
        "writer_calls": writer_calls,
        "cards": out_cards,
        "interim_searches": search.interim_searches,
        "final_topic_scores": {k: round(v, 4) for k, v in sorted(search.topic_scores().items())},
    }


@pytest.mark.parametrize("name", NAMES)
def test_search_golden(name: str, index) -> None:
    actual = _run(name, index)
    path = GOLDEN / f"{name}.json"
    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(actual, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    assert path.exists(), f"missing golden {path}; run with UPDATE_GOLDEN=1"
    assert actual == json.loads(path.read_text(encoding="utf-8"))


def test_search_golden_is_deterministic(index) -> None:
    assert _run("sample_1", index) == _run("sample_1", index)
