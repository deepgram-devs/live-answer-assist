"""Golden reference outputs: card pipeline on the 3 fixture transcripts (mocked LLM).

Regenerate intentionally with: UPDATE_GOLDEN=1 pytest tests/test_pipeline_golden.py
"""

from __future__ import annotations

import asyncio
import csv
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from dg_link_helper.engine.answer import CardPipeline, load_prompts
from dg_link_helper.events import Link
from tests.fakes import FakeLlm

REPO = Path(__file__).resolve().parent.parent
FIXTURES = REPO / "tests" / "fixtures" / "transcripts"
GOLDEN = REPO / "tests" / "golden" / "pipeline"
PASS_JSON = '{"score": 9, "passes": true, "checks": {}, "issues": []}'
COMMITMENTS = ("discount", "lower price", "% off", "guarantee", "we commit", "roadmap", "sla")

WRITER = {
    "sample_1": """QUESTION: Is keywords with boost numbers still right for Nova-3?
SAY THIS: On Nova-3, use keyterm prompting instead of keywords with boosts; just list your product names as keyterms.
DETAILS:
- Keywords with intensifiers is the legacy approach for older models
LINKS:
- Keyterm Prompting — https://developers.deepgram.com/docs/keyterm
- Multichannel vs Diarization — https://developers.deepgram.com/docs/multichannel-vs-diarization
CONFIDENCE: High — none""",
    "sample_2": """QUESTION: Can Deepgram commit to a lower price if they sign before December?
SAY THIS: I can't commit to pricing on this call, but I'll bring your timeline to our team and follow up with options.
DETAILS:
LINKS:
CONFIDENCE: Medium — pricing goes through the account team""",
    "sample_3": "NO_CARD",
}


@dataclass
class Check:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    links: list[Link] = field(default_factory=list)


def _allowlist() -> dict[str, str]:
    with open(REPO / "sources.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {r["url"]: r["title"] for r in rows if r.get("customer_safe", "").strip() == "yes"}


def _checker(say: str, links: list[Link]) -> Check:
    allowed = _allowlist()
    reasons = [f"unapproved link: {l.url}" for l in links if l.url not in allowed]
    reasons += [f"commitment: {k}" for k in COMMITMENTS if k in say.lower()]
    return Check(ok=not reasons, reasons=reasons,
                 links=[Link(title=allowed[l.url], url=l.url) for l in links if l.url in allowed])


def _run(name: str) -> tuple[dict, FakeLlm]:
    convo = (FIXTURES / f"{name}.txt").read_text(encoding="utf-8").strip()
    utterance = [l for l in convo.splitlines() if l.startswith("[Customer")][-1].split("] ", 1)[1]
    llm = FakeLlm(responses=[WRITER[name], PASS_JSON])
    pipe = CardPipeline(llm, knowledge_text="(knowledge)",
                        prompts=load_prompts(REPO / "prompts"), checker=_checker)
    res = asyncio.run(pipe.run(convo, utterance))
    out: dict = {"reason": res.reason, "card": None}
    if res.card is not None:
        card = json.loads(res.card.to_json())
        card.pop("id")
        out["card"] = card
    return out, llm


@pytest.mark.parametrize("name", ["sample_1", "sample_2", "sample_3"])
def test_pipeline_matches_golden(name):
    out, _ = _run(name)
    path = GOLDEN / f"{name}.json"
    text = json.dumps(out, indent=2, sort_keys=True) + "\n"
    if os.environ.get("UPDATE_GOLDEN"):
        path.write_text(text, encoding="utf-8")
    assert path.exists(), f"missing golden {path}"
    assert text == path.read_text(encoding="utf-8")


def test_golden_semantics():
    s1, llm1 = _run("sample_1")
    assert s1["reason"] == "card" and len(llm1.calls) == 2
    assert {l["url"] for l in s1["card"]["links"]} <= set(_allowlist())
    s2, _ = _run("sample_2")
    assert s2["reason"] == "card" and "can't commit" in s2["card"]["say"]
    s3, llm3 = _run("sample_3")
    assert s3 == {"reason": "no_card", "card": None} and len(llm3.calls) == 1
