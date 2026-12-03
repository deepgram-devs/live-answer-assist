"""Generate tests/eval/mixed.jsonl from tests/eval/outside.jsonl (T53 eval set, tester-owned).

Deterministic: same outside.jsonl -> same mixed.jsonl. Two kinds of records:
- `mx-NN-<kind>`: an outside question with generic small talk before and/or after it
  (statements and small-talk questions from the fixed lists below; picks by sha256 of the id).
- `mx-NN-it`: an outside question rewritten by hand so the product subject is a referring
  word ("it"), as if it were the first utterance of the call (no earlier line). Some of these
  also get a greeting in front.
expected_pages / expected_fact are copied unchanged from the outside record.

Run: .venv/bin/python tests/eval/make_mixed.py  (rewrites tests/eval/mixed.jsonl)
Public-docs content only; never copy FAQ / held-out text in here.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTSIDE = HERE / "outside.jsonl"
OUT = HERE / "mixed.jsonl"

# Generic small talk, nothing product-related.
BEFORE = (
    "Hey, good morning, sorry I'm a couple minutes late.",
    "Hi! Hope you had a good weekend.",
    "Wow, it's pouring rain here today.",
    "Sorry, I just grabbed a coffee, I'm finally awake.",
    "Ha, my kid's soccer game went into overtime last night.",
    "I just got back from lunch, that taco place was great.",
    "Okay, I think my audio is working now.",
)
SMALL_TALK_QUESTIONS = (
    "How's your week going?",
    "Did you catch the game last night?",
    "Are you doing anything fun this weekend?",
    "How's the weather on your side?",
)
AFTER = (
    "Anyway, sorry, it's been a long week.",
    "Also it's freezing in this office today.",
    "Oh and I'm starving, I skipped breakfast.",
    "By the way, love your background.",
)
KINDS = ("before", "after", "stq_before", "stq_after", "both")

# Hand-rewritten "it" variants (outside id -> question with the product subject as "it").
IT_VARIANTS = {
    "out-16": "What programming languages does it have official client libraries for?",
    "out-32": "Our phone system needs mu-law audio. Can it hand that back to us?",
    "out-21": "We sell into federal agencies. Can it run in a FIPS mode on-prem?",
    "out-41": "When we run it on-prem, does it check API keys by itself, or is that on us?",
    "out-19": "Does it encrypt our data when it's stored or sent around?",
    "out-26": "Does it have a drop-in widget to put a talking assistant on our website "
              "without building our own UI?",
    "out-35": "For a chat fallback, can somebody type to it instead of talking?",
    "out-39": "Can it make those little 'mhmm' noises while the caller is still talking?",
    "out-36": "We need subtitle files for our videos, srt or vtt. Can it give us those?",
    "out-17": "Is there something I can install from the terminal to poke at it without "
              "writing any code?",
}
# These "it" variants also open with a greeting.
IT_WITH_GREETING = ("out-32", "out-19", "out-39")
N_COMBINED = 30


def _h(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest(), 16)


def _pick(seq: tuple[str, ...], key: str) -> str:
    return seq[_h(key) % len(seq)]


def combine(qid: str, question: str) -> tuple[str, str]:
    kind = _pick(KINDS, qid + ":kind")
    if kind == "before":
        text = f"{_pick(BEFORE, qid + ':b')} {question}"
    elif kind == "after":
        text = f"{question} {_pick(AFTER, qid + ':a')}"
    elif kind == "stq_before":
        text = f"{_pick(BEFORE, qid + ':b')} {_pick(SMALL_TALK_QUESTIONS, qid + ':q')} {question}"
    elif kind == "stq_after":
        text = f"{question} {_pick(SMALL_TALK_QUESTIONS, qid + ':q')}"
    else:
        text = f"{_pick(BEFORE, qid + ':b')} {question} {_pick(AFTER, qid + ':a')}"
    return kind, text


def build() -> list[dict]:
    outside = [json.loads(line) for line in OUTSIDE.read_text().splitlines() if line.strip()]
    by_id = {r["id"]: r for r in outside}
    records = []
    for qid, text in IT_VARIANTS.items():
        if qid in IT_WITH_GREETING:
            text = f"{_pick(BEFORE, qid + ':itb')} {text}"
        src = by_id[qid]
        records.append({"id": f"mx-{qid[4:]}-it", "question": text,
                        "expected_pages": src["expected_pages"],
                        "expected_fact": src["expected_fact"], "source_id": qid})
    rest = sorted((r for r in outside if r["id"] not in IT_VARIANTS),
                  key=lambda r: _h("mixed:" + r["id"]))[:N_COMBINED]
    for src in sorted(rest, key=lambda r: r["id"]):
        kind, text = combine(src["id"], src["question"])
        records.append({"id": f"mx-{src['id'][4:]}-{kind}", "question": text,
                        "expected_pages": src["expected_pages"],
                        "expected_fact": src["expected_fact"], "source_id": src["id"]})
    return sorted(records, key=lambda r: r["id"])


def main() -> None:
    records = build()
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    print(f"wrote {len(records)} records to {OUT}")


if __name__ == "__main__":
    main()
