"""Tester-added (T24d): stemming must not merge distinct Deepgram concepts, and safety code
must never depend on the search stemmer."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from live_answer_assist.engine.docs_index import Chunk, DocsIndex, _stem, tokenize

REPO = Path(__file__).resolve().parent.parent

ENDPOINTING = "https://developers.deepgram.com/docs/endpointing"
REGIONAL = "https://developers.deepgram.com/reference/regional-endpoints"


@pytest.mark.parametrize(
    ("word", "stem"),
    [
        ("us", "us"), ("bus", "bus"), ("status", "status"), ("analysis", "analysis"),
        ("nova", "nova"), ("aura", "aura"), ("flux", "flux"), ("pcm", "pcm"),
        ("mulaw", "mulaw"), ("8000", "8000"), ("16khz", "16khz"), ("linear16", "linear16"),
        ("keys", "key"), ("sdks", "sdk"), ("um", "um"), ("uh", "uh"),
    ],
)
def test_domain_words_stem_safely(word: str, stem: str) -> None:
    assert _stem(word) == stem


def test_used_does_not_collide_with_us() -> None:
    assert _stem("used") != _stem("us")


def test_endpointing_feature_is_not_folded_into_api_endpoint() -> None:
    """"endpointing" (end-of-speech feature) and "endpoint(s)" (API URL) are different things
    in Deepgram docs. Folding them makes "How does endpointing work?" rank SageMaker/regional
    endpoint pages above docs/endpointing on the real cache."""
    assert _stem("endpointing") != _stem("endpoint")
    assert _stem("endpointing") != _stem("endpoints")


def test_endpointing_query_prefers_endpointing_page() -> None:
    chunks = [
        Chunk(url=ENDPOINTING, title="Endpointing", topic="Speech-to-text",
              text="Endpointing detects pauses in speech and returns speech_final."),
        Chunk(url=REGIONAL, title="Regional endpoints", topic="Platform",
              text="Use regional endpoints. Each endpoint serves one region. Endpoints list."),
    ]
    index = DocsIndex(chunks)
    top = index.search("How does endpointing work?", k=1)
    assert top and top[0].url == ENDPOINTING


def test_tokenize_is_consistent_for_query_and_doc_forms() -> None:
    assert tokenize("SDKs") == tokenize("SDK")
    assert tokenize("voices") == tokenize("voice")


@pytest.mark.parametrize("module", ["guards.py", "sources.py"])
def test_safety_modules_do_not_use_search_stemmer(module: str) -> None:
    tree = ast.parse((REPO / "live_answer_assist" / "engine" / module).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
            imported.update(f"{node.module}.{a.name}" for a in node.names)
        elif isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
    assert not any("docs_index" in name or name.endswith(("_stem", "tokenize"))
                   for name in imported)
