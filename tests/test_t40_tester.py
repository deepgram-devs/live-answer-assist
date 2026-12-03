"""T40 tester additions: scorecard semantic fallback when not explicitly requested, partial
build save on close, and the redirect-log URL regex edge cases. No network, no model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import pytest

from live_answer_assist import cli
from live_answer_assist.engine import semantic as semantic_mod
from live_answer_assist.engine.docs_index import Chunk, DocsIndex
from live_answer_assist.engine.faq import OMITTED_MARKER, strip_commitments
from live_answer_assist.engine.semantic import EmbeddingStore, SemanticSearch
from live_answer_assist.eval import scorecard as sc
from live_answer_assist.redirect_log import redact_links
from tests.fakes import FakeLlm
from tests.test_scorecard import PROFANITY, _committed, _handler, frozen  # noqa: F401


def test_scorecard_without_flag_falls_back_to_bm25_when_model_fails(
    tmp_path: Path, frozen: Path, monkeypatch, capsys  # noqa: F811
):
    # Default ON (no --semantic flag) but the model can't load: run continues, retrieval bm25.
    monkeypatch.setattr(cli, "DEFAULT_SEMANTIC", True)
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: object())
    for name in ("WRITER_MODEL", "CRITIC_MODEL", "MIN_CRITIC_SCORE", "JUDGE_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    monkeypatch.setattr(sc, "AnthropicLlm", lambda key: FakeLlm(handler=_handler))
    index = DocsIndex([Chunk(url=PROFANITY, title="Profanity filtering",
                             text="profanity_filter=true masks swear words.", topic="STT")])

    async def fake_index(args, sources, status):
        return index

    monkeypatch.setattr(cli, "load_index", fake_index)
    out_dir = tmp_path / "out"
    code = sc.main(["run", "--eval-dir", str(frozen),
                    "--committed-dir", str(_committed(tmp_path, "outside.jsonl")),
                    "--sets", "outside", "--runs", "1", "--out-dir", str(out_dir),
                    "--cache-dir", str(tmp_path / "nocache")])
    assert code == sc.EXIT_OK
    err = capsys.readouterr().err
    assert "semantic search off:" in err and "keyword search only" in err
    (report_path,) = out_dir.glob("*.json")
    assert json.loads(report_path.read_text())["meta"]["retrieval"] == "bm25"


class _Embedder:
    model = "fake"

    def __init__(self) -> None:
        self.documents: list[str] = []

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.documents.extend(texts)
        return [[float(len(t) % 5 + 1), 1.0] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 1.0]


def _chunks(n: int) -> list[Chunk]:
    return [Chunk(url=f"https://developers.deepgram.com/docs/q{i}", title=f"Q{i}",
                  text=f"text {i}", seq=0) for i in range(n)]


def test_missing_count_after_partial_save_counts_only_the_rest(tmp_path: Path) -> None:
    n = semantic_mod.EMBED_BATCH * 3
    index = DocsIndex(_chunks(n))
    store = EmbeddingStore(tmp_path, "pkg")
    first = SemanticSearch(_Embedder, store=store)
    assert first.load()
    assert first.missing_count(index) == n
    # embed only the first batch's worth by building a smaller index
    small = DocsIndex(_chunks(semantic_mod.EMBED_BATCH))
    assert first.build(small) is not None
    second = SemanticSearch(_Embedder, store=EmbeddingStore(tmp_path, "pkg"))
    assert second.load()
    assert second.missing_count(index) == n - semantic_mod.EMBED_BATCH
    assert second.build(index) is not None
    assert second.missing_count(index) == 0  # ready


def test_store_file_has_no_chunk_text(tmp_path: Path) -> None:
    secret = "internal-faq-sentence-zz9"
    index = DocsIndex([Chunk(url="https://developers.deepgram.com/docs/a", title="A",
                             text=secret, seq=0)])
    s = SemanticSearch(_Embedder, store=EmbeddingStore(tmp_path, "pkg"))
    assert s.load() and s.build(index) is not None
    blobs = b"".join(p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())
    assert secret.encode() not in blobs


@pytest.mark.parametrize("text", [
    "Dropped. Price is $5 per month.",
    "Esperanto output is on the roadmap for next quarter.",
])
def test_strip_commitments_never_marker_alone(text: str) -> None:
    out = strip_commitments(text)
    assert out != OMITTED_MARKER
    if out:
        assert out.endswith(OMITTED_MARKER) and out.count(OMITTED_MARKER) == 1


def test_strip_commitments_clean_text_unchanged() -> None:
    assert strip_commitments("Widgets hum. Use lang=eo.") == "Widgets hum. Use lang=eo."


@pytest.mark.parametrize("text,leaked", [
    ("see https://evil.example.com/a?b=1).", "evil.example.com"),
    ("mail me: bob@evil.io!", "evil.io"),
    ("go to www.evil.com, then", "evil.com"),
    ("(evil.example.org/path/x)", "evil.example.org"),
])
def test_redact_links_removes_host_but_keeps_punctuation(text: str, leaked: str) -> None:
    out = redact_links(text)
    assert leaked not in out and "[link]" in out
    assert out[-1] == text[-1]
