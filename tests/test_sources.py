"""Tests for approved-source loading and the exact-match URL allowlist."""

from pathlib import Path

import pytest

from live_answer_assist.engine.sources import Allowlist, Source, SourcesError, load_sources

REPO_SOURCES = Path(__file__).resolve().parent.parent / "sources.csv"
DIARIZATION_URL = "https://developers.deepgram.com/docs/diarization"
HEADER = "url,title,type,customer_safe,notes\n"


def _write(tmp_path: Path, body: str, header: str = HEADER) -> Path:
    path = tmp_path / "sources.csv"
    path.write_text(header + body, encoding="utf-8")
    return path


def test_repo_sources_load() -> None:
    sources = load_sources(REPO_SOURCES)
    assert sources
    assert all(isinstance(s, Source) for s in sources)
    diar = next(s for s in sources if s.url == DIARIZATION_URL)
    assert diar.title == "Speaker Diarization"
    assert diar.type == "docs"


def test_customer_safe_filter_is_case_and_whitespace_insensitive(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "https://a.example/1,A,docs, YES ,\n"
        "https://a.example/2,B,docs,Yes,note b\n"
        "https://a.example/3,C,docs,no,\n"
        "https://a.example/4,D,docs,,\n"
        "https://a.example/5,E,docs,yes please,\n",
    )
    sources = load_sources(path)
    assert [s.url for s in sources] == ["https://a.example/1", "https://a.example/2"]
    assert sources[1].notes == "note b"


def test_values_trimmed_and_blank_urls_skipped(tmp_path: Path) -> None:
    path = _write(tmp_path, "  https://a.example/1  , Title ,docs,yes,\n,No URL,docs,yes,\n")
    sources = load_sources(path)
    assert sources == [Source(url="https://a.example/1", title="Title", type="docs", notes="")]


def test_missing_file_raises_clear_error(tmp_path: Path) -> None:
    missing = tmp_path / "nope.csv"
    with pytest.raises(SourcesError, match="not found"):
        load_sources(missing)


def test_wrong_columns_raise_clear_error(tmp_path: Path) -> None:
    path = _write(tmp_path, "https://a.example/1,A,yes\n", header="link,title,safe\n")
    with pytest.raises(SourcesError, match="missing column"):
        load_sources(path)


def test_empty_file_raises(tmp_path: Path) -> None:
    path = _write(tmp_path, "", header="")
    with pytest.raises(SourcesError):
        load_sources(path)


def test_allowlist_exact_match() -> None:
    allowlist = Allowlist(load_sources(REPO_SOURCES))
    assert allowlist.is_allowed(DIARIZATION_URL)
    assert allowlist.is_allowed(f"  {DIARIZATION_URL}\n")
    assert DIARIZATION_URL in allowlist
    assert allowlist.title_for(DIARIZATION_URL) == "Speaker Diarization"


@pytest.mark.parametrize(
    "url",
    [
        DIARIZATION_URL + "/",
        DIARIZATION_URL + "/extra",
        DIARIZATION_URL + "?x=1",
        DIARIZATION_URL.replace("https://", "http://"),
        "https://developers.deepgram.com/docs",
        "https://developers.deepgram.com/docs/diarizatio",
        "developers.deepgram.com/docs/diarization",
        "https://evil.example/docs/diarization",
        "",
        None,
    ],
)
def test_allowlist_rejects_near_misses(url) -> None:
    allowlist = Allowlist(load_sources(REPO_SOURCES))
    assert not allowlist.is_allowed(url)
    assert allowlist.title_for(url) is None


def test_allowlist_excludes_unsafe_rows(tmp_path: Path) -> None:
    path = _write(tmp_path, "https://a.example/ok,OK,docs,yes,\nhttps://a.example/int,Int,docs,no,\n")
    allowlist = Allowlist(load_sources(path))
    assert allowlist.urls == ["https://a.example/ok"]
    assert not allowlist.is_allowed("https://a.example/int")


def test_topic_column_optional(tmp_path: Path) -> None:
    without = _write(tmp_path, "https://a.example/1,A,docs,yes,n\n")
    assert load_sources(without)[0].topic == ""
    with_topic = tmp_path / "with_topic.csv"
    with_topic.write_text(
        "url,title,type,customer_safe,notes,topic\nhttps://a.example/1,A,docs,yes,n, Voice Agent \n",
        encoding="utf-8",
    )
    assert load_sources(with_topic) == [
        Source(url="https://a.example/1", title="A", type="docs", notes="n", topic="Voice Agent")
    ]
