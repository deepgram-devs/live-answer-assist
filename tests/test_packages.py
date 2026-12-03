"""Tests for knowledge packages (T35): package.toml loading, --package / --profile alias,
--list-packages, the faq.json reader and the startup status line.

Fixture FAQ content is invented. No network, no API keys, never the real packages/*/data/.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from live_answer_assist import cli
from live_answer_assist.packages import (
    FAQ_FILE,
    LoadedFaq,
    Package,
    PackageError,
    available_packages,
    faq_status,
    format_age,
    load_package,
    package_from_profile,
    read_faq,
    resolve_package,
)
from live_answer_assist.profiles import load_profile
from tests.fakes import critic_json
from tests.test_cli import FakeStt, _customer, _replay_args, fakes, keys  # noqa: F401

REPO = Path(__file__).resolve().parent.parent
PROFILES = REPO / "profiles"
NOW = datetime(2026, 11, 17, 12, 0, tzinfo=timezone.utc)

FAQ_ROWS = [
    {"id": "aaaa111111", "question": "Can the widget endpoint return results in Esperanto?",
     "current_answer": "Yes, the widget endpoint returns Esperanto when lang=eo is set.",
     "doc_hints": [], "answer_status": "Verified", "topic": "Widgets", "segment": "",
     "last_verified": "2026-11-01", "time_sensitive": False},
    {"id": "bbbb222222", "question": "How long are widget logs kept?",
     "current_answer": "Widget logs are kept for a configurable period.",
     "doc_hints": [], "answer_status": "Verified", "topic": "Widgets", "segment": "",
     "last_verified": "2026-10-01", "time_sensitive": True},
]


def faq_doc(rows: list[dict[str, Any]] | None = None, synced_at: str = "2026-11-14T12:00:00Z",
            **overrides: Any) -> dict[str, Any]:
    rows = FAQ_ROWS if rows is None else rows
    return {"version": "2026-11-14-abcd1234", "synced_at": synced_at, "row_count": len(rows),
            "rows": rows, **overrides}


def write_package(root: Path, name: str, *, faq: str | None = "data/faq.json",
                  profile: str = "appeng", extra: str = "",
                  faq_data: dict[str, Any] | None = None) -> Path:
    """A package folder under `root` (profile from the repo's profiles/)."""
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    lines = [f'name = "{name}"', 'version = "3"', 'description = "Test package"',
             'audience = "Testers"', f'profile = "{profile}"']
    if faq is not None:
        lines.append(f'faq = "{faq}"')
    (folder / "package.toml").write_text("\n".join(lines) + "\n" + extra, encoding="utf-8")
    if faq_data is not None:
        (folder / "data").mkdir(exist_ok=True)
        (folder / "data" / FAQ_FILE).write_text(json.dumps(faq_data), encoding="utf-8")
    return folder


# ---------- package.toml ----------

def test_committed_packages_load(committed_packages_dir):
    assert available_packages(committed_packages_dir) == ["appeng", "sales"]
    appeng = load_package("appeng", committed_packages_dir, PROFILES)
    assert appeng.profile.name == "appeng" and appeng.version
    assert appeng.faq_path == (committed_packages_dir / "appeng" / "data" / FAQ_FILE).resolve()
    sales = load_package("sales", committed_packages_dir, PROFILES)
    assert sales.profile.name == "sales"
    assert sales.faq_path is None  # docs only until a sales FAQ exists


def test_repo_package_tomls_are_valid_and_data_is_gitignored():
    for name in ("appeng", "sales"):
        package = load_package(name, REPO / "packages", PROFILES)
        assert package.name == name and package.description and package.audience
    ignore = (REPO / ".gitignore").read_text(encoding="utf-8")
    assert "/packages/*/data/" in ignore


@pytest.mark.parametrize("name", ["..", ".", "", "/etc", "appeng/", "../packages/appeng",
                                  "appeng/../sales", "data"])
def test_traversal_like_package_names_rejected(name, committed_packages_dir):
    with pytest.raises(PackageError, match="unknown package"):
        load_package(name, committed_packages_dir, PROFILES)
    with pytest.raises(PackageError, match="unknown package"):
        resolve_package(name, committed_packages_dir, PROFILES)


@pytest.mark.parametrize(("extra", "faq", "profile", "match"), [
    ("bogus = 1\n", "data/faq.json", "appeng", "unknown key"),
    ("", "../outside.json", "appeng", "inside the package directory"),
    ("", "/etc/passwd", "appeng", "inside the package directory"),
    ("", "data/faq.json", "nope", "profile: unknown profile"),
])
def test_invalid_package_toml(tmp_path, extra, faq, profile, match):
    write_package(tmp_path, "p", faq=faq, profile=profile, extra=extra)
    with pytest.raises(PackageError, match=match):
        load_package("p", tmp_path, PROFILES)


def test_package_name_must_match_folder_and_keys_are_required(tmp_path):
    folder = write_package(tmp_path, "p")
    text = (folder / "package.toml").read_text(encoding="utf-8")
    (folder / "package.toml").write_text(text.replace('name = "p"', 'name = "q"'),
                                         encoding="utf-8")
    with pytest.raises(PackageError, match="must match the folder name"):
        load_package("p", tmp_path, PROFILES)
    (folder / "package.toml").write_text(text.replace('version = "3"\n', ""), encoding="utf-8")
    with pytest.raises(PackageError, match="version must be a non-empty string"):
        load_package("p", tmp_path, PROFILES)
    (folder / "package.toml").write_text("name = [", encoding="utf-8")
    with pytest.raises(PackageError, match="invalid TOML"):
        load_package("p", tmp_path, PROFILES)


def test_profile_alias_falls_back_to_a_docs_only_profile(tmp_path):
    package = resolve_package("sales", tmp_path, PROFILES)  # no packages here at all
    assert package.from_profile and package.faq_path is None
    assert package.profile == load_profile("sales", PROFILES)
    with pytest.raises(PackageError, match="unknown package 'nope'; available: none"):
        resolve_package("nope", tmp_path, PROFILES)


# ---------- CLI ----------

def test_package_flag_and_profile_alias(committed_packages_dir):
    parse = cli.build_parser().parse_args
    assert cli.package_name(parse(["--live"])) == "appeng"
    assert cli.package_name(parse(["--live", "--package", "sales"])) == "sales"
    assert cli.package_name(parse(["--live", "--profile", "sales"])) == "sales"
    assert cli.package_name(parse(["--live", "--package", "sales", "--profile", "sales"])) \
        == "sales"
    with pytest.raises(cli.SettingError, match="disagree"):
        cli.package_name(parse(["--live", "--package", "sales", "--profile", "appeng"]))


def test_apply_package_sets_profile_settings_and_faq_path(committed_packages_dir):
    args = cli.build_parser().parse_args(["--live"])
    package = load_package("appeng", committed_packages_dir, PROFILES)
    cli.apply_package(args, package, {})
    assert args.knowledge_package is package
    assert args.faq_path == package.faq_path
    assert args.sources == package.profile.sources
    assert args.keyterms == list(package.profile.settings["keyterms"])


@pytest.mark.parametrize("argv", [
    ["--live", "--package", "nope"],
    ["--live", "--profile", "../profiles/appeng"],
    ["--live", "--package", "sales", "--profile", "appeng"],
])
def test_main_bad_package_exits_2_one_line(argv, monkeypatch, capsys):
    for name in ("DEEPGRAM_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert cli.main(argv) == 2
    err = capsys.readouterr().err.strip()
    assert len(err.splitlines()) == 1 and err.startswith("live-answer-assist: error: ")


def test_list_packages_needs_no_keys_and_shows_faq_state(monkeypatch, capsys, tmp_path):
    for name in ("DEEPGRAM_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    write_package(tmp_path, "withfaq", faq_data=faq_doc())
    write_package(tmp_path, "unsynced")
    write_package(tmp_path, "docsonly", faq=None, profile="sales")
    write_package(tmp_path, "broken", extra="bogus = 1\n")
    monkeypatch.setattr(cli, "default_packages_dir", lambda: tmp_path)
    assert cli.main(["--list-packages"]) == 0
    out = capsys.readouterr().out
    lines = {line.split()[0]: line for line in out.splitlines()}
    assert "[docs + FAQ]" in lines["withfaq"] and "v3" in lines["withfaq"]
    assert "[docs + FAQ (not synced yet)]" in lines["unsynced"]
    assert "[docs only]" in lines["docsonly"]
    assert "(invalid:" in lines["broken"]
    assert "Esperanto" not in out  # no FAQ content


def test_list_packages_is_a_mode():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["--live", "--list-packages"])


ESPERANTO_Q = "Can the widget endpoint return results in Esperanto?"
FAQ_WRITER = f"""QUESTION: {ESPERANTO_Q}
SAY THIS: Yes, set lang=eo on the widget endpoint.
LINKS:
CONFIDENCE: Medium — none"""


def _faq_replay(fakes: dict[str, Any], monkeypatch, root: Path, *extra: str) -> list[Any]:
    """Replay one customer question with packages from `root`; return the writer calls."""
    monkeypatch.setattr(cli, "default_packages_dir", lambda: root)
    FakeStt.events = [_customer(ESPERANTO_Q)]
    fakes["llm"].handler = lambda call: (
        critic_json() if "# Card to review" in call.user else FAQ_WRITER)
    assert cli.main(_replay_args(fakes, *extra)) == 0
    return [c for c in fakes["llm"].calls if "# Card to review" not in c.user]


def test_replay_with_package_faq_prints_status_and_feeds_writer(fakes, monkeypatch, capsys,
                                                                tmp_path):
    synced = (datetime.now(timezone.utc) - timedelta(days=3, hours=1))
    write_package(tmp_path, "kb", faq_data=faq_doc(
        synced_at=synced.strftime("%Y-%m-%dT%H:%M:%SZ")))
    writers = _faq_replay(fakes, monkeypatch, tmp_path, "--package", "kb")
    out = capsys.readouterr().out
    assert "package kb v3: FAQ v2026-11-14-abcd1234 synced 3 d ago, 2 rows" in out
    assert "warning: the FAQ is" not in out
    retrieved = writers[0].system[-2]["text"]
    assert retrieved.startswith("# Knowledge sources (retrieved for this question)")
    assert f"internal FAQ: {ESPERANTO_Q}" in retrieved
    # The FAQ rules come after the retrieved block, only because an FAQ entry is in it.
    assert writers[0].system[-1]["text"].startswith("# Internal FAQ entries")
    assert "(verified 2026-11-01)" in retrieved
    assert "faq:" not in retrieved  # the chunk key is never shown as a URL
    assert "Yes, set lang=eo" in out  # the FAQ-informed card is shown, with no link


def test_replay_stale_faq_warns_and_keeps_working(fakes, monkeypatch, capsys, tmp_path):
    write_package(tmp_path, "kb", faq_data=faq_doc(synced_at="2026-01-01T00:00:00Z"))
    _faq_replay(fakes, monkeypatch, tmp_path, "--profile", "kb")  # alias
    out = capsys.readouterr().out
    assert "warning: the FAQ is" in out and "days old (over 7)" in out
    assert "Yes, set lang=eo" in out


@pytest.mark.parametrize(("content", "reason"), [
    (None, "faq.json not found"),
    ("{not json", "faq.json is not valid JSON"),
    (json.dumps(faq_doc(row_count=5)), "faq.json rows do not match row_count"),
])
def test_replay_missing_or_invalid_faq_runs_docs_only(fakes, monkeypatch, capsys, tmp_path,
                                                      content, reason):
    folder = write_package(tmp_path, "kb")
    if content is not None:
        (folder / "data").mkdir()
        (folder / "data" / FAQ_FILE).write_text(content, encoding="utf-8")
    writers = _faq_replay(fakes, monkeypatch, tmp_path, "--package", "kb")
    out = capsys.readouterr().out
    assert f"package kb v3: FAQ unavailable ({reason}), docs only" in out
    assert "internal FAQ" not in writers[0].system[-1]["text"]
    assert out.rstrip().endswith("replay finished")


def test_replay_sales_package_is_docs_only(fakes, monkeypatch, capsys, committed_packages_dir):
    writers = _faq_replay(fakes, monkeypatch, committed_packages_dir, "--package", "sales")
    out = capsys.readouterr().out
    assert "package sales v1: docs only (no internal FAQ)" in out
    assert "internal FAQ:" not in writers[0].system[-1]["text"]


# ---------- faq.json reader and status ----------

def _write_faq(tmp_path: Path, data: Any) -> Path:
    path = tmp_path / FAQ_FILE
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return path


def test_read_faq_valid(tmp_path):
    faq = read_faq(_write_faq(tmp_path, faq_doc()))
    assert faq.ok and faq.row_count == 2 and faq.skipped == 0
    assert faq.version == "2026-11-14-abcd1234"
    assert faq.synced_at == datetime(2026, 11, 14, 12, tzinfo=timezone.utc)
    assert faq.rows[0]["question"] == ESPERANTO_Q


def test_read_faq_skips_unusable_rows_and_unknown_keys(tmp_path):
    rows = [{**FAQ_ROWS[0], "accounts": "should never be kept"},
            {"question": "No answer?", "current_answer": ""}, "not a row",
            {**FAQ_ROWS[1], "answer_status": "Needs review"},
            {k: v for k, v in FAQ_ROWS[1].items() if k != "answer_status"}]
    faq = read_faq(_write_faq(tmp_path, faq_doc(rows=rows)))
    assert faq.ok and faq.row_count == 1 and faq.skipped == 4
    assert "accounts" not in faq.rows[0]


@pytest.mark.parametrize(("data", "error"), [
    ("{oops", "not valid JSON"),
    ("[]", "not a JSON object"),
    (faq_doc(version=""), "has no version"),
    (faq_doc(synced_at="yesterday"), "no valid synced_at"),
    (faq_doc(row_count=7), "do not match row_count"),
    (faq_doc(rows=[{"question": "q"}]), "no usable rows"),
])
def test_read_faq_invalid_never_raises(tmp_path, data, error):
    faq = read_faq(_write_faq(tmp_path, data))
    assert not faq.ok and error in faq.error and faq.rows == []


def test_read_faq_missing_file(tmp_path):
    faq = read_faq(tmp_path / "nope.json")
    assert not faq.ok and faq.error == "faq.json not found"


def _package(faq_path: Path | None = Path("/x/faq.json"), from_profile: bool = False) -> Package:
    return Package(name="kb", version="3", description="d", audience="a",
                   profile=load_profile("appeng", PROFILES), faq_path=faq_path,
                   from_profile=from_profile)


def test_faq_status_lines():
    fresh = LoadedFaq(rows=[{}], version="v9", synced_at=NOW - timedelta(days=3, hours=2),
                      row_count=87)
    assert faq_status(_package(), fresh, NOW) == [
        "package kb v3: FAQ vv9 synced 3 d ago, 87 rows; docs + internal FAQ (FAQ never linked)"
    ]
    stale = LoadedFaq(rows=[{}], version="v9", synced_at=NOW - timedelta(days=9), row_count=1,
                      skipped=2)
    lines = faq_status(_package(), stale, NOW)
    assert "1 rows, 2 skipped" in lines[0] and len(lines) == 2
    assert lines[1].startswith("warning: the FAQ is 9 days old (over 7)")
    week = LoadedFaq(rows=[{}], version="v", synced_at=NOW - timedelta(days=7), row_count=1)
    assert len(faq_status(_package(), week, NOW)) == 1  # exactly 7 days is not stale yet
    missing = LoadedFaq(error="faq.json not found")
    assert faq_status(_package(), missing, NOW) == [
        "package kb v3: FAQ unavailable (faq.json not found), docs only"]
    assert faq_status(_package(faq_path=None), None, NOW) == [
        "package kb v3: docs only (no internal FAQ)"]
    alias = package_from_profile(load_profile("sales", PROFILES))
    assert faq_status(alias, None, NOW) == ["package sales: docs only (no internal FAQ)"]


def test_faq_status_future_sync_time_is_just_now():
    future = LoadedFaq(rows=[{}], version="v", synced_at=NOW + timedelta(hours=2), row_count=1)
    assert "synced just now" in faq_status(_package(), future, NOW)[0]


@pytest.mark.parametrize(("delta", "text"), [
    (timedelta(seconds=5), "just now"), (timedelta(minutes=12), "12 min ago"),
    (timedelta(hours=5), "5 h ago"), (timedelta(hours=47), "47 h ago"),
    (timedelta(days=3), "3 d ago"),
])
def test_format_age(delta, text):
    assert format_age(delta) == text


def test_replay_faq_row_brings_its_allowlisted_docs_page(fakes, monkeypatch, capsys, tmp_path):
    from tests.test_cli import DIAR
    rows = [{**FAQ_ROWS[0], "doc_hints": [DIAR + "#setup", "https://evil.example/x"]}]
    write_package(tmp_path, "kb", faq_data=faq_doc(rows=rows))
    writers = _faq_replay(fakes, monkeypatch, tmp_path, "--package", "kb")
    retrieved = writers[0].system[-2]["text"]
    assert f"internal FAQ: {ESPERANTO_Q}" in retrieved
    assert f"URL: {DIAR}" in retrieved  # the hinted docs page came along (it is allowlisted)
    assert "evil.example" not in retrieved
    capsys.readouterr()
