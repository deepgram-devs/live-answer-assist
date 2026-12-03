"""Tester probes: the locally supplied Notion FAQ id (packages/<name>/data/faq_sync.toml).

All in tmp_path; never touches the real packages/appeng/data/faq_sync.toml.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from live_answer_assist.packages import MAX_LOCAL_FAQ_SYNC_BYTES, faq_sync_source, load_package
from live_answer_assist.profiles import default_profiles_dir

FAKE = "abcdef01-2345-4678-9abc-def012345678"  # fake id
HINT = "set the Notion FAQ id"
SHOWN = "packages/kb/data/faq_sync.toml"


def _package(tmp_path: Path, local: bytes | None, committed: str = ""):
    folder = tmp_path / "packages" / "kb"
    (folder / "data").mkdir(parents=True)
    (folder / "package.toml").write_text(
        'name = "kb"\nversion = "1"\ndescription = "d"\naudience = "a"\nprofile = "appeng"\n'
        f'faq = "data/faq.json"\n\n[faq_sync]\nnotion_data_source = "{committed}"\n',
        encoding="utf-8")
    if local is not None:
        (folder / "data" / "faq_sync.toml").write_bytes(local)
    return load_package("kb", folder.parent, default_profiles_dir())


@pytest.mark.parametrize("local", [b"", b"\n\n", b"# just a comment\n",
                                   b'notion_data_source = ""\n',
                                   b'notion_data_source = "   "\n'])
def test_empty_local_file_falls_back_to_hint(tmp_path, local) -> None:
    source, missing = faq_sync_source(_package(tmp_path, local))
    assert source == "" and missing.startswith(HINT) and SHOWN in missing


@pytest.mark.parametrize("local", [b"", b'notion_data_source = ""\n'])
def test_empty_local_file_falls_back_to_committed_id(tmp_path, local) -> None:
    assert faq_sync_source(_package(tmp_path, local, committed=FAKE)) == (FAKE, "")


@pytest.mark.parametrize("value, expected", [
    (FAKE, FAKE),
    (FAKE.upper(), FAKE),
    (FAKE.replace("-", ""), FAKE.replace("-", "")),
    (FAKE.replace("-", "").upper(), FAKE.replace("-", "")),
    (f"  {FAKE}  ", FAKE),
])
def test_id_forms_are_accepted_and_normalized(tmp_path, value, expected) -> None:
    local = f'notion_data_source = "{value}"\n'.encode()
    assert faq_sync_source(_package(tmp_path, local)) == (expected, "")


def test_local_wins_over_committed(tmp_path) -> None:
    other = "11111111-2222-4333-8444-555555555555"
    local = f'notion_data_source = "{FAKE}"\n'.encode()
    assert faq_sync_source(_package(tmp_path, local, committed=other)) == (FAKE, "")


@pytest.mark.parametrize("local, match", [
    (f'notion_data_source = "{FAKE}x"\n'.encode(), "must be a Notion id"),
    (f'notion_data_source = "{FAKE[:-1]}"\n'.encode(), "must be a Notion id"),
    (f'notion_data_source = "https://notion.so/{FAKE}"\n'.encode(), "must be a Notion id"),
    (f'notion_data_source = ["{FAKE}"]\n'.encode(), "must be a Notion id"),
    (f'notion_data_source = "{FAKE}"\nextra = "{FAKE}"\n'.encode(), "unknown key"),
    (f'[faq_sync]\nnotion_data_source = "{FAKE}"\nextra = "{FAKE}"\n'.encode(), "unknown key"),
    (f'notion_data_source = {FAKE}\n'.encode(), "not valid TOML"),
    (f'notion_data_source = "{FAKE}"\nnotion_data_source = "{FAKE}"\n'.encode(),
     "not valid TOML"),
    (b"\xff\xfe\x00garbage\x80", "not valid TOML"),
    (b"\x00\x01\x02\x03", "not valid TOML"),
    (f'{FAKE}\n'.encode(), "not valid TOML"),
])
def test_bad_local_file_one_line_no_id_no_content(tmp_path, local, match) -> None:
    source, missing = faq_sync_source(_package(tmp_path, local, committed=""))
    assert source == "" and match in missing, missing
    assert "\n" not in missing and SHOWN in missing
    assert FAKE not in missing.lower() and FAKE.replace("-", "") not in missing.lower()
    assert FAKE[:8] not in missing.lower()


def test_faq_sync_table_form_is_accepted(tmp_path) -> None:
    local = f'[faq_sync]\nnotion_data_source = "{FAKE}"\n'.encode()
    assert faq_sync_source(_package(tmp_path, local, committed="")) == (FAKE, "")


def test_bad_local_file_does_not_fall_back_to_committed(tmp_path) -> None:
    """A broken local file is reported, not silently replaced by the committed id."""
    source, missing = faq_sync_source(
        _package(tmp_path, b'notion_data_source = "nope"\n', committed=FAKE))
    assert source == "" and "must be a Notion id" in missing


def test_huge_local_file_is_refused_without_reading_it_all(tmp_path) -> None:
    big = f'notion_data_source = "{FAKE}"\n'.encode() + b"#" * (MAX_LOCAL_FAQ_SYNC_BYTES * 50)
    source, missing = faq_sync_source(_package(tmp_path, big))
    assert source == "" and "too large" in missing and FAKE not in missing


def test_local_file_exactly_at_limit_is_read(tmp_path) -> None:
    line = f'notion_data_source = "{FAKE}"\n'.encode()
    local = line + b"#" * (MAX_LOCAL_FAQ_SYNC_BYTES - len(line))
    assert len(local) == MAX_LOCAL_FAQ_SYNC_BYTES
    assert faq_sync_source(_package(tmp_path, local)) == (FAKE, "")


def test_local_path_is_a_directory(tmp_path) -> None:
    package = _package(tmp_path, None)
    package.faq_sync_file.mkdir()
    source, missing = faq_sync_source(package)
    assert source == "" and "cannot read" in missing and SHOWN in missing


def test_id_written_as_a_key_is_not_echoed(tmp_path) -> None:
    source, missing = faq_sync_source(_package(tmp_path, f'{FAKE} = ""\n'.encode()))
    assert source == "" and "unknown key" in missing
    assert FAKE not in missing.lower()
