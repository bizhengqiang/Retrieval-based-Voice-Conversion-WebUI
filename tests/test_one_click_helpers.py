from pathlib import Path

import pytest

from infer.modules.one_click import (
    find_index_for_model,
    find_latest_model_weight,
    pick_first_audio_file,
    sanitize_model_name,
)


def test_sanitize_model_name_accepts_common_names():
    assert sanitize_model_name("my_voice-01") == "my_voice-01"
    assert sanitize_model_name(" 用户声音 ") == "用户声音"


@pytest.mark.parametrize("value", ["", "../escape", "a/b", "a\\b", ".hidden", "name?bad"])
def test_sanitize_model_name_rejects_unsafe_names(value):
    with pytest.raises(ValueError):
        sanitize_model_name(value)


def test_find_latest_model_weight_prefers_matching_newest(tmp_path):
    root = tmp_path / "weights"
    root.mkdir()
    old = root / "alice_old.pth"
    new = root / "alice_new.pth"
    other = root / "bob.pth"
    old.write_text("old")
    other.write_text("other")
    new.write_text("new")
    assert find_latest_model_weight("alice", root) == new


def test_find_index_for_model_skips_trained_index(tmp_path):
    logs = tmp_path / "logs"
    assets = tmp_path / "assets"
    logs.mkdir()
    assets.mkdir()
    (logs / "trained_IVF_demo.index").write_text("ignored")
    expected = assets / "demo_added.index"
    expected.write_text("index")
    assert find_index_for_model("demo", [logs, assets]) == str(expected)


def test_pick_first_audio_file_ignores_non_audio(tmp_path):
    root = tmp_path / "vocal"
    root.mkdir()
    (root / "note.txt").write_text("ignore")
    wav = root / "song_vocals.wav"
    wav.write_text("audio")
    assert pick_first_audio_file(root) == wav
