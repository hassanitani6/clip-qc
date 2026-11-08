import csv
import json
import os
import sys

import pytest

from clip_qc import cli
from clip_qc.cli import main

pytestmark = pytest.mark.needs_ffmpeg


def _report(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_score_folder_writes_json_and_flags_outliers(clips, tmp_path, capsys):
    out = tmp_path / "r.json"
    assert main(["score", str(clips), "-o", str(out)]) == 0
    rep = _report(out)
    flags = {r["clip"]: r["flags"] for r in rep["clips"]}
    assert flags == {"soft.mkv": ["soft"], "shaky.mkv": ["shaky"], "sharp.mkv": [], "pan.mkv": []}
    assert rep["skipped"] == [] and rep["tool"].startswith("clip-qc ")
    assert "2 flagged" in capsys.readouterr().out
    assert not list(tmp_path.glob("*.part")) and not list(tmp_path.glob(".r.json.*"))


def test_score_csv_without_shake(clips, tmp_path):
    out = tmp_path / "r.csv"
    assert main(["score", str(clips), "-o", str(out), "--no-shake", "--sort", "focus"]) == 0
    rows = list(csv.DictReader(out.read_text(encoding="utf-8").splitlines()))
    assert rows[0]["clip"] == "soft.mkv" and rows[0]["flags"] == "soft" and rows[0]["jitter"] == ""


def test_existing_report_is_kept_without_overwrite(clips, tmp_path, capsys):
    out = tmp_path / "r.json"
    out.write_text("keep", encoding="utf-8")
    assert main(["score", str(clips / "sharp.mkv"), "-o", str(out)]) == 2
    assert "already exist" in capsys.readouterr().err and out.read_text(encoding="utf-8") == "keep"
    assert main(["score", str(clips / "sharp.mkv"), "-o", str(out), "--overwrite"]) == 0
    assert _report(out)["clips"][0]["clip"] == "sharp.mkv"


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need extra rights on Windows")
def test_report_that_is_an_input_is_refused_even_with_overwrite(clips, tmp_path, capsys):
    out = tmp_path / "r.json"
    out.symlink_to(clips / "sharp.mkv")
    before = (clips / "sharp.mkv").read_bytes()
    assert main(["score", str(clips / "sharp.mkv"), "-o", str(out), "--overwrite"]) == 2
    assert "would replace an input" in capsys.readouterr().err
    assert (clips / "sharp.mkv").read_bytes() == before


def test_windows_reserved_report_name(clips, tmp_path, capsys):
    assert main(["score", str(clips), "-o", str(tmp_path / "CON .json")]) == 2
    assert "reserved device name" in capsys.readouterr().err


def test_report_folder_blocked_by_a_file(clips, tmp_path, capsys):
    blocker = tmp_path / "out"
    blocker.write_text("x", encoding="utf-8")
    assert main(["score", str(clips), "-o", str(blocker / "r.json")]) == 2
    assert "is not a folder" in capsys.readouterr().err


def test_report_must_be_json_or_csv(clips, tmp_path, capsys):
    assert main(["score", str(clips), "-o", str(tmp_path / "r.txt")]) == 2
    assert ".json or .csv" in capsys.readouterr().err


def test_missing_and_non_video_inputs(tmp_path, capsys):
    assert main(["score", str(tmp_path / "nope.mp4")]) == 2
    assert "not found" in capsys.readouterr().err
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    assert main(["score", str(tmp_path / "notes.txt")]) == 2
    assert "not a video file" in capsys.readouterr().err
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["score", str(empty), "-o", str(tmp_path / "r.json")]) == 2
    assert "no video files found" in capsys.readouterr().err


def test_unreadable_clip_is_skipped_and_reported(clips, tmp_path, capsys):
    (clips / "broken.mp4").write_text("not video", encoding="utf-8")
    out = tmp_path / "r.json"
    assert main(["score", str(clips), "-o", str(out), "--no-shake"]) == 1
    rep = _report(out)
    assert [s["clip"] for s in rep["skipped"]] == ["broken.mp4"] and len(rep["clips"]) == 4
    assert "broken.mp4: skipped" in capsys.readouterr().err


def test_hidden_files_skipped_recursion_optional_duplicates_once(clips, tmp_path):
    sub = clips / "day2"
    sub.mkdir()
    (clips / "pan.mkv").rename(sub / "pan.mkv")
    (clips / ".hidden.mkv").write_text("x", encoding="utf-8")
    out = tmp_path / "r.json"
    assert main(["score", str(clips), str(clips / "sharp.mkv"), "-o", str(out), "--no-shake"]) == 0
    assert sorted(r["clip"] for r in _report(out)["clips"]) == ["shaky.mkv", "sharp.mkv", "soft.mkv"]
    assert main(["score", str(clips), "-o", str(out), "--no-shake", "--recursive", "--overwrite"]) == 0
    assert "pan.mkv" in {r["clip"] for r in _report(out)["clips"]}


@pytest.mark.parametrize("args,message", [
    (["--fps", "0"], "--fps must be"), (["--fps", "nan"], "--fps must be"),
    (["--shaky-above", "-1"], "--shaky-above must be"), (["--shaky-above", "inf"], "--shaky-above must be"),
])
def test_bad_numbers(clips, tmp_path, capsys, args, message):
    assert main(["score", str(clips), "-o", str(tmp_path / "r.json"), *args]) == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "r.json").exists()


def test_interrupted_write_keeps_the_old_report_and_leaves_no_part(clips, tmp_path, monkeypatch):
    out = tmp_path / "r.json"
    out.write_text("old", encoding="utf-8")

    def boom(tmp):
        tmp.write_text("half", encoding="utf-8")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        cli._atomic(out, boom)
    assert out.read_text(encoding="utf-8") == "old"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["clips", "r.json"]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_report_gets_normal_permissions(clips, tmp_path):
    out = tmp_path / "r.json"
    old = os.umask(0o022)
    try:
        assert main(["score", str(clips / "sharp.mkv"), "-o", str(out), "--no-shake"]) == 0
    finally:
        os.umask(old)
    assert out.stat().st_mode & 0o777 == 0o644


def test_missing_ffmpeg_is_a_clean_error(clips, tmp_path, monkeypatch, capsys):
    from clip_qc import video
    monkeypatch.setattr(video.shutil, "which", lambda name: None)
    assert main(["score", str(clips), "-o", str(tmp_path / "r.json")]) == 2
    assert "ffmpeg was not found" in capsys.readouterr().err


def test_demo_writes_four_clips_and_refuses_to_overwrite(tmp_path, capsys):
    d = tmp_path / "demo"
    assert main(["demo", "-o", str(d)]) == 0
    assert sorted(p.name for p in d.iterdir()) == ["pan.mkv", "shaky.mkv", "sharp.mkv", "soft.mkv"]
    assert main(["demo", "-o", str(d)]) == 2
    assert "already exist" in capsys.readouterr().err


def test_doctor(capsys):
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "clip-qc doctor report" in out and "ffmpeg version" in out


def test_doctor_redacts_home_and_email():
    from clip_qc.doctor import redact
    text = redact("/Users/someone/clips and C:\\Users\\someone\\x and me@example.com and api_key=abc")
    assert "someone" not in text and "example.com" not in text and "abc" not in text
