"""Fixes from the pre-release reviews: CSV formulas, hangs, oversized input, flat clips, disguised formats,
per-clip errors, control characters and the report folder."""

import json
import os
import subprocess
import sys

import pytest

from clip_qc import cli, video
from clip_qc.cli import main


def _lavfi(path, src, codec="ffv1"):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", src, "-c:v", codec, str(path)], check=True)
    return path


def test_csv_cells_that_look_like_formulas_are_neutralised():
    rows = [{"clip": "=HYPERLINK(1).mp4", "path": "-tiny.mp4", "flags": [], "warnings": [], "focus": 1.0},
            {"clip": "@x.mp4", "path": "+y.mp4", "flags": [], "warnings": [], "focus": -2.0}]
    lines = cli._csv_text(rows).splitlines()
    assert lines[1].startswith("'=HYPERLINK(1).mp4,") and ",'-tiny.mp4" in lines[1]
    assert lines[2].startswith("'@x.mp4,") and ",'+y.mp4" in lines[2]
    assert ",-2.0," in lines[2]  # numbers are left alone


def _sleeper(cmd, err):
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err)


def test_stalled_motion_read_is_stopped_whatever_the_claimed_length(monkeypatch, tmp_path):
    started = []
    monkeypatch.setattr(video, "_spawn", lambda cmd, err: started.append(_sleeper(cmd, err)) or started[-1])
    monkeypatch.setattr(video, "STALL_TIMEOUT_S", 1)
    monkeypatch.setattr(video, "tool", lambda name: name)
    with pytest.raises(video.VideoError, match="produced no frames"):
        list(video.small_frames(tmp_path / "x.mp4", 25))
    assert started and started[0].poll() is not None  # ffmpeg was killed, not left running


def test_stalled_frame_read_is_stopped(monkeypatch, tmp_path):
    started = []
    monkeypatch.setattr(video, "_spawn", lambda cmd, err: started.append(_sleeper(cmd, err)) or started[-1])
    monkeypatch.setattr(video, "RUN_TIMEOUT_S", 1)
    monkeypatch.setattr(video, "tool", lambda name: name)
    with pytest.raises(video.VideoError, match="took more than 1 s"):
        video.read_frame(tmp_path / "x.mp4", 0.0)
    assert started[0].poll() is not None


def test_output_beyond_the_cap_is_stopped(monkeypatch, tmp_path):
    def flood(cmd, err):
        return subprocess.Popen([sys.executable, "-c", "import sys\nwhile True: sys.stdout.buffer.write(b'x' * 65536)"],
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err)
    monkeypatch.setattr(video, "_spawn", flood)
    with pytest.raises(video.VideoError, match="far more data"):
        video._run_capped(["ffmpeg"], tmp_path / "x.mp4", 100_000, "read it")


@pytest.mark.needs_ffmpeg
def test_absurd_shapes_are_refused_before_decoding(tmp_path):
    tall = _lavfi(tmp_path / "tall.mkv", "color=c=gray:size=100x600:duration=1")
    with pytest.raises(video.VideoError, match="too tall"):
        video.probe(tall)
    wide = _lavfi(tmp_path / "wide.mkv", "color=c=gray:size=1920x40:duration=1")
    with pytest.raises(video.VideoError, match="too wide"):
        video.probe(wide)


@pytest.mark.needs_ffmpeg
def test_flat_and_tiny_clips_get_warnings(tmp_path, capsys):
    d = tmp_path / "c"
    d.mkdir()
    _lavfi(d / "black.mkv", "color=c=black:size=640x360:duration=1")
    _lavfi(d / "tiny.mkv", "testsrc=size=160x120:duration=1")
    out = tmp_path / "r.json"
    assert main(["score", str(d), "-o", str(out), "--no-shake"]) == 0
    rows = {r["clip"]: r for r in json.loads(out.read_text(encoding="utf-8"))["clips"]}
    assert any("no detail" in w for w in rows["black.mkv"]["warnings"])
    assert any("small source (160 x 120)" in w for w in rows["tiny.mkv"]["warnings"])
    err = capsys.readouterr().err
    assert "warning: black.mkv: no detail" in err


@pytest.mark.needs_ffmpeg
def test_disguised_concat_list_is_refused(clips):
    # Without the format allow-list ffmpeg would follow this list and read another file.
    fake = clips / "innocent.mp4"
    fake.write_text("ffconcat version 1.0\nfile 'sharp.mkv'\n", encoding="utf-8")
    with pytest.raises(video.VideoError, match="not a readable video"):
        video.probe(fake)


def test_every_ffmpeg_call_is_restricted_to_local_files_and_video_formats(monkeypatch, tmp_path):
    seen = []

    class Stop(Exception):
        pass

    def record(cmd, *a, **k):
        seen.append(cmd)
        raise Stop

    monkeypatch.setattr(video.subprocess, "Popen", record)
    monkeypatch.setattr(video.subprocess, "run", record)
    monkeypatch.setattr(video, "tool", lambda name: name)
    clip = tmp_path / "a.mp4"
    for call in (lambda: video.probe(clip), lambda: video.read_frame(clip, 1.0),
                 lambda: list(video.small_frames(clip, 25))):
        with pytest.raises(Stop):
            call()
    assert len(seen) == 3
    for cmd in seen:
        i = cmd.index("-protocol_whitelist")
        assert cmd[i + 1] == "file"
        assert cmd[cmd.index("-format_whitelist") + 1] == video.FORMATS
        assert video._url(clip) in cmd and not any(c == str(clip) for c in cmd)


@pytest.mark.needs_ffmpeg
def test_per_clip_os_error_is_a_skip_not_a_crash(clips, tmp_path, monkeypatch):
    from clip_qc import score
    real = score.score_clip

    def flaky(path, **kw):
        if path.name == "pan.mkv":
            raise PermissionError(13, "Permission denied")
        return real(path, **kw)

    monkeypatch.setattr(score, "score_clip", flaky)
    out = tmp_path / "r.json"
    assert main(["score", str(clips), "-o", str(out), "--no-shake"]) == 1
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert [s["clip"] for s in rep["skipped"]] == ["pan.mkv"] and len(rep["clips"]) == 3
    assert rep["skipped"][0]["reason"] == "Permission denied"


@pytest.mark.skipif(sys.platform == "win32", reason="control characters aren't allowed in Windows file names")
@pytest.mark.needs_ffmpeg
def test_control_characters_in_names_are_not_printed(tmp_path, capsys):
    d = tmp_path / "c"
    d.mkdir()
    (d / "bad\x1b[2Jname.mp4").write_text("not video", encoding="utf-8")
    assert main(["score", str(d), "-o", str(tmp_path / "r.json"), "--no-shake"]) == 1
    captured = capsys.readouterr()
    assert "\x1b" not in captured.err + captured.out and "bad?[2Jname.mp4" in captured.err


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_unwritable_report_folder_is_found_before_scoring(clips, tmp_path, monkeypatch, capsys):
    from clip_qc import score

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root can write anywhere")
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    called = []
    monkeypatch.setattr(score, "score_clip", lambda *a, **k: called.append(a))
    monkeypatch.setattr(video, "tool", lambda name: name)
    try:
        assert main(["score", str(clips), "-o", str(locked / "r.json")]) == 2
    finally:
        locked.chmod(0o700)
    assert "can't write the report" in capsys.readouterr().err and called == []


@pytest.mark.skipif(sys.platform == "win32", reason="control characters aren't allowed in Windows file names")
@pytest.mark.needs_ffmpeg
def test_no_absolute_path_or_control_character_reaches_screen_or_reports(clips, tmp_path, monkeypatch, capsys):
    # ffprobe rewrites control characters in its own messages, so the path no longer matches the name we know.
    (clips / "bad\x1b[2Jname.mp4").write_text("not video", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    texts = []
    for report in ("r.json", "r.csv"):
        assert main(["score", "clips", "-o", report, "--no-shake"]) == 1
        captured = capsys.readouterr()
        texts += [captured.out, captured.err, (tmp_path / report).read_text(encoding="utf-8")]
    absolute = {str(tmp_path), str(tmp_path.resolve())}
    for text in texts:
        assert not any(a in text for a in absolute) and "file:" not in text
        assert not any(ch in text for ch in "\x1b\x00\x07\x7f")
    assert "bad?[2Jname.mp4" in texts[1]


def test_why_keeps_the_message_but_drops_a_rewritten_path(tmp_path):
    clip = tmp_path / "odd.mp4"
    msg = f"/elsewhere/{tmp_path.name}/od\\033d.mp4: Invalid data found when processing input".encode()
    assert video._why(msg, clip) == "Invalid data found when processing input"


def test_why_falls_back_to_a_generic_message_when_a_path_survives(tmp_path):
    clip = tmp_path / "odd.mp4"
    msg = b"Error opening input: No such file C:\\Users\\x\\od\\033d.mp4"
    assert video._why(msg, clip) == "ffmpeg couldn't open it"
    assert video._why(b"file:/x/od\\033d.mp4", clip) == "ffmpeg couldn't open it"


def test_report_text_cells_are_cleaned_but_formula_prefix_kept(tmp_path):
    rows = [{"clip": "=a\x1bb.mp4", "path": "c/=a\x1bb.mp4", "flags": [], "warnings": [], "focus": 1.0}]
    skipped = [{"clip": "x\x07.mp4", "path": "c/x\x07.mp4", "reason": "bad\x1b[0m"}]
    cli.write_report(tmp_path / "r.json", rows, skipped)
    cli.write_report(tmp_path / "r.csv", rows, skipped)
    j = (tmp_path / "r.json").read_text(encoding="utf-8")
    c = (tmp_path / "r.csv").read_text(encoding="utf-8")
    assert "\\u001b" not in j and "\\u0007" not in j and "\x1b" not in c
    assert "=a?b.mp4" in j and c.splitlines()[1].startswith("'=a?b.mp4,")
