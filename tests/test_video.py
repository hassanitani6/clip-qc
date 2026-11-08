import os
import sys

import numpy as np
import pytest

from clip_qc import video
from clip_qc.score import jitter_of, score_clip, sharpness_of

pytestmark = pytest.mark.needs_ffmpeg


def test_probe_demo_clip(demo_dir):
    assert video.probe(demo_dir / "sharp.mkv") == {"duration": 4.0, "width": 640, "height": 360}


def test_read_frame_is_1920_wide(demo_dir):
    f = video.read_frame(demo_dir / "sharp.mkv", 1.0)
    assert f.shape == (1080, 1920) and f.dtype == np.float64 and 0 <= f.min() and f.max() <= 255


def test_small_frames_streams_every_frame(demo_dir):
    frames = list(video.small_frames(demo_dir / "sharp.mkv", 25))
    assert len(frames) == 100 and frames[0].shape == (108, 192)


def test_not_a_video_is_a_clean_error(tmp_path):
    fake = tmp_path / "fake.mp4"
    fake.write_text("this is not a video", encoding="utf-8")
    with pytest.raises(video.VideoError, match="not a readable video") as e:
        video.probe(fake)
    assert str(fake.resolve()) not in str(e.value) and "fake.mp4" in str(e.value)


def test_very_wide_short_picture_is_refused(tmp_path):
    import subprocess
    p = tmp_path / "strip.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=1920x40:rate=25:duration=1",
                    "-c:v", "ffv1", str(p)], check=True)
    with pytest.raises(video.VideoError, match="too wide and short"):
        video.read_frame(p, 0.5)


def test_clip_is_passed_as_a_local_file_url(tmp_path):
    url = video._url(tmp_path / "a.mp4")
    assert url.startswith("file:") and url.endswith("a.mp4") and os.path.isabs(url[len("file:"):])


@pytest.mark.skipif(sys.platform == "win32", reason="':' isn't allowed in Windows file names")
def test_protocol_looking_name_is_read_as_a_local_file(clips):
    # Without the file: prefix, ffmpeg would treat this name as its concat protocol and read other files.
    odd = clips / "concat:sharp.mkv|soft.mkv"
    (clips / "sharp.mkv").rename(odd)
    assert video.probe(odd)["duration"] == 4.0


def test_missing_ffmpeg_is_reported(monkeypatch, demo_dir):
    monkeypatch.setattr(video.shutil, "which", lambda name: None)
    with pytest.raises(video.VideoError, match="ffprobe was not found"):
        video.probe(demo_dir / "sharp.mkv")


def test_demo_clips_score_as_designed(demo_dir):
    s = {n: sharpness_of(demo_dir / f"{n}.mkv", 0.0, 4.0) for n in ("sharp", "soft")}
    assert s["soft"]["focus"] < 0.4 * s["sharp"]["focus"]
    j = {n: jitter_of(demo_dir / f"{n}.mkv", 25, 4.0) for n in ("sharp", "pan", "shaky")}
    assert j["sharp"] == 0.0 and j["pan"] < 0.05 and j["shaky"] > 0.5


def test_score_clip_without_shake(demo_dir):
    row = score_clip(demo_dir / "sharp.mkv", shake=False)
    assert row["clip"] == "sharp.mkv" and "jitter" not in row and row["duration"] == 4.0
