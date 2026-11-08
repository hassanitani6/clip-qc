import os
import shutil

import pytest

from clip_qc.demo import CLIPS, write_clip

HAVE_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def pytest_collection_modifyitems(config, items):
    """Tests that read video need ffmpeg. They are skipped without it, except in CI, where a missing ffmpeg
    must fail the run instead of silently testing nothing."""
    if HAVE_FFMPEG:
        return
    if os.environ.get("CLIP_QC_REQUIRE_FFMPEG"):
        raise pytest.UsageError("CLIP_QC_REQUIRE_FFMPEG is set but ffmpeg/ffprobe are not on PATH")
    skip = pytest.mark.skip(reason="ffmpeg is not installed")
    for item in items:
        if "needs_ffmpeg" in item.keywords:
            item.add_marker(skip)


def pytest_configure(config):
    config.addinivalue_line("markers", "needs_ffmpeg: the test reads or writes video with ffmpeg")


@pytest.fixture(scope="session")
def demo_dir(tmp_path_factory):
    """The four synthetic demo clips (no recorded footage), made once per test run."""
    d = tmp_path_factory.mktemp("demo")
    for name in CLIPS:
        write_clip(name, d / f"{name}.mkv")
    return d


@pytest.fixture
def clips(demo_dir, tmp_path):
    """A private copy of the demo clips, so a test can add or change files freely."""
    d = tmp_path / "clips"
    shutil.copytree(demo_dir, d)
    return d
