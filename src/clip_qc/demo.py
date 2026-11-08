"""Synthetic demo clips: the same made-up scene filmed sharp, out of focus, shaky and as a smooth pan."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from .video import VideoError, tool

W, H, FPS, SECONDS = 640, 360, 25, 4
CLIPS = ("sharp", "soft", "shaky", "pan")


def _scene() -> np.ndarray:
    """A 1280 x 720 grey scene of chequered squares and discs, deterministic and easy to compress."""
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:720, 0:1280]
    img = np.where(((yy // 40) + (xx // 40)) % 2 == 0, 70.0, 180.0)
    for _ in range(25):
        cx, cy, r = rng.integers(0, 1280), rng.integers(0, 720), rng.integers(20, 90)
        img[(xx - cx) ** 2 + (yy - cy) ** 2 < r * r] = float(rng.integers(20, 235))
    return img


def _blur(img: np.ndarray, radius: int = 6, passes: int = 3) -> np.ndarray:
    """Repeated box blur, close to a gaussian; stands in for a lens out of focus."""
    k = np.ones(2 * radius + 1) / (2 * radius + 1)
    out = img
    for _ in range(passes):
        out = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 1, out)
        out = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 0, out)
    return out


def frames(kind: str) -> list[np.ndarray]:
    scene = _blur(_scene()) if kind == "soft" else _scene()
    rng = np.random.default_rng(11)
    n = FPS * SECONDS
    out = []
    for i in range(n):
        if kind == "shaky":
            dx, dy = (int(v) for v in rng.integers(-8, 9, size=2))
            x, y = 320 + dx, 180 + dy
        elif kind == "pan":
            x, y = 100 + 4 * i, 180
        else:
            x, y = 320, 180
        out.append(scene[y:y + H, x:x + W])
    return out


def write_clip(kind: str, dest: Path) -> None:
    """Encode the clip losslessly (FFV1 in Matroska, built into every ffmpeg)."""
    cmd = [tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo",
           "-pix_fmt", "gray", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "ffv1", "-f", "matroska",
           str(dest)]
    data = b"".join(np.clip(f, 0, 255).astype(np.uint8).tobytes() for f in frames(kind))
    r = subprocess.run(cmd, input=data, capture_output=True)
    if r.returncode != 0:
        raise VideoError("ffmpeg couldn't write the demo clip: "
                         + r.stderr.decode("utf-8", "replace").strip()[-200:])
