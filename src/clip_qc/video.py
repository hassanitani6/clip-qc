"""Reading frames with ffmpeg. Nothing is written beside the clips.

Every call hands ffmpeg the clip as an absolute `file:` URL, allows only the local-file protocol, and allows only
ordinary video container formats. So a file name such as `concat:...` or `http:...` is only ever read as a local
file, and a playlist or concat list disguised as a video is refused instead of making ffmpeg read other files or
connect anywhere. Every ffmpeg run has a wall-clock time limit and a cap on how much output it may produce.
"""

from __future__ import annotations

import json
import math
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np

SHARP_W = 1920  # frames for focus and noise are read at this width
SMALL_W, SMALL_H = 192, 108  # frames for camera motion
MIN_SHARP_H = 90  # below this the 9 x 16 tile grid has too few pixels per tile
MAX_SIDE = 16384  # larger pictures are refused before decoding
MAX_TALL = 4.0  # height / width; taller pictures would make a huge 1920-wide frame
MAX_WIDE = 1920 / MIN_SHARP_H  # width / height; wider pictures are too short to measure at 1920 wide
MAX_HOURS = 6  # longest clip whose motion is measured; longer streams are stopped
RUN_TIMEOUT_S = 120  # wall-clock limit for one probe or one frame
STALL_TIMEOUT_S = 60  # motion reading stops if ffmpeg produces no frame for this long
# Demuxers ffmpeg may use: MP4/MOV family, Matroska/WebM, AVI, MPEG transport and program streams, ASF/WMV.
FORMATS = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpegts,mpeg,mpegvideo,asf"
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
# Anything that still looks like a path or URL after shortening: a slash or backslash, or a "file:" prefix.
_PATHISH = re.compile(r"[/\\]|file:", re.IGNORECASE)


class VideoError(Exception):
    """A clip ffmpeg couldn't read; the message says why in plain words."""


def clean(text: str) -> str:
    """Text safe to print: control characters (including terminal escape sequences) become '?'."""
    return _CONTROL.sub("?", text)


def tool(name: str) -> str:
    found = shutil.which(name)
    if not found:
        raise VideoError(f"{name} was not found; install ffmpeg (https://ffmpeg.org) and make sure {name} is on PATH")
    return found


def _url(path: Path) -> str:
    return "file:" + str(Path(path).resolve())


def _input(path: Path) -> list[str]:
    return ["-protocol_whitelist", "file", "-format_whitelist", FORMATS, "-i", _url(path)]


def _why(stderr: bytes, path: Path) -> str:
    """ffmpeg's last error line, without the clip's location. ffmpeg may print the path rewritten (for example with
    control characters escaped), so after removing the forms we know, any line that still contains a path is
    reduced to its final message, and if even that looks like a path a generic reason is given instead."""
    text = stderr.decode("utf-8", "replace")
    for form in (_url(path), str(Path(path).resolve()), str(path)):
        text = text.replace(form, Path(path).name)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return "ffmpeg gave no reason"
    line = lines[-1]
    if _PATHISH.search(line):
        line = line.rsplit(": ", 1)[-1]  # ffmpeg writes "<input>: <message>"
    line = clean(line[:200])
    return "ffmpeg couldn't open it" if _PATHISH.search(line) or not line else line


def _spawn(cmd: list[str], err) -> subprocess.Popen:
    return subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err)


def _stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.kill()
    proc.wait()
    proc.stdout.close()


def _run_capped(cmd: list[str], path: Path, limit: int, what: str, fail: str = "") -> bytes:
    """Run ffmpeg/ffprobe and return its output; stop it after RUN_TIMEOUT_S seconds or `limit` bytes.
    `fail` is the start of the message when ffmpeg reports an error (default: "couldn't <what>")."""
    chunks: list[bytes] = []
    with tempfile.TemporaryFile() as err:  # a file, not a pipe, so a chatty ffmpeg can never block
        proc = _spawn(cmd, err)

        def reader():
            total = 0
            while total <= limit:
                b = proc.stdout.read(min(1 << 20, limit + 1 - total))
                if not b:
                    return
                chunks.append(b)
                total += len(b)

        t = threading.Thread(target=reader, daemon=True)
        t.start()
        t.join(RUN_TIMEOUT_S)
        try:
            if t.is_alive():
                raise VideoError(f"ffmpeg took more than {RUN_TIMEOUT_S} s to {what}")
            out = b"".join(chunks)
            if len(out) > limit:
                raise VideoError(f"ffmpeg produced far more data than expected while trying to {what}")
            try:
                proc.wait(timeout=RUN_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                raise VideoError(f"ffmpeg didn't finish after it was asked to {what}") from None
            if proc.returncode != 0:
                err.seek(0)
                raise VideoError(f"{fail or 'could not ' + what} ({_why(err.read(), path)})")
            return out
        finally:
            _stop(proc)
            t.join(5)


def probe(path: Path) -> dict:
    """{'duration': seconds, 'width': px, 'height': px} of the first video stream. Refuses formats that aren't
    ordinary video containers and pictures too large or oddly shaped to measure, before anything is decoded."""
    cmd = [tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
           "stream=width,height:format=duration", "-of", "json",
           "-protocol_whitelist", "file", "-format_whitelist", FORMATS, _url(path)]
    out = _run_capped(cmd, path, 1 << 20, "read it as a video", fail="not a readable video")
    try:
        info = json.loads(out.decode("utf-8", "replace"))
        stream = info["streams"][0]
        duration = float(info["format"]["duration"])
        width, height = int(stream["width"]), int(stream["height"])
    except (ValueError, KeyError, IndexError, TypeError):
        raise VideoError("no video stream with a known length") from None
    if not math.isfinite(duration) or duration <= 0 or width <= 0 or height <= 0:
        raise VideoError("no video stream with a known length")
    if width > MAX_SIDE or height > MAX_SIDE:
        raise VideoError(f"the picture is {width} x {height}; at most {MAX_SIDE} px on each side is supported")
    if height / width > MAX_TALL:
        raise VideoError(f"the picture is {width} x {height}, too tall and narrow to measure")
    if width / height > MAX_WIDE:
        raise VideoError(f"the picture is {width} x {height}, too wide and short to measure")
    return {"duration": duration, "width": width, "height": height}


def read_frame(path: Path, t: float) -> np.ndarray:
    """One grey frame at time t, scaled to 1920 px wide, as a float array of 0..255."""
    cmd = [tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-ss", f"{t:.3f}", *_input(path),
           "-frames:v", "1", "-an", "-vf", f"scale={SHARP_W}:-2,format=gray", "-f", "rawvideo", "-"]
    limit = SHARP_W * (int(SHARP_W * MAX_TALL) + 2)
    raw = _run_capped(cmd, path, limit, f"read the frame at {t:.2f} s")
    if not raw or len(raw) % SHARP_W:
        raise VideoError(f"couldn't read the frame at {t:.2f} s")
    frame = np.frombuffer(raw, dtype=np.uint8).reshape(-1, SHARP_W).astype(np.float64)
    if frame.shape[0] < MIN_SHARP_H:
        raise VideoError(f"the picture is too wide and short to measure ({frame.shape[0]} px tall at 1920 wide)")
    return frame


def small_frames(path: Path, fps: float) -> Iterator[np.ndarray]:
    """Every frame at `fps`, grey and 192 x 108, streamed one at a time so long clips use little memory.

    ffmpeg is stopped if it produces no frame for STALL_TIMEOUT_S seconds, or more than MAX_HOURS of frames,
    whatever length the file claims to have."""
    cmd = [tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", *_input(path), "-an",
           "-vf", f"fps={fps},scale={SMALL_W}:{SMALL_H},format=gray", "-f", "rawvideo", "-"]
    size = SMALL_W * SMALL_H
    max_frames = int(MAX_HOURS * 3600 * fps)
    frames: queue.Queue = queue.Queue(maxsize=64)  # bounded, so a fast ffmpeg can't fill memory
    done = object()
    with tempfile.TemporaryFile() as err:
        proc = _spawn(cmd, err)

        def reader():
            try:
                while True:
                    buf = proc.stdout.read(size)
                    if len(buf) < size:
                        break
                    frames.put(buf)
            except (OSError, ValueError):
                pass  # the pipe was closed because we stopped ffmpeg; the main thread reports why
            finally:
                frames.put(done)

        t = threading.Thread(target=reader, daemon=True)
        t.start()
        count = 0
        try:
            while True:
                try:
                    buf = frames.get(timeout=STALL_TIMEOUT_S)
                except queue.Empty:
                    raise VideoError(f"ffmpeg produced no frames for {STALL_TIMEOUT_S} s and was stopped") from None
                if buf is done:
                    break
                count += 1
                if count > max_frames:
                    raise VideoError(f"the clip is longer than {MAX_HOURS} hours; split it to measure its motion")
                yield np.frombuffer(buf, dtype=np.uint8).reshape(SMALL_H, SMALL_W).astype(np.float64)
            deadline = time.monotonic() + RUN_TIMEOUT_S
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            if proc.poll() is None:
                raise VideoError("ffmpeg didn't finish after reading the clip")
            if proc.returncode != 0:
                err.seek(0)
                raise VideoError(f"couldn't read the clip's frames ({_why(err.read(), path)})")
        finally:
            _stop(proc)
            while not frames.empty():  # unblock the reader if it is waiting on a full queue
                frames.get_nowait()
            t.join(5)
