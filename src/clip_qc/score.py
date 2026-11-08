"""Scoring whole clips and flagging the ones that stand out from the batch."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .metrics import frame_metrics, jitter, translation
from .video import SMALL_W, probe, read_frame, small_frames

SOFT_RATIO = 0.4
NOISY_RATIO = 2.0
NOISY_MIN = 2.0
SHAKY_ABOVE = 0.5  # jitter, in % of frame width, above which a clip is flagged shaky
NO_DETAIL = 0.5  # focus below this means a flat, black or blank picture with nothing to measure
SMALL_SIDE = 360  # sources whose shorter side is below this are upscaled a lot before measuring
SAMPLE_AT = (0.2, 0.5, 0.8)  # fractions of the clip where focus and noise are measured


def sharpness_of(path: Path, t0: float, dur: float) -> dict:
    ms = [frame_metrics(read_frame(path, t0 + dur * f)) for f in SAMPLE_AT]
    return {"focus": round(float(np.median([m["focus"] for m in ms])), 1),
            "noise": round(float(np.median([m["noise"] for m in ms])), 2),
            "dark_tiles": int(max(m["dark_tiles"] for m in ms))}


def jitter_of(path: Path, fps: float, duration: float) -> float:
    steps, prev = [], None
    for frame in small_frames(path, fps):
        if prev is not None:
            steps.append(translation(prev, frame))
        prev = frame
    arr = np.array(steps) if steps else np.zeros((0, 2))
    return round(jitter(arr, SMALL_W, fps), 3)


def score_clip(path: Path, fps: float = 25.0, shake: bool = True) -> dict:
    info = probe(path)
    row = {"clip": Path(path).name, "path": str(path), "duration": round(info["duration"], 3),
           **sharpness_of(path, 0.0, info["duration"])}
    if shake:
        row["jitter"] = jitter_of(path, fps, info["duration"])
    row["warnings"] = warnings_for(row, info)
    return row


def warnings_for(row: dict, info: dict) -> list[str]:
    """Reasons a clip's scores can't be trusted or compared."""
    out = []
    if row["focus"] < NO_DETAIL:
        out.append("no detail (a flat, black or blank picture), so it can't be ranked")
    if min(info["width"], info["height"]) < SMALL_SIDE:
        out.append(f"small source ({info['width']} x {info['height']}): focus and noise read lower than on "
                   "full-size footage")
    return out


def flag(rows: list[dict], shaky_above: float = SHAKY_ABOVE) -> list[dict]:
    """Marks clips far softer or noisier than the batch median, and clips whose camera jitter is above a fixed
    level. Flags are prompts to look, not verdicts. When most clips have no detail at all (median focus 0), nothing
    can be called soft by comparison; those clips carry a 'no detail' warning instead."""
    if not rows:
        return rows
    mf = float(np.median([r["focus"] for r in rows]))
    mn = float(np.median([r["noise"] for r in rows]))
    for r in rows:
        r["flags"] = [f for f, bad in (("soft", r["focus"] < SOFT_RATIO * mf),
                                       ("noisy", r["noise"] > max(NOISY_RATIO * mn, NOISY_MIN)),
                                       ("shaky", r.get("jitter", 0.0) > shaky_above)) if bad]
    return rows


def ordered(rows: list[dict], key: str = "flags") -> list[dict]:
    """flags: flagged first, then softest. focus: softest first. noise: noisiest first. jitter: shakiest first."""
    if key == "focus":
        return sorted(rows, key=lambda r: r["focus"])
    if key == "noise":
        return sorted(rows, key=lambda r: -r["noise"])
    if key == "jitter":
        return sorted(rows, key=lambda r: -r.get("jitter", 0.0))
    return sorted(rows, key=lambda r: (-len(r["flags"]), r["focus"]))
