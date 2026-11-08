"""Focus, shadow noise and camera jitter, measured on plain numpy arrays.

Focus is the 90th percentile of per-tile Laplacian variance, so a sharp subject against a soft background still
scores as sharp. Noise is Immerkaer's estimate on the flattest dark tiles, where grain shows first. Jitter is the
frame-to-frame camera path (phase correlation) minus its ~1 s moving average, so deliberate pans score low and bob or
vibration scores high. All three are relative measures: compare clips from the same camera and shoot.
"""

from __future__ import annotations

import numpy as np

GRID = (9, 16)
DARK = 70
SMOOTH_S = 1.0

LAPLACE = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)


def _conv3(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    h, w = img.shape
    out = np.zeros((h - 2, w - 2))
    for dy in range(3):
        for dx in range(3):
            if k[dy, dx]:
                out += k[dy, dx] * img[dy:dy + h - 2, dx:dx + w - 2]
    return out


def _tiles(a: np.ndarray, grid=GRID):
    rows, cols = grid
    th, tw = a.shape[0] // rows, a.shape[1] // cols
    for r in range(rows):
        for c in range(cols):
            yield a[r * th:(r + 1) * th, c * tw:(c + 1) * tw]


def frame_metrics(luma: np.ndarray) -> dict:
    """luma: 2-D float array 0..255. Returns focus (p90 tile Laplacian variance) and dark-tile noise sigma."""
    lap = _conv3(luma, LAPLACE)
    imm = _conv3(luma, IMMERKAER)
    inner = luma[1:-1, 1:-1]
    rows = [(float(t_l.var()), float(np.sqrt(np.pi / 2) * np.abs(t_i).mean() / 6), float(t_y.mean()))
            for t_l, t_i, t_y in zip(_tiles(lap), _tiles(imm), _tiles(inner), strict=True)]
    energy = np.array([r[0] for r in rows])
    flat = energy <= np.percentile(energy, 30)
    dark = [r[1] for r, f in zip(rows, flat, strict=True) if f and r[2] < DARK]
    pool = dark or [r[1] for r, f in zip(rows, flat, strict=True) if f]
    return {"focus": float(np.percentile(energy, 90)), "noise": float(np.median(pool)), "dark_tiles": len(dark)}


def translation(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(dx, dy) in pixels such that b is a shifted by it."""
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa, fb = np.fft.fft2(a * win), np.fft.fft2(b * win)
    r = fb * np.conj(fa)
    r /= np.abs(r) + 1e-9
    c = np.fft.ifft2(r).real
    y, x = np.unravel_index(np.argmax(c), c.shape)
    h, w = c.shape
    return float(x - w if x > w // 2 else x), float(y - h if y > h // 2 else y)


def jitter(steps: np.ndarray, width: int, fps: float) -> float:
    """steps: (n, 2) per-frame translations. Returns the RMS of the path minus its moving average, in % of width."""
    if len(steps) < 3:
        return 0.0
    path = np.cumsum(steps, axis=0)
    k = max(3, int(round(SMOOTH_S * fps)) | 1)
    # Odd reflection continues a steady pan through the ends, so the average does not lag it there.
    pad = np.pad(path, ((k // 2, k // 2), (0, 0)), mode="reflect", reflect_type="odd")
    kernel = np.ones(k) / k
    smooth = np.column_stack([np.convolve(pad[:, i], kernel, mode="valid") for i in range(2)])
    resid = np.linalg.norm(path - smooth, axis=1)
    return float(np.sqrt(np.mean(resid ** 2)) / width * 100)
