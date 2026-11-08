"""The maths, on plain arrays; no ffmpeg needed."""

import numpy as np
import pytest

from clip_qc.metrics import _conv3, frame_metrics, jitter, translation
from clip_qc.score import flag, ordered


def checker(h=1080, w=1920, cell=40, lo=70.0, hi=180.0):
    yy, xx = np.mgrid[0:h, 0:w]
    return np.where(((yy // cell) + (xx // cell)) % 2 == 0, lo, hi)


def test_conv3_laplacian_of_a_single_point():
    img = np.zeros((5, 5))
    img[2, 2] = 1.0
    lap = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
    out = _conv3(img, lap)
    assert out.shape == (3, 3)
    assert out[1, 1] == -4 and out[0, 1] == out[1, 0] == out[1, 2] == out[2, 1] == 1 and out[0, 0] == 0


def test_golden_frame_metrics():
    # Golden values for a fixed chequerboard.
    # A change here changes every score and needs a CHANGELOG entry.
    m = frame_metrics(checker())
    assert m == {"focus": pytest.approx(1281.689146, rel=1e-6), "noise": pytest.approx(0.0973551, rel=1e-5),
                 "dark_tiles": 0}


def test_flat_frame_has_no_focus_and_no_noise():
    assert frame_metrics(np.full((1080, 1920), 128.0)) == {"focus": 0.0, "noise": 0.0, "dark_tiles": 0}


def test_noise_is_measured_on_dark_flat_tiles():
    rng = np.random.default_rng(0)
    img = np.full((1080, 1920), 30.0) + rng.normal(0, 5, (1080, 1920))
    m = frame_metrics(img)
    assert m["dark_tiles"] > 0 and 4.0 < m["noise"] < 6.0  # Immerkaer recovers sigma = 5


def test_blur_lowers_focus():
    sharp = checker()
    k = np.ones(9) / 9
    soft = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), 1, sharp)
    soft = np.apply_along_axis(lambda c: np.convolve(c, k, mode="same"), 0, soft)
    assert frame_metrics(soft)["focus"] < 0.4 * frame_metrics(sharp)["focus"]


@pytest.mark.parametrize("dy,dx", [(3, -2), (0, 5), (-4, 0)])
def test_translation_recovers_a_known_shift(dy, dx):
    rng = np.random.default_rng(1)
    a = rng.random((108, 192))
    b = np.roll(a, (dy, dx), (0, 1))
    assert translation(a, b) == (float(dx), float(dy))


def test_steady_pan_has_no_jitter_but_vibration_does():
    pan = np.tile([3.0, 0.0], (100, 1))
    assert jitter(pan, 192, 25) == pytest.approx(0.0, abs=1e-9)
    shake = np.random.default_rng(2).normal(0, 3, (100, 2))
    assert jitter(shake, 192, 25) > 1.0


def test_jitter_needs_three_steps():
    assert jitter(np.zeros((2, 2)), 192, 25) == 0.0


def _row(name, focus, noise=0.1, jit=0.0):
    return {"clip": name, "focus": focus, "noise": noise, "jitter": jit}


def test_flags_compare_with_the_batch():
    rows = flag([_row("a", 40), _row("b", 42), _row("c", 10), _row("d", 41, noise=3.0), _row("e", 40, jit=0.9)])
    got = {r["clip"]: r["flags"] for r in rows}
    assert got == {"a": [], "b": [], "c": ["soft"], "d": ["noisy"], "e": ["shaky"]}


def test_shaky_threshold_is_adjustable_and_missing_jitter_is_not_shaky():
    rows = [_row("a", 40, jit=0.3), {"clip": "b", "focus": 40, "noise": 0.1}]
    assert [r["flags"] for r in flag(rows, shaky_above=0.2)] == [["shaky"], []]


def test_flag_empty_batch():
    assert flag([]) == []


def test_ordering():
    rows = flag([_row("a", 40, 0.5, 0.1), _row("b", 5, 0.2, 0.0), _row("c", 30, 0.9, 0.8)])
    assert [r["clip"] for r in ordered(rows, "flags")] == ["b", "c", "a"]
    assert [r["clip"] for r in ordered(rows, "focus")] == ["b", "c", "a"]
    assert [r["clip"] for r in ordered(rows, "noise")] == ["c", "a", "b"]
    assert [r["clip"] for r in ordered(rows, "jitter")] == ["c", "a", "b"]
