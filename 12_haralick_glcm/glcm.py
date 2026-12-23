"""12 · Haralick. Gray-level co-occurrence statistics."""

from __future__ import annotations

import numpy as np

from .common import check_frame

PROFILES = {"vera": (0,), "scut": (1, 2), "plus": (3,)}
HARALICK_NAMES = ("H3_d2", "H3_d3", "H12_d3", "H9_d1")


def glcm(image, distance):
    """Normalize once after pooling all eight lattice directions with stride d."""
    if type(distance) is not int or not 1 <= distance < min(image.shape):
        raise ValueError("Некорректное расстояние GLCM")
    x = check_frame(image).astype(np.int32)
    d = distance
    counts = np.zeros(65536, dtype=np.int64)
    for a, b in (
        (x[:, :-d], x[:, d:]),
        (x[:-d], x[d:]),
        (x[:-d, :-d], x[d:, d:]),
        (x[:-d, d:], x[d:, :-d]),
    ):
        counts += np.bincount((256 * a + b).ravel(), minlength=65536)
    matrix = counts.reshape(256, 256)
    return (matrix + matrix.T) / (2.0 * counts.sum())


def _entropy(p):
    z = p[p > 0]
    return -float(z @ np.log2(z))


def haralick_stats(p):
    """H3 (correlation), H9 (joint entropy), H12 (information correlation 1)."""
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or p.shape[0] != p.shape[1] or np.any(p < 0) or not np.isclose(p.sum(), 1):
        raise ValueError("Expected a square probability matrix")
    i = np.arange(len(p))
    x, y = p.sum(axis=1), p.sum(axis=0)
    dx, dy = i - i @ x, i - i @ y
    scale = np.sqrt((dx * dx @ x) * (dy * dy @ y))
    h3 = float(np.sum(p * np.outer(dx, dy)) / scale) if scale > 0 else 0.0
    hx, hy, h9 = _entropy(x), _entropy(y), _entropy(p)
    # HXY1 = H(X)+H(Y), including in the presence of empty rows.
    h12 = (h9 - hx - hy) / max(hx, hy) if max(hx, hy) > 0 else 0.0
    return h3, h9, h12


def haralick(image):
    h = {d: haralick_stats(glcm(image, d)) for d in (1, 2, 3)}
    return np.array([h[2][0], h[3][0], h[3][2], h[1][1]])
