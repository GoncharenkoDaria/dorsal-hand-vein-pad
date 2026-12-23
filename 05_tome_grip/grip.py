"""05 · Tomé (2015), GRIP-PRIAMUS. Full-frame and ROI descriptors."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import correlate, correlate1d

from .common import _hist, check_frame

HP = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=float)


def residual_lbp(image):
    """Integer residual 4r, then circular LBP(8,1) with bilinear samples."""
    x = check_frame(image).astype(float)
    residual = correlate(x, HP, mode="mirror")
    # Keep only positions whose complete 5x5 support lies inside the frame.
    center = residual[2:-2, 2:-2]
    code = np.zeros(center.shape, dtype=np.uint8)
    for bit in range(8):
        theta = bit * np.pi / 4
        dx, dy = round(np.cos(theta), 14), round(-np.sin(theta), 14)

        # Differences first avoid numerical sign flips on a flat field.
        def delta(oy, ox):
            return (
                residual[
                    2 + oy : residual.shape[0] - 2 + oy,
                    2 + ox : residual.shape[1] - 2 + ox,
                ]
                - center
            )

        ix, iy = int(np.sign(dx)), int(np.sign(dy))
        a, b = abs(dx), abs(dy)
        d = (
            a * (1 - b) * delta(0, ix)
            + b * (1 - a) * delta(iy, 0)
            + a * b * delta(iy, ix)
        )
        code |= (d >= -1e-12).astype(np.uint8) << bit
    return _hist(code, 256)


def lpq(image, window=7):
    """Four short-time Fourier coefficients, split into eight sign bits."""
    x = check_frame(image).astype(float)
    if window < 3 or window % 2 == 0 or window > min(x.shape):
        raise ValueError("Invalid LPQ window")
    r = window // 2
    grid = np.arange(-r, r + 1)
    code = np.zeros((x.shape[0] - 2 * r, x.shape[1] - 2 * r), dtype=np.uint8)
    for k, (u, v) in enumerate(((1, 0), (0, 1), (1, 1), (1, -1))):
        # scipy.ndimage.correlate1d conjugates its complex weights.
        horizontal = correlate1d(x, np.exp(2j * np.pi * u * grid / window), axis=1)
        z = correlate1d(horizontal, np.exp(2j * np.pi * v * grid / window), axis=0)[
            r:-r, r:-r
        ]
        code |= (z.real >= -1e-10).astype(np.uint8) << k
        code |= (z.imag >= -1e-10).astype(np.uint8) << (k + 4)
    return _hist(code, 256)


def wld(image):
    """Weber local descriptor, 120 excitation levels × 8 directions."""
    x = check_frame(image).astype(float)
    center = x[1:-1, 1:-1]
    diff = correlate(x, np.ones((3, 3)))[1:-1, 1:-1] - 9 * center
    exc = np.arctan2(diff, np.maximum(center, 1.0))
    dx = x[1:-1, 2:] - x[1:-1, :-2]
    dy = x[2:, 1:-1] - x[:-2, 1:-1]
    direction = np.floor(np.arctan2(dy, dx) * (4 / np.pi) + 0.5).astype(int) % 8
    level = np.clip(np.floor((exc / np.pi + 0.5) * 120).astype(int), 0, 119)
    return _hist(direction * 120 + level, 960)
