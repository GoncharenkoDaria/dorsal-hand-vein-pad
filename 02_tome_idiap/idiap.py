"""02 · Tomé (2015), Idiap. FSBE descriptor."""

from __future__ import annotations

import numpy as np

from .common import check_frame


def equalize_bob(x: np.ndarray) -> np.ndarray:
    """Bob CDF excludes zero pixels and truncates to uint8 before rescaling."""
    counts = np.bincount(check_frame(x).ravel(), minlength=256)
    n = x.size - counts[0]
    if n == 0:
        return np.zeros_like(x)
    lut = np.zeros(256, dtype=np.uint8)
    lut[1:] = np.minimum(255, np.cumsum(counts[1:] / n) * 255).astype(np.uint8)
    return lut[x]


def fsbe(image: np.ndarray) -> float:
    """Idiap. A larger fraction is evidence for bona fide, not a probability."""
    x = equalize_bob(image).astype(float) / 255
    h, w = x.shape
    # Match the historical Python 2 indexing, even for an odd width.
    center = w // 2 + 1
    spectrum = np.fft.fftshift(np.fft.fft2(x, norm="ortho"))
    stripe = spectrum[:, center - 10 : center + 10]
    with np.errstate(divide="ignore"):
        profile = np.log10(np.abs(stripe) ** 2).mean(axis=1)
    return float(np.count_nonzero(profile > -3.0) / h)
