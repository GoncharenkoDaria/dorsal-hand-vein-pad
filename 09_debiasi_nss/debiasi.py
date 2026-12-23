"""09 · Debiasi. Natural scene statistics."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.special import gammaln

from .common import check_frame

# Ratio of squared first absolute moment to second moment of a symmetric GGD.
_SHAPE = np.arange(200, 10001, dtype=float) / 1000
_RATIO = np.exp(2 * gammaln(2 / _SHAPE) - gammaln(1 / _SHAPE) - gammaln(3 / _SHAPE))


def aggd(values):
    """Moment estimates: shape, theoretical mean, left and right variances."""
    x = np.asarray(values, dtype=np.float64).ravel()
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Missing or non-finite NSS samples")
    neg, pos = x[x < 0], x[x > 0]
    vl = float(np.mean(neg * neg)) if neg.size else 0.0
    vr = float(np.mean(pos * pos)) if pos.size else 0.0
    if not vl + vr:
        return 2.0, 0.0, 0.0, 0.0
    left, right = np.sqrt(vl), np.sqrt(vr)
    r = np.mean(np.abs(x)) ** 2 / np.mean(x * x)
    # Symmetric form avoids division by a zero right or left deviation.
    rn = r * ((left**3 + right**3) * (left + right)) / (vl + vr) ** 2
    shape = _SHAPE[np.argmin(np.abs(_RATIO - rn))]
    mean = (right - left) * np.exp(
        gammaln(2 / shape) - 0.5 * (gammaln(1 / shape) + gammaln(3 / shape))
    )
    return float(shape), float(mean), vl, vr


def mscn(x):
    """Locally normalized luminance. Input floats in [0,1] before interpolation."""

    def smooth(a):
        return cv2.GaussianBlur(a, (7, 7), 7 / 6, borderType=cv2.BORDER_REPLICATE)

    mu = smooth(x)
    variance = smooth(x * x) - mu * mu
    return (x - mu) / (np.sqrt(np.abs(variance)) + np.float32(1 / 255))


def nss(image):
    """BRISQUE-family 36-D natural scene statistics, prior to quality regression."""
    a = check_frame(image).astype(np.float32) * np.float32(1 / 255)
    half = cv2.resize(a, (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv2.INTER_CUBIC)
    result = []
    for scale in (a, half):
        u = mscn(scale)
        shape, _, v1, v2 = aggd(u)
        result.extend((shape, (v1 + v2) / 2))
        for dy, dx in ((0, 1), (1, 0), (1, 1), (-1, 1)):
            prod = np.zeros_like(u)
            yy = slice(max(0, -dy), u.shape[0] - max(0, dy))
            xx = slice(0, u.shape[1] - dx)
            prod[yy, xx] = u[yy, xx] * u[yy.start + dy : yy.stop + dy, dx:]
            result.extend(aggd(prod))
    return np.asarray(result)
