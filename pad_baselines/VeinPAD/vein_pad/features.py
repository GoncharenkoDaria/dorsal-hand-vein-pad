"""PAD 09 / 12 / 13. One-channel feature extractors, no network or data writes."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist
from scipy.special import gammaln
from sklearn.cluster import KMeans

METHODS = ("debiasi", "haralick", "sift")
VIEWS = ("full", "cropped")
PROFILES = {"vera": (0,), "scut": (1, 2), "plus": (3,)}
HARALICK_NAMES = ("H3_d2", "H3_d3", "H12_d3", "H9_d1")
# Ratio of squared first absolute moment to second moment of a symmetric GGD.
_SHAPE = np.arange(200, 10001, dtype=float) / 1000
_RATIO = np.exp(2 * gammaln(2 / _SHAPE) - gammaln(1 / _SHAPE) - gammaln(3 / _SHAPE))


def check_frame(x):
    if not isinstance(x, np.ndarray) or x.ndim != 2 or x.dtype != np.uint8 or min(x.shape) < 16:
        raise ValueError("Нужен один канал uint8, минимум 16 × 16 пикселей")
    if np.ptp(x) == 0:
        raise ValueError("Однотонный кадр не позволяет оценить предъявление")
    return x


def read_frame(path: str | Path):
    with Image.open(path) as im:
        if im.mode != "L" or getattr(im, "n_frames", 1) != 1:
            raise ValueError("Требуется одиночный 8-битный кадр в оттенках серого")
        return check_frame(np.asarray(im))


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


@lru_cache(maxsize=8)
def _grid(height, width):
    return [
        cv2.KeyPoint(float(x), float(y), 3.0, 0.0)
        for y in range(1, height - 1, 3)
        for x in range(1, width - 1, 3)
    ]


def dense_sift(image):
    """128-D descriptors at centres of complete 3x3 cells, fixed orientation."""
    a = check_frame(image)
    points = _grid(*a.shape)
    _, desc = cv2.SIFT_create().compute(a, points)
    if desc is None or desc.shape != (len(points), 128) or not np.isfinite(desc).all():
        raise ValueError("Неполный набор DenseSIFT")
    return desc


def dictionary(features, seed=2805):
    """Training descriptors only. Fixed vocabulary size from SAC 2025, §3.2.2."""
    x = np.asarray(features, dtype=np.float32)
    if (
        x.ndim != 2
        or x.shape[1] != 128
        or not np.isfinite(x).all()
        or len(x) < 9
        or len(set(row.tobytes() for row in x)) < 9
    ):
        raise ValueError("Для словаря нужны хотя бы 9 различных дескрипторов")
    km = KMeans(n_clusters=9, random_state=seed, n_init=5, algorithm="lloyd").fit(x)
    return km.cluster_centers_.astype(np.float64)


def bow(descriptors, words):
    """Euclidean nearest-word coding, L1-normalized 9-bin visual histogram."""
    if (
        descriptors.ndim != 2
        or descriptors.shape[1] != 128
        or not len(descriptors)
        or words.shape != (9, 128)
        or not np.isfinite(words).all()
        or not np.isfinite(descriptors).all()
    ):
        raise ValueError("Некорректные дескрипторы или словарь")
    assignments = cdist(descriptors, words, metric="sqeuclidean").argmin(axis=1)
    return np.bincount(assignments, minlength=9) / len(descriptors)


def vector(image, method, words=None):
    if method == "debiasi":
        return nss(image)
    if method == "haralick":
        return haralick(image)
    if method == "sift" and words is not None:
        return bow(dense_sift(image), words)
    raise ValueError("Выберите метод. Для DenseSIFT нужен обученный словарь.")
