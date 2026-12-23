"""13 · Dense SIFT and bag of visual words."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

from .common import check_frame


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
