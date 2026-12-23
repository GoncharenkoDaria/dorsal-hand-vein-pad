"""Shared feature API for methods 09, 12 and 13."""

from __future__ import annotations

from .common import check_frame, read_frame
from .debiasi import _RATIO, _SHAPE, aggd, mscn, nss
from .glcm import HARALICK_NAMES, PROFILES, _entropy, glcm, haralick, haralick_stats
from .sift import _grid, bow, dense_sift, dictionary

__all__ = [
    "METHODS",
    "VIEWS",
    "PROFILES",
    "HARALICK_NAMES",
    "_SHAPE",
    "_RATIO",
    "check_frame",
    "read_frame",
    "aggd",
    "mscn",
    "nss",
    "glcm",
    "_entropy",
    "haralick_stats",
    "haralick",
    "_grid",
    "dense_sift",
    "dictionary",
    "bow",
    "vector",
]

METHODS = ("debiasi", "haralick", "sift")
VIEWS = ("full", "cropped")


def vector(image, method, words=None):
    if method == "debiasi":
        return nss(image)
    if method == "haralick":
        return haralick(image)
    if method == "sift" and words is not None:
        return bow(dense_sift(image), words)
    raise ValueError("Выберите метод. Для DenseSIFT нужен обученный словарь.")
