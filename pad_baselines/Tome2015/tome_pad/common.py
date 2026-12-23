"""Shared NIR frame validation, I/O and histograms for Tomé (2015)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def check_frame(x: np.ndarray) -> np.ndarray:
    if not isinstance(x, np.ndarray) or x.ndim != 2 or x.dtype != np.uint8:
        raise ValueError(
            "Нужен один ИК-канал uint8, размер H×W. Проверьте разрядность."
        )
    if x.shape[0] < 8 or x.shape[1] < 22:
        raise ValueError("Маленький кадр. Требуется высота ≥ 8 и ширина ≥ 22.")
    return x


def read_frame(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.mode != "L" or getattr(image, "n_frames", 1) != 1:
            raise ValueError(
                f"{path}: ожидается одиночный 8-битный кадр в оттенках серого"
            )
        return check_frame(np.array(image))


def _hist(codes, size, weights=None):
    counts = np.bincount(codes.ravel(), weights=weights, minlength=size).astype(float)
    total = counts.sum()
    return counts / total if total else counts
