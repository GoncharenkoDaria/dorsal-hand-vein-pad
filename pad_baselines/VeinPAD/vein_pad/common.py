"""Shared frame validation and input for methods 09, 12 and 13."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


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
