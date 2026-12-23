"""Shared input normalization for methods 07, 08 and 11."""

from __future__ import annotations

import numpy as np
from PIL import Image
import torch


def tensor(a, item):
    if a.ndim != 2 or a.dtype != np.uint8 or min(a.shape) < 16 or not np.ptp(a):
        raise ValueError("Ожидается непостоянное одноканальное uint8-изображение")
    size = {7: (64, 64), 8: (151, 87), 11: (64, 64)}[item]
    arr = np.array(
        Image.fromarray(a).resize(size, Image.Resampling.BILINEAR), dtype=np.float32
    )
    return torch.from_numpy(arr).unsqueeze(0) / 127.5 - 1
