"""03 · Tomé (2015), GUC. Binarized statistical image features."""

from __future__ import annotations

import cv2
import numpy as np

from .assets import BSIF_CONFIG
from .common import _hist, check_frame


def bsif(image, bank):
    """Circular correlation. The last ICA filter is the least significant bit."""
    data = check_frame(image).astype(float)
    size, _, bits = bank.shape
    if (size, bits) not in BSIF_CONFIG or bank.shape[1] != size:
        raise ValueError("Unexpected filter shape")
    r = size // 2
    padded = np.pad(data, r, mode="wrap")
    code = np.zeros(data.shape, dtype=np.uint16)
    for kernel in np.moveaxis(bank, -1, 0):
        response = cv2.filter2D(padded, cv2.CV_64F, kernel)[r:-r, r:-r]
        code = (code << 1) | (response > 0)
    return _hist(code, 1 << bits)
