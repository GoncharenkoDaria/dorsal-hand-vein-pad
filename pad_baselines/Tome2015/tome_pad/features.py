"""Tomé et al., ICB 2015, §§3.1–3.4. One 8-bit NIR frame per call."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import fft
from scipy.ndimage import correlate, correlate1d

from .assets import BSIF_CONFIG

METHODS = ("idiap", "guc", "blab", "grip")
VIEWS = ("full", "cropped")
DIMS = {"idiap": 1, "guc": 4864, "blab": 108, "grip": 1216}
HP = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=float)


def dimension(method: str, view: str) -> int:
    if view not in VIEWS or method not in METHODS:
        raise ValueError(f"Unknown method or view: {method}, {view}")
    return 256 if (method, view) == ("grip", "cropped") else DIMS[method]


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


def _hist(codes, size, weights=None):
    counts = np.bincount(codes.ravel(), weights=weights, minlength=size).astype(float)
    total = counts.sum()
    return counts / total if total else counts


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


def monogenic(image, wavelengths=(4.0, 8.0, 16.0), sigma=0.55):
    """Three log-Gabor bands, first-order Riesz pair, unsigned orientation."""
    x = check_frame(image).astype(float)
    h, w = x.shape
    fy, fx = fft.fftfreq(h)[:, None], fft.fftfreq(w)[None, :]
    radius = np.hypot(fx, fy)
    radius[0, 0] = 1  # DC explicitly removed below
    rx, ry = -1j * fx / radius, -1j * fy / radius
    if w % 2 == 0:
        rx[:, w // 2] = 0
    if h % 2 == 0:
        ry[h // 2, :] = 0
    f = fft.fft2(x - x.mean())
    f[0, 0] = 0
    out = []
    for wl in wavelengths:
        band = f * np.exp(-0.5 * (np.log(radius * wl) / np.log(sigma)) ** 2)
        even = fft.ifft2(band).real
        odd_x = fft.ifft2(rx * band).real
        odd_y = fft.ifft2(ry * band).real
        energy = np.sqrt(even**2 + odd_x**2 + odd_y**2)
        angle = np.mod(np.arctan2(odd_y, odd_x), np.pi)
        bins = np.minimum(35, np.floor(angle * (36 / np.pi)).astype(int))
        out.append(_hist(bins, 36, energy.ravel()))
    return np.concatenate(out)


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


def extract(image, method, view="full", banks=None):
    """The caller supplies the requested frame or ROI. No implicit cropping."""
    size = dimension(method, view)
    if method == "idiap":
        feat = np.array([fsbe(image)])
    elif method == "guc":
        if banks is None or tuple(b.shape for b in banks) != tuple(
            (s, s, n) for s, n in BSIF_CONFIG
        ):
            raise ValueError("GUC requires the published 3x3, 5x5 and 7x7 filter banks")
        feat = np.concatenate([bsif(image, bank) for bank in banks])
    elif method == "blab":
        feat = monogenic(image)
    else:
        feat = (
            residual_lbp(image)
            if view == "cropped"
            else np.concatenate([lpq(image), wld(image)])
        )
    if feat.shape != (size,) or not np.isfinite(feat).all():
        raise ValueError("Invalid feature vector")
    return feat
