"""04 · Tomé (2015), B-Lab. Monogenic orientation histograms."""

from __future__ import annotations

import numpy as np
from scipy import fft

from .common import _hist, check_frame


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
