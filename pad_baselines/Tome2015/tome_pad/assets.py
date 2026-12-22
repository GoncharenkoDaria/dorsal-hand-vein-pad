"""Download verified research resources on explicit request. No image uploads."""

from __future__ import annotations

import hashlib
import ssl
import urllib.request
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import certifi
import numpy as np
from scipy.io import loadmat

BSIF_CONFIG = ((3, 8), (5, 9), (7, 12))
ASSETS = {
    "bsif": (
        "https://users.aalto.fi/~kannalj1/bsif/bsif_code_and_data.zip",
        "ebe7523bd4aed64b1eedb7ab2086eb3e205c832166d5af89655e2a93a31bd527",
    ),
    "scores": (
        "https://files.pythonhosted.org/packages/fd/66/9ca5709358ed57d1c1f1476faaaf3901ac88660426737b567409aa1e3618/bob.hobpad2.veins-1.0.2.zip",
        "9aec52225ab16460c181c2cc46699307de7a491f256fa34843505af77adc1a47",
    ),
}


def verify(name: str, data: bytes) -> None:
    if hashlib.sha256(data).hexdigest() != ASSETS[name][1]:
        raise ValueError(
            f"{name}.zip: контрольная сумма не совпала. Проверьте источник."
        )


def fetch(name: str, folder: Path) -> Path:
    url, _ = ASSETS[name]
    dest = folder / f"{name}.zip"
    if dest.exists():
        verify(name, dest.read_bytes())
        return dest
    ctx = ssl.create_default_context()
    ctx.load_verify_locations(certifi.where())
    with urllib.request.urlopen(url, timeout=50, context=ctx) as stream:
        data = stream.read(10_000_000)
    verify(name, data)
    folder.mkdir(exist_ok=True, parents=True)
    dest.write_bytes(data)
    return dest


def load_banks(path: Path) -> tuple[np.ndarray, ...]:
    """Read three published ICA filter banks, without running any MATLAB code."""
    if not path.is_file():
        raise FileNotFoundError(f"Нет {path}. Выполните python -m tome_pad fetch bsif")
    raw = path.read_bytes()
    verify("bsif", raw)
    banks = []
    with ZipFile(BytesIO(raw)) as archive:
        for size, bits in BSIF_CONFIG:
            file = f"bsif_code_and_data/texturefilters/ICAtextureFilters_{size}x{size}_{bits}bit.mat"
            mat = loadmat(BytesIO(archive.read(file)))["ICAtextureFilters"]
            if mat.shape != (size, size, bits) or not np.isfinite(mat).all():
                raise ValueError(f"Некорректная матрица {file}")
            banks.append(np.asarray(mat, dtype=np.float64))
    return tuple(banks)
