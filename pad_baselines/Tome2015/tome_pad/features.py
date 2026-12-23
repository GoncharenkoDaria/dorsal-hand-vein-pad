"""Tomé et al., ICB 2015. Shared descriptor API for methods 02–05."""

from __future__ import annotations

import numpy as np

from .assets import BSIF_CONFIG
from .blab import monogenic
from .common import _hist, check_frame, read_frame
from .grip import HP, lpq, residual_lbp, wld
from .guc import bsif
from .idiap import equalize_bob, fsbe

__all__ = [
    "METHODS",
    "VIEWS",
    "DIMS",
    "HP",
    "BSIF_CONFIG",
    "dimension",
    "check_frame",
    "read_frame",
    "equalize_bob",
    "fsbe",
    "_hist",
    "bsif",
    "monogenic",
    "residual_lbp",
    "lpq",
    "wld",
    "extract",
]

METHODS = ("idiap", "guc", "blab", "grip")
VIEWS = ("full", "cropped")
DIMS = {"idiap": 1, "guc": 4864, "blab": 108, "grip": 1216}


def dimension(method: str, view: str) -> int:
    if view not in VIEWS or method not in METHODS:
        raise ValueError(f"Unknown method or view: {method}, {view}")
    return 256 if (method, view) == ("grip", "cropped") else DIMS[method]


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
