"""Defensive PAD methods from the 2015 finger vein competition."""

from pathlib import Path

# Resolve the original package imports in a full repository checkout.
_package = Path(__file__).resolve().parent
_root = _package.parent.parent.parent
if _root / "pad_baselines/Tome2015/tome_pad" == _package:
    __path__.append(str(_root / "02_tome_idiap"))
    __path__.append(str(_root / "03_tome_guc"))
    __path__.append(str(_root / "04_tome_blab"))
    __path__.append(str(_root / "05_tome_grip"))

from .assets import load_banks
from .features import extract, fsbe, read_frame
from .metrics import evaluate, select_threshold
from .model import Detector, fit

__all__ = [
    "Detector",
    "evaluate",
    "extract",
    "fit",
    "fsbe",
    "load_banks",
    "read_frame",
    "select_threshold",
]
