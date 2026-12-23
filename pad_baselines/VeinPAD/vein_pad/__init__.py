"""MIEM 2805. Detectors 9, 12 and 13."""

from pathlib import Path

# Resolve the original package imports in a full repository checkout.
_package = Path(__file__).resolve().parent
_root = _package.parent.parent.parent
if _root / "pad_baselines/VeinPAD/vein_pad" == _package:
    __path__.append(str(_root / "09_debiasi_nss"))
    __path__.append(str(_root / "12_haralick_glcm"))
    __path__.append(str(_root / "13_dense_sift_bovw"))

from .features import METHODS, bow, dense_sift, haralick, nss, read_frame

__version__ = "1.0.0"
__all__ = ["METHODS", "nss", "haralick", "dense_sift", "bow", "read_frame"]
