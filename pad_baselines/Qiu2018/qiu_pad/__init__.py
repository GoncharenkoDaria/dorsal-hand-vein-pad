"""Project 2805. Qiu et al., 2018. Standalone implementation of item 6."""

from pathlib import Path

# Resolve the original package imports in a full repository checkout.
_package = Path(__file__).resolve().parent
_root = _package.parent.parent.parent
if _root / "pad_baselines/Qiu2018/qiu_pad" == _package:
    __path__.append(str(_root / "06_qiu_2018"))

from .features import Config, SCHEMES, decompose, extract, read_frame, widths

__version__ = "1.0.0"
__all__ = ["Config", "SCHEMES", "decompose", "extract", "read_frame", "widths"]
