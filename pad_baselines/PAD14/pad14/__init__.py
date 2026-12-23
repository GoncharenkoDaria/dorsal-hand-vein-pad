"""Additional PAD candidates. The previous ten results stay immutable."""

from pathlib import Path
import sys

# Resolve the original package imports in a full repository checkout.
_package = Path(__file__).resolve().parent
_root = _package.parent.parent.parent
if _root / "pad_baselines/PAD14/pad14" == _package:
    __path__.append(str(_root / "07_qiu_fpnet"))
    __path__.append(str(_root / "08_nguyen_2017"))
    __path__.append(str(_root / "10_schuiki_fusion"))
    __path__.append(str(_root / "11_shaheed_dsc_lsvm"))

ROOT = Path(__file__).resolve().parents[1]
PAD10 = ROOT.parent / "PAD10"
if not (PAD10 / "asaari/results.py").is_file():
    raise FileNotFoundError(
        "Нужны соседние PAD10, PADStudy, VeinPAD, Tome2015, Qiu2018."
    )
sys.path.insert(0, str(PAD10))
from asaari import TEN, PRIMARY, STAGES, STUDY

ADDED = {7: "fpnet", 8: "nguyen2017", 10: "schuiki", 11: "dsc_lsvm"}
ALL = dict(sorted({**TEN, **ADDED}.items()))
SCORED = ("full", "raw", "frozen", "norm")
__all__ = [
    "TEN",
    "ALL",
    "ADDED",
    "ROOT",
    "PAD10",
    "PRIMARY",
    "SCORED",
    "STAGES",
    "STUDY",
]
