"""Additional PAD candidates. The previous ten results stay immutable."""

from pathlib import Path
import sys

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
