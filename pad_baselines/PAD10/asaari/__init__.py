"""MIEM 2805. Candidate 14 from Asaari et al. (2026)."""

import sys
from pathlib import Path

# Resolve the original package imports in a full repository checkout.
_package = Path(__file__).resolve().parent
_root = _package.parent.parent.parent
if _root / "pad_baselines/PAD10/asaari" == _package:
    __path__.append(str(_root / "14_asaari_2026"))

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT.parent / "PADStudy"
if not (STUDY / "study" / "results.py").is_file():
    raise FileNotFoundError(
        "Поместите PAD10 рядом с PADStudy, VeinPAD, Tome2015 и Qiu2018."
    )
sys.path.insert(0, str(STUDY))
from study import METHODS, PRIMARY, STAGES

TEN = {**METHODS, 14: "asaari"}
__version__ = "1.0.0"
__all__ = ["PRIMARY", "STAGES", "STUDY", "ROOT", "TEN", "METHODS"]
