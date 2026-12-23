"""Controlled three-view PAD experiment, MIEM 2805."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for directory in ("Tome2015", "Qiu2018", "VeinPAD"):
    package = ROOT.parent / directory
    if not package.is_dir():
        raise FileNotFoundError(f"Рядом с PADStudy нужен каталог {directory}")
    sys.path.insert(0, str(package))

METHODS = {1: "nguyen", 2: "idiap", 3: "guc", 4: "blab", 5: "grip", 6: "qiu",
           9: "debiasi", 12: "haralick", 13: "sift"}
PRIMARY = ("full", "raw", "norm")
STAGES = ("full", "raw", "frozen", "recalibrated", "norm")
