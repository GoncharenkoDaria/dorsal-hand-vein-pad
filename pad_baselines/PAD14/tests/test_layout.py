"""The public method numbers, source modules and stored results must agree."""

import csv
from importlib import import_module
from pathlib import Path

import pytest

from pad14 import ALL, ROOT

REPO = ROOT.parent.parent
METHODS = [
    ("01_nguyen_2013", "nguyen", "study.nguyen"),
    ("02_tome_idiap", "idiap", "tome_pad.idiap"),
    ("03_tome_guc", "guc", "tome_pad.guc"),
    ("04_tome_blab", "blab", "tome_pad.blab"),
    ("05_tome_grip", "grip", "tome_pad.grip"),
    ("06_qiu_2018", "qiu", "qiu_pad.features qiu_pad.model"),
    ("07_qiu_fpnet", "fpnet", "pad14.nets"),
    ("08_nguyen_2017", "nguyen2017", "pad14.alex pad14.recover"),
    ("09_debiasi_nss", "debiasi", "vein_pad.debiasi vein_pad.debiasi50"),
    ("10_schuiki_fusion", "schuiki", "pad14.fusion"),
    ("11_shaheed_dsc_lsvm", "dsc_lsvm", "pad14.dsc"),
    ("12_haralick_glcm", "haralick", "vein_pad.glcm"),
    ("13_dense_sift_bovw", "sift", "vein_pad.sift"),
    ("14_asaari_2026", "asaari", "asaari.model asaari.engine asaari.checkpoint"),
]


@pytest.mark.parametrize("folder, key, modules", METHODS)
def test_method_sources(folder, key, modules):
    directory = REPO / folder
    item = int(folder.split("_", 1)[0])
    assert ALL[item] == key
    assert (directory / "README.md").is_file()
    assert f"]({folder}/)" in (REPO / "README.md").read_text(encoding="utf-8")
    for name in modules.split():
        module = import_module(name)
        assert directory == Path(module.__file__).resolve().parent


def test_comparison_has_all_numbered_methods():
    expected = {(int(folder[:2]), key) for folder, key, _ in METHODS}
    with (ROOT / "evidence/comparison.csv").open(encoding="utf-8", newline="") as src:
        actual = {(int(row["item"]), row["method"]) for row in csv.DictReader(src)}
    assert expected == actual == set(ALL.items())
    assert sorted(ALL) == list(range(1, 15))
