import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from examples.cv5 import cross_validate
from vein_pad.data import write_manifest


def test_cv5_every_train_frame_once(tmp_path: Path):
    rows = []
    rng = np.random.default_rng(16)
    for i, sp in enumerate(["train"] * 6 + ["dev", "test"]):
        for j in range(4):
            key = f"s{i}_p{j}"
            # All non-training images have identical pixels to one another.
            # Only training data should be read in this separate validation protocol.
            a = (
                rng.integers(10, 240, (24, 27), dtype="uint8")
                if sp == "train"
                else np.zeros((24, 27), dtype="uint8")
            )
            Image.fromarray(a).save(tmp_path / (key + ".png"))
            rows.append(
                [
                    key,
                    str(i),
                    key,
                    sp,
                    "bona_fide" if j < 2 else "attack",
                    "" if j < 2 else "print",
                    key + ".png",
                    "",
                    "",
                ]
            )
    path = tmp_path / "data.csv"
    write_manifest(path, rows)
    info = cross_validate(path, tmp_path / "out", views=("full",))
    assert info["frames"] == 24 and info["subjects"] == 6
    with (tmp_path / "out" / "cv5_frames.csv").open() as f:
        scores = list(csv.DictReader(f))
    assert len(scores) == 48
    for m in ("sift", "haralick"):
        part = [r for r in scores if r["method"] == m]
        assert {r["sample_id"] for r in part} == {r[0] for r in rows[:24]}
        assert len({r["fold"] for r in part}) == 5
        for i in range(6):
            assert len({r["fold"] for r in part if r["sample_id"].startswith(f"s{i}_")}) == 1
    write_manifest(tmp_path / "short.csv", rows[8:])
    with pytest.raises(ValueError, match="пять"):
        cross_validate(tmp_path / "short.csv", tmp_path / "bad")
