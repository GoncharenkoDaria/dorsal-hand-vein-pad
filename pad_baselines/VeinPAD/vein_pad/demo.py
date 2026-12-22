"""Deterministic software fixtures. They are textures, not biometric samples."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from .data import write_manifest


def make_demo(root: Path, seed=2805, closed=False):
    root.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(seed)
    rows = []
    h, w = 96, 128
    y, x = np.mgrid[0:h, 0:w]
    for i in range(12):
        subject = f"s{i:02}"
        split = "train" if i < 6 else "dev" if i < 9 else "test"
        background = 105 + 23 * np.sin((x + y * 0.4) / rng.uniform(5, 11)) + rng.normal(0, 15)
        for group in range(4):
            kind = (
                ""
                if group < 2
                else (
                    "pattern_b"
                    if group == 2
                    else ("unseen_c" if split == "test" and not closed else "pattern_a")
                )
            )
            pres = f"{subject}_p{group}"
            scale = rng.uniform(0.35, 1.30) + (0.35 if kind else 0)
            for k in range(2):
                key = f"{pres}_f{k}"
                noise = gaussian_filter(rng.normal(0, 45, (h, w)), scale)
                signal = background + noise + rng.normal(0, 3, (h, w))
                if kind == "pattern_b":
                    signal += 9 * np.cos(1.7 * x)
                image = np.clip(np.rint(signal), 0, 255).astype("uint8")
                with (root / (key + ".png")).open("xb") as f:
                    Image.fromarray(image).save(f, format="PNG")
                rows.append(
                    [
                        key,
                        subject,
                        pres,
                        split,
                        "attack" if kind else "bona_fide",
                        kind,
                        key + ".png",
                        "",
                        "24 8 80 80",
                    ]
                )
    write_manifest(root / "manifest.csv", rows)
    return root / "manifest.csv"
