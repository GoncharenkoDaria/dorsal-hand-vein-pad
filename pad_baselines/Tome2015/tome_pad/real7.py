"""Adapter inferred from the Wang2013 demonstration (02.12.26, 17:02–17:03).
It has been tested on generated .npy fixtures, not the private dataset.
"""

from pathlib import Path

import numpy as np
from PIL import Image

from .data import write_manifest


def centroid_roi(frame, size=381):
    """Odd square about intensity centroid, edge replication, then min-max to uint8."""
    x = np.asarray(frame, dtype=float)
    if (
        x.ndim != 2
        or size % 2 != 1
        or size < 1
        or not np.isfinite(x).all()
        or x.min() < 0
        or x.sum() <= 0
    ):
        raise ValueError("Invalid input to centroid ROI")
    cy, cx = [
        int(np.rint(np.average(np.arange(n), weights=x.sum(axis=1 - i))))
        for i, n in enumerate(x.shape)
    ]
    offset = np.arange(size) - size // 2
    y_index = (cy + offset).clip(0, x.shape[0] - 1)
    x_index = (cx + offset).clip(0, x.shape[1] - 1)
    crop = x[np.ix_(y_index, x_index)]
    contrast = np.ptp(crop)
    if not contrast:
        raise ValueError("Empty ROI")
    return np.rint(255 * (crop - crop.min()) / contrast).astype(np.uint8)


def load_array(path, white_level=None):
    raw = np.load(path, allow_pickle=False)
    if (
        not isinstance(raw, np.ndarray)
        or raw.shape != (480, 640)
        or raw.dtype.kind not in "iuf"
    ):
        raise ValueError(f"{path}: нужен числовой массив 480×640")
    if white_level is None:
        if raw.dtype != np.uint8:
            raise ValueError(
                f"{path}: для {raw.dtype} задайте общий --white-level по паспорту камеры"
            )
        white_level = 255
    if (
        not np.isfinite(white_level)
        or white_level <= 0
        or not np.isfinite(raw).all()
        or raw.min() < 0
        or raw.max() > white_level
        or np.ptp(raw.astype(float)) == 0
    ):
        raise ValueError(f"{path}: неверная экспозиция, диапазон или пустой кадр")
    frame = np.rint(raw.astype(float) * (255 / white_level)).astype(np.uint8)
    return frame, centroid_roi(raw)


def prepare_real7(
    root: Path,
    out: Path,
    channel="910",
    hand="R",
    dev="4",
    limit=200,
    extra_limit=70,
    white_level=None,
    include_unseen=True,
):
    """Input root is read-only. Save paired PNGs under a new private folder."""
    if (
        dev not in "1234"
        or len(dev) != 1
        or hand not in ("L", "R")
        or not channel.isdecimal()
        or min(limit, extra_limit) < 1
    ):
        raise ValueError("Invalid channel, hand, dev subject or sample cap")
    if out.resolve().is_relative_to(root.resolve()):
        raise ValueError("Выберите отдельный каталог вне исходной базы")
    tasks = []
    for person in "1234567":
        split = "test" if person in "567" else ("dev" if person == dev else "train")
        for cat in ("real", "paper", "gloves", "pad"):
            tasks.append((person, split, cat, "", limit))
        if person in "57" and include_unseen:
            tasks.extend(
                (person, split, "sticker+cream", pos, extra_limit) for pos in "123"
            )
    chosen = []
    for person, split, cat, pos, cap in tasks:
        folder = root / cat / person / pos / hand / channel
        files = sorted(folder.glob("*.npy"))
        if not files:
            raise FileNotFoundError(
                f"Нет кадров {folder}. Проверьте руку, канал и структуру данных"
            )
        idx = np.rint(np.linspace(0, len(files) - 1, min(len(files), cap))).astype(int)
        kind = {"real": "", "sticker+cream": "tatoo"}.get(cat, cat)
        for k in idx:
            path = files[k]
            if not path.resolve().is_relative_to(root.resolve()):
                raise ValueError("Source outside dataset")
            # A folder is treated as one recording until session labels are available.
            presentation = f"p{person}_{kind or 'real'}_{pos or '0'}_{hand}_{channel}"
            chosen.append((path, presentation, person, split, kind, int(k)))
    out.mkdir(parents=True, exist_ok=False)
    (out / "full").mkdir()
    (out / "roi").mkdir()
    rows = []
    source_rows = []
    for path, presentation, person, split, kind, index in chosen:
        key = f"{presentation}_{index:07d}"
        full, roi = load_array(path, white_level)
        for name, x in (("full", full), ("roi", roi)):
            Image.fromarray(x).save(out / name / (key + ".png"), compress_level=2)
        rows.append(
            [
                key,
                person,
                presentation,
                split,
                "attack" if kind else "bona_fide",
                kind,
                f"full/{key}.png",
                f"roi/{key}.png",
                "",
            ]
        )
        source_rows.append((key, path.relative_to(root).as_posix()))
    import csv

    with (out / "source_index.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "source"])
        writer.writerows(source_rows)
    manifest = out / "manifest.csv"
    write_manifest(manifest, rows)
    return manifest
