"""One record per physical frame. All frames from one subject stay together."""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from .features import check_frame, read_frame

COLUMNS = (
    "sample_id",
    "subject",
    "presentation",
    "split",
    "label",
    "attack_type",
    "full",
    "cropped",
    "roi",
)
SPLITS = ("train", "dev", "test")


@dataclass(frozen=True)
class Sample:
    sample_id: str
    subject: str
    presentation: str
    split: str
    label: int
    attack_type: str
    full: Path
    cropped: Path | None
    roi: tuple[int, ...] | None

    def frames(self, views):
        x = read_frame(self.full)
        if "full" in views:
            yield "full", x
        if "cropped" in views:
            if self.cropped is not None:
                region = read_frame(self.cropped)
            elif self.roi is not None:
                left, top, w, h = self.roi
                if left + w > x.shape[1] or top + h > x.shape[0]:
                    raise ValueError(f"{self.sample_id}: ROI вне кадра")
                region = check_frame(x[top : top + h, left : left + w])
            else:
                raise ValueError(
                    f"{self.sample_id}: нужен cropped или roi для режима cropped"
                )
            yield "cropped", region


def _path(root, value):
    f = (root / value).resolve()
    if not f.is_relative_to(root) or not f.is_file() or Path(value).is_absolute():
        raise ValueError(f"Файл должен существовать внутри каталога манифеста: {value}")
    return f


def read_manifest(path: Path):
    root = path.resolve().parent
    samples = []
    people, groups, files = {}, {}, set()
    ids = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if (
            not reader.fieldnames
            or set(reader.fieldnames) != set(COLUMNS)
            or len(reader.fieldnames) != len(COLUMNS)
        ):
            raise ValueError("CSV должен содержать поля " + ",".join(COLUMNS))
        for line, row in enumerate(reader, 2):
            if None in row or None in row.values():
                raise ValueError(f"Строка {line}: неверное количество полей")
            row = {k: v.strip() for k, v in row.items()}
            key, sub, pres, sp, label, kind, full, crop, box = [row[x] for x in COLUMNS]
            if not all([key, sub, pres, full]) or key in ids or sp not in SPLITS:
                raise ValueError(
                    f"Строка {line}: неверный идентификатор, дубликат или split"
                )
            if label not in ("attack", "bona_fide") or bool(kind) != (
                label == "attack"
            ):
                raise ValueError(f"{key}: проверьте label и attack_type")
            if people.setdefault(sub, sp) != sp:
                raise ValueError(f"{key}: участник {sub} попал в разные выборки")
            group = (sub, sp, label, kind)
            if groups.setdefault(pres, group) != group:
                raise ValueError(f"{key}: противоречивое предъявление {pres}")
            ids.add(key)
            if crop and box:
                raise ValueError(f"{key}: задайте либо cropped, либо roi")
            roi = tuple(map(int, box.split())) if box else None
            if roi is not None and (len(roi) != 4 or min(roi) < 0 or min(roi[2:]) == 0):
                raise ValueError(f"{key}: roi задаётся как x y width height")
            fullpath = _path(root, full)
            croppath = _path(root, crop) if crop else None
            for f in [fullpath, croppath]:
                if f is None:
                    continue
                if f in files:
                    raise ValueError(f"Повтор пути {f.name}")
                files.add(f)
            samples.append(
                Sample(
                    key,
                    sub,
                    pres,
                    sp,
                    int(label == "bona_fide"),
                    kind,
                    fullpath,
                    croppath,
                    roi,
                )
            )
    for split in SPLITS:
        if {s.label for s in samples if s.split == split} != {0, 1}:
            raise ValueError(f"Нет обоих классов в {split}")
    return samples


def stream_frames(samples, views, seen=None):
    if seen is None:
        seen = {}
    for sample in samples:
        for view, img in sample.frames(views):
            if int(img.max()) == int(img.min()):
                raise ValueError(f"{sample.sample_id}: пустой или однотонный кадр")
            digest = sha256(str(img.shape).encode() + img.tobytes()).hexdigest()
            if digest in seen:
                raise ValueError(
                    f"Дубликат пикселей: {sample.sample_id}/{view} и {seen[digest]}"
                )
            seen[digest] = f"{sample.sample_id}/{view}"
            yield sample, view, img, digest


def by_presentation(samples, scores):
    groups = defaultdict(list)
    if len(samples) != len(scores):
        raise ValueError("Mismatching lengths")
    for s, score in zip(samples, scores):
        groups[s.presentation].append((s, score))
    reps = [g[0][0] for g in groups.values()]
    values = [np.mean([score for _, score in g]) for g in groups.values()]
    return reps, np.asarray(values)


def write_manifest(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows(rows)


def make_vera_manifest(root):
    """VERA FingerVein PAD 2015. Use the actual cropped files, not a guessed offset."""
    root = Path(root)
    rows = []
    # Subject IDs present in the published PAD score files. VERA also has other subsets.
    excluded = {7, 41, *range(43, 50), 61, 64, 68, 88, 100}
    for category in ("bf", "pa"):
        for path in sorted((root / "full" / category).glob("*/*.png")):
            sub = path.stem.split("_")[0]
            if len(sub) != 3 or not sub.isdigit() or not 1 <= int(sub) <= 124:
                raise ValueError(f"Unexpected VERA file: {path.name}")
            if int(sub) in excluded:
                continue
            if path.stem not in {f"{sub}_{h}_{k}" for h in "LR" for k in (1, 2)}:
                raise ValueError(f"Unexpected VERA frame: {path.name}")
            split = "train" if int(sub) <= 31 else "dev" if int(sub) <= 72 else "test"
            crop = root / "cropped" / category / path.parent.name / path.name
            if not crop.is_file():
                raise FileNotFoundError(crop)
            key = category + "_" + path.stem
            rows.append(
                [
                    key,
                    sub,
                    key,
                    split,
                    "attack" if category == "pa" else "bona_fide",
                    "print" if category == "pa" else "",
                    path.relative_to(root).as_posix(),
                    crop.relative_to(root).as_posix(),
                    "",
                ]
            )
    for split, n in zip(SPLITS, [30, 30, 50]):
        part = [r for r in rows if r[3] == split]
        counts = {(r[1], r[4]) for r in part}
        if (
            len({r[1] for r in part}) != n
            or len(counts) != 2 * n
            or len(part) != 8 * n
            or len({r[0] for r in part}) != 8 * n
        ):
            raise ValueError(
                f"VERA {split}: ожидалось {8 * n} кадров от {n} участников"
            )
    path = root / "vera_pad.csv"
    write_manifest(path, rows)
    return path
