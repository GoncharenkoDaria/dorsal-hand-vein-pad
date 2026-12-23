"""Complete scoring from a previously saved Alex checkpoint, without optimizing on test."""

import numpy as np
from time import perf_counter
from .dataset import split, calibration
from .runner import load, score
from .classifiers import train_head
from .training import vectors, images
from study.runner import digest, read, dump
from vein_pad.experiment import save_csv


def recover_alex(path, ctx, view):
    root = path / "8" / view
    if {p.name for p in root.iterdir()} != {"model.npz", "training.csv", "pca.csv"}:
        raise ValueError("Разрешено продолжать только с тремя исходными файлами")
    meta, net, head = load(root / "model.npz")
    if meta["item"] != 8 or meta["view"] != view:
        raise ValueError("Модель другой серии")
    log = read(root / "training.csv")
    if (
        len(log) != meta["epochs"]
        or int(min(log, key=lambda r: float(r["dev_loss"]))["epoch"])
        != meta["best_epoch"]
    ):
        raise ValueError("Эпохи не совпадают")
    parts = ctx[3]
    tr, dev, test = [split(parts[view], s) for s in ("train", "dev", "test")]
    batch = meta["batch"]

    def features(rows):
        return vectors(net, images(rows, view, 8), batch)

    rebuilt, trials = train_head(
        8, features(tr), [r.label for r in tr], dev, features(dev)
    )
    for k in rebuilt:
        np.testing.assert_array_equal(rebuilt[k], head[k])
    if read(root / "pca.csv") != [
        {k: str(v) for k, v in row.items()} for row in trials
    ]:
        raise ValueError("Отличаются варианты размерности")
    frames = []

    def add(rows, kind, stage):
        z = score(rows, kind, 8, net, head, batch, None)
        for r, v in zip(rows, z, strict=True):
            frames.append(
                dict(
                    item=8,
                    stage=stage,
                    sample_id=r.sample_id,
                    subject=r.subject,
                    presentation=r.presentation,
                    split=r.split,
                    bona_fide=r.label,
                    attack_type=r.attack_type,
                    score=float(v),
                )
            )
        return z

    d = add(dev, view, view)
    if calibration(dev, d) != meta["threshold"]:
        raise ValueError("Порог не воспроизводится")
    start = perf_counter()
    add(test, view, view)
    ms = (perf_counter() - start) * 1000 / len(test)
    if view == "raw":
        for part in ("dev", "test"):
            add(split(parts["norm"], part), "norm", "frozen")
    save_csv(root / "frames.csv", frames)
    dump(
        root / "audit.json",
        dict(
            **meta,
            train=[r.sample_id for r in tr],
            dev=[r.sample_id for r in dev],
            seconds=sum(float(r["seconds"]) for r in log),
            ms_per_frame=ms,
            series=digest(path / "series.json"),
            gallery=None,
            files={p.name: digest(p) for p in root.iterdir()},
            resumed=True,
        ),
    )
    print("Повторно проверены PCA, SVM, эпоха и порог", view, len(frames), flush=True)
