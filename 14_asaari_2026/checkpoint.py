"""Scoring is separate from optimization. Use only a local, numeric checkpoint."""

import json
from statistics import median
import numpy as np
from .experiment import inputs, development_threshold
from study.runner import digest, dump, read
from vein_pad.experiment import save_csv


def score_checkpoint(folder, view):
    from .engine import measure, load_model
    import torch

    if view not in ("full", "raw", "norm"):
        raise ValueError("Invalid view")
    base, info, (raw, norm) = inputs(folder)
    out = folder / view
    model, meta = load_model(out / "model.npz")
    if meta["view"] != view:
        raise ValueError("Wrong checkpoint")
    history = read(out / "training.csv")
    if (
        int(min(history, key=lambda r: float(r["validation"]))["epoch"])
        != meta["best_epoch"]
    ):
        raise ValueError("Checkpoint is not the selected epoch")
    settings = meta["settings"]
    rows = norm if view == "norm" else raw
    kind = "full" if view == "full" else "cropped"
    seen = [s.sample_id for s in rows if s.split == "train" and s.label == 1]
    valid = [[s.sample_id for s in rows if s.split == "dev" and s.label == 1]]
    if settings["validation"] == "balanced":
        valid.append([s.sample_id for s in rows if s.split == "dev" and s.label == 0])
    dev = [s for s in rows if s.split == "dev"]
    test = [s for s in rows if s.split == "test"]
    d = measure(model, dev, kind, settings["batch"])
    if development_threshold(dev, d) != meta["threshold"]:
        raise ValueError("Threshold mismatch after reloading")
    tables = {"main": d + measure(model, test, kind, settings["batch"])}
    if view == "raw":
        tables["frozen"] = sum(
            [
                measure(
                    model,
                    [s for s in norm if s.split == p],
                    "cropped",
                    settings["batch"],
                )
                for p in ("dev", "test")
            ],
            [],
        )
    for run, table in tables.items():
        dest = out / (run + ".csv")
        if not dest.exists():
            save_csv(dest, table)
        else:
            old = read(dest)
            if [r["sample_id"] for r in old] != [r["sample_id"] for r in table]:
                raise ValueError("Score files have different inputs")
            for key in ("joint", "plain", "display", "paper"):
                np.testing.assert_array_equal(
                    [float(r[key]) for r in old], [r[key] for r in table]
                )
    filenames = ["model.npz", "training.csv", *[k + ".csv" for k in tables]]
    obj = dict(
        **meta,
        train_ids=seen,
        validation_ids=valid,
        source_hash=digest(folder / "source.json"),
        sha256={p: digest(out / p) for p in filenames},
        train_attacks=0,
        train_people=len({s.subject for s in rows if s.split == "train" and s.label}),
        parameters=sum(p.numel() for p in model.parameters()),
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        ms_per_frame_median=median(t["batch_ms_per_frame"] for t in tables["main"]),
    )
    path = out / "audit.json"
    if not path.exists():
        dump(path, obj)
    else:
        saved = json.loads(path.read_text("utf8"))
        if any(
            saved[k] != obj[k]
            for k in (
                "sha256",
                "source_hash",
                "train_ids",
                "validation_ids",
                "threshold",
            )
        ):
            raise ValueError("Invalid original audit")
    return obj
