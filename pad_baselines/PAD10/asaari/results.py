"""Build a versioned comparison, then recompute it from archived scores."""

import json
import numpy as np
from . import TEN, PRIMARY
from .experiment import inputs
from .metrics import aggregate, tables, threshold, MODES
from study.runner import digest, dump, read
from study.results import verify as verify_prior
from vein_pad.experiment import save_csv


def _as_text(rows):
    return [{k: str(v) for k, v in row.items()} for row in rows]


def audit_training(meta, rows):
    expected = [s.sample_id for s in rows if s.split == "train" and s.label == 1]
    dev = [[s.sample_id for s in rows if s.split == "dev" and s.label]]
    if meta["settings"]["validation"] == "balanced":
        dev.append([s.sample_id for s in rows if s.split == "dev" and not s.label])
    if (
        meta["train_ids"] != expected
        or meta["train_attacks"] != 0
        or meta["validation_ids"] != dev
    ):
        raise ValueError("Нарушена изоляция обучения или настройки")


def merge(folder):
    base, old, (samples, normalized) = inputs(folder)
    grouped = {}
    training = []
    summary = []
    config = None
    for stage in PRIMARY:
        root = folder / stage
        meta = json.loads((root / "audit.json").read_text("utf8"))
        if (
            meta["source_hash"] != digest(folder / "source.json")
            or meta["view"] != stage
        ):
            raise ValueError("Источник изменился")
        audit_training(meta, samples)
        paths = ["model.npz", "training.csv", "main.csv"] + (
            ["frozen.csv"] if stage == "raw" else []
        )
        if meta["sha256"] != {f: digest(root / f) for f in paths}:
            raise ValueError("Изменены файлы обучения")
        config = config or meta["settings"]
        if config != meta["settings"]:
            raise ValueError("Разные настройки обучения")
        history = read(root / "training.csv")
        if (
            int(min(history, key=lambda r: float(r["validation"]))["epoch"])
            != meta["best_epoch"]
        ):
            raise ValueError("Не совпала лучшая эпоха")
        training.extend(dict(stage=stage, **row) for row in history)
        summary.append(
            dict(
                stage=stage,
                epochs=len(history),
                best_epoch=meta["best_epoch"],
                parameters=meta["parameters"],
                train_genuine_frames=len(meta["train_ids"]),
                train_attacks=0,
                validation_genuine_frames=len(meta["validation_ids"][0]),
                threshold=meta["threshold"],
                median_ms_per_frame=meta["ms_per_frame_median"],
                torch=meta["torch"],
                threads=meta["threads"],
                model_sha256=meta["sha256"]["model.npz"],
            )
        )
        paired = [s for p in ("dev", "test") for s in samples if s.split == p]
        grouped[stage] = aggregate(paired, read(root / "main.csv"))
        if threshold(grouped[stage]) != meta["threshold"]:
            raise ValueError("Порог не соответствует dev")
        if stage == "raw":
            grouped["frozen"] = aggregate(paired, read(root / "frozen.csv"))
    prior = read(base / "decisions.csv")
    combined = tables(prior, grouped, old["known"])
    for f in (
        "comparison.csv",
        "diagnostics.csv",
        "by_attack.csv",
        "transitions.csv",
        "decisions.csv",
    ):
        before = read(base / f)
        if _as_text(combined[f][: len(before)]) != before:
            raise ValueError(f"{f}: предыдущие результаты изменились")
    combined["spectra.csv"] = [
        dict(stage=s, **r) for s, v in grouped.items() for r in v
    ]
    combined["training.csv"] = training
    combined["models.csv"] = summary
    result = folder / "results"
    result.mkdir(exist_ok=False)
    for name, rows in combined.items():
        save_csv(result / name, rows)
    dump(
        result / "run.json",
        dict(
            version="ten-1",
            methods=TEN,
            baseline=digest(base / "run.json"),
            settings=config,
            dataset=old["dataset"],
            synthetic=old["synthetic"],
            counts=old["counts"],
            known=old["known"],
            unseen=old["unseen"],
            inputs=old["inputs"],
            positive="bona_fide",
            unit="presentation",
            score="negative joint spectral error, averaged over frames",
            rule="dev eer; frozen reuses raw",
            source="https://doi.org/10.47852/bonviewAIA62027476",
            sha256={k: digest(result / k) for k in combined},
        ),
    )
    return verify(result, base)


def verify(result, baseline=None):
    info = json.loads((result / "run.json").read_text("utf8"))
    required = {
        "decisions.csv",
        "spectra.csv",
        "training.csv",
        "models.csv",
        "transitions.csv",
        "by_attack.csv",
        "new_types.csv",
        "comparison.csv",
        "diagnostics.csv",
        "masks.csv",
    }
    if "paper_protocol.csv" in info["sha256"]:
        required.add("paper_protocol.csv")
    if (
        info["version"] != "ten-1"
        or {int(k): v for k, v in info["methods"].items()} != TEN
    ):
        raise ValueError("Не тот протокол")
    if info["sha256"] != {k: digest(result / k) for k in required}:
        raise ValueError("Контрольные суммы файлов не совпали")
    prior = [r for r in read(result / "decisions.csv") if int(r["item"]) != 14]
    if baseline is not None:
        original = verify_prior(baseline)
        if (
            info["baseline"] != digest(baseline / "run.json")
            or prior != read(baseline / "decisions.csv")
            or any(
                info[k] != original[k]
                for k in ["inputs", "known", "unseen", "counts", "synthetic", "dataset"]
            )
        ):
            raise ValueError("Непарный базовый эксперимент")
    bands = {}
    for row in read(result / "spectra.csv"):
        view = row.pop("stage")
        if not all(np.isfinite(float(row[k])) and float(row[k]) <= 0 for k in MODES):
            raise ValueError("Неверный спектр")
        bands.setdefault(view, []).append(row)
    expected = tables(prior, bands, info["known"])
    if set(expected) | {"spectra.csv", "training.csv", "models.csv"} != required:
        raise ValueError("Неполный комплект")
    for filename, rows in expected.items():
        if read(result / filename) != _as_text(rows):
            raise ValueError("Расхождение при пересчёте " + filename)
    models = read(result / "models.csv")
    if [m["stage"] for m in models] != list(PRIMARY):
        raise ValueError("Неполный набор моделей")
    train = read(result / "training.csv")
    for model in models:
        stage = model["stage"]
        series = [r for r in train if r["stage"] == stage]
        if (
            model["train_attacks"] != "0"
            or int(model["epochs"]) != len(series)
            or [int(r["epoch"]) for r in series] != list(range(1, len(series) + 1))
            or min(series, key=lambda r: float(r["validation"]))["epoch"]
            != model["best_epoch"]
            or float(model["threshold"]) != threshold(bands[stage])
        ):
            raise ValueError("Расхождение в журнале")
    return info
