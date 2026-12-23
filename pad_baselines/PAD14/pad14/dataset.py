"""Pair each new experiment with exactly the same people, frames and labels."""

from pathlib import Path
import json
import numpy as np
from . import PAD10, STUDY
from asaari.experiment import setup, inputs
from asaari.results import verify as check_ten
from study.runner import digest, dump
from vein_pad.data import by_presentation
from vein_pad.metrics import select_threshold


def prepare(path, nine=None, ten=None, refs=None):
    if (nine is None) != (ten is None):
        raise ValueError("Для пользовательского опыта нужны оба предыдущих результата")
    if nine is not None and (
        path.resolve().is_relative_to(nine.resolve())
        or path.resolve().is_relative_to(ten.resolve())
    ):
        raise ValueError("Выберите отдельную рабочую папку")
    prior = ten if ten is not None else PAD10 / "evidence"
    info = check_ten(prior, nine if nine is not None else STUDY / "evidence")
    if not info["synthetic"] and not refs:
        raise ValueError("Для №10 нужен отдельный манифест регистрации")
    setup(path, nine)
    _, old, (raw, _) = inputs(path)
    if old["inputs"] != info["inputs"] or old["synthetic"] != info["synthetic"]:
        raise ValueError("Входы расходятся с десяткой")
    dump(
        path / "series.json",
        dict(
            version=1,
            ten=str(ten.resolve()) if ten else None,
            baseline_sha=digest(prior / "run.json"),
            refs=str(refs.resolve()) if refs else None,
            refs_sha=digest(refs) if refs else None,
            synthetic=info["synthetic"],
            source=digest(path / "source.json"),
        ),
    )
    print("Сверены входы и десять методов. Кадров", len(raw), flush=True)


def context(path):
    meta = json.loads((path / "series.json").read_text("utf8"))
    ten = Path(meta["ten"]) if meta["ten"] else PAD10 / "evidence"
    if meta["baseline_sha"] != digest(ten / "run.json") or meta["source"] != digest(
        path / "source.json"
    ):
        raise ValueError("Изменились условия опыта")
    base, old, (raw, norm) = inputs(path)
    evidence = check_ten(ten, base)
    if (
        any(
            old[k] != evidence[k]
            for k in ("inputs", "known", "unseen", "synthetic", "counts")
        )
        or meta["synthetic"] != old["synthetic"]
    ):
        raise ValueError("Несовместимые серии")
    if meta["refs"] and digest(Path(meta["refs"])) != meta["refs_sha"]:
        raise ValueError("Изменился манифест эталонов")
    return meta, ten, old, {"full": raw, "raw": raw, "norm": norm}


def split(rows, part):
    z = [r for r in rows if r.split == part]
    if part not in ("train", "dev", "test") or {r.label for r in z} != {0, 1}:
        raise ValueError("Для PAD нужны оба класса в каждой части")
    return z


def group(rows, z):
    if not rows or np.shape(z) != (len(rows),) or not np.isfinite(z).all():
        raise ValueError("Некорректные покадровые оценки")
    reps, vals = by_presentation(rows, np.asarray(z, dtype=float))
    return reps, vals


def calibration(rows, z):
    if {r.split for r in rows} != {"dev"}:
        raise ValueError("Порог задаётся только на dev")
    reps, v = group(rows, z)
    return select_threshold([r.label for r in reps], v)


def check_splits(train, dev):
    if (
        {s.split for s in train} != {"train"}
        or {s.split for s in dev} != {"dev"}
        or {s.subject for s in train} & {s.subject for s in dev}
    ):
        raise ValueError("Смешаны обучающие и валидационные данные")
    split(train, "train")
    split(dev, "dev")
