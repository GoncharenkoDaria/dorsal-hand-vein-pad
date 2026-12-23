"""Attach #14 only to an authenticated, paired PADStudy run."""

from dataclasses import asdict
import json
from pathlib import Path
from statistics import median
import numpy as np
from . import PRIMARY, STUDY
from study.runner import digest, dump, inputs_hash, key
from study.inputs import prepare
from study.results import verify as verify_prior
from vein_pad.data import read_manifest, by_presentation
from vein_pad.demo import make_demo
from vein_pad.metrics import select_threshold
from vein_pad.experiment import save_csv


def paired(folder, original):
    prior = verify_prior(original)
    if (
        prior["views"] != list(PRIMARY)
        or prior["unit"] != "presentation"
        or prior["positive"] != "bona_fide"
    ):
        raise ValueError("Нужен общий протокол PADStudy")
    parts = []
    for group, mode, kinds in [
        ("original", "raw", ("full", "cropped")),
        ("stretched", "norm", ("cropped",)),
    ]:
        path = folder / "inputs" / (mode + ".csv")
        rows = read_manifest(path)
        got = dict(manifest=digest(path), decoded=inputs_hash(rows, kinds))
        if got != prior["inputs"][group]:
            raise ValueError(f"{mode}: входы не совпали с PADStudy")
        parts.append(rows)
    if [key(s) for s in parts[0]] != [key(s) for s in parts[1]]:
        raise ValueError("Непарные манифесты")
    for sp, counts in prior["counts"].items():
        sample = [s for s in parts[0] if s.split == sp]
        if counts != dict(
            people=len({s.subject for s in sample}),
            frames=len(sample),
            bona_fide=len({s.presentation for s in sample if s.label}),
            attacks=len({s.presentation for s in sample if not s.label}),
        ):
            raise ValueError("Число предъявлений не совпадает с PADStudy")
    return prior, parts


def setup(folder, baseline=None):
    if folder.exists():
        raise FileExistsError("Для новой серии выберите свободное имя каталога")
    folder.mkdir(parents=True, exist_ok=False)
    if baseline is None:
        baseline = STUDY / "evidence"
        manifest = make_demo(folder / "textures")
        if digest(manifest) != verify_prior(baseline)["manifest_sha256"]:
            raise ValueError("Изменились условия генерации искусственных данных")
        prepare(manifest, folder / "inputs")
    else:
        verify_prior(baseline)
        if folder.is_relative_to(baseline.resolve()):
            raise ValueError("Выберите отдельную папку рядом с прошлым запуском")
    src = folder if baseline == STUDY / "evidence" else baseline
    old, _ = paired(src, baseline)
    dump(
        folder / "source.json",
        dict(
            version=1,
            synthetic=old["synthetic"],
            run_hash=digest(baseline / "run.json"),
            baseline=None if src == folder else str(baseline.resolve()),
        ),
    )
    print(
        "Сверены 9 методов, состав выборок, манифесты и контрольные суммы пикселей.",
        flush=True,
    )


def inputs(folder):
    task = json.loads((folder / "source.json").read_text("utf8"))
    baseline = Path(task["baseline"]) if task["baseline"] else STUDY / "evidence"
    if digest(baseline / "run.json") != task["run_hash"]:
        raise ValueError("Изменился исходный протокол")
    info, parts = paired(baseline if task["baseline"] else folder, baseline)
    return baseline, info, parts


def development_threshold(rows, table):
    if [s.sample_id for s in rows] != [x["sample_id"] for x in table] or {
        s.split for s in rows
    } != {"dev"}:
        raise ValueError("Разрешена только калибровка по dev")
    reps, v = by_presentation(rows, [r["joint"] for r in table])
    return select_threshold([s.label for s in reps], v)


def fit_one(folder, view, config):
    from .engine import train_inputs, fit, measure, load_model, save_model
    import torch

    if view not in PRIMARY:
        raise ValueError("Неизвестный режим")
    base, info, (raw, norm) = inputs(folder)
    out = folder / view
    out.mkdir(exist_ok=False)
    rows = norm if view == "norm" else raw
    kind = "full" if view == "full" else "cropped"
    train, dev, seen, validation_ids = train_inputs(rows, kind, config)
    print(
        f"{view}: обучение на {len(seen)} подлинных кадрах, модель {config.epochs} эпох макс.",
        flush=True,
    )
    net, history = fit(train, dev, config)
    save_csv(out / "training.csv", history)
    splits = {p: [s for s in rows if s.split == p] for p in ("dev", "test")}
    d = measure(net, splits["dev"], kind, config.batch)
    threshold = development_threshold(splits["dev"], d)
    meta = dict(
        format="asaari-1",
        view=view,
        mode="joint",
        threshold=threshold,
        best_epoch=history[-1]["best_epoch"],
        settings=asdict(config),
    )
    save_model(out / "model.npz", net, meta)
    model, reloaded = load_model(out / "model.npz")
    if meta != reloaded:
        raise ValueError("Параметры модели изменились")
    repeated = measure(model, splits["dev"], kind, config.batch)
    np.testing.assert_array_equal(
        [r["joint"] for r in d], [r["joint"] for r in repeated]
    )
    tables = {"main": d + measure(model, splits["test"], kind, config.batch)}
    if view == "raw":
        tables["frozen"] = sum(
            [
                measure(
                    model, [s for s in norm if s.split == p], "cropped", config.batch
                )
                for p in ("dev", "test")
            ],
            [],
        )
    for run, table in tables.items():
        save_csv(out / (run + ".csv"), table)
    out_files = {p.name: digest(p) for p in out.iterdir() if p.is_file()}
    dump(
        out / "audit.json",
        dict(
            **meta,
            train_ids=seen,
            validation_ids=validation_ids,
            source_hash=digest(folder / "source.json"),
            sha256=out_files,
            train_attacks=0,
            train_people=len(
                {s.subject for s in rows if s.split == "train" and s.label}
            ),
            parameters=sum(p.numel() for p in model.parameters()),
            torch=str(torch.__version__),
            threads=torch.get_num_threads(),
            ms_per_frame_median=median(t["batch_ms_per_frame"] for t in tables["main"]),
        ),
    )
    print("Сохранено и проверено", view, flush=True)
