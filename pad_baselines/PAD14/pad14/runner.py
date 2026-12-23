"""One view at a time. Numeric checkpoints, no Python object deserialization."""

import json
from time import perf_counter
import numpy as np
from . import ADDED, PRIMARY
from .dataset import split, calibration
from study.runner import digest, dump, read
from vein_pad.experiment import save_csv


def save(path, meta, net, head):
    data = {"h_" + n: a for n, a in head.items()}
    if net is not None:
        data.update({"n_" + n: p.detach().numpy() for n, p in net.state_dict().items()})
    if any(
        v.dtype.kind not in "iuf" or not np.isfinite(v).all() for v in data.values()
    ):
        raise ValueError("Недопустимый параметр")
    with path.open("xb") as f:
        np.savez(f, header=json.dumps(meta, allow_nan=False), **data)


def load(path):
    with np.load(path, allow_pickle=False) as data:
        if len(set(data.files)) != len(data.files) or "header" not in data:
            raise ValueError("Неверный архив")
        meta = json.loads(data["header"].item())
        i = meta["item"]
        if (
            meta["format"] != "pad14.1"
            or i not in ADDED
            or meta["view"] not in PRIMARY
            or not np.isfinite(meta["threshold"])
        ):
            raise ValueError("Неверный заголовок")
        weights = {}
        head = {}
        for name in data.files:
            if name == "header":
                continue
            val = data[name]
            if (
                not name.startswith(("h_", "n_"))
                or val.dtype.kind not in "iuf"
                or not np.isfinite(val).all()
            ):
                raise ValueError("Параметры повреждены")
            (weights if name.startswith("n_") else head)[name[2:]] = val
    fields = set() if i == 7 else {"coef", "bias", "offset", "scale"}
    if i == 8:
        fields |= {"mean", "components"}
    if set(head) != fields:
        raise ValueError("Неверный классификатор")
    if fields:
        k = {8: meta["components"], 10: 3, 11: meta["features"]}[i]
        dims = {
            "coef": (k,),
            "bias": (1,),
            "scale": (k,),
            "offset": (k,),
            "components": (k, 1024),
            "mean": (1024,),
        }
        if (
            any(a.shape != dims[n] for n, a in head.items())
            or (head["scale"] <= 0).any()
        ):
            raise ValueError("Недопустимая форма параметров")
    if i == 10:
        if weights:
            raise ValueError("Для слияния не нужна сеть")
        return meta, None, head
    from .training import unpack

    return meta, unpack(i, weights), head


def score(rows, view, item, model, head, batch, gallery):
    if item == 10:
        from .fusion import similarities
        from .classifiers import linear

        return linear(similarities(rows, view, gallery), head)
    from .training import classify, images

    return np.concatenate(
        [
            classify(model, item, images(rows[j : j + batch], view, item), head, batch)
            for j in range(0, len(rows), batch)
        ]
    )


def fit_one(folder, ctx, item, view, epochs=6, seed=2805, batch=8):
    if item not in ADDED or view not in PRIMARY:
        raise ValueError("Проверьте метод и вид")
    settings, ten, previous, parts = ctx
    out = folder / str(item) / view
    if out.exists():
        raise FileExistsError(out)
    tr, dev, test = [split(parts[view], part) for part in ("train", "dev", "test")]
    start = perf_counter()
    gallery = None
    options = []
    if item == 10:
        from .fusion import gallery_for, fit_pairs

        gallery = gallery_for(folder, settings, parts)
        model = None
        head, alternatives, match_rows = fit_pairs(tr, dev, test, view, gallery)
        history = []
    else:
        from .training import train

        model, head, history, options = train(item, tr, dev, view, epochs, seed, batch)
    elapsed = perf_counter() - start
    d = score(dev, view, item, model, head, batch, gallery)
    threshold = calibration(dev, d)
    params = 0 if model is None else sum(p.numel() for p in model.parameters())
    info = dict(
        format="pad14.1",
        item=item,
        view=view,
        seed=seed,
        epochs=len(history),
        batch=batch,
        features={7: 64, 8: 1024, 10: 3, 11: 1536}[item],
        components=len(head.get("components", [])),
        best_epoch=history[-1]["best_epoch"] if history else 0,
        parameters=params,
        threshold=threshold,
    )
    out.mkdir(exist_ok=False, parents=True)
    save(out / "model.npz", info, model, head)
    del model
    meta, net, clf = load(out / "model.npz")
    if meta != info:
        raise ValueError("Изменился заголовок")
    d2 = score(dev, view, item, net, clf, batch, gallery)
    np.testing.assert_array_equal(d, d2)
    if history:
        save_csv(out / "training.csv", history)
    if options:
        save_csv(out / "pca.csv", options)
    if item == 10:
        save_csv(out / "fusion.csv", alternatives)
        save_csv(out / "matches.csv", match_rows)
    ticks = perf_counter()
    t = score(test, view, item, net, clf, batch, gallery)
    latency = (perf_counter() - ticks) * 1000 / len(test)
    records = []

    def add(stage, rows, values):
        if len(rows) != len(values) or not np.isfinite(values).all():
            raise ValueError("Неверное число оценок")
        for r, v in zip(rows, values):
            records.append(
                dict(
                    item=item,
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

    add(view, dev, d)
    add(view, test, t)
    if view == "raw":
        for part in ("dev", "test"):
            z = split(parts["norm"], part)
            add("frozen", z, score(z, "norm", item, net, clf, batch, gallery))
    save_csv(out / "frames.csv", records)
    ledger = dict(
        **info,
        train=[s.sample_id for s in tr],
        dev=[s.sample_id for s in dev],
        seconds=elapsed,
        ms_per_frame=latency,
        series=digest(folder / "series.json"),
        gallery=gallery.signature if gallery else None,
        files={p.name: digest(p) for p in out.iterdir()},
    )
    dump(out / "audit.json", ledger)
    print(
        "Сохранено и проверено",
        item,
        view,
        "параметров",
        params,
        "компонент PCA",
        info["components"],
        flush=True,
    )


def replay(folder, ctx, item, view):
    settings, _, _, parts = ctx
    path = folder / str(item) / view
    meta, net, head = load(path / "model.npz")
    if meta["item"] != item or meta["view"] != view:
        raise ValueError("Не та модель")
    expected = read(path / "frames.csv")
    gallery = None
    if item == 10:
        from .fusion import gallery_for

        gallery = gallery_for(folder, settings, parts)
    seen = 0
    for stage in [view, "frozen"] if view == "raw" else [view]:
        actual = "norm" if stage == "frozen" else stage
        for part in ("dev", "test"):
            rows = split(parts[actual], part)
            z = score(rows, actual, item, net, head, meta["batch"], gallery)
            rec = [r for r in expected if r["stage"] == stage and r["split"] == part]
            if [r.sample_id for r in rows] != [v["sample_id"] for v in rec]:
                raise ValueError("Непарные записи")
            np.testing.assert_array_equal(z, [float(v["score"]) for v in rec])
            if (
                part == "dev"
                and stage == view
                and calibration(rows, z) != meta["threshold"]
            ):
                raise ValueError("Неверный порог")
            seen += len(rows)
    if seen != len(expected):
        raise ValueError("Лишние записи")
    return seen
