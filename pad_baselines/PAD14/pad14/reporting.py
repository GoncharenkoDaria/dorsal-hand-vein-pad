"""Reproduce decisions and all error counts from numeric frame scores."""

from pathlib import Path
from collections import Counter, defaultdict
import json
import numpy as np
from . import PRIMARY, STAGES, SCORED, ADDED, ALL, PAD10, STUDY
from .dataset import context, split
from study.runner import digest, read, dump
from study.results import PAIRS
from asaari.results import verify as check_ten
from vein_pad.experiment import save_csv
from vein_pad.metrics import evaluate, select_threshold

CORE = (
    "comparison",
    "diagnostics",
    "by_attack",
    "transitions",
    "decisions",
    "new_types",
)
EXTRA = ("frames", "models", "training", "pca", "fusion", "matches")
FIELDS = ("sample_id", "subject", "presentation", "split", "bona_fide", "attack_type")


def key(r):
    return tuple(str(r[k]) for k in FIELDS)


def textrows(rows):
    return [{k: str(v) for k, v in row.items()} for row in rows]


def readpack(folder):
    return {n: read(folder / (n + ".csv")) for n in CORE}


def collect(folder, ctx):
    cfg, _, _, parts = ctx
    extra = {n: [] for n in EXTRA}
    train, dev, test = [split(parts["raw"], s) for s in ("train", "dev", "test")]

    def keys(rows):
        return [
            (
                r.sample_id,
                r.subject,
                r.presentation,
                r.split,
                str(r.label),
                r.attack_type,
            )
            for r in rows
        ]

    signatures = set()
    for i in ADDED:
        for v in PRIMARY:
            root = folder / str(i) / v
            log = json.loads((root / "audit.json").read_text("utf8"))
            files = {"model.npz", "frames.csv"} | (
                {"fusion.csv", "matches.csv"} if i == 10 else {"training.csv"}
            )
            if i == 8:
                files.add("pca.csv")
            if (
                log["item"] != i
                or log["view"] != v
                or log["series"] != digest(folder / "series.json")
                or log["files"] != {f: digest(root / f) for f in files}
            ):
                raise ValueError(f"Файлы изменились в №{i} {v}")
            if log["train"] != [s.sample_id for s in train] or log["dev"] != [
                s.sample_id for s in dev
            ]:
                raise ValueError("Смешаны выборки")
            with np.load(root / "model.npz", allow_pickle=False) as data:
                m = json.loads(data["header"].item())
                if any(log.get(k) != a for k, a in m.items()):
                    raise ValueError("Заголовок модели расходится с журналом")
            extra["models"].append(
                dict(
                    item=i,
                    stage=v,
                    epochs=log["epochs"],
                    best_epoch=log["best_epoch"],
                    train_frames=len(train),
                    dev_frames=len(dev),
                    train_people=len({s.subject for s in train}),
                    features=log["features"],
                    pca=log["components"],
                    nn_parameters=log["parameters"],
                    seed=log["seed"],
                    batch=log["batch"],
                    threshold=log["threshold"],
                    test_ms_per_frame=log["ms_per_frame"],
                    resumed=int(log.get("resumed", False)),
                    model_sha256=log["files"]["model.npz"],
                )
            )
            frames = read(root / "frames.csv")
            views = [v, "frozen"] if v == "raw" else [v]
            if [(int(r["item"]), r["stage"], key(r)) for r in frames] != [
                (i, stage, k) for stage in views for k in keys(dev + test)
            ]:
                raise ValueError("Непарные кадры")
            extra["frames"].extend(frames)
            if i == 10:
                signatures.add(log["gallery"])
                matches = read(root / "matches.csv")
                if [key(r) for r in matches] != keys(train + dev + test):
                    raise ValueError("Непарные сравнения")
                extra["matches"].extend(matches)
                extra["fusion"].extend(read(root / "fusion.csv"))
            else:
                extra["training"].extend(
                    dict(item=i, stage=v, **r) for r in read(root / "training.csv")
                )
                if i == 8:
                    extra["pca"].extend(
                        dict(stage=v, **r) for r in read(root / "pca.csv")
                    )
    if len(signatures) != 1 or not next(iter(signatures)):
        raise ValueError("Эталоны отличаются")
    return extra, next(iter(signatures))


def aggregate(rows):
    groups = defaultdict(list)
    ids = set()
    reps = []
    for r in rows:
        k = r["sample_id"]
        if not k or k in ids or not np.isfinite(float(r["score"])):
            raise ValueError("Битый балл либо повторный кадр")
        ids.add(k)
        groups[r["presentation"]].append(r)
    for p, g in groups.items():
        if not p or len({key(r)[1:] for r in g}) != 1:
            raise ValueError("Противоречивое предъявление")
        r = g[0]
        reps.append(
            dict(
                split=r["split"],
                subject=r["subject"],
                presentation=p,
                bona_fide=int(r["bona_fide"]),
                attack_type=r["attack_type"],
                score=float(np.mean([float(r["score"]) for r in g])),
            )
        )
    return reps


def recalc(base, extra, info):
    out = {n: list(base[n]) for n in CORE}
    cases = {
        r["presentation"]: key({"sample_id": "", **r})[1:] for r in base["decisions"]
    }
    expected = {(i, s) for i in ADDED for s in SCORED}
    cells = defaultdict(list)
    for r in extra["frames"]:
        cells[int(r["item"]), r["stage"]].append(r)
    if set(cells) != expected:
        raise ValueError("Неверные комбинации входов")
    serial = [key(r) for r in cells[7, "full"]]
    if any([key(r) for r in cell] != serial for cell in cells.values()):
        raise ValueError("Состав кадров изменился")
    devtest = info["counts"]["dev"]["frames"] + info["counts"]["test"]["frames"]
    if len(serial) != devtest:
        raise ValueError("Не все входы")
    for item, name in ADDED.items():
        errors = {}
        groups = {s: aggregate(cells[item, s]) for s in SCORED}
        groups["recalibrated"] = groups["frozen"]
        for stage in STAGES:
            rows = groups[stage]
            if {
                r["presentation"]: key({"sample_id": "", **r})[1:] for r in rows
            } != cases:
                raise ValueError("Иные люди, попытки или метки")
            dv = [
                r
                for r in groups["raw" if stage == "frozen" else stage]
                if r["split"] == "dev"
            ]
            t = select_threshold([r["bona_fide"] for r in dv], [r["score"] for r in dv])
            test = [r for r in rows if r["split"] == "test"]
            res = evaluate(
                [r["bona_fide"] for r in test],
                [r["score"] for r in test],
                t,
                [r["attack_type"] for r in test],
            )
            (blocked, missed), (reject, ok) = res["confusion"]
            line = dict(
                item=item,
                method=name,
                stage=stage,
                threshold=t,
                attacks=res["n_attack"],
                bona_fide=res["n_bona_fide"],
                blocked=blocked,
                missed=missed,
                rejected=reject,
                accepted_genuine=ok,
                apcer=res["apcer_pooled"],
                worst_apcer=res["apcer_worst"],
                bpcer=res["bpcer"],
                acer=res["hter"],
                eer=res["eer"],
            )
            out["diagnostics"].append(line)
            n = m = 0
            for kind, r in res["apcer_by_type"].items():
                unseen = kind not in info["known"]
                out["by_attack"].append(
                    dict(
                        item=item,
                        method=name,
                        stage=stage,
                        attack_type=kind,
                        unseen=int(unseen),
                        **r,
                    )
                )
                if unseen:
                    n += r["n"]
                    m += r["missed"]
            if stage in PRIMARY:
                out["comparison"].append(line)
                out["new_types"].append(
                    dict(
                        item=item,
                        method=name,
                        stage=stage,
                        missed=m,
                        attacks=n,
                        apcer=m / n if n else "",
                        bpcer=res["bpcer"],
                    )
                )
            errors[stage] = {}
            for r in rows:
                accepted = int(r["score"] >= t)
                out["decisions"].append(
                    dict(
                        item=item,
                        method=name,
                        stage=stage,
                        **r,
                        threshold=t,
                        accepted=accepted,
                    )
                )
                if r["split"] == "test":
                    errors[stage][r["presentation"]] = accepted != r["bona_fide"]
        for a, b in PAIRS:
            for y, label in ((0, "attack"), (1, "bona_fide")):
                c = Counter(
                    (errors[a][p], errors[b][p])
                    for p in errors[a]
                    if int(cases[p][3]) == y
                )
                out["transitions"].append(
                    dict(
                        item=item,
                        method=name,
                        before=a,
                        after=b,
                        label=label,
                        n=c.total(),
                        both_correct=c[False, False],
                        both_wrong=c[True, True],
                        fixed=c[True, False],
                        new_errors=c[False, True],
                        delta_pp=100 * (c[False, True] - c[True, False]) / c.total(),
                    )
                )
    return out


def audit(extra, out, info):
    models = extra["models"]
    if [(int(r["item"]), r["stage"]) for r in models] != [
        (i, v) for i in ADDED for v in PRIMARY
    ]:
        raise ValueError("Неверный список моделей")
    train = extra["training"]
    if len(train) != sum(int(m["epochs"]) for m in models):
        raise ValueError("Число эпох не сходится")
    for m in models:
        i, v = int(m["item"]), m["stage"]
        cell = next(
            r for r in out["comparison"] if int(r["item"]) == i and r["stage"] == v
        )
        if (
            float(m["threshold"]) != float(cell["threshold"])
            or int(m["train_frames"]) != info["counts"]["train"]["frames"]
            or int(m["dev_frames"]) != info["counts"]["dev"]["frames"]
        ):
            raise ValueError("Порог или размер выборки не совпадает")
        seq = [r for r in train if int(r["item"]) == i and r["stage"] == v]
        if i != 10:
            if (
                not seq
                or [int(r["epoch"]) for r in seq]
                != list(range(1, int(m["epochs"]) + 1))
                or int(min(seq, key=lambda r: float(r["dev_loss"]))["epoch"])
                != int(m["best_epoch"])
            ):
                raise ValueError("Ошибка выбора контрольной точки")
            if i == 8:
                tests = [r for r in extra["pca"] if r["stage"] == v]
                if not tests or int(
                    min(
                        tests, key=lambda r: (float(r["dev_eer"]), int(r["components"]))
                    )["components"]
                ) != int(m["pca"]):
                    raise ValueError("Ошибка выбора числа компонент")
        else:
            variants = [r for r in extra["fusion"] if r["stage"] == v]
            wanted = {
                (x, y)
                for x in ["none", "z", "minmax"]
                for y in ["min", "max", "sum", "lsvm", "fisher"]
            }
            if (
                len(variants) != 15
                or {(r["normalization"], r["fusion"]) for r in variants} != wanted
            ):
                raise ValueError("Не все варианты №10")
            prime = [r for r in variants if int(r["primary"])]
            if (
                len(prime) != 1
                or (prime[0]["normalization"], prime[0]["fusion"]) != ("z", "lsvm")
                or any(
                    float(prime[0][k]) != float(cell[k])
                    for k in ("threshold", "missed", "rejected", "acer")
                )
            ):
                raise ValueError("Изменён основной вариант №10")
            pairs = [r for r in extra["matches"] if r["stage"] == v]
            if len(pairs) != sum(p["frames"] for p in info["counts"].values()) or len(
                {r["sample_id"] for r in pairs}
            ) != len(pairs):
                raise ValueError("Недостаточно сравнений")
            if [key(r) for r in pairs if r["split"] != "train"] != [
                key(r)
                for r in extra["frames"]
                if int(r["item"]) == 10 and r["stage"] == v
            ]:
                raise ValueError("Непарные сравнения")
            if any(
                not 0 <= float(r[k]) <= 1
                for r in pairs
                for k in ("lbp", "curvature", "gabor")
            ):
                raise ValueError("Некорректное сходство")


def merge(folder):
    ctx = context(folder)
    _, ten, old, _ = ctx
    extra, signature = collect(folder, ctx)
    out = recalc(readpack(ten), extra, old)
    audit(extra, out, old)
    dest = folder / "results"
    dest.mkdir(exist_ok=False)
    for n, rows in {**out, **extra}.items():
        save_csv(dest / (n + ".csv"), rows)
    info = {
        k: old[k]
        for k in ("inputs", "dataset", "synthetic", "counts", "known", "unseen")
    }
    dump(
        dest / "run.json",
        dict(
            version="pad14.1",
            methods=ALL,
            baseline=digest(ten / "run.json"),
            **info,
            unit="presentation",
            positive="bona_fide",
            gallery=signature,
            references="independent_synthetic" if not ctx[0]["refs"] else "external",
            rule="dev EER; frozen uses raw",
            sha256={k + ".csv": digest(dest / (k + ".csv")) for k in CORE + EXTRA},
        ),
    )
    return verify(
        dest,
        ten,
        Path(
            json.loads((folder / "source.json").read_text("utf8"))["baseline"]
            or STUDY / "evidence"
        ),
    )


def verify(dest, ten=PAD10 / "evidence", nine=STUDY / "evidence"):
    info = json.loads((dest / "run.json").read_text("utf8"))
    parent = check_ten(ten, nine)
    if (
        info["version"] != "pad14.1"
        or info["methods"] != {str(k): v for k, v in ALL.items()}
        or info["baseline"] != digest(ten / "run.json")
        or any(
            info[k] != parent[k]
            for k in ("synthetic", "dataset", "inputs", "known", "unseen", "counts")
        )
    ):
        raise ValueError("Протокол отличается от исходного")
    if info["sha256"] != {
        n + ".csv": digest(dest / (n + ".csv")) for n in CORE + EXTRA
    }:
        raise ValueError("Файлы результатов изменены")
    extra = {n: read(dest / (n + ".csv")) for n in EXTRA}
    out = recalc(readpack(ten), extra, info)
    for n, rows in out.items():
        if read(dest / (n + ".csv")) != textrows(rows):
            raise ValueError("Ошибка пересчёта " + n)
    audit(extra, out, info)
    return info
