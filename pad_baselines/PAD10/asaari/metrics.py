"""Independent recount using one threshold per representation for every attack."""

from collections import Counter
import numpy as np
from . import PRIMARY, STAGES, TEN
from study.results import PAIRS, summarize as summarize_base
from vein_pad.data import by_presentation
from vein_pad.metrics import evaluate, select_threshold

MODES = ("joint", "plain", "paper", "display")


def aggregate(samples, table):
    keys = [s.sample_id for s in samples]
    if (
        not keys
        or len(set(keys)) != len(keys)
        or keys != [r["sample_id"] for r in table]
    ):
        raise ValueError("Разные кадры или порядок")
    values = {}
    for col in MODES:
        numbers = [float(r[col]) for r in table]
        if not np.isfinite(numbers).all() or max(numbers) > 0:
            raise ValueError("Балл равен минус ошибке восстановления")
        reps, v = by_presentation(samples, numbers)
        values[col] = v
    return [
        dict(
            split=s.split,
            subject=s.subject,
            presentation=s.presentation,
            bona_fide=s.label,
            attack_type=s.attack_type,
            **{k: float(values[k][i]) for k in MODES},
        )
        for i, s in enumerate(reps)
    ]


def threshold(rows, mode="joint", policy="eer"):
    dev = [r for r in rows if r["split"] == "dev"]
    x = [float(r[mode]) for r in dev]
    y = [int(r["bona_fide"]) for r in dev]
    if policy == "genuine":
        genuine = [v for v, label in zip(x, y) if label]
        if not genuine or not np.isfinite(genuine).all():
            raise ValueError("Пустая валидация")
        return float(np.quantile(genuine, 0.05, method="lower"))
    return select_threshold(y, x, policy)


def counts(rows, t, mode="joint"):
    test = [r for r in rows if r["split"] == "test"]
    score = [float(r[mode]) for r in test]
    return evaluate(
        [int(r["bona_fide"]) for r in test], score, t, [r["attack_type"] for r in test]
    )


def compare_bands(stages, known):
    """Fixed filters for all test attempts. Label-aware paper protocol is reported separately."""
    experiments = []
    for stage in PRIMARY:
        z = stages[stage]
        for mode, policy in [
            ("joint", "eer"),
            ("joint", "genuine"),
            ("plain", "eer"),
            ("paper", "eer"),
            ("display", "eer"),
        ]:
            t = threshold(z, mode, policy)
            a = counts(z, t, mode)
            new = [v for k, v in a["apcer_by_type"].items() if k not in known]
            experiments.append(
                dict(
                    stage=stage,
                    mask=mode,
                    calibration=policy,
                    threshold=t,
                    missed=a["confusion"][0][1],
                    attacks=a["n_attack"],
                    rejected=a["confusion"][1][0],
                    bona_fide=a["n_bona_fide"],
                    unseen_missed=sum(r["missed"] for r in new),
                    unseen_n=sum(r["n"] for r in new),
                    acer=a["hter"],
                )
            )
    return experiments


def paper_protocol(bands):
    """Separate, predeclared print and display experiments. Never route individual scores by label."""
    rows = []
    for stage in PRIMARY:
        for label, mode in [("print", "paper"), ("display", "display")]:
            z = [r for r in bands[stage] if r["attack_type"] in ("", label)]
            if not all(
                any(r["split"] == part and r["attack_type"] == label for r in z)
                for part in ("dev", "test")
            ):
                continue
            t = threshold(z, mode, "min_hter")
            a = counts(z, t, mode)
            rows.append(
                dict(
                    stage=stage,
                    protocol=label,
                    threshold=t,
                    attacks=a["n_attack"],
                    genuine=a["n_bona_fide"],
                    apcer=a["apcer_pooled"],
                    bpcer=a["bpcer"],
                    acer=a["hter"],
                )
            )
    return rows


def signature(rows):
    index = {
        r["presentation"]: (
            r["split"],
            r["subject"],
            int(r["bona_fide"]),
            r["attack_type"],
        )
        for r in rows
    }
    if not rows or len(index) != len(rows):
        raise ValueError("Пустое или повторное предъявление")
    return index


def tables(prior, bands, known):
    metrics, attacks, changes = summarize_base(prior, known)
    reference = signature(
        [r for r in prior if r["stage"] == "full" and int(r["item"]) == 1]
    )
    if set(bands) != {"full", "raw", "norm", "frozen"} or any(
        signature(part) != reference for part in bands.values()
    ):
        raise ValueError("Не совпадают предъявления, субъекты или разметка")
    decisions = list(prior)
    errors = {}
    for stage in STAGES:
        rows = bands["frozen" if stage == "recalibrated" else stage]
        t = threshold(bands["raw"] if stage == "frozen" else rows)
        a = counts(rows, t)
        c = a["confusion"]
        metrics.append(
            dict(
                item=14,
                method="asaari",
                stage=stage,
                threshold=t,
                attacks=a["n_attack"],
                bona_fide=a["n_bona_fide"],
                blocked=c[0][0],
                missed=c[0][1],
                rejected=c[1][0],
                accepted_genuine=c[1][1],
                apcer=a["apcer_pooled"],
                worst_apcer=a["apcer_worst"],
                bpcer=a["bpcer"],
                acer=a["hter"],
                eer=a["eer"],
            )
        )
        for kind, g in a["apcer_by_type"].items():
            attacks.append(
                dict(
                    item=14,
                    method="asaari",
                    stage=stage,
                    attack_type=kind,
                    unseen=int(kind not in known),
                    **g,
                )
            )
        errors[stage] = {}
        for r in rows:
            z = float(r["joint"])
            accepted = int(z >= t)
            meta = {
                k: r[k]
                for k in [
                    "split",
                    "subject",
                    "presentation",
                    "bona_fide",
                    "attack_type",
                ]
            }
            decisions.append(
                dict(
                    item=14,
                    method="asaari",
                    stage=stage,
                    **meta,
                    score=z,
                    threshold=t,
                    accepted=accepted,
                )
            )
            if r["split"] == "test":
                errors[stage][r["presentation"]] = accepted != int(r["bona_fide"])
    for left, right in PAIRS:
        for label, name in [(0, "attack"), (1, "bona_fide")]:
            paired = Counter(
                (errors[left][p], errors[right][p])
                for p in errors[left]
                if reference[p][2] == label
            )
            new, fixed = paired[False, True], paired[True, False]
            changes.append(
                dict(
                    item=14,
                    method="asaari",
                    before=left,
                    after=right,
                    label=name,
                    n=paired.total(),
                    both_correct=paired[False, False],
                    both_wrong=paired[True, True],
                    fixed=fixed,
                    new_errors=new,
                    delta_pp=100 * (new - fixed) / paired.total(),
                )
            )
    main = [m for m in metrics if m["stage"] in PRIMARY]
    if len(main) != 3 * len(TEN):
        raise ValueError("Неполная сводка")
    unseen = []
    for m in main:
        data = [
            r
            for r in attacks
            if r["item"] == m["item"] and r["stage"] == m["stage"] and r["unseen"]
        ]
        n = sum(r["n"] for r in data)
        missed = sum(r["missed"] for r in data)
        unseen.append(
            dict(
                item=m["item"],
                method=m["method"],
                stage=m["stage"],
                missed=missed,
                attacks=n,
                apcer=(missed / n if n else ""),
                bpcer=m["bpcer"],
            )
        )
    result = {
        "comparison.csv": main,
        "diagnostics.csv": metrics,
        "by_attack.csv": attacks,
        "transitions.csv": changes,
        "decisions.csv": decisions,
        "new_types.csv": unseen,
        "masks.csv": compare_bands(bands, known),
    }
    if paper := paper_protocol(bands):
        result["paper_protocol.csv"] = paper
    return result
