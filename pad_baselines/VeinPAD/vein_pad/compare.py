"""Check paired inputs and recompute fixed-threshold results for all eight methods."""

import csv
import json
from pathlib import Path

import numpy as np

from .experiment import save_csv
from .metrics import evaluate, select_threshold


def _read(folder, key, rule):
    with (folder / f"{key}_presentations.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    identities = {
        r["presentation"]: (r["split"], r["subject"], r["bona_fide"], r["attack_type"])
        for r in rows
    }
    if not rows or len(identities) != len(rows) or {r["split"] for r in rows} != {"dev", "test"}:
        raise ValueError(f"{key}: repeated or missing presentation")
    if any(not r["presentation"] or not r["subject"] for r in rows):
        raise ValueError("Missing subject or presentation")
    dev = [r for r in rows if r["split"] == "dev"]
    test = [r for r in rows if r["split"] == "test"]
    if {r["subject"] for r in dev} & {r["subject"] for r in test}:
        raise ValueError("Subject overlap between dev and test")
    threshold = select_threshold(
        [int(r["bona_fide"]) for r in dev], [float(r["score"]) for r in dev], rule
    )
    if any(
        float(r["threshold"]) != threshold
        or int(r["accepted"]) != int(float(r["score"]) >= threshold)
        for r in rows
    ):
        raise ValueError(f"{key}: threshold or decisions differ from calibration on dev")
    stats = evaluate(
        [int(r["bona_fide"]) for r in test],
        [float(r["score"]) for r in test],
        threshold,
        [r["attack_type"] for r in test],
    )
    return identities, stats


def compare(tome, qiu, pad, output):
    tome, qiu, pad = Path(tome), Path(qiu), Path(pad)
    a, b, c = [json.loads((p / "metrics.json").read_text("utf-8")) for p in (tome, qiu, pad)]
    for k in (
        "dataset",
        "manifest_sha256",
        "frames_sha256",
        "counts",
        "rule",
        "aggregation",
        "positive",
        "views",
        "units",
    ):
        if not all(k in v for v in (a, b, c)) or a[k] != b[k] or a[k] != c[k]:
            raise ValueError(f"Несовместимые запуски Tomé, Qiu и VeinPAD: {k}")
    splits = [set(b["counts"][sp]["subjects"]) for sp in ("train", "dev", "test")]
    if sum(map(len, splits)) != len(set.union(*splits)):
        raise ValueError("Участник встречается в разных выборках")
    if not b["views"] or not set(b["views"]) <= {"full", "cropped"}:
        raise ValueError("Unexpected view")
    rows, reference = [], None
    for view in b["views"]:
        for item, name in {
            2: "idiap",
            3: "guc",
            4: "blab",
            5: "grip",
            6: "qiu",
            9: "debiasi",
            12: "haralick",
            13: "sift",
        }.items():
            meta, folder = (c, pad) if item > 6 else ((b, qiu) if item == 6 else (a, tome))
            key = name + "_" + view
            ids, stats = _read(folder, key, meta["rule"])
            if reference is None:
                reference = ids
            if ids != reference:
                raise ValueError(f"{key}: несовпадение предъявлений или разметки")
            for sp in ("dev", "test"):
                people = [v[1] for v in ids.values() if v[0] == sp]
                if (
                    len(people) != meta["counts"][sp]["presentations"]
                    or sorted(set(people)) != meta["counts"][sp]["subjects"]
                ):
                    raise ValueError(f"{key}: неполная выборка")
            for field in ("confusion", "threshold", "apcer_pooled", "bpcer", "eer", "hter"):
                if not np.allclose(
                    meta["results"][key]["test"][field], stats[field], atol=1e-12, rtol=0
                ):
                    raise ValueError(f"{key}: несогласованные результаты {field}")
            rows.append(
                dict(
                    dataset=meta["dataset"],
                    item=item,
                    method=name,
                    view=view,
                    attacks=stats["n_attack"],
                    bona_fide=stats["n_bona_fide"],
                    missed=stats["confusion"][0][1],
                    rejected=stats["confusion"][1][0],
                    apcer=stats["apcer_pooled"],
                    bpcer=stats["bpcer"],
                    acer=stats["hter"],
                    eer=stats["eer"],
                    threshold=stats["threshold"],
                )
            )
    save_csv(output, rows)
    return rows
