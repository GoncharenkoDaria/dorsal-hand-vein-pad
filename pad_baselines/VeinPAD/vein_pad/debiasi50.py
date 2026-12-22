"""Separate Debiasi closed-set evaluation. Never used to select project thresholds."""

import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .data import read_manifest, stream_frames
from .experiment import operating_points, save_csv
from .features import VIEWS, nss
from .metrics import evaluate
from .model import fit


def read_labels(samples, metadata):
    """Same subject on different hands/sides is allowed only within the training partition."""
    if metadata is None:
        return [s.subject for s in samples]
    with Path(metadata).open(encoding="utf-8-sig", newline="") as stream:
        r = csv.DictReader(stream)
        if r.fieldnames != ["sample_id", "hand", "perspective"]:
            raise ValueError("Нужны sample_id,hand,perspective")
        refs = {}
        for row in r:
            key = row["sample_id"]
            if (
                not key
                or key in refs
                or None in row
                or row["hand"] not in ("L", "R")
                or row["perspective"] not in ("dorsal", "palmar")
            ):
                raise ValueError("Неверная или повторная метка руки")
            refs[key] = (row["hand"], row["perspective"])
    if refs.keys() != {s.sample_id for s in samples}:
        raise ValueError("Таблица рук и манифест должны описывать одни и те же кадры")
    return [json.dumps([s.subject, *refs[s.sample_id]]) for s in samples]


@threadpool_limits.wrap(limits=1)
def evaluate_half(manifest, out, *, metadata=None, views=VIEWS, dataset="user"):
    """Use a preassigned half of subjects for fitting. Pool dev+test only in this protocol."""
    manifest, out = Path(manifest), Path(out)
    samples = read_manifest(manifest)
    if not views or not set(views) <= set(VIEWS) or len(views) != len(set(views)):
        raise ValueError("Некорректный выбор вида изображения")
    people = [
        {s.subject for s in samples if (s.split == "train") == flag} for flag in (True, False)
    ]
    if people[0] & people[1] or len(people[0]) != len(people[1]):
        raise ValueError("Протокол 50/50 требует равного числа участников в train и dev+test")
    tr = np.array([s.split == "train" for s in samples])
    y = np.array([s.label for s in samples])
    groups = np.array(read_labels(samples, metadata))[tr]
    attacks = [
        {s.attack_type for s in samples if (s.split == "train") == flag and not s.label}
        for flag in (True, False)
    ]
    if not attacks[1].issubset(attacks[0]):
        raise ValueError("Для закрытого протокола все типы атак должны присутствовать в train")
    out.mkdir(exist_ok=False, parents=True)
    data = dict(
        dataset=dataset,
        units="frames",
        training_people=len(people[0]),
        evaluation_people=len(people[1]),
        split="preassigned train vs dev+test",
        grouping="subject/hand/perspective" if metadata else "subject (one view and hand)",
        manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
        labels_sha256=sha256(Path(metadata).read_bytes()).hexdigest() if metadata else None,
        results={},
    )
    seen = {}
    for view in views:
        x = np.vstack([nss(a) for _, _, a, _ in stream_frames(samples, [view], seen)])
        model, audit = fit(x[tr], y[tr], method="debiasi", view=view, subjects=groups)
        audit["cv"] = "leave-one-label-out"
        scores = model.scores(x[~tr])
        hold = [s for s in samples if s.split != "train"]
        report = evaluate(y[~tr], scores, 0.0, [s.attack_type for s in hold])
        report.update(curve=operating_points(y[~tr], scores), audit=audit)
        data["results"][view] = report
        model.save(out / f"debiasi50_{view}.npz")
        save_csv(
            out / f"heldout_{view}.csv",
            [
                dict(sample_id=s.sample_id, bona_fide=s.label, score=float(z))
                for s, z in zip(hold, scores)
            ],
        )
    (out / "debiasi50.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    return data
