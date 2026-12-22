"""Additional five-fold baseline for items 12 and 13, confined to train subjects."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from vein_pad.data import read_manifest, stream_frames
from vein_pad.experiment import save_csv
from vein_pad.features import PROFILES, VIEWS, vector
from vein_pad.metrics import evaluate
from vein_pad.model import fit, learn_words


@threadpool_limits.wrap(limits=1)
def cross_validate(manifest, out, *, views=VIEWS, profile="auto", seed=2805):
    """Frame-level voting; no dev/test input pixels, scores or calibration."""
    rows = [s for s in read_manifest(manifest) if s.split == "train"]
    groups = np.array([s.subject for s in rows])
    y = np.array([s.label for s in rows])
    if len(set(groups)) < 5:
        raise ValueError("Для пяти фолдов нужно минимум пять участников train")
    cv = list(GroupKFold(n_splits=5).split(y, y, groups))
    if any(set(y[i]) != {0, 1} for pair in cv for i in pair):
        raise ValueError("Каждый фолд должен содержать оба класса")
    out.mkdir(exist_ok=False, parents=True)
    records, decisions, seen = [], [], {}
    for view in views:
        # Validate image uniqueness before learning any parameters.
        h = np.vstack(
            [vector(img, "haralick") for _, _, img, _ in stream_frames(rows, [view], seen)]
        )
        for fold, (tr, va) in enumerate(cv, 1):
            if set(groups[tr]) & set(groups[va]):
                raise RuntimeError("Утечка участников")
            vocab = learn_words([rows[i] for i in tr], view, seed)
            bags = np.vstack([vector(next(s.frames((view,)))[1], "sift", vocab[0]) for s in rows])
            for method, mat in (("haralick", h), ("sift", bags)):
                model, audit = fit(
                    mat[tr],
                    y[tr],
                    method=method,
                    view=view,
                    subjects=groups[tr],
                    vocab=vocab,
                    profile=profile,
                )
                score = model.scores(mat[va])
                r = evaluate(y[va], score, 0.0, [rows[i].attack_type for i in va])
                records.append(
                    dict(
                        view=view,
                        method=method,
                        fold=fold,
                        heldout="|".join(sorted(set(groups[va]))),
                        k=audit["k"],
                        profile=audit.get("profile", ""),
                        n=len(va),
                        apcer=r["apcer_pooled"],
                        bpcer=r["bpcer"],
                        acer=r["hter"],
                    )
                )
                for i, z in zip(va, score):
                    decisions.append(
                        dict(
                            view=view,
                            method=method,
                            fold=fold,
                            sample_id=rows[i].sample_id,
                            bona_fide=int(y[i]),
                            score=float(z),
                            accepted=int(z >= 0),
                        )
                    )
    save_csv(out / "cv5_folds.csv", records)
    save_csv(out / "cv5_frames.csv", decisions)
    avg = {}
    for v in views:
        for m in ("haralick", "sift"):
            rr = [r for r in records if r["view"] == v and r["method"] == m]
            avg[m + "_" + v] = {
                k: float(np.mean([r[k] for r in rr])) for k in ("apcer", "bpcer", "acer")
            }
    info = dict(
        scope="train only, one decision per frame, five disjoint groups, equal fold weights",
        subjects=len(set(groups)),
        frames=len(rows),
        seed=seed,
        manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
        mean=avg,
    )
    (out / "cv5.json").write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8")
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--views", nargs="+", choices=VIEWS, default=VIEWS)
    p.add_argument("--profile", choices=["auto", *PROFILES], default="auto")
    args = p.parse_args()
    cv2.setNumThreads(1)
    cross_validate(args.manifest, args.out, views=args.views, profile=args.profile)
    print(args.out / "cv5.json")
