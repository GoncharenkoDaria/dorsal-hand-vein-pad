"""Manifest-compatible runs with Tomé, per-presentation decisions and paired errors."""

from __future__ import annotations

import csv
import json
import platform
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from . import __version__
from .data import SPLITS, by_presentation, read_manifest, stream_frames
from .features import METHODS, PROFILES, VIEWS, vector
from .metrics import evaluate, roc_points, select_threshold
from .model import Detector, fit, learn_words
from .paired import paired_counts


def save_csv(path, rows):
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _report(samples, scores, model, rule):
    metrics, decisions, roc = {}, [], []
    for split in ("dev", "test"):
        ix = [i for i, s in enumerate(samples) if s.split == split]
        reps, z = by_presentation([samples[i] for i in ix], scores[ix])
        y = [s.label for s in reps]
        if split == "dev":
            model.threshold = select_threshold(y, z, rule)
        t = model.threshold
        m = evaluate(y, z, t, [s.attack_type for s in reps])
        m["acer"] = m["hter"]  # Pooled error rate
        metrics[split] = m
        for s, value in zip(reps, z):
            decisions.append(
                dict(
                    split=split,
                    subject=s.subject,
                    presentation=s.presentation,
                    bona_fide=s.label,
                    attack_type=s.attack_type,
                    score=float(value),
                    threshold=t,
                    accepted=int(value >= t),
                )
            )
        for threshold, a, b in zip(*roc_points(y, z)):
            roc.append(
                dict(
                    split=split,
                    threshold=float(threshold),
                    apcer=float(a),
                    bpcer=float(b),
                    true_bona_fide_rate=float(1 - b),
                )
            )
    return metrics, decisions, roc


def _counts(samples):
    counts = {}
    for split in SPLITS:
        items = [s for s in samples if s.split == split]
        counts[split] = dict(
            frames=len(items),
            presentations=len({s.presentation for s in items}),
            subjects=sorted({s.subject for s in items}),
            attacks=sorted({s.attack_type for s in items if s.label == 0}),
        )
    return counts


def operating_points(y, z):
    """Descriptive curve only. These points are never used as decision thresholds."""
    _, a, b = roc_points(y, z)
    return dict(
        bpcer0=float(b[a == 0].min()),
        bpcer1000=float(b[a <= 0.001].min()),
        apcer_resolution=1.0 / np.count_nonzero(np.asarray(y) == 0),
    )


def _extract(rows, view, methods, words, hashes, seen, out, progress):
    vectors = {k: [] for k in methods}
    timings = []
    for i, (s, _, a, digest) in enumerate(stream_frames(rows, (view,), seen)):
        hashes.update(digest.encode())
        record = dict(sample_id=s.sample_id, height=a.shape[0], width=a.shape[1])
        for method in methods:
            start = perf_counter()
            vectors[method].append(vector(a, method, words))
            record[method] = 1000 * (perf_counter() - start)
        timings.append(record)
        if progress and ((i + 1) % 50 == 0 or i + 1 == len(rows)):
            print(f"{view}: {i + 1}/{len(rows)}", flush=True)
    save_csv(out / f"diagnostics_{view}_ms.csv", timings)
    stats = {}
    for method in methods:
        v = [r[method] for r in timings]
        stats[method] = dict(ms_median=float(np.median(v)), ms_p95=float(np.percentile(v, 95)))
    return {k: np.vstack(x) for k, x in vectors.items()}, stats


@threadpool_limits.wrap(limits=1)
def run(
    manifest,
    out,
    *,
    methods=METHODS,
    views=VIEWS,
    profile="auto",
    seed=2805,
    rule="eer",
    dataset="user",
    progress=False,
):
    """The presence of metrics.json marks a completed run."""
    manifest, out = Path(manifest), Path(out)
    methods, views = tuple(methods), tuple(views)
    if (
        not methods
        or not views
        or not set(methods) <= set(METHODS)
        or not set(views) <= set(VIEWS)
        or len(set(views)) != len(views)
        or len(set(methods)) != len(methods)
        or profile not in ("auto", *PROFILES)
        or rule not in {"eer", "min_hter"}
        or not 0 <= seed < 2**32
    ):
        raise ValueError("Invalid run settings")
    rows = read_manifest(manifest)
    out.mkdir(parents=True, exist_ok=False)
    (out / "models").mkdir()
    train = np.array([i for i, s in enumerate(rows) if s.split == "train"])
    subjects = [rows[i].subject for i in train]
    y = np.array([rows[i].label for i in train])
    counts = _counts(rows)
    unseen = sorted(
        set(counts["test"]["attacks"])
        - set(counts["dev"]["attacks"])
        - set(counts["train"]["attacks"])
    )
    results, timings = {}, {}
    info = dict(
        dataset=dataset,
        rule=rule,
        seed=seed,
        profile=profile,
        counts=counts,
        methods=list(methods),
        views=list(views),
        opencv=cv2.__version__,
        train_selection="grouped by subject",
        positive="bona_fide",
        units="fractions",
        unseen=unseen,
        aggregation="mean frame score per presentation",
        manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
        python=platform.python_version(),
        vein_pad_version=__version__,
        versions={k: version(k) for k in ("numpy", "scipy", "scikit-learn", "pillow")},
        results=results,
        timings=timings,
    )
    hashes, seen = sha256(), {}
    pairs, summary, attacks, decisions_for = [], [], [], {}

    for view in views:
        vocab, word_seconds = None, 0.0
        if "sift" in methods:
            t0 = perf_counter()
            vocab = learn_words([rows[i] for i in train], view, seed)
            word_seconds = perf_counter() - t0
        bank, timings[view] = _extract(
            rows, view, methods, None if vocab is None else vocab[0], hashes, seen, out, progress
        )
        for method in methods:
            key = method + "_" + view
            x = bank.pop(method)
            t0 = perf_counter()
            model, audit = fit(
                x[train],
                y,
                method=method,
                view=view,
                subjects=subjects,
                profile=profile,
                vocab=vocab,
            )
            train_seconds = perf_counter() - t0 + (word_seconds if method == "sift" else 0)
            scores = model.scores(x)
            report, decisions, roc = _report(rows, scores, model, rule)
            file = out / "models" / (key + ".npz")
            model.save(file)
            loaded = Detector.load(file)
            np.testing.assert_allclose(loaded.scores(x), scores, rtol=1e-10, atol=1e-10)
            selected = [d for d in decisions if d["split"] == "test"]
            report["test_curve_only"] = operating_points(
                [d["bona_fide"] for d in selected], [d["score"] for d in selected]
            )
            audit["train_subjects"] = counts["train"]["subjects"]
            dims = audit.get("selected_dimensions", x.shape[1])
            report.update(train_seconds=train_seconds, audit=audit, features=dims)
            results[key] = report
            save_csv(out / f"{key}_presentations.csv", decisions)
            save_csv(out / f"{key}_roc.csv", roc)
            save_csv(
                out / f"{key}_frames.csv",
                [
                    dict(
                        sample_id=s.sample_id,
                        subject=s.subject,
                        presentation=s.presentation,
                        split=s.split,
                        bona_fide=s.label,
                        attack_type=s.attack_type,
                        score=float(score),
                    )
                    for s, score in zip(rows, scores)
                ],
            )
            decisions_for[key] = {
                d["presentation"]: (d["subject"], d["bona_fide"], d["accepted"])
                for d in decisions
                if d["split"] == "test"
            }
            summary.append(
                dict(
                    dataset=dataset,
                    experiment=key,
                    **{
                        k: report["test"][k]
                        for k in (
                            "n_attack",
                            "n_bona_fide",
                            "threshold",
                            "apcer_pooled",
                            "apcer_worst",
                            "bpcer",
                            "hter",
                            "eer",
                            "d_prime",
                            "acer",
                        )
                    },
                    features=dims,
                    **report["test_curve_only"],
                    extract_ms_median=timings[view][method]["ms_median"],
                )
            )
            for split in ("dev", "test"):
                for kind, values in report[split]["apcer_by_type"].items():
                    attacks.append(
                        dict(
                            experiment=key,
                            split=split,
                            attack_type=kind,
                            unseen_in_train_and_dev=kind in unseen,
                            **values,
                        )
                    )
    for method in methods:
        if len(views) == 2:
            pairs.extend(
                paired_counts(
                    method, decisions_for[method + "_full"], decisions_for[method + "_cropped"]
                )
            )
    if pairs:
        save_csv(out / "paired_test.csv", pairs)
    info["frames_sha256"] = hashes.hexdigest()
    save_csv(out / "summary.csv", summary)
    save_csv(out / "by_attack.csv", attacks)
    (out / "metrics.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    return info


def predict(model_file, images):
    """Frames of one presentation, already in the saved model's view."""
    model = Detector.load(model_file)
    vectors = [model.extract(image) for image in images]
    if not vectors:
        raise ValueError("Нужен хотя бы один кадр")
    score = float(model.scores(np.vstack(vectors)).mean())
    return dict(
        view=model.view,
        method=model.method,
        frames=len(vectors),
        score=score,
        threshold=model.threshold,
        decision="bona_fide" if score >= model.threshold else "attack",
    )
