"""One manifest, matched frames, split by person, metrics per presentation."""

from __future__ import annotations

import csv
import json
import platform
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .assets import ASSETS, load_banks
from .data import SPLITS, by_presentation, read_manifest, stream_frames
from .features import METHODS, VIEWS, check_frame, dimension, extract
from .metrics import evaluate, select_threshold
from .model import Detector, fit
from .paired import paired_counts


def _save_csv(path, records):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def _report(samples, scores, rule, threshold=None):
    total = {}
    rows = []
    for sp in ("dev", "test"):
        idx = [i for i, s in enumerate(samples) if s.split == sp]
        reps, values = by_presentation([samples[i] for i in idx], scores[idx])
        labels = [s.label for s in reps]
        if sp == "dev" and threshold is None:
            threshold = select_threshold(labels, values, rule)
        total[sp] = evaluate(labels, values, threshold, [s.attack_type for s in reps])
        for s, z in zip(reps, values):
            rows.append(
                {
                    "split": sp,
                    "subject": s.subject,
                    "presentation": s.presentation,
                    "bona_fide": s.label,
                    "attack_type": s.attack_type,
                    "score": float(z),
                    "threshold": threshold,
                    "accepted": int(z >= threshold),
                }
            )
    return total, rows


def run(
    manifest: Path,
    out: Path,
    cache=Path(".cache"),
    methods=METHODS,
    views=VIEWS,
    rule="eer",
    C=1.0,
    dataset="user",
    progress=False,
):
    """No optimization uses test labels. Refuse an existing output folder."""
    if (
        not methods
        or not views
        or len(set(methods)) != len(methods)
        or len(set(views)) != len(views)
    ):
        raise ValueError("Select distinct methods and views")
    if not set(methods) <= set(METHODS) or not set(views) <= set(VIEWS):
        raise ValueError("Invalid method or view")
    rows = read_manifest(manifest)
    banks = load_banks(cache / "bsif.zip") if "guc" in methods else None
    out.mkdir(parents=True, exist_ok=False)
    (out / "models").mkdir()
    train = np.array([i for i, s in enumerate(rows) if s.split == "train"])
    dev = np.array([i for i, s in enumerate(rows) if s.split == "dev"])
    y = np.asarray([s.label for s in rows])
    summary = []
    results = {}
    counts = {}
    for sp in SPLITS:
        items = [x for x in rows if x.split == sp]
        counts[sp] = {
            "frames": len(items),
            "presentations": len({s.presentation for s in items}),
            "subjects": sorted({s.subject for s in items}),
            "attacks": sorted({s.attack_type for s in items if s.label == 0}),
        }
    info = {
        "dataset": dataset,
        "rule": rule,
        "C": C,
        "counts": counts,
        "methods": list(methods),
        "views": list(views),
        "positive": "bona_fide",
        "units": "fractions",
        "aggregation": "mean frame score per presentation",
        "unseen": sorted(
            set(counts["test"]["attacks"])
            - set(counts["train"]["attacks"])
            - set(counts["dev"]["attacks"])
        ),
        "manifest_sha256": sha256(manifest.read_bytes()).hexdigest(),
        "versions": {
            k: version(k)
            for k in (
                "numpy",
                "scipy",
                "scikit-learn",
                "pillow",
                "opencv-python-headless",
            )
        },
        "python": platform.python_version(),
        "bsif_sha256": ASSETS["bsif"][1] if banks else None,
        "results": results,
    }
    hashes = sha256()
    seen = {}
    for view in views:
        if progress:
            print(f"{view}: extracting {len(rows)} frames", flush=True)
        data = {m: np.empty((len(rows), dimension(m, view))) for m in methods}
        times = {m: [] for m in methods}
        for i, (sample, _, img, digest) in enumerate(stream_frames(rows, [view], seen)):
            hashes.update(digest.encode())
            for m in methods:
                t = perf_counter()
                data[m][i] = extract(img, m, view, banks)
                times[m].append(1000 * (perf_counter() - t))
            if progress and (i + 1) % 100 == 0:
                print(f"{view}: {i + 1}/{len(rows)}", flush=True)
        fusion = []
        stats = {}
        for m in methods:
            x = data.pop(m)
            with threadpool_limits(limits=1):
                t = perf_counter()
                model = fit(m, view, x[train], y[train], C)
                seconds = perf_counter() - t
                ds = model.scores(x[dev])
                reps, values = by_presentation([rows[i] for i in dev], ds)
                model.calibrate([s.label for s in reps], values, rule)
                key = m + "_" + view
                file = out / "models" / (key + ".npz")
                model.save(file)
                scores = model.scores(x)
                reloaded = Detector.load(file)
                np.testing.assert_allclose(
                    reloaded.scores(x), scores, atol=1e-10, rtol=1e-10
                )
            report, decisions = _report(rows, scores, rule, model.threshold)
            report.update(
                train_seconds=seconds,
                extract_ms_median=float(np.median(times[m])),
                extract_ms_p95=float(np.percentile(times[m], 95)),
                features=x.shape[1],
            )
            results[key] = report
            _save_csv(out / (key + "_presentations.csv"), decisions)
            _save_csv(
                out / (key + "_frames.csv"),
                [
                    {
                        "sample_id": s.sample_id,
                        "subject": s.subject,
                        "presentation": s.presentation,
                        "split": s.split,
                        "bona_fide": s.label,
                        "attack_type": s.attack_type,
                        "score": float(score),
                    }
                    for s, score in zip(rows, scores)
                ],
            )
            mean, sd = float(scores[train].mean()), float(scores[train].std())
            if sd > 1e-12:
                stats[m] = {"mean": mean, "std": sd}
                fusion.append((scores - mean) / sd)
        if len(fusion) >= 2:
            key = "fusion_" + view
            combined = np.mean(fusion, axis=0)
            report, decisions = _report(rows, combined, rule)
            report["train_scale"] = stats
            results[key] = report
            _save_csv(out / (key + "_presentations.csv"), decisions)
            config = {
                "view": view,
                "scale": stats,
                "threshold": report["dev"]["threshold"],
            }
            (out / "models" / (key + ".json")).write_text(
                json.dumps(config, indent=2), encoding="utf-8"
            )

    def decisions_for(key):
        with (out / (key + "_presentations.csv")).open(
            encoding="utf-8", newline=""
        ) as stream:
            return {
                r["presentation"]: (
                    r["subject"],
                    int(r["bona_fide"]),
                    int(r["accepted"]),
                )
                for r in csv.DictReader(stream)
                if r["split"] == "test"
            }

    comparisons = []
    for method in (*methods, "fusion"):
        f, c = method + "_full", method + "_cropped"
        if f in results and c in results:
            if method == "fusion" and set(results[f]["train_scale"]) != set(
                results[c]["train_scale"]
            ):
                continue
            comparisons.extend(
                paired_counts(method, decisions_for(f), decisions_for(c))
            )
    if comparisons:
        _save_csv(out / "paired_test.csv", comparisons)
    info["frames_sha256"] = hashes.hexdigest()
    for key, entry in results.items():
        test = entry["test"]
        summary.append(
            dict(
                dataset=dataset,
                experiment=key,
                **{
                    k: test[k]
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
                    )
                },
                extract_ms_median=entry.get("extract_ms_median", ""),
            )
        )
    attacks = []
    for key, entry in results.items():
        for split in ("dev", "test"):
            for kind, values in entry[split]["apcer_by_type"].items():
                attacks.append(
                    {
                        "experiment": key,
                        "split": split,
                        "attack_type": kind,
                        "unseen_in_train_and_dev": kind in info["unseen"],
                        **values,
                    }
                )
    _save_csv(out / "by_attack.csv", attacks)
    _save_csv(out / "summary.csv", summary)
    (out / "metrics.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return info


def predict(model_file, images, cache=Path(".cache")):
    """Score one presentation (one or more frames), using matching input view."""
    if not images:
        raise ValueError("Provide at least one frame")
    for image in images:
        check_frame(image)
        if int(image.max()) == int(image.min()):
            raise ValueError("Однотонный кадр не позволяет оценить предъявление")
    if model_file.suffix == ".json":
        meta = json.loads(model_file.read_text(encoding="utf-8"))
        view = meta["view"]
        scale = meta["scale"]
        if view not in VIEWS or not scale or not set(scale) <= set(METHODS):
            raise ValueError("Unknown fusion configuration")
        threshold = float(meta["threshold"])
        paths = {m: model_file.parent / f"{m}_{view}.npz" for m in scale}
    else:
        single = Detector.load(model_file)
        threshold = single.threshold
        view = single.view
        paths = {single.method: model_file}
        scale = {single.method: {"mean": 0.0, "std": 1.0}}
    banks = load_banks(cache / "bsif.zip") if "guc" in paths else None
    outputs = []
    for m, path in paths.items():
        det = Detector.load(path)
        if det.method != m or det.view != view or scale[m]["std"] <= 0:
            raise ValueError("Incompatible model")
        values = det.scores(np.vstack([extract(a, m, view, banks) for a in images]))
        outputs.append((values - scale[m]["mean"]) / scale[m]["std"])
    score = float(np.mean(outputs))
    if not np.isfinite(score) or not np.isfinite(threshold):
        raise ValueError("Invalid prediction")
    return {
        "view": view,
        "frames": len(images),
        "score": score,
        "threshold": threshold,
        "decision": "bona_fide" if score >= threshold else "attack",
    }
