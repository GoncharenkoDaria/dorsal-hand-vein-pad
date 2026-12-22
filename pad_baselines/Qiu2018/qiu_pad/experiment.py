"""Manifest-compatible runs with Tomé, per-presentation decisions and paired errors."""
from __future__ import annotations

import csv
import json
import platform
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from . import __version__
from .data import SPLITS, by_presentation, read_manifest, stream_frames
from .features import Config, VIEWS, SCHEMES, extract_many, widths
from .metrics import evaluate, roc_points, select_threshold
from .model import Detector, fit, PROTOCOLS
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
        m["acer"] = m["hter"]   # Eq. (6) for pooled attacks
        metrics[split] = m
        for s, value in zip(reps, z):
            decisions.append(dict(split=split, subject=s.subject, presentation=s.presentation,
                                  bona_fide=s.label, attack_type=s.attack_type,
                                  score=float(value), threshold=t, accepted=int(value >= t)))
        for threshold, a, b in zip(*roc_points(y, z)):
            roc.append(dict(split=split, threshold=float(threshold), apcer=float(a),
                            bpcer=float(b), true_bona_fide_rate=float(1-b)))
    return metrics, decisions, roc


def _counts(samples):
    counts = {}
    for split in SPLITS:
        items = [s for s in samples if s.split == split]
        counts[split] = dict(frames=len(items),
                             presentations=len({s.presentation for s in items}),
                             subjects=sorted({s.subject for s in items}),
                             attacks=sorted({s.attack_type for s in items if s.label == 0}))
    return counts


def _extract(rows, view, schemes, cfg, hashes, seen, out, progress):
    vectors = {k: np.empty((len(rows), sum(widths(k, cfg)))) for k in schemes}
    timings = []
    for i, (s, _, a, digest) in enumerate(stream_frames(rows, (view,), seen)):
        hashes.update(digest.encode())
        start = perf_counter()
        values, check = extract_many(a, schemes, cfg)
        ms = 1000*(perf_counter()-start)
        if check and not check["converged"]:
            raise ValueError(f"{s.sample_id}/{view}: TV не сошёлся, увеличьте --max-iter")
        for key in schemes:
            vectors[key][i] = values[key]
        timings.append(dict(sample_id=s.sample_id, height=a.shape[0], width=a.shape[1],
                            extract_ms=ms, **(check or {})))
        if progress and ((i+1) % 50 == 0 or i+1 == len(rows)):
            print(f"{view}: {i+1}/{len(rows)}", flush=True)
    save_csv(out / f"diagnostics_{view}.csv", timings)
    times = [r["extract_ms"] for r in timings]
    return vectors, dict(schemes_timed_together=list(schemes),
                         ms_median=float(np.median(times)), ms_p95=float(np.percentile(times, 95)),
                         max_relative_gap=max((r.get("relative_gap", 0) for r in timings)))


def run(manifest, out, *, schemes=("qiu",), views=VIEWS, cfg=Config(), protocol="paper80",
        C=1.0, seed=2805, rule="eer", dataset="user", progress=False):
    """Call on an unused directory. metrics.json is written last to mark a complete run."""
    manifest, out = Path(manifest), Path(out)
    schemes, views = tuple(schemes), tuple(views)
    if (not schemes or not views or not set(schemes) <= SCHEMES.keys()
            or not set(views) <= set(VIEWS) or len(set(views)) != len(views)
            or len(set(schemes)) != len(schemes) or protocol not in PROTOCOLS
            or not 0 < C < np.inf or rule not in {"eer", "min_hter"}):
        raise ValueError("Invalid run settings")
    rows = read_manifest(manifest)
    out.mkdir(parents=True, exist_ok=False)
    (out / "models").mkdir()
    train = np.array([i for i, s in enumerate(rows) if s.split == "train"])
    subjects = [rows[i].subject for i in train]
    y = np.array([rows[i].label for i in train])
    counts = _counts(rows)
    unseen = sorted(set(counts["test"]["attacks"])-set(counts["dev"]["attacks"])
                    -set(counts["train"]["attacks"]))
    results, timings = {}, {}
    info = dict(dataset=dataset, rule=rule, C=C, seed=seed, protocol=protocol,
                settings=asdict(cfg), counts=counts, methods=list(schemes), views=list(views),
                positive="bona_fide", units="fractions", unseen=unseen,
                aggregation="mean frame score per presentation",
                manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
                python=platform.python_version(), qiu_version=__version__,
                versions={k: version(k) for k in ("numpy", "scipy", "scikit-learn", "pillow")},
                results=results, timings=timings)
    hashes, seen = sha256(), {}
    pairs, summary, attacks, decisions_for = [], [], [], {}
    for view in views:
        bank, timings[view] = _extract(rows, view, schemes, cfg, hashes, seen, out, progress)
        for scheme in schemes:
            key = scheme + "_" + view
            x = bank.pop(scheme)
            with threadpool_limits(limits=1):
                t0 = perf_counter()
                model, audit = fit(x[train], y, scheme=scheme, view=view, cfg=cfg,
                                   protocol=protocol, subjects=subjects, C=C, seed=seed)
                train_seconds = perf_counter()-t0
                scores = model.scores(x)
                report, decisions, roc = _report(rows, scores, model, rule)
                file = out / "models" / (key + ".npz")
                model.save(file)
                loaded = Detector.load(file)
                np.testing.assert_allclose(loaded.scores(x), scores, rtol=1e-10, atol=1e-10)
            audit["first_level_sample_ids"] = [
                rows[train[i]].sample_id for i in audit.pop("first_level_train_rows")
            ]
            report.update(train_seconds=train_seconds, audit=audit, features=x.shape[1])
            results[key] = report
            save_csv(out / f"{key}_presentations.csv", decisions)
            save_csv(out / f"{key}_roc.csv", roc)
            save_csv(out / f"{key}_frames.csv",
                     [dict(sample_id=s.sample_id, subject=s.subject, presentation=s.presentation,
                           split=s.split, bona_fide=s.label, attack_type=s.attack_type,
                           score=float(score)) for s, score in zip(rows, scores)])
            decisions_for[key] = {d["presentation"]: (d["subject"], d["bona_fide"], d["accepted"])
                                  for d in decisions if d["split"] == "test"}
            summary.append(dict(dataset=dataset, experiment=key,
                                **{k: report["test"][k] for k in (
                                    "n_attack", "n_bona_fide", "threshold", "apcer_pooled",
                                    "apcer_worst", "bpcer", "hter", "eer", "d_prime", "acer")},
                                features=x.shape[1], protocol=model.protocol,
                                extract_ms_median=timings[view]["ms_median"] if len(schemes)==1 else ""))
            for split in ("dev", "test"):
                for kind, values in report[split]["apcer_by_type"].items():
                    attacks.append(dict(experiment=key, split=split, attack_type=kind,
                                        unseen_in_train_and_dev=kind in unseen, **values))
    for scheme in schemes:
        if len(views) == 2:
            pairs.extend(paired_counts(scheme, decisions_for[scheme+"_full"],
                                      decisions_for[scheme+"_cropped"]))
    if pairs:
        save_csv(out / "paired_test.csv", pairs)
    info["frames_sha256"] = hashes.hexdigest()
    save_csv(out / "summary.csv", summary)
    save_csv(out / "by_attack.csv", attacks)
    (out / "metrics.json").write_text(json.dumps(info, ensure_ascii=False, indent=2,
                                                allow_nan=False), encoding="utf-8")
    return info


def predict(model_file, images):
    """Supply frames of one presentation, already in the model's view."""
    model = Detector.load(model_file)
    vectors = []
    for image in images:
        bank, check = extract_many(image, (model.scheme,), model.cfg)
        if check and not check["converged"]:
            raise ValueError("TV не сошёлся при параметрах сохранённой модели")
        vectors.append(bank[model.scheme])
    if not vectors:
        raise ValueError("Нужен хотя бы один кадр")
    x = np.vstack(vectors)
    score = float(model.scores(x).mean())
    return dict(view=model.view, scheme=model.scheme, frames=len(x), score=score,
                margins=model.margins(x).mean(axis=0).tolist(),
                threshold=model.threshold, decision="bona_fide" if score >= model.threshold else "attack")
