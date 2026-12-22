"""Check the scoring procedure separately from image-to-feature code."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .assets import verify
from .experiment import _save_csv
from .features import METHODS, VIEWS, fsbe, read_frame
from .metrics import evaluate
from .paired import paired_counts

NAMES = {"idiap": "idiap", "guc": "guc", "blab": "blab", "grip": "grip-priamus"}
# Published values, Table 2, test HTER in percent. Used only after evaluation.
EXPECTED = {"full": (0, 4, 0, 0), "cropped": (20.5, 2.75, 1.25, 0)}
PREFIX = "bob.hobpad2.veins-1.0.2/bob/hobpad2/veins/scores/pad-competition/"


def _archive(cache):
    raw = (cache / "scores.zip").read_bytes()
    verify("scores", raw)
    return ZipFile(BytesIO(raw))


def _read(z, m, view, split):
    file = PREFIX + f"{NAMES[m]}/{view}/scores-{split}"
    rows = [line.split() for line in z.read(file).decode().splitlines() if line.strip()]
    y = np.array([int("/bf/" in r[2]) for r in rows])
    if len(rows) != {"train": 240, "dev": 240, "eval": 400}[
        split
    ] or y.sum() * 2 != len(y):
        raise ValueError(f"Unexpected score file {file}")
    return y, np.array([float(r[-1]) for r in rows]), [r[2] for r in rows]


def bob_threshold(y, s, rule):
    """Reconstruct Bob 2.0.1's 100-point grid and tie refinement for this archive."""
    low, high = s.min(), s.max()
    a, b = np.sort(s[y == 0]), np.sort(s[y == 1])
    for _ in range(25):
        if high == low or abs(high - low) < 1e-10 * abs(high):
            return float(low)
        step = (high - low) / 100
        grid = low + np.arange(100) * step
        far = (len(a) - np.searchsorted(a, grid)) / len(a)
        frr = np.searchsorted(b, grid) / len(b)
        err = (far + frr) / 2 if rule == "min_hter" else abs(far - frr)
        candidates = []
        best = np.inf
        for threshold, loss in zip(grid, err):
            if loss < best:
                candidates = [threshold]
                best = loss
            elif abs(loss - best) < 1e-16:
                candidates.append(threshold)
        pivot = candidates[len(candidates) // 2]
        if len(candidates) == 100:
            return float(pivot)
        low, high = pivot - step, pivot + step
    raise RuntimeError("Threshold refinement did not converge")


def replay(cache: Path, dest: Path):
    rows = []
    with _archive(cache) as z:
        for view in VIEWS:
            for i, m in enumerate(METHODS):
                dy, ds, _ = _read(z, m, view, "dev")
                ty, ts, _ = _read(z, m, view, "eval")
                for rule in ("min_hter", "eer"):
                    t = bob_threshold(dy, ds, rule)
                    r = evaluate(ty, ts, t)
                    d = evaluate(dy, ds, t)
                    pct = round(r["hter"] * 100, 6)
                    ref = EXPECTED[view][i]
                    rows.append(
                        {
                            "source": "published_scores_only",
                            "view": view,
                            "method": m,
                            "dev_rule": rule,
                            "threshold": t,
                            "dev_n": len(ds),
                            "test_n": len(ts),
                            "dev_far_pct": round(d["apcer_pooled"] * 100, 6),
                            "dev_frr_pct": round(d["bpcer"] * 100, 6),
                            "dev_hter_pct": round(d["hter"] * 100, 6),
                            "dev_d_prime": d["d_prime"],
                            "test_far_pct": round(r["apcer_pooled"] * 100, 6),
                            "test_frr_pct": round(r["bpcer"] * 100, 6),
                            "test_d_prime": r["d_prime"],
                            "fa": r["confusion"][0][1],
                            "fr": r["confusion"][1][0],
                            "test_hter_pct": pct,
                            "table2_pct": ref,
                            "matches": bool(abs(pct - ref) < 1e-7),
                        }
                    )
    _save_csv(dest, rows)
    return rows


def compare_examples(folder, cache, dest):
    """Validate public documentation examples of subject 029, if available locally."""
    rows = []
    with _archive(cache) as z:
        for view in VIEWS:
            _, values, paths = _read(z, "idiap", view, "train")
            reference = dict(zip(paths, values))
            for cat in ("bf", "pa"):
                for side in ("L", "R"):
                    for shot in (1, 2):
                        key = f"029_{side}_{shot}"
                        p = folder / view / cat / (key + ".png")
                        image = read_frame(p)
                        expected = reference[f"{view}/{cat}/029-M/{key}"]
                        actual = fsbe(image)
                        crop_49 = shifted = ""
                        if view == "cropped":
                            full = read_frame(folder / "full" / cat / (key + ".png"))
                            shifted = fsbe(full[50:200, 50:615])
                            crop_49 = bool(np.array_equal(full[49:199, 49:614], image))
                        rows.append(
                            {
                                "view": view,
                                "category": cat,
                                "key": key,
                                "reference": expected,
                                "calculated": actual,
                                "abs_error": abs(expected - actual),
                                "match": abs(expected - actual) < 1e-10,
                                "roi_origin_49": crop_49,
                                "score_shifted_1px": shifted,
                            }
                        )
    _save_csv(dest, rows)
    return rows


def compare_reference_views(cache: Path, dest: Path):
    """Compare errors on identical public test presentations for the table-2 reconstruction."""
    rows = []
    with _archive(cache) as z:
        for method in METHODS:
            pairs = []
            for view in VIEWS:
                dy, ds, _ = _read(z, method, view, "dev")
                t = bob_threshold(dy, ds, "min_hter")
                y, s, paths = _read(z, method, view, "eval")
                pairs.append(
                    {
                        p.split("/", 1)[1]: (p.split("/")[2], int(a), int(b >= t))
                        for p, a, b in zip(paths, y, s)
                    }
                )
            rows.extend(
                {"source": "published_scores_only", "dev_rule": "min_hter", **x}
                for x in paired_counts(method, *pairs)
            )
    _save_csv(dest, rows)
    return rows
