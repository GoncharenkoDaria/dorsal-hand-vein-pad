"""Measure preprocessing and feature extraction on a local example. No predictions."""

import argparse
import csv
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_limits

from tome_pad.assets import load_banks
from tome_pad.features import METHODS, extract, read_frame
from tome_pad.real7 import centroid_roi


def benchmark(frame, banks, repeats):
    if repeats < 2:
        raise ValueError("At least two repeats required")
    roi = centroid_roi(frame)
    tasks = [("roi_381", "full", frame, lambda: centroid_roi(frame))]
    for view, im in [("full", frame), ("cropped", roi)]:
        for method in METHODS:
            tasks.append(
                (
                    method,
                    view,
                    im,
                    lambda x=im, m=method, v=view: extract(x, m, v, banks),
                )
            )
    rows = []
    with threadpool_limits(limits=1):
        for step, view, img, fn in tasks:
            base = fn()
            times = []
            for _ in range(repeats):
                t = perf_counter_ns()
                result = fn()
                times.append((perf_counter_ns() - t) / 1e6)
                np.testing.assert_array_equal(result, base)
            rows.append(
                {
                    "input_hw": "x".join(map(str, img.shape)),
                    "view": view,
                    "step": step,
                    "output_shape": "x".join(map(str, base.shape)),
                    "repeats": repeats,
                    "median_ms": round(float(np.median(times)), 3),
                    "p95_ms": round(float(np.percentile(times, 95)), 3),
                }
            )
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("image", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--repeats", type=int, default=20)
    cli.add_argument("--cache", type=Path, default=Path(".cache"))
    args = cli.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    data = benchmark(
        read_frame(args.image), load_banks(args.cache / "bsif.zip"), args.repeats
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)
    print(args.out)
