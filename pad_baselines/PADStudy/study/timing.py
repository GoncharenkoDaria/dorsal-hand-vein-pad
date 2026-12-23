"""Summarize only feature extraction, excluding file I/O, fitting and ROI preparation."""
import argparse
import json
from pathlib import Path
from . import METHODS
from .runner import part
from vein_pad.experiment import save_csv


def summarize(run):
    records = []
    for group, stage, kind in [
        ("original", "full", "full"),
        ("original", "raw", "cropped"),
        ("stretched", "norm", "cropped"),
    ]:
        root = run / group
        for i, method in METHODS.items():
            if i == 1:
                data = json.loads((root / stage / "nguyen.json").read_text("utf8"))
                ms = data["extract_ms_median"]
            else:
                data = json.loads((root / part(i) / "metrics.json").read_text("utf8"))
                if i < 6:
                    ms = data["results"][method+"_"+kind]["extract_ms_median"]
                elif i == 6:
                    ms = data["timings"][kind]["ms_median"]
                else:
                    ms = data["timings"][kind][method]["ms_median"]
            records.append(dict(item=i, method=method, stage=stage, extract_ms_median=ms))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    save_csv(args.out, summarize(args.run))
