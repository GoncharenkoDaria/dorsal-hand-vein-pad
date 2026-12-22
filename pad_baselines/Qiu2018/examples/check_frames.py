"""Check extraction on 16 known VERA illustrations. No training or PAD claims."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from qiu_pad.features import Config, block_histograms, decompose, read_frame


def check(path):
    frame = read_frame(path)
    started = perf_counter()
    cfg = Config()
    structure, noise, cert = decompose(frame, cfg)
    vector = np.concatenate([block_histograms(c, 2, cfg) for c in (structure, noise)])
    elapsed = (perf_counter()-started)*1000
    np.testing.assert_allclose(noise+structure, frame, rtol=0, atol=1e-10)
    np.testing.assert_allclose(vector.reshape(8, 59).sum(axis=1), 1.0, atol=1e-12)
    if not cert["converged"] or not np.isfinite(vector).all():
        raise ValueError(f"Недостаточная точность TV или неконечные признаки: {cert}")
    return dict(height=frame.shape[0], width=frame.shape[1], features=len(vector),
                **cert, reconstruction_max_abs=float(np.max(abs(structure+noise-frame))),
                extract_ms=round(elapsed, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".cache/vera"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hand", type=Path, help="Local grayscale example. No pixels exported.")
    args = parser.parse_args()
    checksums = json.loads(Path(__file__).with_name("vera029_sha256.json").read_text("utf-8"))
    rows = []
    for key, expected in checksums.items():
        path = args.root / key
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {key}")
        row = dict(example=key, **check(path))
        rows.append(row)
        print(key, row["iterations"], flush=True)
    if args.hand:
        rows.append(dict(example="local_hand_example", **check(args.hand)))
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Проверено {len(rows)} изображений. Классификация не выполнялась.")


if __name__ == "__main__":
    main()
