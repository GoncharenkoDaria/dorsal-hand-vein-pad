"""Check extraction on example files only. No classification and no model training."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from vein_pad.features import bow, dense_sift, haralick, nss, read_frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vera", type=Path)
    parser.add_argument("--hand", type=Path)
    parser.add_argument(
        "--reference", action="store_true", help="Needs opencv-contrib in separate env"
    )
    parser.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    inventory = json.loads(Path(__file__).with_name("vera029_sha256.json").read_text("utf8"))
    todo = []
    for name, digest in inventory.items():
        path = opt.vera / name
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name}: контрольная сумма не совпала")
        todo.append((name, path))
    if opt.hand:
        todo.append(("hand_local", opt.hand))
    records = []
    cv2.setNumThreads(1)
    # A fixed random test dictionary exercises encoding without fitting to these images.
    words = np.random.default_rng(42).uniform(0, 100, (9, 128))
    with threadpool_limits(limits=1):
        for label, path in todo:
            image = read_frame(path)
            f = nss(image)
            g = haralick(image)
            desc = dense_sift(image)
            z = bow(desc, words)
            assert f.shape == (36,) and g.shape == (4,) and z.shape == (9,)
            assert np.isfinite(np.r_[f, g, z]).all() and np.isclose(z.sum(), 1)
            assert len(desc) == (image.shape[0] // 3) * (image.shape[1] // 3)
            row = dict(
                sample=label,
                size=list(image.shape),
                descriptors=len(desc),
                widths=[36, 4, 9],
                finite=True,
            )
            if opt.reference:
                ref = cv2.quality.QualityBRISQUE_computeFeatures(image).ravel()
                delta = np.abs(ref - f)
                if not np.isfinite(delta).all():
                    raise ValueError("Non-finite reference values")
                row.update(max_abs=float(delta.max()), mean_abs=float(delta.mean()))
            records.append(row)
    result = dict(
        note="Feature checks only. No classifier, accuracy or biometric images.",
        opencv=cv2.__version__,
        vera_files=len(inventory),
        vera_subjects=1,
        local_hand_files=int(opt.hand is not None),
        samples=records,
    )
    if opt.reference:
        result["max_abs_vs_opencv_brisque"] = max(x["max_abs"] for x in records)
        print("max absolute difference", result["max_abs_vs_opencv_brisque"])
    with opt.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print("OK", len(records), "files")


if __name__ == "__main__":
    main()
