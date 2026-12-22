"""Small inference models stored as numeric arrays, never a pickle."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import manhattan_distances
from sklearn.svm import SVC

from .features import check_frame, dimension, extract
from .metrics import select_threshold


def intersection(a, b):
    # sum min(x,y) = (|x|_1 + |y|_1 - |x-y|_1) / 2 for nonnegative histograms.
    sums = a.sum(axis=1)[:, None] + b.sum(axis=1)[None, :]
    return (sums - manhattan_distances(a, b)) / 2.0


def _matrix(x, dim):
    x = np.asarray(x, dtype=float)
    if (
        x.ndim != 2
        or len(x) == 0
        or x.shape[1] != dim
        or not np.isfinite(x).all()
        or (x < 0).any()
    ):
        raise ValueError("Некорректная матрица признаков")
    return x


def _slices(method):
    if method == "guc":
        return (slice(0, 256), slice(256, 768), slice(768, 4864))
    return (slice(None),)


@dataclass
class Detector:
    method: str
    view: str
    params: dict[str, np.ndarray]
    threshold: float | None = None

    def scores(self, features):
        x = _matrix(features, dimension(self.method, self.view))
        p = self.params
        if self.method == "idiap":
            return x[:, 0].copy()
        if self.method == "blab":
            return np.concatenate(
                [
                    intersection(part, p["sv"]) @ p["coef"] + p["bias"]
                    for part in np.array_split(x, 1 + (len(x) - 1) // 256)
                ]
            )
        result = np.zeros(len(x))
        for i, sl in enumerate(_slices(self.method)):
            z = x[:, sl] @ p[f"w{i}"] + p[f"bias{i}"]
            if self.method == "guc":
                lo, hi = p[f"bounds{i}"]
                # No test-set scaling. Held-out values may lie outside [0,1].
                z = (z - lo) / (hi - lo) if hi - lo > 1e-12 else np.zeros_like(z)
            result += z
        return result

    def calibrate(self, dev_labels, dev_scores, rule="eer"):
        self.threshold = select_threshold(dev_labels, dev_scores, rule)
        return self

    def predict_frame(self, frame, banks=None):
        if self.threshold is None:
            raise ValueError("Сначала настройте порог на dev")
        check_frame(frame)
        if int(frame.max()) == int(frame.min()):
            raise ValueError("Однотонный кадр не позволяет оценить предъявление")
        x = extract(frame, self.method, self.view, banks)
        score = float(self.scores(x[None, :])[0])
        return score, "bona_fide" if score >= self.threshold else "attack"

    def save(self, path):
        if self.threshold is None or not np.isfinite(self.threshold):
            raise ValueError("Cannot save an uncalibrated model")
        np.savez_compressed(
            path,
            method=self.method,
            view=self.view,
            threshold=self.threshold,
            format_version=1,
            **self.params,
        )

    @classmethod
    def load(cls, path: str | Path):
        with np.load(path, allow_pickle=False) as pack:
            if pack["format_version"].item() != 1:
                raise ValueError("Unsupported model version")
            method, view = str(pack["method"].item()), str(pack["view"].item())
            threshold = float(pack["threshold"].item())
            params = {
                k: pack[k]
                for k in pack.files
                if k not in {"method", "view", "threshold", "format_version"}
            }
        if not np.isfinite(threshold) or any(
            not np.isfinite(v).all() for v in params.values()
        ):
            raise ValueError("Non-finite model")
        model = cls(method, view, params, threshold)
        check = model.scores(np.zeros((1, dimension(method, view))))
        if check.shape != (1,) or not np.isfinite(check).all():
            raise ValueError("Invalid model")
        return model


def fit(method, view, x, y, C=1.0):
    """Train on extracted features from training subjects only."""
    data = _matrix(x, dimension(method, view))
    labels = np.asarray(y)
    if labels.shape != (len(data),) or set(labels.tolist()) != {0, 1}:
        raise ValueError("Для обучения нужны оба класса и по одной метке на образец")
    if not np.isfinite(C) or C <= 0:
        raise ValueError("C must be positive")
    params = {}
    if method == "blab":
        clf = SVC(kernel="precomputed", C=C, tol=1e-3)
        clf.fit(intersection(data, data), labels)
        params.update(
            sv=data[clf.support_], coef=clf.dual_coef_[0], bias=clf.intercept_[0]
        )
    elif method in ("guc", "grip"):
        for i, sl in enumerate(_slices(method)):
            part = data[:, sl]
            clf = SVC(kernel="linear", C=C, tol=1e-3).fit(part, labels)
            params[f"w{i}"] = clf.coef_[0]
            params[f"bias{i}"] = clf.intercept_[0]
            if method == "guc":
                z = part @ clf.coef_[0] + clf.intercept_[0]
                params[f"bounds{i}"] = np.array([z.min(), z.max()])
    return Detector(method, view, params)
