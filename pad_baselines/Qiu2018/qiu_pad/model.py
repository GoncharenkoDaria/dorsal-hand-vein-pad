"""Linear SVM cascade for TV-LBP. Save numeric coefficients, never executable objects."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.svm import SVC

from .features import Config, VIEWS, widths

PROTOCOLS = ("paper80", "oof")


def _matrix(x, width):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != width or not len(x) or not np.isfinite(x).all():
        raise ValueError(f"Expected finite matrix N × {width}")
    return x


def _linear(x, y, C):
    svc = SVC(kernel="linear", C=C, tol=1e-6).fit(x, y)
    w, b = svc.coef_[0].copy(), float(svc.intercept_[0])
    # Verify the exported primal hyperplane against libsvm's dual prediction.
    np.testing.assert_allclose(x @ w + b, svc.decision_function(x), atol=1e-7, rtol=1e-7)
    return w, b


def _level1(x, y, dims, C):
    if set(y.tolist()) != {0, 1}:
        raise ValueError("Оба класса обязательны для обучения каждого SVM")
    low = x.min(axis=0)
    span = np.ptp(x, axis=0)
    span[span == 0] = 1.0
    z = (x - low) / span
    coefs, offsets = [], []
    for block in np.split(z, np.cumsum(dims)[:-1], axis=1):
        w, b = _linear(block, y, C)
        coefs.append(w)
        offsets.append(b)
    return low, span, np.concatenate(coefs), np.asarray(offsets)


def _margins(x, dims, params):
    low, span, w, b = params
    parts = np.split(((x-low) / span) * w, np.cumsum(dims)[:-1], axis=1)
    return np.column_stack([a.sum(axis=1) for a in parts]) + b


def paper_subset(y, seed):
    """Approximate the paper's 80% of training frames. Both labels must survive."""
    y = np.asarray(y)
    if set(y.tolist()) != {0, 1} or min(np.sum(y == k) for k in (0, 1)) < 2:
        raise ValueError("Для paper80 нужны хотя бы два кадра каждого класса в train")
    n = max(2, 4*len(y)//5)
    if len(y)-n < 2:
        # Keep round-down size on tiny sets and ensure both labels are retained.
        order = np.random.default_rng(seed).permutation(len(y))
        return np.sort(order[:n])
    idx, _ = train_test_split(np.arange(len(y)), train_size=n,
                              random_state=seed, stratify=y)
    return np.sort(idx)


@dataclass
class Detector:
    scheme: str
    view: str
    cfg: Config
    protocol: str
    level1: tuple
    final_w: np.ndarray
    final_b: float
    threshold: float | None = None

    def validate(self):
        dims = widths(self.scheme, self.cfg)
        if self.view not in VIEWS or self.protocol not in (*PROTOCOLS, "single"):
            raise ValueError("Unknown model configuration")
        if (len(dims) == 1) != (self.protocol == "single"):
            raise ValueError("Incompatible classifier structure")
        expected = [sum(dims)]*3 + [len(dims)]*2
        for a, n in zip((*self.level1, self.final_w), expected, strict=True):
            if a.shape != (n,) or not np.isfinite(a).all():
                raise ValueError("Invalid coefficients")
        if (self.level1[1] <= 0).any() or not np.isfinite(self.final_b):
            raise ValueError("Invalid scale or offset")
        if self.threshold is not None and not np.isfinite(self.threshold):
            raise ValueError("Invalid threshold")

    def margins(self, x):
        dims = widths(self.scheme, self.cfg)
        return _margins(_matrix(x, sum(dims)), dims, self.level1)

    def scores(self, x):
        values = self.margins(x) @ self.final_w + self.final_b
        if not np.isfinite(values).all():
            raise ValueError("Invalid scores")
        return values

    def save(self, path):
        self.validate()
        if self.threshold is None:
            raise ValueError("Порог должен быть определён на dev")
        meta = dict(format="qiu-2805-v1", scheme=self.scheme, view=self.view,
                    config=asdict(self.cfg), protocol=self.protocol,
                    threshold=self.threshold, final_b=self.final_b)
        low, span, coef, bias = self.level1
        with Path(path).open("xb") as f:
            np.savez_compressed(f, meta=json.dumps(meta, allow_nan=False),
                                low=low, span=span, coef=coef, bias=bias, final_w=self.final_w)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(data["meta"].item())
            if meta["format"] != "qiu-2805-v1":
                raise ValueError("Unknown Qiu model format")
            params = tuple(data[k].astype(float) for k in ("low","span","coef","bias"))
            m = cls(meta["scheme"], meta["view"], Config(**meta["config"]), meta["protocol"],
                    params, data["final_w"].astype(float), float(meta["final_b"]),
                    float(meta["threshold"]))
        m.validate()
        return m


def fit(x, y, *, scheme="qiu", view="full", cfg=Config(), protocol="paper80",
        subjects=None, C=1.0, seed=2805):
    """Only X_train and y_train enter this function. Returns detector and audit data."""
    dims = widths(scheme, cfg)
    x = _matrix(x, sum(dims))
    y = np.asarray(y)
    if y.shape != (len(x),) or set(y.tolist()) != {0, 1}:
        raise ValueError("Нужны совпадающие по длине признаки и метки классов 0/1")
    if protocol not in PROTOCOLS or view not in VIEWS or not 0 < C < np.inf:
        raise ValueError("Invalid protocol, view or C")
    all_idx = np.arange(len(y))
    audit = {}
    if len(dims) == 1:
        # Single-component controls do not need a second margin classifier.
        protocol = "single"
        idx = all_idx
        first = _level1(x, y, dims, C)
        final_w, final_b = np.ones(1), 0.0
    else:
        if protocol == "paper80":
            idx = paper_subset(y, seed)
            first = _level1(x[idx], y[idx], dims, C)
            meta_x = _margins(x, dims, first)
        else:
            groups = np.asarray(subjects)
            if (groups.shape != y.shape or len(np.unique(groups)) < 2
                    or any(not str(g).strip() for g in groups)):
                raise ValueError("Для oof нужны как минимум два участника train")
            idx = all_idx
            cv = GroupKFold(n_splits=min(5, len(np.unique(groups))))
            meta_x = np.empty((len(x), len(dims)))
            audit["held_out_train_subjects"] = []
            for tr, va in cv.split(x, y, groups):
                part = _level1(x[tr], y[tr], dims, C)
                meta_x[va] = _margins(x[va], dims, part)
                audit["held_out_train_subjects"].append(np.unique(groups[va]).tolist())
            first = _level1(x, y, dims, C)
        final_w, final_b = _linear(meta_x, y, C)
    model = Detector(scheme, view, cfg, protocol, first, final_w, final_b)
    model.validate()
    audit.update(protocol=protocol, first_level_train_rows=idx.tolist(),
                 second_level_size=len(y) if len(dims) > 1 else 0)
    return model, audit
