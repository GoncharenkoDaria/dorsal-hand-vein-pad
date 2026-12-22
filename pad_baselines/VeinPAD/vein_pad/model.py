"""Training, group validation and numerical inference without pickle."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import expit
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from .features import METHODS, PROFILES, VIEWS, bow, dense_sift, dictionary, vector


def _folds(y, groups, logo=True):
    groups = np.asarray(groups)
    n = len(np.unique(groups))
    if n < 2 or len(groups) != len(y):
        raise ValueError("Для подбора нужны минимум два участника train")
    cv = LeaveOneGroupOut() if logo else GroupKFold(min(n, 3))
    splits = list(cv.split(np.zeros(len(y)), y, groups))
    for tr, val in splits:
        if set(y[tr]) != {0, 1} or set(groups[tr]) & set(groups[val]):
            raise ValueError("В каждом обучающем фолде нужны оба класса и независимые участники")
    return splits


def _vote(x, ref, labels, k):
    """Stable order of training rows breaks equal distance ties."""
    if not 1 <= k <= len(ref) or k % 2 == 0:
        raise ValueError("Нужно нечётное k от 1 до числа обучающих примеров")

    def batches():
        for start in range(0, len(x), 256):
            d2 = cdist(x[start : start + 256], ref, "sqeuclidean")
            ids = np.argsort(d2, axis=1, kind="stable")[:, :k]
            yield 2.0 * labels[ids].mean(axis=1) - 1

    return np.concatenate(list(batches()))


def _sigmoid(margins, y):
    """Regularised, increasing Platt curve from out-of-fold margins only."""
    pos, neg = int(y.sum()), len(y) - int(y.sum())
    target = np.where(y, (pos + 1) / (pos + 2), 1 / (neg + 2))
    design = np.column_stack((margins, np.ones(len(y))))

    def fun(ab):
        z = design @ ab
        loss = np.sum(np.logaddexp(0.0, z) - target * z) + 1e-6 * ab @ ab
        grad = design.T @ (expit(z) - target) + 2e-6 * ab
        return float(loss), grad

    res = minimize(
        fun, [1.0, 0.0], jac=True, method="L-BFGS-B", bounds=[(1e-5, None), (None, None)]
    )
    if not res.success or not np.isfinite(res.x).all():
        raise ValueError(f"Ошибка калибровки: {res.message}")
    return res.x


@dataclass
class Detector:
    method: str
    view: str
    arrays: dict
    threshold: float = 0.0

    def _check(self):
        a = self.arrays
        if self.method not in METHODS or self.view not in VIEWS or not np.isfinite(self.threshold):
            raise ValueError("Неверные параметры детектора")
        if any(v.dtype.kind not in "iuf" or not np.isfinite(v).all() for v in a.values()):
            raise ValueError("Параметры должны быть конечными числами")
        if self.method == "debiasi":
            ok = (
                set(a) == {"mean", "scale", "sv", "dual", "gamma", "bias", "platt"}
                and a["mean"].shape == a["scale"].shape == (36,)
                and (a["scale"] > 0).all()
                and a["sv"].ndim == 2
                and a["sv"].shape == (a["dual"].size, 36)
                and len(a["sv"]) > 0
                and a["dual"].ndim == 1
                and a["platt"].shape == (2,)
                and a["platt"][0] > 0
                and a["gamma"].shape == a["bias"].shape == ()
                and a["gamma"].item() > 0
            )
        else:
            is_sift = self.method == "sift"
            ok = (
                set(a) == {"ref", "y", "k", "words" if is_sift else "cols"}
                and a["ref"].ndim == 2
                and a["y"].shape == (len(a["ref"]),)
                and set(a["y"]) == {0, 1}
                and a["k"].dtype.kind in "iu"
                and a["k"].shape == ()
                and 0 < int(a["k"]) <= len(a["ref"])
                and int(a["k"]) % 2 == 1
            )
            if ok and is_sift:
                ok = a["words"].shape == (9, 128) and a["ref"].shape[1] == 9
            elif ok:
                ok = (
                    a["cols"].ndim == 1
                    and a["cols"].dtype.kind in "iu"
                    and tuple(a["cols"]) in PROFILES.values()
                    and int(a["k"]) == 9
                    and a["ref"].shape[1] == len(a["cols"])
                )
        if not ok:
            raise ValueError("Нарушена структура сохранённой модели")

    def extract(self, image):
        return vector(image, self.method, self.arrays.get("words"))

    def scores(self, x):
        self._check()
        x = np.asarray(x, dtype=float)
        width = dict(debiasi=36, haralick=4, sift=9)[self.method]
        if x.ndim != 2 or not len(x) or x.shape[1] != width or not np.isfinite(x).all():
            raise ValueError("Неверный размер или значения признаков")
        a = self.arrays
        if self.method == "debiasi":
            z = (x - a["mean"]) / a["scale"]
            margins = []
            for start in range(0, len(z), 256):
                d = cdist(z[start : start + 256], a["sv"], "sqeuclidean")
                margins.append(np.exp(-a["gamma"] * d) @ a["dual"] + a["bias"])
            slope, offset = a["platt"]
            return 2 * expit(slope * np.concatenate(margins) + offset) - 1
        if self.method == "haralick":
            x = x[:, a["cols"]]
        return _vote(x, a["ref"], a["y"], int(a["k"]))

    def save(self, path):
        self._check()
        with Path(path).open("xb") as f:
            np.savez_compressed(
                f,
                schema=1,
                method=self.method,
                view=self.view,
                threshold=self.threshold,
                **self.arrays,
            )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if data["schema"].item() != 1:
                raise ValueError("Неизвестный формат")
            obj = cls(
                str(data["method"].item()),
                str(data["view"].item()),
                {
                    k: data[k]
                    for k in data.files
                    if k not in ("schema", "method", "view", "threshold")
                },
                float(data["threshold"].item()),
            )
        obj._check()
        return obj


def _svm(x, y, groups, view):
    splits = _folds(y, groups)
    scaled = []
    for tr, va in splits:
        sc = StandardScaler().fit(x[tr])
        scaled.append((tr, va, sc.transform(x[tr]), sc.transform(x[va])))
    trials, oof = {}, {}

    def search(exponents):
        for c, g in exponents:
            if (c, g) in trials:
                continue
            margins = np.empty(len(y))
            for tr, va, xt, xv in scaled:
                clf = SVC(C=2.0**c, gamma=2.0**g / 36, kernel="rbf").fit(xt, y[tr])
                margins[va] = clf.decision_function(xv)
            trials[c, g] = float(np.mean((margins >= 0) == y))
            oof[c, g] = margins
        return max(trials, key=trials.get)

    c, g = search((c, g) for c in (-1, 2, 5) for g in (-3, 0, 3))
    c, g = search((c + i, g + j) for i in (-1, 0, 1) for j in (-1, 0, 1))
    params = dict(C=2.0**c, gamma=2.0**g / 36)
    platt = _sigmoid(oof[c, g], y)
    sc = StandardScaler().fit(x)
    clf = SVC(kernel="rbf", **params).fit(sc.transform(x), y)
    model = Detector(
        "debiasi",
        view,
        dict(
            mean=sc.mean_,
            scale=sc.scale_,
            sv=clf.support_vectors_,
            dual=clf.dual_coef_[0],
            bias=np.asarray(clf.intercept_[0]),
            gamma=np.asarray(params["gamma"]),
            platt=platt,
        ),
    )
    target = 2 * expit(platt[0] * clf.decision_function(sc.transform(x)) + platt[1]) - 1
    np.testing.assert_allclose(model.scores(x), target, atol=1e-9, rtol=1e-9)
    return model, dict(
        **params,
        cv="leave-one-subject-out",
        folds=len(splits),
        candidates=[dict(C=2.0**i, gamma=2.0**j / 36, accuracy=v) for (i, j), v in trials.items()],
        calibration="monotone sigmoid on pooled training OOF margins",
    )


def _texture(x, y, groups, view, profile):
    candidates = {}
    if len(y) < 9:
        raise ValueError("Для 9-NN нужно минимум 9 кадров train")
    if profile == "auto":
        splits = _folds(y, groups)
        if min(len(t) for t, _ in splits) < 9:
            raise ValueError("Нужно минимум 9 кадров на обучающий фолд или фиксированный --profile")
        for name, cols in PROFILES.items():
            z = x[:, cols]
            votes = np.empty(len(y))
            for tr, va in splits:
                votes[va] = _vote(z[va], z[tr], y[tr], 9)
            candidates[name] = float(np.mean((votes >= 0) == y))
        profile = max(candidates, key=candidates.get)
    if profile not in PROFILES:
        raise ValueError("Неизвестный профиль Haralick")
    cols = np.asarray(PROFILES[profile])
    model = Detector("haralick", view, dict(ref=x[:, cols], y=y, k=np.asarray(9), cols=cols))
    return model, dict(
        profile=profile,
        k=9,
        cv="leave-one-subject-out" if candidates else "fixed",
        accuracy=candidates,
        selected_dimensions=len(cols),
    )


def _vocabulary(bags, y, groups, view, seed):
    splits = _folds(y, groups, logo=False)
    options = [k for k in (3, 5, 7, 9) if all(len(t) >= k for t, _ in splits)]
    if not options:
        raise ValueError("Нужны минимум три кадра в каждом обучающем фолде")
    acc = {k: 0 for k in options}
    for tr, va in splits:
        # Refit words inside each fold. Validation images never influence centres.
        words = dictionary(np.vstack([bags[i] for i in tr]), seed)
        a = np.vstack([bow(bags[i], words) for i in tr])
        b = np.vstack([bow(bags[i], words) for i in va])
        for k in options:
            acc[k] += int(np.sum((_vote(b, a, y[tr], k) >= 0) == y[va]))
    k = max(acc, key=acc.get)
    words = dictionary(np.vstack(bags), seed)
    return (
        words,
        k,
        dict(
            k=k,
            words=9,
            folds=len(splits),
            cv="GroupKFold by subject",
            sampled_descriptors=sum(map(len, bags)),
            accuracy={str(i): v / len(y) for i, v in acc.items()},
        ),
    )


def learn_words(samples, view, seed=2805):
    """Bound memory of the codebook pool independently of image resolution."""
    if not samples or any(s.split != "train" for s in samples):
        raise ValueError("Для словаря допускается только train")
    rng = np.random.default_rng(seed)
    cap = min(256, max(1, 24000 // len(samples)))
    bags = []
    for s in samples:
        a = next(s.frames([view]))[1]
        desc = dense_sift(a)
        bags.append(desc[rng.choice(len(desc), min(len(desc), cap), replace=False)])
    with threadpool_limits(limits=1):
        return _vocabulary(
            bags, np.array([s.label for s in samples]), [s.subject for s in samples], view, seed
        )


def fit(x, y, *, method, view, subjects, profile="auto", vocab=None):
    x, y = np.asarray(x, dtype=float), np.asarray(y)
    if (
        method not in METHODS
        or view not in VIEWS
        or y.ndim != 1
        or x.shape != (len(y), dict(debiasi=36, haralick=4, sift=9)[method])
        or not np.isfinite(x).all()
        or set(y) != {0, 1}
        or len(subjects) != len(y)
    ):
        raise ValueError("Неверные параметры обучения")
    if method == "debiasi":
        return _svm(x, y, subjects, view)
    if method == "haralick":
        return _texture(x, y, subjects, view, profile)
    if vocab is None:
        raise ValueError("Не обучен словарь DenseSIFT")
    words, k, audit = vocab
    detector = Detector(method, view, dict(ref=x, y=y, k=np.asarray(k), words=words))
    detector._check()
    return detector, audit
