"""Numerical linear classifiers, including PCA fitted entirely on train."""

import numpy as np
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from vein_pad.metrics import eer
from .dataset import group


def matrix(x):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all():
        raise ValueError("Ожидается конечная матрица признаков")
    return a


def normalize(x, method="z"):
    x = matrix(x)
    if method == "z":
        a, b = x.mean(0), x.std(0)
    elif method == "minmax":
        a, b = x.min(0), np.ptp(x, axis=0)
    elif method == "none":
        a, b = np.zeros(x.shape[1]), np.ones(x.shape[1])
    else:
        raise ValueError("Неизвестный способ нормировки")
    return dict(offset=a, scale=np.where(b > 1e-12, b, 1.0))


def transform(x, state):
    x = matrix(x)
    if "components" in state:
        x = (x - state["mean"]) @ state["components"].T
    return (x - state["offset"]) / state["scale"]


def svm(x, y):
    clf = SVC(C=1.0, kernel="linear", class_weight="balanced", tol=1e-5).fit(x, y)
    if list(clf.classes_) != [0, 1]:
        raise ValueError("Нужны два класса")
    out = dict(coef=clf.coef_[0].copy(), bias=clf.intercept_.copy())
    np.testing.assert_allclose(
        x @ out["coef"] + out["bias"], clf.decision_function(x), rtol=1e-6, atol=2e-7
    )
    return out


def linear(x, state):
    z = transform(x, state)
    return np.einsum("ij,j->i", z, state["coef"]) + state["bias"].item()


def train_head(item, x, y, dev, xdev):
    x = matrix(x)
    if item == 11:
        state = normalize(x)
        state.update(svm(transform(x, state), y))
        return state, []
    if item != 8:
        raise ValueError("Ожидается №8 или №11")
    if any(s.split != "dev" for s in dev):
        raise ValueError("Выбор размерности только на dev")
    dim = min(200, len(x) - 1, x.shape[1])
    if dim < 1 or np.max(np.ptp(x, axis=0)) == 0:
        raise ValueError("Нет вариации для PCA")
    basis = PCA(n_components=dim, svd_solver="full").fit(x)
    rank = int((basis.singular_values_ > basis.singular_values_[0] * 1e-9).sum())
    if not rank:
        raise ValueError("Матрица вырождена")
    options = sorted({min(k, rank) for k in (5, 10, 20, 40, 75, 120, 200)})
    chosen = None
    log = []
    for k in options:
        st = {"mean": basis.mean_.copy(), "components": basis.components_[:k].copy()}
        st.update(normalize((x - st["mean"]) @ st["components"].T))
        st.update(svm(transform(x, st), y))
        reps, z = group(dev, linear(xdev, st))
        e = eer([r.label for r in reps], z)
        log.append(dict(components=k, dev_eer=e))
        if chosen is None or e < chosen[0]:
            chosen = (e, st)
    return chosen[1], log
