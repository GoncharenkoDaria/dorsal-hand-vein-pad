"""PAD metrics at a fixed threshold. 1 = bona fide, 0 = attack."""

from __future__ import annotations

import numpy as np


def _arrays(labels, scores):
    y = np.asarray(labels)
    s = np.asarray(scores, dtype=float)
    if (
        y.ndim != 1
        or y.shape != s.shape
        or not np.isfinite(s).all()
        or set(y.tolist()) != {0, 1}
    ):
        raise ValueError("Нужны конечные оценки и оба класса 0/1 одной длины")
    return y, s


def roc_points(labels, scores):
    """Sweep every distinct decision, preserving score ties."""
    y, s = _arrays(labels, scores)
    a = np.sort(s[y == 0])
    b = np.sort(s[y == 1])
    u = np.unique(s)
    mid = u[:-1] / 2 + u[1:] / 2
    t = np.r_[u[0], np.where(mid > u[:-1], mid, u[1:]), np.nextafter(u[-1], np.inf)]
    ap = (a.size - np.searchsorted(a, t, side="left")) / a.size
    bp = np.searchsorted(b, t, side="left") / b.size
    return t, ap, bp


def eer(labels, scores):
    """Linear interpolation at APCER=BPCER. Descriptive only, never a test threshold."""
    _, ap, bp = roc_points(labels, scores)
    d = ap - bp
    k = int(np.flatnonzero(d <= 0)[0])
    fraction = d[k - 1] / (d[k - 1] - d[k])
    return float(ap[k - 1] + fraction * (ap[k] - ap[k - 1]))


def select_threshold(labels, scores, rule="eer"):
    """Use only development predictions. Break final ties conservatively."""
    t, a, b = roc_points(labels, scores)
    gap = np.abs(a - b)
    loss = a + b
    if rule not in {"eer", "min_hter"}:
        raise ValueError("Unknown threshold criterion")
    first, second = (gap, loss) if rule == "eer" else (loss, gap)
    return float(t[np.lexsort((-t, second, first))[0]])


def decidability(labels, scores):
    """d-prime, using class sample variances. Undefined for <2 per class or zero spread."""
    y, s = _arrays(labels, scores)
    a, b = s[y == 0], s[y == 1]
    if min(len(a), len(b)) < 2:
        return None
    scale = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float(abs(a.mean() - b.mean()) / scale) if scale > 0 else None


def evaluate(labels, scores, threshold, attack_types=None):
    """All error rates are fractions. The confusion matrix is [attack, bona fide]."""
    y, s = _arrays(labels, scores)
    if not np.isfinite(threshold):
        raise ValueError("Invalid threshold")
    a = y == 0
    b = ~a
    accepted = s >= threshold
    fa = int(np.sum(accepted & a))
    fr = int(np.sum(~accepted & b))
    na, nb = int(a.sum()), int(b.sum())
    if attack_types is None:
        attack_types = np.where(a, "unspecified", "")
    kinds = np.asarray(attack_types, dtype=str)
    if (
        kinds.shape != y.shape
        or np.any(np.char.strip(kinds[a]) == "")
        or np.any(kinds[b] != "")
    ):
        raise ValueError(
            "Укажите тип для каждой атаки и пустое поле для подлинных образцов"
        )
    groups = {}
    for kind in sorted(set(kinds[a].tolist())):
        idx = a & (kinds == kind)
        n = int(idx.sum())
        missed = int(accepted[idx].sum())
        groups[kind] = {"n": n, "missed": missed, "apcer": missed / n}
    return {
        "n_attack": na,
        "n_bona_fide": nb,
        "threshold": float(threshold),
        "apcer_pooled": fa / na,
        "bpcer": fr / nb,
        "hter": (fa / na + fr / nb) / 2,
        "eer": eer(y, s),
        "d_prime": decidability(y, s),
        "apcer_by_type": groups,
        "apcer_worst": max(v["apcer"] for v in groups.values()),
        "confusion": [[na - fa, fa], [fr, nb - fr]],
    }
