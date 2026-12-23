"""Schuiki et al. Fuse *recognition* similarities from the same probe/reference pair."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from .classifiers import normalize, transform, svm
from .dataset import check_splits, group, calibration
from study.runner import read
from study.inputs import region, stretch
from vein_pad.features import read_frame, check_frame
from vein_pad.metrics import evaluate


@dataclass(frozen=True)
class Gallery:
    templates: dict
    signature: str


def synthetic_refs(seed=2805, capture_seed=239819):
    """Reuse only the subject's latent background. Separate RNG for enrollment noise.
    Advance the original demo RNG to the next subject, without using any query pixel.
    """
    base = np.random.default_rng(seed)
    capture = np.random.default_rng(capture_seed)
    h, w = 96, 128
    y, x = np.mgrid[:h, :w]
    for i in range(12):
        bg = 105 + 23 * np.sin((x + y * 0.4) / base.uniform(5, 11)) + base.normal(0, 15)
        scale = capture.uniform(0.35, 1.30)
        signal = (
            bg
            + gaussian_filter(capture.normal(0, 45, (h, w)), scale)
            + capture.normal(0, 3, (h, w))
        )
        frame = np.clip(np.rint(signal), 0, 255).astype(np.uint8)
        yield f"s{i:02}", frame, (24, 8, 80, 80)
        for _ in range(4):
            base.uniform(0.35, 1.3)
            for _ in range(2):
                base.normal(0, 45, (h, w))
                base.normal(0, 3, (h, w))


def enrolled(path):
    rows = read(path)
    if not rows or set(rows[0]) != {"subject", "full", "roi"}:
        raise ValueError("Регистрационный CSV должен содержать subject,full,roi")
    root = path.parent.resolve()
    for r in rows:
        p = (root / r["full"]).resolve()
        if (
            Path(r["full"]).is_absolute()
            or not p.is_relative_to(root)
            or not r["subject"].strip()
        ):
            raise ValueError("Неверный путь или субъект регистрации")
        box = tuple(int(x) for x in r["roi"].split())
        if len(box) != 4:
            raise ValueError("Неверный ROI эталона")
        yield r["subject"], read_frame(p), box


def fingerprint(a):
    return sha256(str(a.shape).encode() + a.tobytes()).hexdigest()


def validate_gallery(records, subjects, blocked):
    refs = {}
    hashes = set()
    entries = []
    for who, a, box in records:
        if who in refs or who not in subjects:
            raise ValueError("Повторный или посторонний эталон")
        crop = region(a, box)[0]
        views = dict(full=a, raw=crop, norm=stretch(crop))
        dig = {fingerprint(v) for v in views.values()}
        if (hashes | blocked) & dig:
            raise ValueError("Эталон совпал с кадром или чужим эталоном")
        hashes.update(dig)
        refs[who] = views
        entries.append(
            (who, tuple(fingerprint(views[k]) for k in ("full", "raw", "norm")))
        )
    if not refs or set(refs) != subjects:
        raise ValueError("Каждому человеку нужен отдельный эталон")
    return Gallery(refs, sha256(repr(sorted(entries)).encode()).hexdigest())


def gallery_for(folder, settings, parts):
    if settings["refs"]:
        records = enrolled(Path(settings["refs"]))
    elif settings["synthetic"] and not settings["ten"]:
        records = synthetic_refs()
    else:
        raise ValueError("Укажите отдельные эталоны каждого участника")
    blocked = set()
    for a, b in zip(parts["raw"], parts["norm"], strict=True):
        for p in (a.full, a.cropped, b.cropped):
            blocked.add(fingerprint(read_frame(p)))
    return validate_gallery(records, {a.subject for a in parts["raw"]}, blocked)


def lbp(a):
    center = a[1:-1, 1:-1]
    code = np.zeros_like(center, dtype=np.uint8)
    for k, (i, j) in enumerate(
        ((0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0))
    ):
        code |= (a[i : i + center.shape[0], j : j + center.shape[1]] >= center).astype(
            np.uint8
        ) << k
    cells = [
        np.bincount(block.ravel(), minlength=256)
        for row in np.array_split(code, 4, 0)
        for block in np.array_split(row, 4, 1)
    ]
    return np.concatenate(cells).astype(float) / code.size


def describe(a):
    # All pairwise scores refer to exactly one aligned pair.
    a = check_frame(a)
    a = cv2.resize(a, (96, 96), interpolation=cv2.INTER_LINEAR)
    x = a.astype(np.float64) / 255
    response = []
    for angle in np.arange(6) * np.pi / 6:
        kernel = cv2.getGaborKernel(
            (15, 15), 2.6, angle, 7.0, 0.65, np.pi, ktype=cv2.CV_64F
        )
        response.append(
            cv2.filter2D(x, -1, kernel - kernel.mean(), borderType=cv2.BORDER_REFLECT)
        )
    g = np.max(response, axis=0)
    # Principal curvature from the largest eigenvalue of the symmetric
    # derivative of a normalized gradient field.
    gy, gx = np.gradient(gaussian_filter(x, 1.6))
    length = np.sqrt(gx**2 + gy**2 + 1e-8)
    xy, xx = np.gradient(gx / length)
    yy, yx = np.gradient(gy / length)
    eig = 0.5 * (xx + yy + np.hypot(xx - yy, xy + yx))
    return (
        lbp(a),
        (g > np.quantile(g, 0.8)).astype(np.float32),
        (eig > np.quantile(eig, 0.8)).astype(np.float32),
    )


def miura(a, b, border=4):
    if a.shape != b.shape or border < 1 or 2 * border >= min(a.shape):
        raise ValueError("Размеры сопоставления")
    core = a[border:-border, border:-border]
    overlap = np.rint(cv2.matchTemplate(b, core, cv2.TM_CCORR))
    mass = np.rint(cv2.matchTemplate(b, np.ones_like(core), cv2.TM_CCORR))
    return float(np.max(overlap / np.maximum(1, mass + core.sum())))


def compare(q, r):
    return (np.minimum(q[0], r[0]).sum(), miura(q[1], r[1]), miura(q[2], r[2]))


def similarities(rows, view, gallery):
    profiles = {}
    x = []
    for r in rows:
        if r.subject not in profiles:
            profiles[r.subject] = describe(gallery.templates[r.subject][view])
        image = read_frame(r.full if view == "full" else r.cropped)
        x.append(compare(describe(image), profiles[r.subject]))
    return np.asarray(x, dtype=float)


def fit_pairs(tr, dev, test, view, gallery):
    check_splits(tr, dev)
    x = similarities(tr, view, gallery)
    y = [r.label for r in tr]
    d = similarities(dev, view, gallery)
    candidates = []
    # Fit scaling, classifier, and each threshold before any test comparison.
    for scale in ("none", "minmax", "z"):
        state = normalize(x, scale)
        a = transform(x, state)
        state.update(svm(a, y))
        # Pooled-covariance Fisher direction with a small ridge.
        pos, neg = a[np.array(y) == 1], a[np.array(y) == 0]
        rot = np.vstack([pos - pos.mean(0), neg - neg.mean(0)])
        direction = np.linalg.solve(
            rot.T @ rot + 1e-6 * np.eye(3), pos.mean(0) - neg.mean(0)
        )
        funcs = {
            "min": lambda p: p.min(1),
            "max": lambda p: p.max(1),
            "sum": lambda p: p.sum(1),
            "fisher": lambda p, w=direction: p @ w,
            "lsvm": lambda p, h=state: np.einsum("ij,j->i", p, h["coef"])
            + h["bias"].item(),
        }
        if scale == "z":
            primary = state
        for rule, fun in funcs.items():
            th = calibration(dev, fun(transform(d, state)))
            candidates.append((scale, rule, state, fun, th))
    t = similarities(test, view, gallery)
    observations = []
    for rows, vals in ((tr, x), (dev, d), (test, t)):
        for r, v in zip(rows, vals, strict=True):
            observations.append(
                dict(
                    stage=view,
                    sample_id=r.sample_id,
                    subject=r.subject,
                    split=r.split,
                    presentation=r.presentation,
                    bona_fide=r.label,
                    attack_type=r.attack_type,
                    lbp=v[0],
                    gabor=v[1],
                    curvature=v[2],
                )
            )
    variants = []
    for scale, rule, state, fun, th in candidates:
        reps, z = group(test, fun(transform(t, state)))
        result = evaluate([r.label for r in reps], z, th, [r.attack_type for r in reps])
        variants.append(
            dict(
                stage=view,
                normalization=scale,
                fusion=rule,
                primary=int(scale == "z" and rule == "lsvm"),
                threshold=th,
                missed=result["confusion"][0][1],
                rejected=result["confusion"][1][0],
                acer=result["hter"],
            )
        )
    return primary, variants, observations
