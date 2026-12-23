"""Qiu et al. (2018), sections III and V.A. No resizing or contrast enhancement."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

# One tuple entry per first-level classifier. In All, combine grids per component.
SCHEMES = {
    "noise1": (("n1",),),
    "structure1": (("s1",),),
    "noise2": (("n2",),),
    "structure2": (("s2",),),
    "tv1": (("s1",), ("n1",)),
    "qiu": (("s2",), ("n2",)),
    "alltv": (("s1", "s2"), ("n1", "n2")),
    "raw2": (("o2",),),
}
VIEWS = ("full", "cropped")


@dataclass(frozen=True)
class Config:
    weight: float = 12.0
    radius: int = 3
    coding: str = "u2"
    max_iter: int = 600
    tolerance: float = 0.0005

    def __post_init__(self):
        if self.coding not in ("u2", "raw") or type(self.radius) is not int or not 1 <= self.radius <= 8:
            raise ValueError("Expected u2/raw coding and an integer radius from 1 to 8")
        if type(self.max_iter) is not int or self.max_iter < 1:
            raise ValueError("max_iter must be positive")
        if not (0 < self.weight < np.inf and 0 < self.tolerance < 1):
            raise ValueError("Invalid TV configuration")

    @property
    def bins(self):
        return 59 if self.coding == "u2" else 256


def check_frame(x):
    if not isinstance(x, np.ndarray) or x.ndim != 2 or x.dtype != np.uint8 or not x.size:
        raise ValueError("Ожидается один непустой ИК-канал uint8, размер H×W")
    return x


def read_frame(path: str | Path):
    with Image.open(path) as im:
        if im.mode != "L" or getattr(im, "n_frames", 1) != 1:
            raise ValueError(f"{path}: нужен один 8-битный кадр в оттенках серого")
        return check_frame(np.asarray(im))


def _adjoint(px, py):
    """Adjoint of forward differences with zero normal derivative at the border."""
    z = -px - py
    z[:, 1:] += px[:, :-1]
    z[1:, :] += py[:-1, :]
    return z


def _grad(x):
    gx = np.zeros_like(x)
    gy = np.zeros_like(x)
    np.subtract(x[:, 1:], x[:, :-1], out=gx[:, :-1])
    np.subtract(x[1:, :], x[:-1, :], out=gy[:-1, :])
    return gx, gy


def decompose(image, cfg=Config()):
    """ROF dual projected FISTA. Return structure, signed residual and certificate.

    Equivalent to eq. (2) times lambda. For feasible p, u = x - D.T p,
    primal minus dual equals lambda * TV(u) - <u, D.T p>.
    """
    x = check_frame(image).astype(np.float64)
    px, py = np.zeros_like(x), np.zeros_like(x)
    ax, ay = px, py
    t = 1.0
    for step in range(1, cfg.max_iter + 1):
        gx, gy = _grad(x - _adjoint(ax, ay))
        qx, qy = ax + 0.125 * gx, ay + 0.125 * gy
        scale = np.maximum(1.0, np.sqrt(qx*qx + qy*qy) / cfg.weight)
        qx /= scale
        qy /= scale
        if step % 10 == 0 or step == cfg.max_iter:
            noise = _adjoint(qx, qy)
            u = x - noise
            dx, dy = _grad(u)
            penalty = cfg.weight * np.sqrt(dx*dx + dy*dy).sum()
            objective = 0.5 * (noise*noise).sum() + penalty
            gap = max(0.0, float(penalty - (u*noise).sum())) / max(1.0, float(objective))
            if gap <= cfg.tolerance or step == cfg.max_iter:
                return u, noise, dict(iterations=step, relative_gap=gap,
                                      converged=gap <= cfg.tolerance)
        t2 = (1 + np.sqrt(1 + 4*t*t)) / 2
        beta = (t - 1) / t2
        ax, ay = qx + beta*(qx-px), qy + beta*(qy-py)
        px, py, t = qx, qy, t2


def _uniform_lut():
    # 58 distinct orientation-preserving uniform patterns and one other bin.
    codes = np.arange(256)
    bits = (codes[:, None] >> np.arange(8)) & 1
    uniform = np.count_nonzero(bits != np.roll(bits, 1, axis=1), axis=1) <= 2
    table = np.full(256, 58, dtype=np.uint8)
    table[uniform] = np.arange(58)
    return table


U2 = _uniform_lut()


def lbp_codes(block, radius=3):
    """8 circular neighbours, bit 0 at top left, clockwise. Valid centres only."""
    a = np.asarray(block, dtype=np.float64)
    r = radius
    if (type(r) is not int or r < 1 or a.ndim != 2 or min(a.shape) <= 2*r
            or not np.isfinite(a).all()):
        raise ValueError(f"Каждый блок должен содержать минимум {2*r+1} × {2*r+1} пикселей")
    c = a[r:-r, r:-r]
    h, w = c.shape
    code = np.zeros((h, w), dtype=np.uint8)
    d = r / np.sqrt(2.0)
    # Interpolate differences relative to the centre so constant blocks give 255.
    for bit, (y, x) in enumerate(((-d,-d),(-r,0),(-d,d),(0,r),(d,d),(r,0),(d,-d),(0,-r))):
        iy, ix = int(np.floor(y)), int(np.floor(x))
        fy, fx = y-iy, x-ix
        delta = np.zeros_like(c)
        for j, wy in ((0, 1-fy), (1, fy)):
            for i, wx in ((0, 1-fx), (1, fx)):
                if wy*wx:
                    top, left = r+iy+j, r+ix+i
                    delta += (wy*wx) * (a[top:top+h, left:left+w] - c)
        code |= (delta >= 0).astype(np.uint8) << bit
    return code


def block_histograms(component, grid, cfg=Config()):
    """Form LBP inside each block. np.array_split preserves odd edge pixels."""
    if grid not in (1, 2):
        raise ValueError("grid must be 1 or 2")
    histograms = []
    for row in np.array_split(component, grid, axis=0):
        for block in np.array_split(row, grid, axis=1):
            codes = lbp_codes(block, cfg.radius)
            if cfg.coding == "u2":
                codes = U2[codes]
            histograms.append(np.bincount(codes.ravel(), minlength=cfg.bins) / codes.size)
    return np.concatenate(histograms)


def widths(scheme="qiu", cfg=Config()):
    if scheme not in SCHEMES:
        raise ValueError(f"Неизвестный вариант {scheme}")
    return tuple(sum(int(key[1])**2 * cfg.bins for key in group)
                 for group in SCHEMES[scheme])


def extract_many(image, schemes=("qiu",), cfg=Config()):
    """Use one TV decomposition per image, even for the full Table V study."""
    a = check_frame(image)
    if np.ptp(a) == 0:
        raise ValueError("Однотонный кадр не позволяет оценить предъявление")
    if not schemes or not set(schemes) <= SCHEMES.keys():
        raise ValueError("Unknown or empty scheme list")
    needed = {k for s in schemes for g in SCHEMES[s] for k in g}
    size = max(int(k[1]) for k in needed) * (2*cfg.radius + 1)
    if min(a.shape) < size:
        raise ValueError(f"Слишком маленькое изображение, минимум {size} × {size}")
    components = {"o": a}
    diagnostics = None
    if needed - {"o2"}:
        components["s"], components["n"], diagnostics = decompose(a, cfg)
    bank = {k: block_histograms(components[k[0]], int(k[1]), cfg) for k in sorted(needed)}
    return {s: np.concatenate([bank[k] for g in SCHEMES[s] for k in g])
            for s in schemes}, diagnostics


def extract(image, scheme="qiu", cfg=Config()):
    vectors, check = extract_many(image, (scheme,), cfg)
    if check and not check["converged"]:
        raise ValueError("TV не сошёлся, увеличьте max_iter")
    return vectors[scheme]
