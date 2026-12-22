from pathlib import Path

import numpy as np
import pytest
from scipy.signal import correlate2d

from tome_pad.assets import load_banks, verify
from tome_pad.features import (
    HP,
    bsif,
    dimension,
    equalize_bob,
    extract,
    fsbe,
    lpq,
    monogenic,
    residual_lbp,
    wld,
)
from tome_pad.reference import compare_examples, replay

rng = np.random.default_rng(20261220)
img = rng.integers(1, 256, (39, 63), dtype=np.uint8)
cache = Path(".cache")


def test_bob_histogram():
    x = np.tile(np.array([0, 5, 5, 10, 20, 20, 20, 20, 20], dtype=np.uint8), (8, 3))
    np.testing.assert_array_equal(equalize_bob(x)[0, :4], [0, 63, 63, 95])
    assert fsbe(np.zeros_like(x)) == 0


@pytest.mark.parametrize(
    "bad",
    [img.astype(float), img[:5], img[:, :20], img[..., None], img.astype(np.uint16)],
)
def test_bad_input(bad):
    with pytest.raises(ValueError):
        fsbe(bad)


@pytest.mark.parametrize("w", [62, 63])
def test_fsbe_direct_dft(w):
    x = img[:, :w]
    h = x.shape[0]

    def dft(n):
        pos = np.arange(n)
        return np.exp(-2j * np.pi * np.outer(pos, pos) / n) / np.sqrt(n)

    spectrum = np.fft.fftshift(dft(h) @ (equalize_bob(x) / 255) @ dft(w))
    expected = np.mean(
        np.log10(abs(spectrum[:, w // 2 - 9 : w // 2 + 11]) ** 2).mean(axis=1) > -3
    )
    assert fsbe(x) == expected


def test_direction_histogram():
    x = np.tile((120 + 60 * np.sin(np.arange(64) * np.pi / 4)).astype("uint8"), (64, 1))
    a = monogenic(x).reshape(3, 36)
    b = monogenic(np.ascontiguousarray(x.T)).reshape(3, 36)
    assert a[1, 0] + a[1, 35] > 0.999
    assert b[1, 18] + b[1, 17] > 0.999
    assert np.allclose(a.sum(1), 1)
    assert not np.any(monogenic(np.full_like(x, 80)))


def test_residual_circular_reference():
    r = correlate2d(img.astype(float), HP, mode="valid")
    codes = []
    for y in range(1, len(r) - 1):
        for x in range(1, r.shape[1] - 1):
            code = 0
            for k in range(8):
                a = np.pi * k / 4
                yy, xx = y - np.sin(a), x + np.cos(a)
                iy, ix = min(int(yy), r.shape[0] - 2), min(int(xx), r.shape[1] - 2)
                dy, dx = yy - iy, xx - ix
                z = (1 - dy) * ((1 - dx) * r[iy, ix] + dx * r[iy, ix + 1]) + dy * (
                    (1 - dx) * r[iy + 1, ix] + dx * r[iy + 1, ix + 1]
                )
                code += int(z >= r[y, x] - 1e-9) << k
            codes.append(code)
    assert np.allclose(
        residual_lbp(img), np.bincount(codes, minlength=256) / len(codes)
    )


def test_lpq_direct_patches():
    from numpy.lib.stride_tricks import sliding_window_view

    patches = sliding_window_view(img, (7, 7))
    spectrum = np.fft.fft2(np.fft.ifftshift(patches, axes=(-2, -1)), axes=(-2, -1))
    codes = np.zeros(patches.shape[:2], dtype=int)
    for k, (u, v) in enumerate([(1, 0), (0, 1), (1, 1), (1, -1)]):
        z = spectrum[..., v, u]
        codes += (z.real >= -1e-10) * (2**k) + (z.imag >= -1e-10) * (2 ** (k + 4))
    np.testing.assert_allclose(
        lpq(img), np.bincount(codes.ravel(), minlength=256) / codes.size
    )


def test_wld_zero():
    out = wld(np.zeros_like(img))
    assert out.size == 960 and out[60] == 1
    assert residual_lbp(np.full_like(img, 100))[255] == 1


@pytest.mark.parametrize(
    "m,v,dim",
    [
        ("idiap", "full", 1),
        ("guc", "cropped", 4864),
        ("blab", "full", 108),
        ("grip", "cropped", 256),
        ("grip", "full", 1216),
    ],
)
def test_dimensions(m, v, dim):
    assert dimension(m, v) == dim
    if m == "guc":
        with pytest.raises(ValueError):
            extract(img, "guc", v)
    else:
        assert extract(img, m, v).shape == (dim,)


def test_fail_closed_assets():
    with pytest.raises(ValueError):
        verify("bsif", b"1234")


@pytest.mark.skipif(
    not (cache / "bsif.zip").exists(), reason="Requires python -m tome_pad fetch bsif"
)
def test_published_bsif():
    banks = load_banks(cache / "bsif.zip")
    for mat in banks:
        code = np.zeros_like(img, dtype=int)
        for k in np.moveaxis(mat, 2, 0):
            code = code * 2 + (correlate2d(img, k, boundary="wrap", mode="same") > 0)
        expected = np.bincount(code.ravel(), minlength=2 ** mat.shape[-1]) / img.size
        np.testing.assert_allclose(expected, bsif(img, mat))
    assert extract(img, "guc", "cropped", banks).shape == (4864,)


@pytest.mark.skipif(
    not (cache / "scores.zip").exists(),
    reason="Requires python -m tome_pad fetch scores",
)
def test_historical_metrics(tmp_path):
    r = replay(cache, tmp_path / "contest.csv")
    match = [row["matches"] for row in r if row["dev_rule"] == "min_hter"]
    assert sum(match) == len(match) == 8
    assert [row["test_hter_pct"] for row in r if not row["matches"]] == [19.0]


@pytest.mark.skipif(
    not (cache / "scores.zip").exists()
    or len(list((cache / "vera").glob("*/*/029_*.png"))) != 16,
    reason="Optional published subject 029 documentation images",
)
def test_vera029(tmp_path):
    r = compare_examples(cache / "vera", cache, tmp_path / "examples.csv")
    assert len(r) == 16 and all(t["match"] for t in r)
    assert sum(t["roi_origin_49"] is True for t in r) == 8
    shifts = [
        abs(t["score_shifted_1px"] - t["calculated"])
        for t in r
        if t["view"] == "cropped"
    ]
    assert sum(x > 1e-10 for x in shifts) == 7
    assert max(shifts) == pytest.approx(7 / 150)
