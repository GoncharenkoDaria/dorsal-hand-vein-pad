import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from qiu_pad.features import (Config, SCHEMES, U2, _adjoint, _grad, block_histograms,
                              decompose, extract, extract_many, lbp_codes, widths)


def frame():
    return np.random.default_rng(42).integers(0, 256, (33, 37), dtype=np.uint8)


def test_discrete_adjoint():
    rng = np.random.default_rng(4)
    x, p, q = rng.normal(size=(3, 5, 6))
    p[:, -1] = 0
    q[-1, :] = 0
    dx, dy = _grad(x)
    assert np.sum(dx*p + dy*q) == pytest.approx(np.sum(x*_adjoint(p, q)))


@pytest.mark.parametrize("a,b,val", [(0, 100, [12, 88]), (50, 40, [45, 45]),
                                      (200, 200, [200, 200]), (200, 140, [188, 152])])
def test_exact_two_pixel_minimum(a, b, val):
    # ROF solution on two pixels is soft thresholding of their difference.
    for arr in (np.array([[a,b]], np.uint8), np.array([[a],[b]], np.uint8)):
        u, n, meta = decompose(arr, Config(tolerance=1e-10))
        np.testing.assert_allclose(u.ravel(), val, atol=1e-6)
        np.testing.assert_allclose(u+n, arr)
        assert meta["converged"]


def test_reconstruction_and_certificate():
    x = frame()
    s, n, diag = decompose(x)
    np.testing.assert_allclose(s+n, x, atol=1e-10)
    assert n.min() < 0 < n.max() and abs(n.mean()) < 1e-12
    assert diag["relative_gap"] <= Config().tolerance
    def tv(t):
        return np.hypot(*_grad(t)).sum()
    assert tv(s)+np.sum(n*n)/24 <= tv(x.astype(float))
    assert np.std(decompose(x, Config(weight=24))[1]) > np.std(n)


def test_exhausted_solver_is_reported():
    assert not decompose(frame(), Config(max_iter=1, tolerance=1e-12))[2]["converged"]
    with pytest.raises(ValueError, match="TV"):
        extract(frame(), cfg=Config(max_iter=1, tolerance=1e-12))


def test_figure_three_bit_order():
    # Fig. 3 gives eight sampled neighbour values. Place them at the actual
    # bilinear support of eight points at R=3 and check the printed code.
    x = np.zeros((7, 7))
    x[3,3] = 52
    x[:2,:2], x[0,3], x[:2,-2:], x[3,-1] = 25, 43, 97, 36
    x[-2:,-2:], x[-1,3], x[-2:,:2], x[3,0] = 73, 84, 15, 61
    assert lbp_codes(x, 3).item() == 0b10110100


@pytest.mark.parametrize("radius", [1, 2, 3, 5])
def test_lbp_matches_independent_sampler(radius):
    a = frame().astype(float)
    r = radius
    y, x = np.mgrid[r:a.shape[0]-r, r:a.shape[1]-r]
    expected = np.zeros_like(y)
    for k in range(8):
        theta = np.pi/4 * (k-3)
        coords = [y+np.round(r*np.sin(theta), 13), x+np.round(r*np.cos(theta), 13)]
        values = map_coordinates(a, coords, order=1, prefilter=False)
        expected += (values >= a[y, x]) * 2**k
    np.testing.assert_array_equal(lbp_codes(a, r), expected)
    assert np.all(lbp_codes(a*0+0.13, r) == 255)


def test_u2_is_orientation_preserving():
    assert len(set(U2)) == 59
    assert (U2 == 58).sum() == 198
    assert U2[1] != U2[2] and U2[0b10000001] != 58 and U2[0b10101010] == 58


@pytest.mark.parametrize("name,n", zip(SCHEMES, [59,59,236,236,118,472,590,236]))
def test_widths_and_block_mass(name, n):
    x = extract(frame(), name)
    assert len(x) == n == sum(widths(name))
    np.testing.assert_allclose(x.reshape(-1,59).sum(axis=1), 1)


def test_channel_order_and_baseline():
    a = frame()
    result, _ = extract_many(a, tuple(SCHEMES))
    np.testing.assert_equal(result["qiu"], np.r_[result["structure2"], result["noise2"]])
    np.testing.assert_equal(result["alltv"], np.r_[result["structure1"], result["structure2"],
                                                result["noise1"], result["noise2"]])
    raw, diag = extract_many(a, ["raw2"])
    assert diag is None
    np.testing.assert_equal(raw["raw2"], block_histograms(a, 2))
    assert len(extract(a, cfg=Config(coding="raw"))) == 2048


@pytest.mark.parametrize("x", [np.zeros((2,2)), np.zeros((20,30), np.uint8),
                                np.ones((33,27,3), np.uint8), np.arange(60, dtype=np.uint8).reshape(6,10),
                                np.ones((15,18),np.uint16), np.array([])])
def test_bad_input(x):
    with pytest.raises(ValueError):
        extract(x)


@pytest.mark.parametrize("kw", [dict(weight=0), dict(coding="bad"), dict(radius=0),
                                 dict(max_iter=0), dict(tolerance=np.nan)])
def test_bad_parameters(kw):
    with pytest.raises(ValueError):
        Config(**kw)
