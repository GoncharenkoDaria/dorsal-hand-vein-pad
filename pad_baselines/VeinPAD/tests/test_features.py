import numpy as np
import pytest
from PIL import Image
from threadpoolctl import threadpool_limits

from vein_pad.features import (
    aggd,
    bow,
    check_frame,
    dense_sift,
    dictionary,
    glcm,
    haralick,
    haralick_stats,
    nss,
    read_frame,
    vector,
)


def test_reference_nss_opencv_contrib_411():
    a = np.random.default_rng(42).integers(256, size=(110, 120), dtype=np.uint8)
    # Independent output of cv2.quality.QualityBRISQUE_computeFeatures(a).
    ref = [
        10.0,
        0.807127,
        1.536,
        -0.137647,
        0.732985,
        0.458927,
        1.556,
        -0.127640,
        0.713971,
        0.461837,
        1.438,
        -0.054617,
        0.657845,
        0.546729,
        1.435,
        -0.066946,
        0.676509,
        0.539679,
        3.477,
        0.794449,
        1.042,
        -0.204216,
        0.743185,
        0.331969,
        1.007,
        -0.209719,
        0.764314,
        0.334290,
        0.970,
        -0.056081,
        0.626337,
        0.506215,
        0.945,
        -0.041861,
        0.632551,
        0.540609,
    ]
    np.testing.assert_allclose(nss(a), ref, atol=2e-6, rtol=0)


@pytest.mark.parametrize("val", [np.zeros(12), np.arange(12), -np.arange(12), np.array([-2, 0, 2])])
def test_aggd_symmetry(val):
    s, m, left, right = aggd(val)
    assert 0.2 <= s <= 10
    np.testing.assert_allclose(aggd(-val), [s, -m, right, left])


@pytest.mark.parametrize("shape", [(16, 16), (23, 33), (21, 26), (52, 31)])
def test_odd_edges(shape):
    a = np.random.default_rng(5).integers(256, size=shape, dtype="uint8")
    assert nss(a).shape == (36,)
    assert haralick(a).shape == (4,)
    assert dense_sift(a).shape == ((shape[0] // 3) * (shape[1] // 3), 128)
    assert np.isfinite(np.r_[nss(a), haralick(a)]).all()


@pytest.mark.parametrize("d", [1, 2, 3])
def test_glcm_bruteforce(d):
    x = np.random.default_rng(10).integers(7, size=(17, 21), dtype="uint8")
    expected = np.zeros((256, 256))
    for (r, c), v in np.ndenumerate(x):
        for i in (-d, 0, d):
            for j in (-d, 0, d):
                if (i or j) and 0 <= r + i < 17 and 0 <= c + j < 21:
                    expected[v, x[r + i, c + j]] += 1
    np.testing.assert_array_equal(glcm(x, d), expected / expected.sum())
    np.testing.assert_array_equal(glcm(x, d), glcm(np.rot90(x), d))


@pytest.mark.parametrize(
    "p,ref",
    [
        ([[0.5, 0], [0, 0.5]], (1, 1, -1)),
        ([[0, 0.5], [0.5, 0]], (-1, 1, -1)),
        ([[0.25, 0.25], [0.25, 0.25]], (0, 2, 0)),
        ([[1, 0], [0, 0]], (0, 0, 0)),
    ],
)
def test_analytic(p, ref):
    np.testing.assert_allclose(haralick_stats(p), ref, atol=1e-12)


@pytest.mark.parametrize("d", [0, -1, 1.2, 20])
def test_bad_stride(d):
    with pytest.raises(ValueError):
        glcm(np.arange(20 * 20).reshape(20, 20).astype("uint8"), d)


def test_vocabulary_and_histogram():
    words = np.tile(np.arange(9)[:, None], (1, 128)).astype("float32")
    desc = words[[0, 0, 3, 7, 8]]
    np.testing.assert_allclose(bow(desc, words), [0.4, 0, 0, 0.2, 0, 0, 0, 0.2, 0.2])
    with threadpool_limits(limits=1):
        centres = dictionary(np.repeat(words, 3, axis=0))
        np.testing.assert_allclose(np.sort(centres[:, 0]), np.arange(9), atol=1e-5)
    with pytest.raises(ValueError):
        dictionary(np.zeros((40, 128)))
    with pytest.raises(ValueError):
        bow(desc, words[:8])
    with pytest.raises(ValueError):
        vector(desc, "sift")


@pytest.mark.parametrize(
    "img",
    [
        np.zeros((20, 30), "uint8"),
        np.zeros((30, 33), "uint16"),
        np.ones((30, 30, 3), "uint8"),
        np.arange(144).reshape(12, 12).astype("uint8"),
    ],
)
def test_bad_image(img):
    with pytest.raises(ValueError):
        check_frame(img)


def test_reject_color(tmp_path):
    p = tmp_path / "color.png"
    Image.new("RGB", (64, 64)).save(p)
    with pytest.raises(ValueError):
        read_frame(p)
