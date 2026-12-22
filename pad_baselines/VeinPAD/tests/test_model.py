import numpy as np
import pytest
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from vein_pad.experiment import operating_points
from vein_pad.features import PROFILES
from vein_pad.metrics import eer, evaluate, select_threshold
from vein_pad.model import Detector, _folds, _vote, fit
from vein_pad.paired import paired_counts

y = np.tile([0, 1], 12)
groups = np.repeat(np.arange(4), 6)


def test_svm_against_sklearn():
    x = np.random.default_rng(8).normal(size=(24, 36)) + y[:, None] * 0.6
    probe = np.random.default_rng(9).normal(size=(7, 36))
    detector, audit = fit(x, y, method="debiasi", view="full", subjects=groups)
    assert len(audit["candidates"]) == 17 and audit["folds"] == 4
    s = StandardScaler().fit(x)
    svm = SVC(gamma=audit["gamma"], C=audit["C"]).fit(s.transform(x), y)
    a, b = detector.arrays["platt"]
    assert a > 0
    z = 2 * expit(a * svm.decision_function(s.transform(probe)) + b) - 1
    np.testing.assert_allclose(detector.scores(probe), z, atol=1e-10)


@pytest.mark.parametrize("profile", ["vera", "scut", "plus", "auto"])
def test_profile_columns(tmp_path, profile):
    x = np.random.default_rng(42).normal(size=(24, 4))
    m, meta = fit(x, y, method="haralick", view="full", subjects=groups, profile=profile)
    assert m.arrays["k"] == 9
    idx = PROFILES[meta["profile"]]
    np.testing.assert_array_equal(m.arrays["ref"], x[:, idx])
    assert len(meta["accuracy"]) == (3 if profile == "auto" else 0)
    m.save(tmp_path / "m")
    n = Detector.load(tmp_path / "m")
    np.testing.assert_array_equal(m.scores(x), n.scores(x))
    with pytest.raises(FileExistsError):
        m.save(tmp_path / "m")
    with pytest.raises(ValueError):
        n.scores(x[:, :3])


@pytest.mark.parametrize("k", [0, 2, 26, -1])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        _vote(np.ones((3, 1)), np.ones((24, 1)), y, k)


def test_vote_ties():
    x = np.zeros((5, 1))
    v = _vote(x, x, np.array([1, 0, 1, 0, 0]), 3)
    np.testing.assert_allclose(v, 1 / 3)


@pytest.mark.parametrize("logo", [True, False])
def test_independent_folds(logo):
    splits = _folds(y, groups, logo)
    assert sorted(i for _, va in splits for i in va) == list(range(24))
    for tr, va in splits:
        assert not set(groups[tr]) & set(groups[va])
    with pytest.raises(ValueError):
        _folds(y, np.zeros(24), logo)
    with pytest.raises(ValueError):
        _folds(y, y, logo)


@pytest.mark.parametrize("bad", ["method", "schema", "threshold", "ref", "k", "cols", "y"])
def test_model_rejects_corruption(tmp_path, bad):
    a = dict(
        method="haralick",
        schema=1,
        view="full",
        threshold=0.0,
        ref=np.zeros((24, 1)),
        y=y,
        cols=[0],
        k=9,
    )
    a[bad] = dict(
        method="wrong",
        schema=10,
        threshold=np.nan,
        ref=np.zeros((24, 9)),
        k=10,
        cols=[6],
        y=np.ones(24),
    )[bad]
    path = tmp_path / "bad.npz"
    np.savez(path, **a)
    with pytest.raises(ValueError):
        Detector.load(path)


def test_pickle_refusal(tmp_path):
    np.savez(tmp_path / "unsafe.npz", schema=np.array([{}], dtype=object))
    with pytest.raises(ValueError):
        Detector.load(tmp_path / "unsafe.npz")


def test_curve_and_threshold():
    labels = [0, 0, 1, 1]
    z = [-2, 0.5, 0.5, 1]
    r = evaluate(labels, z, 0.5, ["a", "b", "", ""])
    assert r["confusion"] == [[1, 1], [0, 2]] and r["apcer_worst"] == 1
    assert r["hter"] == 0.25 and eer(labels, z) == 0.25
    assert select_threshold(labels, z) == 0.75
    p = operating_points(labels, z)
    assert p["bpcer0"] == p["bpcer1000"] == 0.5
    assert p["apcer_resolution"] == 0.5
    assert eer(labels, [0] * 4) == 0.5


@pytest.mark.parametrize(
    "labels,z", [([1], [1]), ([0, 1], [0]), ([0, 1], [0, np.nan]), ([0, 2], [0.0, 1.0])]
)
def test_bad_stats(labels, z):
    with pytest.raises(ValueError):
        select_threshold(labels, z)


def test_pairs_with_equal_total():
    a = {"a": ("1", 0, 1), "b": ("2", 0, 0), "c": ("2", 1, 1)}
    b = {"a": ("1", 0, 0), "b": ("2", 0, 1), "c": ("2", 1, 1)}
    p = paired_counts("x", a, b)[0]
    assert p["wrong_full_only"] == p["wrong_cropped_only"] == 1
    assert p["error_delta_pp"] == 0 and p["subjects_with_changes"] == 2
