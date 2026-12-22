import numpy as np
import pytest
from sklearn.svm import SVC
from sklearn.preprocessing import MinMaxScaler

from qiu_pad.features import SCHEMES, widths
from qiu_pad.metrics import eer, evaluate, select_threshold
from qiu_pad.model import Detector, fit, paper_subset


def toy(name="qiu"):
    x = np.random.default_rng(5).normal(size=(30, sum(widths(name))))
    x[:, 2] = 0
    y = np.arange(30) % 2
    return x, y, np.arange(30)//6


def test_independent_sklearn_cascade():
    x, y, _ = toy()
    ix = paper_subset(y, 2805)
    assert len(ix) == 24
    x[np.setdiff1d(np.arange(30), ix)[0], 4] = 2e4
    m, audit = fit(x, y)
    assert audit["first_level_train_rows"] == ix.tolist()
    assert audit["second_level_size"] == 30
    z = MinMaxScaler().fit(x[ix]).transform(x)
    margins = np.column_stack([SVC(kernel="linear", tol=1e-6).fit(a[ix], y[ix]).decision_function(a)
                               for a in np.hsplit(z, 2)])
    np.testing.assert_allclose(m.margins(x), margins, atol=1e-6)
    expected = SVC(kernel="linear", tol=1e-6).fit(margins, y).decision_function(margins)
    np.testing.assert_allclose(m.scores(x), expected, atol=2e-5)


def test_oof_cannot_see_held_out_people():
    x, y, g = toy()
    m, audit = fit(x, y, protocol="oof", subjects=g)
    folds = audit["held_out_train_subjects"]
    assert sorted(s for f in folds for s in f) == sorted(set(g))
    meta = np.empty((len(x), 2))
    for fold in folds:
        held = np.isin(g, fold)
        z = MinMaxScaler().fit(x[~held]).transform(x)
        for k, a in enumerate(np.hsplit(z, 2)):
            meta[held, k] = SVC(kernel="linear", tol=1e-6).fit(
                a[~held], y[~held]).decision_function(a[held])
    svm = SVC(kernel="linear", tol=1e-6).fit(meta, y)
    np.testing.assert_allclose(m.final_w, svm.coef_[0], atol=1e-5)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_safe_roundtrip(tmp_path, scheme):
    x, y, _ = toy(scheme)
    m, audit = fit(x, y, scheme=scheme, view="cropped")
    path = tmp_path / "test.npz"
    with pytest.raises(ValueError):
        m.save(path)
    m.threshold = .17
    m.save(path)
    with pytest.raises(FileExistsError):
        m.save(path)
    d = Detector.load(path)
    assert (d.threshold, d.view, d.scheme) == (.17, "cropped", scheme)
    np.testing.assert_allclose(m.scores(x), d.scores(x))
    assert audit["second_level_size"] == (30 if len(widths(scheme)) == 2 else 0)


@pytest.mark.parametrize("kw", [dict(C=0), dict(C=np.nan), dict(protocol="bad"),
                                 dict(protocol="oof"), dict(view="x")])
def test_reject_bad_model(kw):
    x, y, _ = toy()
    with pytest.raises(ValueError):
        fit(x, y, **kw)


def test_invalid_data_or_weights(tmp_path):
    x, y, _ = toy()
    m, _ = fit(x, y)
    m.level1[1][0] = 0
    m.threshold = 0
    with pytest.raises(ValueError):
        m.save(tmp_path/"bad.npz")
    with pytest.raises(ValueError):
        fit(x, np.ones_like(y))
    with pytest.raises(ValueError):
        fit(x[:2], y[:2])
    x[0,0] = np.inf
    with pytest.raises(ValueError):
        fit(x, y)


def test_rates_and_ties():
    y = [0,0,1,1]
    z = [-2,1,1,3]
    assert eer(y, z) == pytest.approx(.25)
    assert select_threshold(y, z) == 2
    m = evaluate(y, z, 1, ["one", "two", "", ""])
    assert m["confusion"] == [[1,1],[0,2]]
    assert m["apcer_worst"] == 1 and m["hter"] == .25
    assert eer(y, [1]*4) == .5
    assert select_threshold(y, [-1,-1,1,1]) == 0
