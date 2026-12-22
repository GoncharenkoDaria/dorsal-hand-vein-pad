import numpy as np
import pytest
from sklearn.svm import SVC

from tome_pad.features import dimension
from tome_pad.metrics import eer, evaluate, select_threshold
from tome_pad.model import Detector, fit, intersection


def test_rates_and_ties():
    x = evaluate(
        [0, 0, 0, 1, 1], [0.5, 0.4, 0.7, 0.5, 0.1], 0.5, ["a", "a", "b", "", ""]
    )
    assert x["confusion"] == [[1, 2], [1, 1]]
    assert x["apcer_pooled"] == pytest.approx(2 / 3)
    assert x["apcer_by_type"]["a"] == {"apcer": 0.5, "n": 2, "missed": 1}
    assert x["apcer_worst"] == 1 and x["bpcer"] == 0.5
    assert x["hter"] == pytest.approx(7 / 12)
    assert eer([0, 1], [0.4, 0.4]) == 0.5
    assert eer([0, 1], [0.6, 0.2]) == 1
    assert eer([0, 1], [0.2, 0.6]) == 0


@pytest.mark.parametrize(
    "labels,scores",
    [([0], [0]), ([0, 1], [0, np.nan]), ([0, 1], [1]), ([0, 2], [0.4, 0.1])],
)
def test_bad_labels(labels, scores):
    with pytest.raises(ValueError):
        select_threshold(labels, scores)


def test_threshold_and_min_hter():
    assert select_threshold([0, 0, 1, 1], [0.1, 0.2, 0.4, 0.5]) == pytest.approx(0.3)
    for i in range(25):
        rng = np.random.default_rng(i)
        s = rng.integers(0, 7, 17)
        y = [0] * 7 + [1] * 10
        t = select_threshold(y, s, "min_hter")
        loss = evaluate(y, s, t)["hter"]
        assert loss == pytest.approx(min(evaluate(y, s, j)["hter"] for j in range(8)))


@pytest.mark.parametrize(
    "m,v",
    [(m, v) for m in ("idiap", "guc", "blab", "grip") for v in ("full", "cropped")],
)
def test_fit_reload_and_independent_inference(tmp_path, m, v):
    rng = np.random.default_rng(42)
    x = rng.random((16, dimension(m, v)))
    y = np.array([0, 1] * 8)
    d = fit(m, v, x[:8], y[:8], C=0.7)
    d.calibrate(y[8:12], d.scores(x[8:12]))
    file = tmp_path / "model.npz"
    d.save(file)
    restored = Detector.load(file)
    assert d.threshold == restored.threshold
    np.testing.assert_allclose(restored.scores(x), d.scores(x), atol=1e-10)
    np.testing.assert_allclose(
        d.scores(x[12:]), [d.scores(q[None, :])[0] for q in x[12:]], atol=1e-10
    )
    if m == "blab":
        ref = np.minimum(x[:, None], x[None, :8]).sum(axis=2)
        np.testing.assert_allclose(intersection(x, x[:8]), ref)
        svm = SVC(kernel="precomputed", C=0.7).fit(ref[:8], y[:8])
        np.testing.assert_allclose(d.scores(x), svm.decision_function(ref), atol=1e-5)
    if m == "grip":
        svm = SVC(kernel="linear", C=0.7).fit(x[:8], y[:8])
        np.testing.assert_allclose(d.scores(x), svm.decision_function(x), atol=1e-10)
    if m == "guc":
        preds = []
        for block in np.split(x, [256, 768], axis=1):
            z = (
                SVC(kernel="linear", C=0.7)
                .fit(block[:8], y[:8])
                .decision_function(block)
            )
            preds.append((z - z[:8].min()) / np.ptp(z[:8]))
        np.testing.assert_allclose(d.scores(x), np.sum(preds, axis=0), atol=1e-9)


def test_decidability():
    from tome_pad.metrics import decidability

    assert decidability([0, 0, 1, 1], [0.0, 2.0, 4.0, 6.0]) == pytest.approx(
        4 / np.sqrt(2)
    )
    assert decidability([0, 0, 1], [0, 2, 4]) is None
    assert decidability([0, 0, 1, 1], [0, 0, 1, 1]) is None
