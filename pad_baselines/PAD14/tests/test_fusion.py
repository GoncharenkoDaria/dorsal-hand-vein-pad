import numpy as np
from PIL import Image
import pytest
from pad14.fusion import (
    synthetic_refs,
    validate_gallery,
    describe,
    compare,
    miura,
    fingerprint,
    enrolled,
    fit_pairs,
)
from pad14.classifiers import normalize, transform
from pad14.dataset import prepare, context, split
from pad14.fusion import gallery_for
from pad14.__main__ import predict
from pad14.runner import save


def test_independent_gallery():
    a = list(synthetic_refs())
    b = list(synthetic_refs(capture_seed=0))
    assert len(a) == len(b) == 12
    assert all(
        w == q and not np.array_equal(x, z) for (w, x, _), (q, z, _) in zip(a, b)
    )
    c = validate_gallery(a, {s for s, _, _ in a}, set())
    assert len(c.templates) == 12 and c.templates["s10"]["raw"].shape == (80, 80)
    assert (
        c.signature == validate_gallery(reversed(a), set(c.templates), set()).signature
    )


def test_repeated_reference_rejected():
    ref = next(synthetic_refs())
    with pytest.raises(ValueError):
        validate_gallery([ref, ref], {"s00"}, set())
    with pytest.raises(ValueError):
        validate_gallery([ref], {"s00", "s01"}, set())
    with pytest.raises(ValueError):
        validate_gallery([ref, ("s01", ref[1], ref[2])], {"s00", "s01"}, set())


def test_probe_not_allowed_as_reference():
    who, a, box = next(synthetic_refs())
    with pytest.raises(ValueError):
        validate_gallery([(who, a, box)], {who}, {fingerprint(a)})
    with pytest.raises(ValueError):
        validate_gallery([(who, a, box)], {who}, {fingerprint(a[8:88, 24:104])})


def test_reference_csv(tmp_path):
    who, a, box = next(synthetic_refs())
    Image.fromarray(a).save(tmp_path / "ref.png")
    p = tmp_path / "gallery.csv"
    p.write_text("subject,full,roi\ns00,ref.png,24 8 80 80\n", "utf8")
    gal = validate_gallery(enrolled(p), {who}, set())
    assert np.array_equal(gal.templates[who]["full"], a)
    p.write_text("subject,full,roi\ns00,../ref.png,24 8 80 80\n", "utf8")
    with pytest.raises(ValueError):
        list(enrolled(p))


def test_pair_features_and_shift():
    _, a, _ = next(synthetic_refs())
    d = describe(a)
    np.testing.assert_allclose(compare(d, d), [1, 0.5, 0.5], atol=1e-6)
    b = np.roll(d[1], 2, axis=0)
    assert miura(d[1], b) == pytest.approx(0.5)


@pytest.mark.parametrize("scale", ["none", "z", "minmax"])
def test_normalization(scale):
    x = np.array([[1.0, 2.0, 3.0], [1.0, 6.0, 7.0]])
    params = normalize(x, scale)
    z = transform(np.array([[1, 8, 2]]), params)
    assert np.isfinite(z).all()
    assert z[0, 1] == {"none": 8, "minmax": 1.5, "z": 2}[scale]


def test_primary_does_not_depend_on_test_labels(tmp_path):
    from dataclasses import replace

    path = tmp_path / "run"
    prepare(path)
    cfg, _, _, parts = context(path)
    g = gallery_for(path, cfg, parts)
    tr, dev, test = [split(parts["raw"], s) for s in ("train", "dev", "test")]
    flip = [
        replace(s, label=1 - s.label, attack_type="other" if s.label else "")
        for s in test
    ]
    a, t, _ = fit_pairs(tr, dev, test, "raw", g)
    b, u, _ = fit_pairs(tr, dev, flip, "raw", g)
    assert len(t) == 15 and sum(r["primary"] for r in t) == 1
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    assert [r["threshold"] for r in t] == [r["threshold"] for r in u]
    assert [r["missed"] for r in t] != [r["missed"] for r in u]


def test_predict_always_requires_reference(tmp_path):
    p = tmp_path / "m.npz"
    state = dict(
        coef=np.ones(3), bias=np.zeros(1), scale=np.ones(3), offset=np.zeros(3)
    )
    save(
        p,
        dict(
            format="pad14.1",
            item=10,
            view="full",
            features=3,
            components=0,
            threshold=1.0,
        ),
        None,
        state,
    )
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    Image.fromarray(next(synthetic_refs())[1]).save(a)
    Image.fromarray(next(synthetic_refs(capture_seed=12))[1]).save(b)
    with pytest.raises(ValueError):
        predict(p, [a])
    with pytest.raises(ValueError):
        predict(p, [a], a)
    assert predict(p, [a], b)["frames"] == 1
