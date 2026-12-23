import shutil
import pytest
from asaari import ROOT, STUDY, PRIMARY
from asaari.experiment import setup, inputs, development_threshold
from asaari.metrics import aggregate, paper_protocol, threshold, tables
from asaari.results import read, verify
from vein_pad.data import read_manifest
from vein_pad.demo import make_demo

E = ROOT / "evidence"


def test_recount_and_frozen_baselines():
    meta = verify(E, STUDY / "evidence")
    assert len(meta["methods"]) == 10 and meta["unseen"] == ["unseen_c"]
    assert len(read(E / "comparison.csv")) == 30
    assert len(read(E / "diagnostics.csv")) == 50
    assert len(read(E / "decisions.csv")) == 1200
    assert read(E / "comparison.csv")[:27] == read(
        STUDY / "evidence" / "comparison.csv"
    )


def test_input_matching(tmp_path):
    p = tmp_path / "series"
    setup(p)
    _, old, (a, b) = inputs(p)
    assert old["synthetic"] and len(a) == len(b) == 96
    with pytest.raises(FileExistsError):
        setup(p)
    x = b[0].cropped
    x.write_bytes(b[1].cropped.read_bytes())
    with pytest.raises(ValueError):
        inputs(p)


def test_refuse_mutated_table(tmp_path):
    p = tmp_path / "results"
    shutil.copytree(E, p)
    with (p / "masks.csv").open("a") as f:
        f.write("changed")
    with pytest.raises(ValueError):
        verify(p)


def test_no_threshold_on_test():
    rows = read(E / "spectra.csv")
    part = [r for r in rows if r["stage"] == "raw"]
    a = threshold(part)
    for r in part:
        if r["split"] == "test":
            r["joint"] = -10000
    assert threshold(part) == a


def test_strict_calibration_ignores_dev_attacks():
    z = [r for r in read(E / "spectra.csv") if r["stage"] == "raw"]
    a = threshold(z, policy="genuine")
    for r in z:
        if int(r["bona_fide"]) == 0:
            r["joint"] = -1e9
    assert threshold(z, policy="genuine") == a


def test_fixed_model_and_shift():
    def selected(s):
        return [
            r
            for r in read(E / "decisions.csv")
            if r["item"] == "14" and r["stage"] == s
        ]

    for a, b, c in zip(
        selected("raw"), selected("frozen"), selected("recalibrated"), strict=True
    ):
        assert a["threshold"] == b["threshold"] and b["score"] == c["score"]
        assert a["presentation"] == b["presentation"] == c["presentation"]


def test_attack_accounting():
    for r in read(E / "diagnostics.csv"):
        assert int(r["blocked"]) + int(r["missed"]) == int(r["attacks"])
        assert int(r["accepted_genuine"]) + int(r["rejected"]) == int(r["bona_fide"])
        assert float(r["acer"]) == pytest.approx(
            (float(r["apcer"]) + float(r["bpcer"])) / 2
        )
    assert all(int(r["attacks"]) == 3 for r in read(E / "new_types.csv"))
    assert not (E / "paper_protocol.csv").exists()


def test_reference_profile_separation():
    data = []
    for part in ["dev", "test"]:
        for label, kind, x in [(1, "", -1.0), (0, "print", -2.0), (0, "display", -3.0)]:
            data.append(
                dict(split=part, bona_fide=label, attack_type=kind, paper=x, display=x)
            )
    out = paper_protocol({stage: data for stage in PRIMARY})
    assert len(out) == 6 and all(z["attacks"] == z["genuine"] == 1 for z in out)
    assert all(z["acer"] == 0 for z in out)


def test_unaligned_pairs_rejected():
    prior = read(STUDY / "evidence" / "decisions.csv")
    bands = {}
    for r in read(E / "spectra.csv"):
        bands.setdefault(r.pop("stage"), []).append(r)
    bands["frozen"][0]["subject"] = "invalid"
    with pytest.raises(ValueError, match="Не совпадают"):
        tables(prior, bands, ["pattern_a", "pattern_b"])


def test_unequal_frames_and_sign(tmp_path):
    samples = read_manifest(make_demo(tmp_path / "data"))[:3]
    values = [
        dict(sample_id=s.sample_id, joint=z, plain=z, paper=z, display=z)
        for s, z in zip(samples, [-2.0, -4.0, -5.0])
    ]
    reps = aggregate(samples, values)
    assert len(reps) == 2 and [r["joint"] for r in reps] == [-3.0, -5.0]
    with pytest.raises(ValueError):
        aggregate(samples, values[::-1])
    with pytest.raises(ValueError):
        development_threshold(samples, values)
    values[0]["joint"] = 0.01
    with pytest.raises(ValueError):
        aggregate(samples, values)
