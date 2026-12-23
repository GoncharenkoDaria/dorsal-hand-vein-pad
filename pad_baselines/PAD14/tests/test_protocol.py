from dataclasses import replace
import shutil
import numpy as np
import pytest
from pad14 import ROOT, PAD10, ADDED
from pad14.dataset import prepare, context, split, calibration, check_splits
from pad14.reporting import verify, aggregate, read, CORE, EXTRA, recalc, readpack
from pad14.__main__ import parse

E = ROOT / "evidence"


def test_complete():
    info = verify(E)
    assert info["synthetic"] and len(info["methods"]) == 14 and len(ADDED) == 4
    for name, n in dict(
        comparison=42,
        diagnostics=70,
        decisions=1680,
        models=12,
        frames=768,
        matches=288,
        fusion=45,
        training=54,
    ).items():
        assert len(read(E / (name + ".csv"))) == n


@pytest.mark.parametrize("table", CORE)
def test_preserve_ten(table):
    prior = read(PAD10 / "evidence" / (table + ".csv"))
    assert [
        r for r in read(E / (table + ".csv")) if int(r["item"]) not in ADDED
    ] == prior


def test_threshold_before_test(tmp_path):
    p = tmp_path / "demo"
    prepare(p)
    raw = context(p)[3]["raw"]
    tr, dev, test = [split(raw, k) for k in ("train", "dev", "test")]
    check_splits(tr, dev)
    with pytest.raises(ValueError):
        calibration(test, np.arange(len(test)))
    with pytest.raises(ValueError):
        check_splits(tr, [replace(r, subject=tr[0].subject) for r in dev])
    with pytest.raises(FileExistsError):
        prepare(p)
    dev[0].cropped.write_bytes(dev[1].cropped.read_bytes())
    with pytest.raises(ValueError):
        context(p)


def test_labels_and_identity():
    rows = read(E / "frames.csv")[:2]
    assert len(aggregate(rows)) == 1
    mean = aggregate(rows)[0]["score"]
    assert mean == np.mean([float(r["score"]) for r in rows])
    with pytest.raises(ValueError):
        aggregate([rows[0], rows[0]])
    with pytest.raises(ValueError):
        aggregate([rows[0], {**rows[1], "attack_type": "changed"}])
    with pytest.raises(ValueError):
        aggregate([{**rows[0], "score": "nan"}])


def test_frozen_vs_recalibrated():
    dec = read(E / "decisions.csv")
    for item in ADDED:
        cell = {
            (r["stage"], r["presentation"]): r for r in dec if int(r["item"]) == item
        }
        for (stage, p), r in cell.items():
            assert int(r["accepted"]) == int(float(r["score"]) >= float(r["threshold"]))
            if stage == "frozen":
                assert r["threshold"] == cell["raw", p]["threshold"]
                assert r["score"] == cell["recalibrated", p]["score"]


def test_no_threshold_leak():
    import json

    base = readpack(PAD10 / "evidence")
    x = {n: read(E / (n + ".csv")) for n in EXTRA}
    for r in x["frames"]:
        if r["split"] == "test":
            r["score"] = str(1000 - float(r["score"]))
    out = recalc(base, x, json.loads((E / "run.json").read_text("utf8")))
    assert [float(r["threshold"]) for r in out["diagnostics"]] == [
        float(r["threshold"]) for r in read(E / "diagnostics.csv")
    ]
    assert all(
        int(r["missed"]) == 6 for r in out["diagnostics"] if int(r["item"]) in ADDED
    )


def test_unknown_counts():
    cases = read(E / "decisions.csv")
    for r in read(E / "new_types.csv"):
        key = [
            c
            for c in cases
            if c["item"] == r["item"]
            and c["stage"] == r["stage"]
            and c["split"] == "test"
            and c["attack_type"] == "unseen_c"
        ]
        assert len(key) == int(r["attacks"]) == 3
        assert sum(int(c["accepted"]) for c in key) == int(r["missed"])


def test_changed_evidence_refused(tmp_path):
    f = tmp_path / "results"
    shutil.copytree(E, f)
    with (f / "frames.csv").open("a") as out:
        out.write("tampered")
    with pytest.raises(ValueError):
        verify(f)


def test_cli_arguments():
    with pytest.raises(SystemExit):
        parse(["prepare", "--nine", "missing", "--out", "here"])
    with pytest.raises(SystemExit):
        parse(["run", "--demo", "--ten", "foo", "--out", "bar"])
    assert parse(["run", "--demo", "--out", "here"]).epochs == 6
