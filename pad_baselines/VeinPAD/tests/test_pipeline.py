import csv
import json
import shutil

import numpy as np
import pytest
from PIL import Image

from vein_pad.cli import main
from vein_pad.compare import compare
from vein_pad.data import read_manifest, stream_frames, write_manifest
from vein_pad.debiasi50 import evaluate_half, read_labels
from vein_pad.demo import make_demo
from vein_pad.experiment import predict, run
from vein_pad.features import METHODS, read_frame
from vein_pad.model import Detector, learn_words
from vein_pad.real7 import load_array, prepare_real7


def fixture(p):
    p.mkdir()
    rows = []
    rng = np.random.default_rng(42)
    for i, sp in enumerate(["train"] * 4 + ["dev", "test"]):
        for j in range(2):
            for k in range(2):
                key = f"s{i}p{j}f{k}"
                a = rng.integers(10, 230, size=(24, 28), dtype=np.uint8)
                Image.fromarray(a).save(p / (key + ".png"))
                rows.append(
                    [
                        key,
                        str(i),
                        key[:-2],
                        sp,
                        ["attack", "bona_fide"][j],
                        "" if j else ("new" if sp == "test" else "known"),
                        key + ".png",
                        "",
                        "2 2 19 18",
                    ]
                )
    path = p / "samples.csv"
    write_manifest(path, rows)
    return path, rows


def test_all_variants_and_inference(tmp_path):
    path, rows = fixture(tmp_path / "data")
    out = tmp_path / "run"
    r = run(path, out)
    assert r["unseen"] == ["new"] and len(r["results"]) == 6
    assert len(list((out / "models").glob("*.npz"))) == 6
    assert r["counts"]["test"]["presentations"] == 2
    for name, report in r["results"].items():
        assert report["test"]["threshold"] == report["dev"]["threshold"]
        assert report["test"]["acer"] == report["test"]["hter"]
        assert report["test"]["n_attack"] == report["test"]["n_bona_fide"] == 1
        assert report["test"]["apcer_by_type"]["new"]["n"] == 1
        assert report["audit"]["train_subjects"] == ["0", "1", "2", "3"]
        with (out / (name + "_presentations.csv")).open() as f:
            d = list(csv.DictReader(f))[-1]
        images = [read_frame(path.parent / r[6]) for r in rows[-2:]]
        if name.endswith("_cropped"):
            images = [i[2:20, 2:21] for i in images]
        result = predict(out / "models" / (name + ".npz"), images)
        assert result["score"] == pytest.approx(float(d["score"]))
        assert result["threshold"] == float(d["threshold"])
    assert len((out / "paired_test.csv").read_text().splitlines()) == 7
    with pytest.raises(FileExistsError):
        run(path, out)


@pytest.mark.parametrize("partition", ["test", "dev"])
def test_no_information_leak(tmp_path, partition):
    path, rows = fixture(tmp_path / "data")
    run(path, tmp_path / "before", views=["full"])
    for row in rows:
        if row[3] == partition:
            f = path.parent / row[6]
            Image.fromarray(255 - read_frame(f)).save(f)
    run(path, tmp_path / "after", views=["full"])
    for method in METHODS:
        a, b = [
            Detector.load(tmp_path / name / "models" / (method + "_full.npz"))
            for name in ("before", "after")
        ]
        for k in a.arrays:
            np.testing.assert_array_equal(a.arrays[k], b.arrays[k])
        if partition == "test":
            assert a.threshold == b.threshold
    with pytest.raises(ValueError):
        learn_words(read_manifest(path), "full")


@pytest.mark.parametrize(
    "index,field,value",
    [
        (23, 1, "0"),
        (23, 2, "s0p0"),
        (23, 0, "s0p0f0"),
        (23, 3, "dev"),
        (23, 4, "wrong"),
        (23, 5, "bad"),
        (23, 6, "s0p0f0.png"),
        (23, 6, "../outside.png"),
        (23, 8, "0 0 0 4"),
        (23, 8, "100 100 8 8"),
        (23, 7, "s0p0f0.png"),
        (23, 8, ""),
    ],
)
def test_bad_manifest_or_roi(tmp_path, index, field, value):
    path, rows = fixture(tmp_path / "data")
    rows[index][field] = value
    bad = path.parent / "bad.csv"
    write_manifest(bad, rows)
    with pytest.raises(ValueError):
        list(stream_frames(read_manifest(bad), ("full", "cropped")))


def test_same_pixels_under_different_names(tmp_path):
    path, rows = fixture(tmp_path / "data")
    shutil.copyfile(path.parent / rows[0][6], path.parent / rows[-1][6])
    with pytest.raises(ValueError, match="Дубликат"):
        list(stream_frames(read_manifest(path), ("full",)))


def test_cli(tmp_path, capsys):
    path, rows = fixture(tmp_path / "data")
    main(["check", str(path)])
    img = str(path.parent / rows[0][6])
    out = tmp_path / "vec.npy"
    main(["extract", img, "--out", str(out)])
    assert np.load(out, allow_pickle=False).shape == (36,)
    main(
        [
            "run",
            str(path),
            "--dataset",
            "fixture",
            "--out",
            str(tmp_path / "good"),
            "--methods",
            "haralick",
            "--views",
            "full",
            "--profile",
            "plus",
        ]
    )
    main(["predict", str(tmp_path / "good/models/haralick_full.npz"), img])
    assert '"decision"' in capsys.readouterr().out


def test_debiasi50(tmp_path):
    m = make_demo(tmp_path / "closed", seed=915, closed=True)
    table = tmp_path / "hands.csv"
    s = read_manifest(m)
    with table.open("w", newline="") as f:
        csv.writer(f).writerows(
            [["sample_id", "hand", "perspective"]]
            + [
                [
                    r.sample_id,
                    "L" if "_p0" in r.presentation or "_p2" in r.presentation else "R",
                    "dorsal",
                ]
                for r in s
            ]
        )
    info = evaluate_half(m, tmp_path / "closed_run", metadata=table, views=["full"])
    assert info["training_people"] == info["evaluation_people"] == 6
    r = info["results"]["full"]
    assert r["threshold"] == 0 and r["n_attack"] == r["n_bona_fide"] == 24
    assert r["audit"]["folds"] == 12
    table.write_text("sample_id,hand,perspective\na,Q,dorsal\n")
    with pytest.raises(ValueError):
        read_labels(s, table)
    with pytest.raises(ValueError, match="50/50"):
        evaluate_half(fixture(tmp_path / "bad")[0], tmp_path / "unequal")
    with pytest.raises(ValueError, match="закрытого"):
        evaluate_half(make_demo(tmp_path / "open"), tmp_path / "open_run")


def test_paired_results_and_tamper_checks(tmp_path):
    path, _ = fixture(tmp_path / "data")
    q, t, pad = tmp_path / "q", tmp_path / "t", tmp_path / "pad"
    info = run(path, pad, views=["full"])
    # Stand-ins for optional external methods, only to test integrity checks.
    for folder, names in ((q, ["qiu"]), (t, ["idiap", "guc", "blab", "grip"])):
        folder.mkdir()
        for k in names:
            name = k + "_full"
            info["results"][name] = info["results"]["debiasi_full"]
            shutil.copyfile(
                pad / "debiasi_full_presentations.csv", folder / (name + "_presentations.csv")
            )
        (folder / "metrics.json").write_text(json.dumps(info), encoding="utf-8")
    assert len(compare(t, q, pad, tmp_path / "ok.csv")) == 8
    p = t / "guc_full_presentations.csv"
    original = p.read_text()
    p.write_text(original.replace("s5p1", "s5p7"))
    with pytest.raises(ValueError, match="разметки"):
        compare(t, q, pad, tmp_path / "bad.csv")
    p.write_text(original.replace("test,5,", "test,4,"))
    with pytest.raises(ValueError, match="overlap"):
        compare(t, q, pad, tmp_path / "bad.csv")
    info["frames_sha256"] = "different"
    (t / "metrics.json").write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(ValueError, match="frames_sha256"):
        compare(t, q, pad, tmp_path / "bad.csv")


def test_adapter_generated_real7_layout(tmp_path):
    root, dest = tmp_path / "arrays", tmp_path / "output"
    rng = np.random.default_rng(2805)
    for person in "1234567":
        for kind in ("real", "gloves", "paper", "pad"):
            d = root / kind / person / "R" / "910"
            d.mkdir(parents=True)
            np.save(d / "frame.npy", rng.integers(0, 256, (480, 640), dtype=np.uint8))
    manifest = prepare_real7(root, dest, include_unseen=False)
    rows = read_manifest(manifest)
    assert len(rows) == 28
    assert {s.subject for s in rows if s.split == "test"} == set("567")
    assert read_frame(rows[0].cropped).shape == (381, 381)
    with pytest.raises(ValueError):
        prepare_real7(root, root / "illegal")


def test_white_level(tmp_path):
    path = tmp_path / "array.npy"
    x = np.arange(480 * 640).reshape(480, 640).astype("uint16") % 1024
    np.save(path, x)
    with pytest.raises(ValueError):
        load_array(path)
    frame, roi = load_array(path, 1023)
    assert frame.max() == 255 and frame.min() == 0 and roi.dtype == np.uint8
    with pytest.raises(ValueError):
        load_array(path, 255)
