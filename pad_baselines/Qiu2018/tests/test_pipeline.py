import csv
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pytest

from qiu_pad.cli import main
from qiu_pad.compare import compare
from qiu_pad.data import read_manifest, stream_frames, write_manifest
from qiu_pad.experiment import run, predict
from qiu_pad.features import Config, SCHEMES, read_frame
from qiu_pad.model import Detector
from qiu_pad.real7 import load_array, prepare_real7


def fixture(p):
    p.mkdir()
    rows = []
    rng = np.random.default_rng(42)
    for i, sp in enumerate(["train"]*3+["dev","test"]):
        for j in range(2):
            for k in range(2):
                key = f"s{i}p{j}f{k}"
                a = rng.integers(10, 230, size=(24, 28), dtype=np.uint8)
                Image.fromarray(a).save(p / (key+".png"))
                rows.append([key, str(i), key[:-2], sp, ["attack","bona_fide"][j],
                             "" if j else ("new" if sp=="test" else "known"),
                             key+".png", "", "2 2 19 18"])
    path = p/"samples.csv"
    write_manifest(path, rows)
    return path, rows


def test_all_variants_and_inference(tmp_path):
    path, rows = fixture(tmp_path/"data")
    out = tmp_path/"run"
    r = run(path, out, schemes=SCHEMES)
    assert r["unseen"] == ["new"] and len(r["results"]) == 16
    assert len(list((out/"models").glob("*.npz"))) == 16
    assert r["counts"]["test"]["presentations"] == 2
    for report in r["results"].values():
        assert report["test"]["threshold"] == report["dev"]["threshold"]
        assert report["test"]["acer"] == report["test"]["hter"]
        assert report["test"]["n_attack"] == report["test"]["n_bona_fide"] == 1
        assert report["test"]["apcer_by_type"]["new"]["n"] == 1
    assert len((out/"paired_test.csv").read_text().splitlines()) == 17
    with (out/"qiu_full_presentations.csv").open() as f:
        d = list(csv.DictReader(f))[-1]
    result = predict(out/"models/qiu_full.npz", [read_frame(path.parent/r[6]) for r in rows[-2:]])
    assert result["score"] == pytest.approx(float(d["score"]))
    assert result["threshold"] == float(d["threshold"])
    with pytest.raises(FileExistsError):
        run(path, out)


def test_no_test_influence(tmp_path):
    path, rows = fixture(tmp_path/"data")
    run(path, tmp_path/"before", views=["full"])
    for row in rows[-4:]:
        f = path.parent/row[6]
        Image.fromarray(255 - read_frame(f)).save(f)
    run(path, tmp_path/"after", views=["full"])
    a, b = [Detector.load(tmp_path/name/"models/qiu_full.npz") for name in ("before","after")]
    for x, y in zip(a.level1, b.level1):
        np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(a.final_w, b.final_w)
    assert a.final_b == b.final_b and a.threshold == b.threshold


@pytest.mark.parametrize("index,field,value", [
    (19,1,"0"), (19,2,"s0p0"), (19,0,"s0p0f0"), (19,3,"dev"), (19,4,"wrong"),
    (19,5,"bad"), (19,6,"s0p0f0.png"), (19,6,"../outside.png"), (19,8,"0 0 0 4"),
    (19,8,"100 100 8 8"), (19,7,"s0p0f0.png"), (19,8,"")])
def test_bad_manifest_or_roi(tmp_path, index, field, value):
    path, rows = fixture(tmp_path/"data")
    rows[index][field] = value
    bad = path.parent/"bad.csv"
    write_manifest(bad, rows)
    with pytest.raises(ValueError):
        list(stream_frames(read_manifest(bad), ("full","cropped")))


def test_same_pixels_under_different_names(tmp_path):
    path, rows = fixture(tmp_path/"data")
    shutil.copyfile(path.parent/rows[0][6], path.parent/rows[-1][6])
    with pytest.raises(ValueError, match="Дубликат"):
        list(stream_frames(read_manifest(path), ("full",)))


def test_cli_and_failed_convergence(tmp_path, capsys):
    path, rows = fixture(tmp_path/"data")
    main(["check",str(path)])
    img = str(path.parent/rows[0][6])
    out = tmp_path/"vec.npy"
    main(["extract",img,"--out",str(out)])
    assert np.load(out, allow_pickle=False).shape == (472,)
    with pytest.raises(ValueError, match="TV"):
        run(path, tmp_path/"bad", cfg=Config(max_iter=1))
    main(["run",str(path),"--dataset","fixture","--out",str(tmp_path/"good"),
          "--protocol","oof","--views","full"])
    main(["predict",str(tmp_path/"good/models/qiu_full.npz"),img])
    assert '"decision"' in capsys.readouterr().out


def test_paired_results_and_tamper_checks(tmp_path):
    path, _ = fixture(tmp_path/"data")
    q, t = tmp_path/"q", tmp_path/"t"
    info = run(path, q, views=["full"])
    # The four stub methods let us test matching without requiring the Tomé package.
    t.mkdir()
    for k in ("idiap","guc","blab","grip"):
        name = k+"_full"
        info["results"][name] = info["results"]["qiu_full"]
        shutil.copyfile(q/"qiu_full_presentations.csv", t/(name+"_presentations.csv"))
    (t/"metrics.json").write_text(json.dumps(info), encoding="utf-8")
    assert len(compare(t, q, tmp_path/"ok.csv")) == 5
    p = t/"guc_full_presentations.csv"
    original = p.read_text()
    p.write_text(original.replace("s4p1","s4p7"))
    with pytest.raises(ValueError, match="разметки"):
        compare(t, q, tmp_path/"bad.csv")
    p.write_text(original.replace("test,4,", "test,3,"))
    with pytest.raises(ValueError, match="overlap"):
        compare(t, q, tmp_path/"bad.csv")
    info["frames_sha256"] = "different"
    (t/"metrics.json").write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(ValueError, match="frames_sha256"):
        compare(t, q, tmp_path/"bad.csv")


def test_adapter_generated_real7_layout(tmp_path):
    root, dest = tmp_path/"arrays", tmp_path/"output"
    rng = np.random.default_rng(2805)
    for person in "1234567":
        for kind in ("real","gloves","paper","pad"):
            d = root/kind/person/"R"/"910"
            d.mkdir(parents=True)
            np.save(d/"frame.npy",rng.integers(0,256,(480,640),dtype=np.uint8))
    manifest = prepare_real7(root, dest, include_unseen=False)
    rows = read_manifest(manifest)
    assert len(rows)==28
    assert {s.subject for s in rows if s.split=="test"} == set("567")
    assert read_frame(rows[0].cropped).shape == (381,381)
    with pytest.raises(ValueError):
        prepare_real7(root, root/"illegal")


def test_white_level(tmp_path):
    path = tmp_path/"array.npy"
    x = np.arange(480*640).reshape(480,640).astype("uint16") % 1024
    np.save(path, x)
    with pytest.raises(ValueError):
        load_array(path)
    frame, roi = load_array(path, 1023)
    assert frame.max()==255 and frame.min()==0 and roi.dtype == np.uint8
    with pytest.raises(ValueError):
        load_array(path, 255)
