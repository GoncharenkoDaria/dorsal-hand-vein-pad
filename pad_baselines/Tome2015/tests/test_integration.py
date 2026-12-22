import csv
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest
from PIL import Image

from tome_pad.cli import main
from tome_pad.data import by_presentation, read_manifest, stream_frames, write_manifest
from tome_pad.demo import make_demo
from tome_pad.experiment import predict, run
from tome_pad.features import METHODS, dimension
from tome_pad.model import Detector
from tome_pad.real7 import centroid_roi, load_array, prepare_real7


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


@pytest.fixture()
def dataset(tmp_path):
    return make_demo(tmp_path / "data")


def update(path, edits):
    items = read(path)
    for i, changes in edits.items():
        items[i].update(changes)
    f = path.with_name("new.csv")
    write_manifest(f, [s.values() for s in items])
    return f


@pytest.mark.parametrize(
    "changes, expected",
    [
        ({"subject": "s00"}, "разные выборки"),
        ({"presentation": "s00_p0"}, "противоречивое"),
        ({"sample_id": "s00_p0_f0"}, "дубликат"),
        ({"label": "attack"}, "attack_type"),
        ({"label": "0"}, "attack_type"),
        ({"full": "s00_p0_f0.png"}, "Повтор пути"),
        ({"full": "../file.png"}, "внутри"),
        ({"roi": "0 -1 24 24"}, "roi"),
        ({"cropped": "e.png"}, "либо"),
    ],
)
def test_bad_manifest(dataset, changes, expected):
    (dataset.parent.parent / "file.png").touch()
    with pytest.raises(ValueError, match=expected):
        read_manifest(update(dataset, {48: changes}))


def test_group_and_validate(dataset):
    items = read_manifest(dataset)
    assert (
        len(items) == 96
        and sum(1 for _ in stream_frames(items, ["full", "cropped"])) == 192
    )
    reps, values = by_presentation(items, np.arange(96))
    assert len(reps) == 48 and np.allclose(values, np.arange(0.5, 96, 2))
    assert main(["validate", str(dataset)]) == 0
    with pytest.raises(ValueError, match="вне кадра"):
        list(
            stream_frames(
                read_manifest(update(dataset, {0: {"roi": "60 8 80 80"}})), ["cropped"]
            )
        )


def test_missing_roi(dataset):
    samples = read_manifest(update(dataset, {0: {"roi": ""}}))
    with pytest.raises(ValueError, match="нужен"):
        list(stream_frames(samples, ["cropped"]))
    assert len(list(stream_frames(samples, ["full"]))) == 96


def test_leakage_across_views(dataset, tmp_path):
    copyfile(dataset.parent / "s00_p0_f0.png", dataset.parent / "duplicate.png")
    path = update(dataset, {94: {"roi": "", "cropped": "duplicate.png"}})
    with pytest.raises(ValueError, match="Дубликат пикселей"):
        run(path, tmp_path / "bad", methods=("idiap",))


@pytest.mark.parametrize("empty", [True, False])
def test_empty_or_duplicate(dataset, empty):
    frame = dataset.parent / "s09_p0_f0.png"
    if empty:
        Image.new("L", (128, 96), 5).save(frame)
    else:
        copyfile(dataset.parent / "s00_p0_f0.png", frame)
    with pytest.raises(ValueError, match="однотонный|Дубликат"):
        list(stream_frames(read_manifest(dataset), ["full"]))


def test_independent_test_set_and_saved_predictions(dataset, tmp_path):
    cache = Path(".cache")
    methods = METHODS if (cache / "bsif.zip").is_file() else ("idiap", "blab", "grip")
    dest = tmp_path / "base"
    result = run(dataset, dest, methods=methods)
    assert len(result["results"]) == 2 * (len(methods) + 1)
    assert result == json.loads((dest / "metrics.json").read_text("utf-8"))
    paired = read(dest / "paired_test.csv")
    assert len(paired) == len(result["results"])
    for row in paired:
        assert (
            sum(
                int(row[k])
                for k in (
                    "wrong_full_only",
                    "wrong_cropped_only",
                    "wrong_both",
                    "correct_both",
                )
            )
            == 6
        )
    attacks = read(dest / "by_attack.csv")
    assert len(attacks) == 4 * len(result["results"])
    assert all(
        x["attack_type"] == "unseen_c"
        for x in attacks
        if x["unseen_in_train_and_dev"] == "True"
    )
    assert result["unseen"] == ["unseen_c"]
    assert len(read(dest / "summary.csv")) == len(result["results"])
    assert result["counts"]["test"]["presentations"] == 12
    items = read_manifest(dataset)
    # Reverse all held-out labels. Scores, parameters and thresholds must be invariant.
    second = update(
        dataset,
        {
            i: {
                "label": "attack" if s.label else "bona_fide",
                "attack_type": "alt" if s.label else "",
            }
            for i, s in enumerate(items)
            if s.split == "test"
        },
    )
    alternate = tmp_path / "alternate"
    changed = run(second, alternate, methods=methods)
    for key, entry in result["results"].items():
        method, view = key.split("_")
        assert entry["test"]["threshold"] == entry["dev"]["threshold"]
        assert entry["dev"] == changed["results"][key]["dev"]
        assert (entry["test"]["n_attack"], entry["test"]["n_bona_fide"]) == (6, 6)
        decisions = read(dest / f"{key}_presentations.csv")
        assert len(decisions) == 24 and decisions[-1]["split"] == "test"
        assert [x["score"] for x in decisions] == [
            x["score"] for x in read(alternate / f"{key}_presentations.csv")
        ]
        img = [
            next(s.frames([view]))[1]
            for s in items
            if s.presentation == decisions[-1]["presentation"]
        ]
        suffix = ".json" if method == "fusion" else ".npz"
        file = dest / "models" / (key + suffix)
        if method != "fusion":
            a, b = Detector.load(file), Detector.load(alternate / "models" / file.name)
            assert entry["features"] == dimension(method, view)
            for k, v in a.params.items():
                np.testing.assert_array_equal(v, b.params[k])
        else:
            assert file.read_bytes() == (alternate / "models" / file.name).read_bytes()
        prediction = predict(file, img)
        assert prediction["frames"] == 2
        assert prediction["score"] == pytest.approx(
            float(decisions[-1]["score"]), abs=1e-10
        )
        assert prediction["threshold"] == entry["dev"]["threshold"]
        assert (prediction["decision"] == "bona_fide") == bool(
            int(decisions[-1]["accepted"])
        )
    with pytest.raises(FileExistsError):
        run(dataset, dest, methods=methods)


def test_real7_layout(tmp_path):
    rng = np.random.default_rng(42)
    root = tmp_path / "raw"
    for person in "1234567":
        for cat in ("real", "gloves", "pad", "paper", "sticker+cream"):
            if cat == "sticker+cream" and person not in "57":
                continue
            for pos in "123" if cat == "sticker+cream" else [""]:
                f = root / cat / person / pos / "R" / "910"
                f.mkdir(parents=True)
                np.save(f / "01.npy", rng.integers(10, 230, (480, 640), dtype=np.uint8))
    with pytest.raises(ValueError, match="отдельный"):
        prepare_real7(root, root / "bad")
    path = prepare_real7(root, tmp_path / "ready")
    items = read_manifest(path)
    assert len(items) == len(read(path.parent / "source_index.csv")) == 34
    assert {s.subject for s in items if s.split == "train"} == set("123")
    assert {s.subject for s in items if s.split == "dev"} == {"4"}
    assert {s.subject for s in items if s.split == "test"} == set("567")
    assert (
        len([s for s in items if s.attack_type == "tatoo" and s.split == "test"]) == 6
    )
    assert {
        img.shape for _, _, img, _ in stream_frames(items, ["full", "cropped"])
    } == {(480, 640), (381, 381)}
    assert len(list(root.rglob("*.*"))) == 34
    other = prepare_real7(root, tmp_path / "custom", dev="2", include_unseen=False)
    assert len(read_manifest(other)) == 28 and {
        s.subject for s in read_manifest(other) if s.split == "dev"
    } == {"2"}


def test_scaling_array(tmp_path):
    x = np.zeros((480, 640), dtype=np.uint16)
    x[10:20, 10:20] = 1023
    x[12, 12] = 4095
    file = tmp_path / "frame.npy"
    np.save(file, x)
    with pytest.raises(ValueError, match="white-level"):
        load_array(file)
    with pytest.raises(ValueError):
        load_array(file, 1023)
    img, roi = load_array(file, 4095)
    assert img[10, 10] == 64 and img[12, 12] == 255
    assert roi.shape == (381, 381) and roi[190, 190] == 64
    assert (roi[0] == 0).all() and (roi[:, 0] == 0).all()
    with pytest.raises(ValueError):
        centroid_roi(x, size=10)
    np.save(file, x.T)
    with pytest.raises(ValueError):
        load_array(file, 4095)


@pytest.mark.skipif(
    not Path(".cache/scores.zip").exists(), reason="Requires published scores"
)
def test_vera_membership(tmp_path):
    from tome_pad.data import make_vera_manifest
    from tome_pad.reference import _archive, _read

    truth = {}
    with _archive(Path(".cache")) as ar:
        for split in ["train", "dev", "eval"]:
            _, _, paths = _read(ar, "idiap", "full", split)
            for path in paths:
                for view in ["full", "cropped"]:
                    f = tmp_path / (path.replace("full/", view + "/") + ".png")
                    f.parent.mkdir(exist_ok=True, parents=True)
                    f.touch()
                truth[(path + ".png")] = "test" if split == "eval" else split
    rows = read_manifest(make_vera_manifest(tmp_path))
    assert len(rows) == 880
    assert {s.full.relative_to(tmp_path).as_posix(): s.split for s in rows} == truth


def test_constant_frame_rejected(tmp_path):
    model = Detector("idiap", "full", {}, 0.3)
    img = np.zeros((80, 80), dtype=np.uint8)
    with pytest.raises(ValueError, match="Однотонный"):
        model.predict_frame(img)
    with pytest.raises(ValueError, match="Однотонный"):
        predict(tmp_path / "absent.npz", [img])


@pytest.mark.skipif(
    not Path(".cache/bsif.zip").is_file()
    or len(list(Path(".cache/vera").glob("*/*/029_*.png"))) != 16,
    reason="Optional 029 and BSIF filters",
)
def test_all_extractors_on_public_images():
    from tome_pad.assets import load_banks
    from tome_pad.features import extract, read_frame

    banks = load_banks(Path(".cache/bsif.zip"))
    for view in ("full", "cropped"):
        files = list((Path(".cache/vera") / view).glob("*/029_*.png"))
        assert len(files) == 8
        for method in METHODS:
            z = np.stack([extract(read_frame(p), method, view, banks) for p in files])
            assert z.shape == (8, dimension(method, view))
            assert (
                np.isfinite(z).all()
                and (z >= 0).all()
                and np.any(np.ptp(z, axis=0) > 0)
            )


def test_feature_pairs():
    from tome_pad.paired import paired_counts

    a = {"a": ("1", 0, 1), "b": ("1", 1, 1), "c": ("2", 1, 1)}
    b = {"c": ("2", 1, 0), "b": ("1", 1, 0), "a": ("1", 0, 0)}
    x, y = paired_counts("test", a, b)
    assert x["error_delta_pp"] == -100 and x["wrong_full_only"] == 1
    assert y["error_delta_pp"] == 100 and y["wrong_cropped_only"] == 2
    assert y["subjects_with_changes"] == 2
    with pytest.raises(ValueError):
        paired_counts("test", a, {"b": ("1", 1, 0)})
    with pytest.raises(ValueError):
        paired_counts("test", a, {**b, "b": ("1", 0, 1)})


@pytest.mark.skipif(
    not Path(".cache/scores.zip").exists(), reason="Requires published scores"
)
def test_contest_pairs(tmp_path):
    from tome_pad.reference import compare_reference_views

    rows = compare_reference_views(Path(".cache"), tmp_path / "pairs.csv")
    assert len(rows) == 8 and all(
        x["subjects"] == 50 and x["presentations"] == 200 for x in rows
    )
    assert [r["wrong_cropped_only"] for r in rows if r["method"] == "idiap"] == [22, 60]
    assert [r["wrong_both"] for r in rows if r["method"] == "guc"] == [0, 5]
