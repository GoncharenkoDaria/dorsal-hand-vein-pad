"""Orchestrate the original eight pipelines, the Nguyen adapter and three views."""
import csv
import json
from hashlib import sha256
import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from tome_pad import experiment as tome
from tome_pad.assets import load_banks
from tome_pad.features import extract as tome_vector
from tome_pad.model import Detector as TomeModel
from qiu_pad import experiment as qiu
from qiu_pad.features import extract as qiu_vector
from qiu_pad.model import Detector as QiuModel
from vein_pad import experiment as pad
from vein_pad.model import Detector as PadModel
from vein_pad.compare import compare
from vein_pad.data import read_manifest, stream_frames, by_presentation
from vein_pad.metrics import select_threshold
from . import METHODS, nguyen
from .inputs import prepare


def dump(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def key(s):
    return (s.sample_id,s.subject,s.presentation,s.split,str(s.label),s.attack_type)


def validate_frames(samples, records):
    meta = ("sample_id","subject","presentation","split","bona_fide","attack_type")
    if len(samples) != len(records) or any(
        key(s) != tuple(r[k] for k in meta) for s,r in zip(samples,records)
    ):
        raise ValueError("Разные кадры, метки, порядок или разбиение")
    scores = np.asarray([float(r["score"]) for r in records])
    if not np.isfinite(scores).all():
        raise ValueError("Недопустимая оценка кадра")
    return scores


def inputs_hash(samples, views):
    h = sha256()
    for view in views:
        for _,_,_,code in stream_frames(samples,(view,)):
            h.update(code.encode())
    return h.hexdigest()


def group_scores(samples, scores):
    reps, vals = by_presentation(samples,scores)
    dev = [(s.label,v) for s,v in zip(reps,vals) if s.split=="dev"]
    return reps, vals, select_threshold(*zip(*dev))


def score_nguyen(samples, view, folder):
    x, ms = nguyen.extract(img for _,_,img,_ in stream_frames(samples,(view,)))
    train = np.array([s.split=="train" for s in samples])
    dev = np.array([s.split=="dev" for s in samples])
    model, audit = nguyen.fit(x[train], [s.label for s in samples if s.split=="train"],
                              x[dev], [s for s in samples if s.split=="dev"])
    raw = nguyen.predict(model,x)
    _,_,threshold = group_scores(samples,raw)
    audit.update(extract_ms_median=ms, threshold=threshold)
    dump(folder/"nguyen.json",audit)
    with (folder/"nguyen.npz").open("xb") as file:
        np.savez_compressed(file,**model, threshold=threshold)
    with np.load(folder/"nguyen.npz",allow_pickle=False) as stored:
        reloaded = nguyen.predict(stored,x)
    np.testing.assert_allclose(raw,reloaded,rtol=1e-10,atol=1e-10)
    pad.save_csv(folder/"nguyen_frames.csv",
                 [dict(sample_id=s.sample_id, score=float(z)) for s,z in zip(samples,raw)])
    return raw,threshold,x


def part(item):
    return "pad" if item>6 else "qiu" if item==6 else "tome"


def run_eight(manifest, folder, views, dataset, cache):
    samples = read_manifest(manifest)
    before = inputs_hash(samples,views)
    for name,mod in [("tome",tome), ("qiu",qiu), ("pad",pad)]:
        print(f"{folder.name} / {name} · {len(samples)} кадров", flush=True)
        args = dict(cache=cache) if name=="tome" else {}
        mod.run(manifest,folder/name,views=views,dataset=dataset,**args)
    result = compare(folder/"tome",folder/"qiu",folder/"pad",folder/"comparison.csv")
    if len(result) != len(views)*8:
        raise ValueError("Неполный комплект исходных методов")
    meta = json.loads((folder/"tome"/"metrics.json").read_text("utf8"))
    if meta["frames_sha256"]!=before or meta["manifest_sha256"]!=digest(manifest):
        raise ValueError("Входные кадры изменились")
    return samples, before


def frozen_scores(folder, samples, cache, x_norm):
    """Apply raw ROI models unchanged to normalized ROI. No new SIFT vocabulary."""
    banks = load_banks(cache/"bsif.zip")
    models = {}
    for item,name in METHODS.items():
        if item==1:
            continue
        cls = TomeModel if item<6 else QiuModel if item==6 else PadModel
        models[item] = cls.load(folder/part(item)/"models"/(name+"_cropped.npz"))
    vectors = {i:[] for i in models}
    out = {}
    with np.load(folder/"raw"/"nguyen.npz",allow_pickle=False) as model:
        out[1] = nguyen.predict(model,x_norm)
    for _,_,image,_ in stream_frames(samples,("cropped",)):
        for i,model in models.items():
            if i<6:
                v = tome_vector(image,model.method,model.view,banks)
            elif i==6:
                v = qiu_vector(image,model.scheme,model.cfg)
            else:
                v = model.extract(image)
            vectors[i].append(v)
    for i,model in models.items():
        out[i] = model.scores(np.stack(vectors[i]))
    return out


@threadpool_limits.wrap(limits=1)
def train(manifest, out, dataset, cache, centroid_size=None):
    cv2.setNumThreads(1)
    raw, norm = prepare(manifest, out/"inputs", centroid_size)
    views = {}
    signatures = {}
    for label, path, kinds in [("original",raw,("full","cropped")),("stretched",norm,("cropped",))]:
        folder = out/label
        rows, checksum = run_eight(path,folder,kinds,dataset,cache)
        signatures[label] = dict(manifest=digest(path), decoded=checksum)
        for kind in kinds:
            view = "full" if kind=="full" else "raw" if label=="original" else "norm"
            destination = folder/view
            destination.mkdir()
            ng, threshold, x = score_nguyen(rows,kind,destination)
            bank = {1:(ng,threshold)}
            for i,method in METHODS.items():
                if i==1:
                    continue
                source = folder/part(i)
                stem = method+"_"+kind
                scores = validate_frames(rows, read(source/(stem+"_frames.csv")))
                saved = read(source/(stem+"_presentations.csv"))
                reps, values, t = group_scores(rows,scores)
                actual = {s.presentation:float(v) for s,v in zip(reps,values) if s.split!="train"}
                if (len(actual)!=len(saved) or {r["presentation"] for r in saved}!=set(actual)
                    or any(float(r["threshold"])!=t or float(r["score"])!=actual[r["presentation"]]
                           for r in saved)):
                    raise ValueError(f"{stem}: не совпали результаты кадров и предъявлений")
                bank[i]=(scores,t)
            views[view] = bank
        if label=="original":
            original = rows
        else:
            if [key(s) for s in original]!=[key(s) for s in rows] or [s.full for s in rows]!=[s.full for s in original]:
                raise ValueError("Пары не совпадают")
            print("Применяю модели исходной области без переобучения",flush=True)
            fixed = frozen_scores(out/"original",rows,cache,x)
            views["frozen"] = {i:(z,views["raw"][i][1]) for i,z in fixed.items()}
            views["recalibrated"] = {i:(z,group_scores(rows,z)[2]) for i,z in fixed.items()}
        if inputs_hash(rows,kinds)!=checksum:
            raise ValueError("Один из входов изменился во время запуска")
    return original,views,signatures
