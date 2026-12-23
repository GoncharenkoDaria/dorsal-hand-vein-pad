"""Optional independent check on synthetic one-frame fixtures. See README."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys
import tempfile
import numpy as np
import nbformat
from nbclient import NotebookClient
from PIL import Image

from study import nguyen
from study.inputs import native_manifest
from study.runner import read, dump
from vein_pad.data import read_manifest, write_manifest

# Reviewed local files, identified by SHA-256. Never run other notebook revisions silently.
EXPECTED = {
    "nguyen_2013_01_features.ipynb": "435222e4b38cc215f1fcadf91f0f9dcd8b36bc05b1af8bd30e3fc6400c5fb180",
    "nguyen_2013_02_train_evaluate.ipynb": "36ebbcd0f4df46bc4a3fbb1c75f756f9029904f11ca19ea09e316708ac9fe1de",
}


def fixture(root):
    # These are API test labels for two artificial patterns, never physical attacks.
    rng = np.random.default_rng(132805)
    rows = []
    yy,xx = np.mgrid[:96,:128]
    for i in range(12):
        subject = f"p{i:02}"
        split = "train" if i < 6 else "dev" if i < 9 else "test"
        for k, kind in enumerate(("","","print","display")):
            key = f"{subject}_{k}"
            signal = 125 + 29*np.sin(xx/9+yy/11+i) + rng.normal(0,rng.uniform(3,14),xx.shape)
            if k>=2:
                signal += 9*np.cos((xx if k==2 else yy)*1.6)
            frame = np.clip(np.rint(signal),0,255).astype("uint8")
            Image.fromarray(frame).save(root/(key+".png"))
            rows.append([key,subject,key,split,"attack" if kind else "bona_fide",
                         kind,key+".png","","24 8 80 80"])
    write_manifest(root/"manifest.csv",rows)
    samples = read_manifest(root/"manifest.csv")
    native_manifest(samples,root/"nguyen_2013_manifest.csv")
    return samples


def run(folder, root):
    files = []
    for name,expected in EXPECTED.items():
        raw = (folder/name).read_bytes()
        if sha256(raw).hexdigest()!=expected:
            raise ValueError(f"{name}: новая версия. Требуется отдельная сверка кода.")
        files.append(nbformat.reads(raw.decode("utf8"),as_version=4))
    data = root/"data"
    data.mkdir()
    rows = fixture(data)
    (root/"nguyen_2013_manifest.csv").write_bytes((data/"nguyen_2013_manifest.csv").read_bytes())
    kernel = root/"kernels"/"padcheck"
    kernel.mkdir(parents=True)
    dump(kernel/"kernel.json", dict(argv=[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"],
                                   display_name="PAD check",language="python"))
    os.environ.update(JUPYTER_PATH=str(root),JUPYTER_RUNTIME_DIR=str(root/"runtime"),
                      IPYTHONDIR=str(root/"ipy"),MPLCONFIGDIR=str(root/"mpl"),MPLBACKEND="Agg")
    for nb in files:
        NotebookClient(nb,timeout=120,kernel_name="padcheck",
                       resources={"metadata":{"path":str(root)}},record_timing=False).execute()
    target = root/"nguyen_2013_outputs"
    original = read(target/"nguyen_2013_features.csv")
    assert [r["sample_id"] for r in original]==[s.sample_id for s in rows]
    features = np.array([[float(r[c]) for c in nguyen.COLUMNS] for r in original])
    local, _ = nguyen.extract(next(s.frames(("full",)))[1] for s in rows)
    np.testing.assert_allclose(local,features,rtol=0,atol=1e-12)
    train,dev,test = [np.array([s.split==k for s in rows]) for k in ("train","dev","test")]
    params, audit = nguyen.fit(local[train],[s.label for s in rows if s.split=="train"],
                               local[dev],[s for s in rows if s.split=="dev"])
    predictions = read(target/"evaluation"/"nguyen_2013_test_predictions.csv")
    svm = [r for r in predictions if r["method"]=="fusion_svm"]
    assert [r["sample_id"] for r in svm]==[s.sample_id for s in rows if s.split=="test"]
    scores = nguyen.predict(params,local[test])
    expected = np.array([float(r["score_bona_fide"]) for r in svm])
    error = float(np.max(np.abs(scores-expected)))
    np.testing.assert_allclose(scores,expected,rtol=0,atol=1e-7)
    return dict(purpose="synthetic interface check only",notebooks=EXPECTED,
                features_checked=int(features.size), frames=len(rows),svm_test_scores=len(svm),
                max_feature_error=float(np.max(np.abs(local-features))), max_svm_error=error,
                selected=audit["columns"],parameters=audit["parameters"],
                scope="One frame per attempt. Compare pre-threshold scores, not calibrated answers.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    with tempfile.TemporaryDirectory(prefix="padcheck_") as name:
        result=run(args.folder,Path(name))
    dump(args.out,result)
    print(result)
