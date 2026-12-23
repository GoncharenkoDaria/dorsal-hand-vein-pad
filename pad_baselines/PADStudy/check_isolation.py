"""Reproduce the held-out-frame check using only synthetic textures and the local BSIF cache."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from study import ROOT, METHODS
from study.runner import train,read,part,digest,dump
from vein_pad.demo import make_demo
from vein_pad.data import read_manifest


def verify_models(before,after):
    count=0
    for group,view,kind in [("original","full","full"),("original","raw","cropped"),
                             ("stretched","norm","cropped")]:
        for i,name in METHODS.items():
            if i==1:
                path=Path(group)/view/"nguyen.npz"
            else:
                path=Path(group)/part(i)/"models"/f"{name}_{kind}.npz"
            with np.load(before/path,allow_pickle=False) as a, np.load(after/path,allow_pickle=False) as b:
                if set(a.files)!=set(b.files):
                    raise ValueError(f"{name}/{view}: разная структура")
                for key in a.files:
                    np.testing.assert_array_equal(a[key],b[key],err_msg=f"{name}/{view}/{key}")
            count+=1
    return count


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--cache",type=Path,default=ROOT.parent/"Tome2015"/".cache")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    before,after=args.out/"base",args.out/"changed"
    for folder in (before,after):
        manifest=make_demo(folder/"data")
        if folder==after:
            for s in read_manifest(manifest):
                if s.split=="test":
                    with Image.open(s.full) as img:
                        image=np.array(img)
                    Image.fromarray(255-np.flip(image,1)).save(s.full)
        train(manifest,folder,"synthetic_software_test",args.cache)
    changes=0
    for row in read(before/"data"/"manifest.csv"):
        altered=digest(before/"data"/row["full"])!=digest(after/"data"/row["full"])
        if altered!=(row["split"]=="test"):
            raise ValueError("Нарушена изоляция тестовых данных")
        changes+=int(altered)
    count=verify_models(before,after)
    archive=ROOT.parent/"VeinPAD"/"evidence"/"comparison.csv"
    same=digest(before/"original"/"comparison.csv")==digest(archive)
    dump(args.out/"isolation.json",dict(changed_test_frames=changes,
          identical_npz_models_and_thresholds=count, prior_16_rows_match=same))
    print("Изменено тестовых кадров",changes,"Совпало моделей",count,"Совпал архив",same)


if __name__=="__main__":
    main()
