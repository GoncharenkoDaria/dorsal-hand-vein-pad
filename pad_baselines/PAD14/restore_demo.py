"""Recreate only the synthetic release from verified local checkpoints."""

from pathlib import Path
import argparse
import shutil
import json
from pad14 import ROOT, ADDED, PRIMARY
from pad14.dataset import prepare
from pad14.reporting import verify, merge
from study.runner import digest, read


def restore(checkpoints, dest):
    evidence = ROOT / "evidence"
    info = verify(evidence)
    if not info["synthetic"] or info["references"] != "independent_synthetic":
        raise ValueError("Разрешена только синтетическая серия")
    if dest.exists() or dest.resolve().is_relative_to(checkpoints.resolve()):
        raise FileExistsError("Нужна новая отдельная папка")
    wanted = {
        (int(r["item"]), r["stage"]): r["model_sha256"]
        for r in read(evidence / "models.csv")
    }
    data = []
    for i in ADDED:
        for view in PRIMARY:
            local = Path(str(i)) / view
            parent = checkpoints / local
            audit = json.loads((parent / "audit.json").read_text("utf8"))
            files = {"model.npz", "frames.csv"} | (
                {"fusion.csv", "matches.csv"} if i == 10 else {"training.csv"}
            )
            if i == 8:
                files.add("pca.csv")
            if (
                audit["files"] != {f: digest(parent / f) for f in files}
                or audit["files"]["model.npz"] != wanted[i, view]
            ):
                raise ValueError(f"Модель или журнал изменены. №{i} {view}")
            data.extend(local / n for n in files | {"audit.json"})
    prepare(dest)
    for name in data:
        out = dest / name
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("xb") as f, (checkpoints / name).open("rb") as src:
            shutil.copyfileobj(src, f)
    rebuilt = merge(dest)
    if rebuilt != info:
        raise ValueError("Восстановленная таблица отличается от выпуска")
    print("Серия восстановлена и сверена", dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoints", type=Path)
    p.add_argument("out", type=Path)
    opts = p.parse_args()
    restore(opts.checkpoints, opts.out)
