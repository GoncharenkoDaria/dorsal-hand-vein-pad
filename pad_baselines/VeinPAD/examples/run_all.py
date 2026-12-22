"""One manifest and one validated comparison for detectors 2–6, 9, 12 and 13."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from vein_pad.compare import compare
from vein_pad.data import read_manifest, stream_frames
from vein_pad.demo import make_demo


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--manifest", type=Path)
    p.add_argument("--dataset")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--views", nargs="+", choices=["full", "cropped"], default=["full", "cropped"])
    p.add_argument("--cache", type=Path, help="Directory containing Tomé bsif.zip")
    p.add_argument(
        "--fetch-bsif", action="store_true", help="Allow download of published Tomé filters"
    )
    args = p.parse_args()
    if args.manifest and not args.dataset:
        p.error("--manifest requires --dataset")
    if len(set(args.views)) != len(args.views):
        p.error("Повтор вида изображения")
    root = Path(__file__).resolve().parents[1]
    tome, qiu = root.parent / "Tome2015", root.parent / "Qiu2018"
    out = args.out.resolve()
    cache = (args.cache or tome / ".cache").resolve()
    env = os.environ.copy()
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )

    def call(folder, module, options):
        print(folder.name, flush=True)
        subprocess.run(
            [sys.executable, "-m", module, *map(str, options)], check=True, cwd=folder, env=env
        )

    for folder, module in ((tome, "tome_pad"), (qiu, "qiu_pad"), (root, "vein_pad")):
        if not (folder / module / "__main__.py").is_file():
            raise FileNotFoundError(f"Нет модуля {folder / module}")
    if out.exists():
        raise FileExistsError(out)
    if args.fetch_bsif:
        call(tome, "tome_pad", ["--cache", cache, "fetch", "bsif"])
    if not (cache / "bsif.zip").is_file():
        raise FileNotFoundError(
            "Нет фильтров Tomé. Задайте --cache или явно разрешите --fetch-bsif"
        )
    if args.demo:
        manifest = make_demo(out / "textures")
        dataset = "synthetic_software_test"
        print("Искусственные текстуры. Оценивается работоспособность программы.", flush=True)
    else:
        manifest = args.manifest.resolve()
        dataset = args.dataset
    frames = sum(1 for _ in stream_frames(read_manifest(manifest), args.views))
    print("Проверено входов", frames, flush=True)
    common = ["run", manifest, "--dataset", dataset, "--views", *args.views, "--out"]
    call(tome, "tome_pad", ["--cache", cache, *common, out / "tome"])
    call(qiu, "qiu_pad", [*common, out / "qiu"])
    call(root, "vein_pad", [*common, out / "pad"])
    table = compare(out / "tome", out / "qiu", out / "pad", out / "comparison.csv")
    print(f"Готово. Проверены {len(table)} строк. {out / 'comparison.csv'}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Ошибка: {exc}") from exc
