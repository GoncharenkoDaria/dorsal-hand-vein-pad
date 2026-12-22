"""Командная строка проекта №2805 для пункта 6."""
from argparse import ArgumentParser
import json
from pathlib import Path

from .compare import compare
from .data import make_vera_manifest, read_manifest, stream_frames
from .demo import make_demo
from .experiment import predict, run
from .features import Config, SCHEMES, VIEWS, extract_many, read_frame
from .model import PROTOCOLS
from .real7 import prepare_real7


def _config(p):
    p.add_argument("--weight", type=float, default=12)
    p.add_argument("--radius", type=int, default=3)
    p.add_argument("--coding", choices=("u2", "raw"), default="u2")
    p.add_argument("--max-iter", type=int, default=600)
    p.add_argument("--tolerance", type=float, default=0.0005)


def config(args):
    return Config(args.weight, args.radius, args.coding, args.max_iter, args.tolerance)


def main(argv=None):
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    for task, help_text in (("demo", "Проверка на искусственных текстурах"),
                            ("run", "Обучение, калибровка и тест по CSV")):
        p = sub.add_parser(task, help=help_text)
        if task == "run":
            p.add_argument("manifest", type=Path)
            p.add_argument("--dataset", required=True)
        p.add_argument("--out", type=Path, required=True)
        choice = p.add_mutually_exclusive_group()
        choice.add_argument("--schemes", choices=SCHEMES, nargs="+", default=["qiu"])
        choice.add_argument("--study", action="store_true", help="Все 8 вариантов таблицы V")
        p.add_argument("--views", choices=VIEWS, nargs="+", default=VIEWS)
        p.add_argument("--protocol", choices=PROTOCOLS, default="paper80")
        p.add_argument("--rule", choices=("eer", "min_hter"), default="eer")
        p.add_argument("--C", type=float, default=1.0)
        p.add_argument("--seed", type=int, default=2805)
        _config(p)
    p = sub.add_parser("extract", help="Проверка одного кадра без классификации")
    p.add_argument("frame", type=Path)
    p.add_argument("--scheme", choices=SCHEMES, default="qiu")
    p.add_argument("--out", type=Path, help="Сохранить вектор в локальный NPY")
    _config(p)
    p = sub.add_parser("check", help="Проверка манифеста и изображений")
    p.add_argument("manifest", type=Path)
    p.add_argument("--views", choices=VIEWS, nargs="+", default=VIEWS)
    p = sub.add_parser("predict", help="Оценка одного предъявления")
    p.add_argument("model", type=Path)
    p.add_argument("frames", nargs="+", type=Path)
    p = sub.add_parser("compare", help="Парная проверка №2–6 по двум каталогам результатов")
    p.add_argument("tome", type=Path)
    p.add_argument("qiu", type=Path)
    p.add_argument("--out", type=Path, required=True)
    sub.add_parser("vera", help="Манифест полного VERA FVD").add_argument("root", type=Path)
    p = sub.add_parser("real7", help="Предварительный адаптер формата из демонстрации REAL7")
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--channel", default="910")
    p.add_argument("--hand", choices=("R", "L"), default="R")
    p.add_argument("--dev", choices=list("1234"), default="4")
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--extra-limit", type=int, default=70)
    p.add_argument("--white-level", type=float)
    p.add_argument("--without-unseen", action="store_true")
    args = cli.parse_args(argv)
    task = args.action
    if task in ("run", "demo"):
        if task == "demo":
            args.out.mkdir(parents=True, exist_ok=False)
            manifest = make_demo(args.out / "textures")
            out = args.out / "out"
            dataset = "synthetic_software_test"
            print("Искусственные текстуры. По ним нельзя оценивать защиту на кистях.")
        else:
            manifest, out, dataset = args.manifest, args.out, args.dataset
        result = run(manifest, out, dataset=dataset, cfg=config(args), protocol=args.protocol,
                     schemes=tuple(SCHEMES) if args.study else args.schemes, views=args.views,
                     seed=args.seed, C=args.C, rule=args.rule, progress=True)
        for k, v in result["results"].items():
            m = v["test"]
            print(f"{k:20s} APCER {m['apcer_pooled']:.2%}   BPCER {m['bpcer']:.2%}   ACER {m['acer']:.2%}")
        print(out / "summary.csv")
    elif task == "extract":
        import numpy as np
        vec, diag = extract_many(read_frame(args.frame), [args.scheme], config(args))
        x = vec[args.scheme]
        if diag and not diag["converged"]:
            raise ValueError("TV не сошёлся, увеличьте --max-iter")
        if args.out:
            with args.out.open("xb") as f:
                np.save(f, x, allow_pickle=False)
        print(json.dumps(dict(features=len(x), tv=diag), indent=2))
    elif task == "check":
        rows = read_manifest(args.manifest)
        n = 0
        for _, _, image, _ in stream_frames(rows, args.views):
            if min(image.shape) < 14:
                raise ValueError("Для стандартного радиуса 3 нужно не менее 14 × 14 пикселей")
            n += 1
        print(f"Проверено {len(rows)} строк, {n} изображений")
    elif task == "compare":
        compare(args.tome, args.qiu, args.out)
        print(args.out)
    elif task == "predict":
        print(json.dumps(predict(args.model, [read_frame(p) for p in args.frames]), indent=2))
    elif task == "vera":
        print(make_vera_manifest(args.root))
    elif task == "real7":
        print(prepare_real7(args.root, args.out, args.channel, args.hand, args.dev, args.limit,
                            args.extra_limit, args.white_level, not args.without_unseen))
