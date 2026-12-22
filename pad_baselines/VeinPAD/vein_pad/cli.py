"""Командная строка проекта №2805 для пунктов 9, 12, 13."""

import json
from argparse import ArgumentParser
from pathlib import Path

import cv2

from .compare import compare
from .data import make_vera_manifest, read_manifest, stream_frames
from .debiasi50 import evaluate_half
from .demo import make_demo
from .experiment import predict, run
from .features import METHODS, PROFILES, VIEWS, dense_sift, haralick, nss, read_frame
from .real7 import prepare_real7


def main(argv=None):
    cv2.setNumThreads(1)
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    for task, help_text in (
        ("demo", "Проверка на искусственных текстурах"),
        ("run", "Обучение, калибровка и тест по CSV"),
    ):
        p = sub.add_parser(task, help=help_text)
        if task == "run":
            p.add_argument("manifest", type=Path)
            p.add_argument("--dataset", required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
        p.add_argument("--views", choices=VIEWS, nargs="+", default=VIEWS)
        p.add_argument("--profile", choices=("auto", *PROFILES), default="auto")
        p.add_argument("--rule", choices=("eer", "min_hter"), default="eer")
        p.add_argument("--seed", type=int, default=2805)
    p = sub.add_parser(
        "debiasi50", help="Отдельный покадровый протокол 50/50 для известных типов атак"
    )
    p.add_argument("manifest", type=Path)
    p.add_argument("--dataset", required=True)
    p.add_argument("--labels", type=Path, help="sample_id,hand,perspective")
    p.add_argument("--views", choices=VIEWS, nargs="+", default=VIEWS)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("extract", help="Признаки одного кадра, для SIFT локальные дескрипторы")
    p.add_argument("frame", type=Path)
    p.add_argument("--method", choices=METHODS, default="debiasi")
    p.add_argument("--out", type=Path)
    p = sub.add_parser("check", help="Проверка манифеста и изображений")
    p.add_argument("manifest", type=Path)
    p.add_argument("--views", choices=VIEWS, nargs="+", default=VIEWS)
    p = sub.add_parser("predict", help="Оценка одного предъявления")
    p.add_argument("model", type=Path)
    p.add_argument("frames", nargs="+", type=Path)
    p = sub.add_parser("compare", help="Парная проверка восьми методов по трём каталогам")
    p.add_argument("tome", type=Path)
    p.add_argument("qiu", type=Path)
    p.add_argument("pad", type=Path)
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
        result = run(
            manifest,
            out,
            dataset=dataset,
            profile=args.profile,
            methods=args.methods,
            views=args.views,
            seed=args.seed,
            rule=args.rule,
            progress=True,
        )
        for k, v in result["results"].items():
            m = v["test"]
            print(
                f"{k:20s} APCER {m['apcer_pooled']:.2%}   BPCER {m['bpcer']:.2%}   ACER {m['acer']:.2%}"
            )
        print(out / "summary.csv")
    elif task == "debiasi50":
        evaluate_half(
            args.manifest, args.out, metadata=args.labels, views=args.views, dataset=args.dataset
        )
        print(args.out / "debiasi50.json")
    elif task == "extract":
        import numpy as np

        x = dict(debiasi=nss, haralick=haralick, sift=dense_sift)[args.method](
            read_frame(args.frame)
        )
        if args.out:
            with args.out.open("xb") as f:
                np.save(f, x, allow_pickle=False)
        print(json.dumps(dict(shape=x.shape), indent=2))
    elif task == "check":
        rows = read_manifest(args.manifest)
        n = sum(1 for _ in stream_frames(rows, args.views))
        print(f"Проверено {len(rows)} строк, {n} изображений")
    elif task == "compare":
        compare(args.tome, args.qiu, args.pad, args.out)
        print(args.out)
    elif task == "predict":
        print(json.dumps(predict(args.model, [read_frame(p) for p in args.frames]), indent=2))
    elif task == "vera":
        print(make_vera_manifest(args.root))
    elif task == "real7":
        print(
            prepare_real7(
                args.root,
                args.out,
                args.channel,
                args.hand,
                args.dev,
                args.limit,
                args.extra_limit,
                args.white_level,
                not args.without_unseen,
            )
        )
