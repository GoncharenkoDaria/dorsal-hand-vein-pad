"""Command-line entrypoint. Local data only except for explicit fetch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .assets import ASSETS, fetch, load_banks
from .data import make_vera_manifest, read_manifest, stream_frames
from .demo import make_demo
from .experiment import predict, run
from .features import METHODS, VIEWS, extract, read_frame
from .real7 import prepare_real7
from .reference import compare_examples, compare_reference_views, replay


def _options(p):
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--views", nargs="+", choices=VIEWS, default=list(VIEWS))
    p.add_argument("--rule", choices=["eer", "min_hter"], default="eer")
    p.add_argument("--C", type=float, default=1.0)


def main(argv=None):
    cli = argparse.ArgumentParser(description="Проект 2805. Tomé 2015, пункты 2–5.")
    cli.add_argument("--cache", type=Path, default=Path(".cache"))
    cmds = cli.add_subparsers(dest="action", required=True)
    fetcher = cmds.add_parser(
        "fetch", help="Получить опубликованные фильтры или готовые оценки"
    )
    fetcher.add_argument("asset", choices=[*ASSETS, "all"])
    for name in ("run", "demo"):
        p = cmds.add_parser(
            name,
            help="Эксперимент по CSV"
            if name == "run"
            else "Проверка на искусственных текстурах",
        )
        if name == "run":
            p.add_argument("manifest", type=Path)
            p.add_argument("--dataset", required=True)
        p.add_argument("--out", type=Path, required=True)
        _options(p)
    p = cmds.add_parser("validate", help="Проверить кадры, разметку и состав выборок")
    p.add_argument("manifest", type=Path)
    p.add_argument("--views", nargs="+", choices=VIEWS, default=list(VIEWS))
    p = cmds.add_parser("inspect", help="Проверить извлечение признаков без модели")
    p.add_argument("frame", type=Path)
    p.add_argument("--view", choices=VIEWS, default="full")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p = cmds.add_parser(
        "predict",
        help="Кадр или серия одного предъявления, полный кадр либо готовая ROI",
    )
    p.add_argument("model", type=Path)
    p.add_argument("frames", type=Path, nargs="+")
    pairs = cmds.add_parser("pairs", help="Сравнить ошибки на парных оценках конкурса")
    pairs.add_argument("--out", required=True, type=Path)
    for action in ("replay", "compare"):
        p = cmds.add_parser(
            action,
            help="Проверка конкурсных оценок"
            if action == "replay"
            else "Сверка FSBE по примерам VERA",
        )
        if action == "compare":
            p.add_argument("folder", type=Path)
        p.add_argument("--out", required=True, type=Path)
    p = cmds.add_parser("vera", help="Подготовить CSV для локальной VERA")
    p.add_argument("root", type=Path)
    p = cmds.add_parser(
        "real7", help="Подготовить отдельную рабочую копию REAL7 для Tomé"
    )
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--channel", default="910")
    p.add_argument("--hand", choices=["R", "L"], default="R")
    p.add_argument("--dev", choices=list("1234"), default="4")
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--extra-limit", type=int, default=70)
    p.add_argument("--white-level", type=float)
    p.add_argument("--without-unseen", action="store_true")
    args = cli.parse_args(argv)
    action = args.action
    if action == "fetch":
        for name in ASSETS if args.asset == "all" else [args.asset]:
            print(fetch(name, args.cache))
    elif action == "validate":
        items = read_manifest(args.manifest)
        views = sum(1 for _ in stream_frames(items, args.views))
        print(
            f"OK: {len(items)} кадров, {views} входов, {len({s.subject for s in items})} участников"
        )
    elif action == "predict":
        print(
            json.dumps(
                predict(args.model, [read_frame(x) for x in args.frames], args.cache)
            )
        )
    elif action == "inspect":
        image = read_frame(args.frame)
        banks = load_banks(args.cache / "bsif.zip") if "guc" in args.methods else None
        for m in args.methods:
            feat = extract(image, m, args.view, banks)
            print(
                m,
                args.view,
                "dim",
                feat.size,
                f"score={feat[0]:.10g}" if m == "idiap" else "",
            )
    elif action == "vera":
        print(make_vera_manifest(args.root))
    elif action == "real7":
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
    elif action == "pairs":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        compare_reference_views(args.cache, args.out)
        print("Парные ошибки по опубликованным оценкам конкурса.", args.out)
    elif action in ("replay", "compare"):
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if action == "replay":
            checks = [
                v["matches"]
                for v in replay(args.cache, args.out)
                if v["dev_rule"] == "min_hter"
            ]
            print("Опубликованные оценки, только проверка метрик.")
        else:
            checks = [
                v["match"] for v in compare_examples(args.folder, args.cache, args.out)
            ]
            print("Проверка вычислений FSBE на 029.")
        print(f"Совпали {sum(checks)} из {len(checks)}")
        return int(not all(checks))
    elif action in ("run", "demo"):
        if "guc" in args.methods:
            load_banks(args.cache / "bsif.zip")
        if action == "demo":
            print(
                "Проверка кода на искусственных текстурах. Числа не измеряют защиту биометрии."
            )
            if args.out.exists():
                raise FileExistsError(args.out)
            manifest = make_demo(args.out / "textures")
            dest = args.out / "out"
            dataset = "synthetic_software_test"
        else:
            manifest, dest, dataset = args.manifest, args.out, args.dataset
        result = run(
            manifest,
            dest,
            args.cache,
            args.methods,
            args.views,
            args.rule,
            args.C,
            dataset,
            progress=True,
        )
        print(f"Готово: {len(result['results'])} вариантов. Файлы в {dest}.")
    return 0
