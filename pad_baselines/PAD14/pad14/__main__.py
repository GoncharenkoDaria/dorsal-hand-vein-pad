"""PAD14. Run four additional methods, merge, or check a saved experiment."""

from pathlib import Path
import argparse
import json
import numpy as np
from . import PAD10, STUDY, PRIMARY, ADDED
from .dataset import context, prepare
from .reporting import merge, verify
from .runner import load, fit_one, replay


def predict(path, frames, reference=None):
    from vein_pad.features import read_frame
    from .classifiers import linear

    meta, net, state = load(path)
    if not frames:
        raise ValueError("Нужны кадры одной попытки")
    if len(set(p.resolve() for p in frames)) != len(frames):
        raise ValueError("Повтор кадра")
    item = meta["item"]
    if (item == 10) != (reference is not None):
        raise ValueError("Отдельный эталон требуется только для №10")
    if item == 10:
        from .fusion import describe, compare, fingerprint

        ref = read_frame(reference)
        desc = describe(ref)
        values = []
        for p in frames:
            a = read_frame(p)
            if fingerprint(a) == fingerprint(ref):
                raise ValueError("Эталон совпадает с запросом")
            values.append(compare(describe(a), desc))
        z = linear(values, state)
    else:
        from .training import torch, tensor, classify

        x = torch.stack([tensor(read_frame(p), item) for p in frames])
        z = classify(net, item, x, state, meta["batch"])
    if not np.isfinite(z).all():
        raise ValueError("Балл не определён")
    score = float(np.mean(z))
    return dict(
        item=item,
        view=meta["view"],
        frames=len(frames),
        score=score,
        threshold=meta["threshold"],
        accepted=score >= meta["threshold"],
    )


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for name in (
        "run",
        "prepare",
        "fit",
        "merge",
        "replay",
        "verify",
        "predict",
        "recover-alex",
    ):
        c = sub.add_parser(name)
        if name in ("run", "prepare"):
            group = c.add_mutually_exclusive_group(required=True)
            group.add_argument("--demo", action="store_true")
            group.add_argument("--nine", type=Path, help="Complete PADStudy run")
            c.add_argument(
                "--ten", type=Path, help="Corresponding PAD10 results folder"
            )
            c.add_argument(
                "--references", type=Path, help="Enrollment CSV for method 10"
            )
            c.add_argument("--out", type=Path, required=True)
        elif name == "predict":
            c.add_argument("model", type=Path)
            c.add_argument("frames", type=Path, nargs="+")
            c.add_argument("--reference", type=Path)
        else:
            c.add_argument("folder", type=Path)
            if name == "verify":
                c.add_argument("--ten", type=Path, default=PAD10 / "evidence")
                c.add_argument("--nine", type=Path, default=STUDY / "evidence")
            if name == "fit":
                c.add_argument("item", type=int, choices=list(ADDED))
            if name == "recover-alex":
                c.add_argument("view", choices=PRIMARY)
            if name in ("fit", "replay"):
                c.add_argument("--view", choices=PRIMARY)
            if name == "replay":
                c.add_argument("--item", type=int, choices=list(ADDED))
        if name in ("run", "fit"):
            c.add_argument("--epochs", type=int, default=6)
            c.add_argument("--seed", type=int, default=2805)
            c.add_argument("--batch", type=int, default=8)
        if name not in ("merge", "prepare", "verify"):
            c.add_argument("--threads", type=int, default=4)
    args = p.parse_args(argv)
    if args.action in ("prepare", "run") and (
        (args.demo and (args.ten or args.references))
        or (args.nine and not (args.ten and args.references))
    ):
        p.error("Выберите --demo либо --nine, --ten и --references вместе.")
    return args


def main(argv=None):
    args = parse(argv)
    name = args.action
    if name == "verify":
        info = verify(args.folder, args.ten, args.nine)
        print(
            "Проверены 14 методов, 42 основные и 28 контрольных строк.", info["dataset"]
        )
        return
    if name in ("prepare", "run"):
        path = args.out.resolve()
        prepare(
            path,
            args.nine.resolve() if args.nine else None,
            args.ten.resolve() if args.ten else None,
            args.references,
        )
        if name == "prepare":
            return
    elif name != "predict":
        path = args.folder.resolve()
    if name == "merge":
        merge(path)
        print("Сравнение готово", path / "results")
        return
    from asaari.engine import configure
    import cv2

    configure(args.threads)
    cv2.setNumThreads(1)
    if name == "predict":
        print(
            json.dumps(
                predict(args.model, args.frames, args.reference), allow_nan=False
            )
        )
        return
    ctx = context(path)
    if name == "recover-alex":
        from .recover import recover_alex

        recover_alex(path, ctx, args.view)
        return
    items = [args.item] if getattr(args, "item", None) else list(ADDED)
    views = [args.view] if getattr(args, "view", None) else PRIMARY
    count = 0
    for i in items:
        for v in views:
            if name == "replay":
                count += replay(path, ctx, i, v)
            else:
                fit_one(path, ctx, i, v, args.epochs, args.seed, args.batch)
    if name == "replay":
        print("Повторно сверены покадровые оценки", count)
    if name == "run":
        merge(path)
        print("Сравнение готово", path / "results")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, AssertionError) as err:
        raise SystemExit(f"Ошибка проверки или запуска: {err}") from err
