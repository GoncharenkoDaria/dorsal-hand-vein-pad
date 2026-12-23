"""Train candidate 14, score one presentation, or verify a previous comparison."""

import argparse
import json
from pathlib import Path
from . import PRIMARY
from .experiment import setup, fit_one
from .results import merge, verify


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="action", required=True)
    for name in ("run", "prepare"):
        c = cmd.add_parser(name)
        src = c.add_mutually_exclusive_group(required=True)
        src.add_argument(
            "--demo", action="store_true", help="Recreate the checked synthetic inputs"
        )
        src.add_argument(
            "--baseline", type=Path, help="Complete PADStudy run including inputs/"
        )
        c.add_argument("--out", type=Path, required=True)
    for name in ("fit", "score", "merge", "verify"):
        c = cmd.add_parser(name)
        c.add_argument("folder", type=Path)
        if name in ("fit", "score"):
            c.add_argument("view", choices=PRIMARY)
        if name == "verify":
            c.add_argument("--baseline", type=Path)
    c = cmd.add_parser("predict")
    c.add_argument("model", type=Path)
    c.add_argument("frames", type=Path, nargs="+")
    for name in ("run", "fit", "score", "predict"):
        c = cmd.choices[name]
        c.add_argument("--threads", type=int, default=4)
        if name in ("run", "fit"):
            c.add_argument("--epochs", type=int, default=None)
            c.add_argument("--batch", type=int, default=8)
            c.add_argument("--seed", type=int, default=2805)
            c.add_argument(
                "--validation", choices=("genuine", "balanced"), default="genuine"
            )
            c.add_argument(
                "--basic",
                action="store_true",
                help="Use only spatial transforms and Gaussian noise",
            )
    return p


def main():
    args = parser().parse_args()
    action = args.action
    if action == "verify":
        info = verify(args.folder, args.baseline)
        print(
            f"Проверено {len(info['methods'])} методов, 30 основных и 20 контрольных строк."
        )
        return
    if action in ("run", "prepare"):
        work = args.out.resolve()
        base = args.baseline.resolve() if args.baseline else None
        if base and (work.is_relative_to(base) or work == base):
            raise ValueError("Разместите новый опыт отдельно от базового")
        setup(work, base)
        if action == "prepare":
            return
    elif action != "predict":
        work = args.folder.resolve()
    if action != "merge":
        from .engine import configure, Settings

        configure(args.threads)
        if action == "score":
            from .checkpoint import score_checkpoint

            score_checkpoint(work, args.view)
            print("Модель и оценки проверены", args.view)
            return
        if action == "predict":
            from .engine import load_model, predict

            model, params = load_model(args.model)
            print(json.dumps(predict(model, params, args.frames), ensure_ascii=False))
            return
        synthetic = json.loads((work / "source.json").read_text("utf8"))["synthetic"]
        epochs = (6 if synthetic else 100) if args.epochs is None else args.epochs
        cfg = Settings(epochs, args.seed, args.batch, not args.basic, args.validation)
        for view in PRIMARY if action == "run" else (args.view,):
            fit_one(work, view, cfg)
        if action == "fit":
            return
    merge(work)
    print("Сравнение готово", work / "results" / "comparison.csv")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as err:
        raise SystemExit(f"Ошибка: {err}") from err
