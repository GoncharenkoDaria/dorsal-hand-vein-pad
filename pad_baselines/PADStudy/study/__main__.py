"""CLI for the controlled PAD experiment."""
import argparse
from pathlib import Path
from tome_pad.assets import fetch
from vein_pad.demo import make_demo
from vein_pad.data import read_manifest,stream_frames
from . import ROOT
from .inputs import native_manifest, region, stretch
from .runner import train, digest
from .results import publish, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo",action="store_true")
    source.add_argument("--manifest",type=Path)
    source.add_argument("--verify",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--dataset")
    parser.add_argument("--centroid-size",type=int)
    parser.add_argument("--cache",type=Path, default=ROOT.parent/"Tome2015"/".cache")
    parser.add_argument("--fetch-bsif",action="store_true")
    parser.add_argument("--check-only",action="store_true")
    parser.add_argument("--export-native",action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify(args.verify)
        print("Проверены пороги, решения и сводные таблицы.")
        return
    if args.check_only:
        if not args.manifest:
            parser.error("--check-only требует --manifest")
        rows=read_manifest(args.manifest)
        for s,_,frame,_ in stream_frames(rows,("full",)):
            raw,_,_=region(frame,s.roi,args.centroid_size)
            stretch(raw)
        print(f"Предварительно проверено кадров: {len(rows)}. Обучение не запущено.")
        return
    if args.out is None or args.out.exists():
        parser.error("Задайте новый каталог --out")
    if args.manifest and not (args.dataset or "").strip():
        parser.error("Для --manifest нужно обезличенное имя --dataset")
    if args.demo and (args.centroid_size is not None or args.export_native or args.dataset):
        parser.error("Демонстрация использует фиксированные координаты и искусственные типы атак.")
    if args.fetch_bsif:
        fetch("bsif",args.cache)
    if not (args.cache/"bsif.zip").is_file():
        parser.error("Укажите --cache с bsif.zip или явно разрешите загрузку --fetch-bsif")
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    manifest = make_demo(out/"demo") if args.demo else args.manifest.resolve()
    dataset = "synthetic_software_test" if args.demo else args.dataset
    if args.demo:
        print("Только искусственные текстуры. Не оценка защиты стенда.",flush=True)
    source_hash = digest(manifest)
    samples,views,hashes = train(manifest,out,dataset,args.cache.resolve(),args.centroid_size)
    if source_hash!=digest(manifest):
        raise ValueError("Исходный CSV изменился во время запуска")
    if args.export_native:
        for tag,mode,kind in [("full","raw","full"),("raw","raw","cropped"),("norm","norm","cropped")]:
            native_manifest(read_manifest(out/"inputs"/(mode+".csv")),
                            out/"inputs"/("nguyen_"+tag+".csv"), kind)
    publish(samples,views,hashes,out,dataset,source_hash,args.centroid_size,args.demo)
    verify(out)
    print(f"Готово. 9 методов × 3 вида, проверены 2 дополнительных режима. {out/'comparison.csv'}")


if __name__=="__main__":
    try:
        main()
    except (ValueError,OSError) as exc:
        raise SystemExit(f"Ошибка: {exc}") from exc
