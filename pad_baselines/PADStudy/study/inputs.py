"""Produce lossless paired inputs. Never assume a supplied cropped file is raw."""
from hashlib import sha256
from pathlib import Path
import numpy as np
from PIL import Image
from vein_pad.data import read_manifest, stream_frames, write_manifest
from vein_pad.experiment import save_csv
from vein_pad.features import check_frame

def stretch(raw):
    x = check_frame(raw).astype(np.float64)
    return np.rint(255.0 * (x - x.min()) / np.ptp(x)).astype(np.uint8)


def region(frame, box=None, size=None):
    """Match the REAL7 adapter for uint8, including centroid rounding and edge replication."""
    check_frame(frame)
    if (box is None) == (size is None):
        raise ValueError("Нужны координаты ROI либо один явный размер для центра яркости")
    if box is not None:
        x, y, w, h = box
        if (not all(isinstance(k, (int, np.integer)) for k in box)
                or min(x, y) < 0 or w < 22 or h < 16
                or x+w > frame.shape[1] or y+h > frame.shape[0]):
            raise ValueError("Неверная геометрия ROI, минимум 22 × 16 (ширина × высота)")
        if (h,w) == frame.shape:
            raise ValueError("ROI совпадает с полным кадром")
        return check_frame(frame[y:y+h, x:x+w]), (x, y, w, h), False
    if not isinstance(size, (int, np.integer)) or size < 23 or size % 2 == 0 or size > min(frame.shape):
        raise ValueError("Сторона квадрата должна быть нечётной, от 23 до меньшей стороны кадра")
    y,x = [int(np.rint(np.average(np.arange(n), weights=frame.sum(axis=1-i))))
           -size//2 for i,n in enumerate(frame.shape)]
    h,w = frame.shape
    yy,xx = (np.arange(size)+y).clip(0,h-1), (np.arange(size)+x).clip(0,w-1)
    padded = x < 0 or y < 0 or x+size > w or y+size > h
    return check_frame(frame[np.ix_(yy,xx)]), (x,y,size,size), padded


def prepare(manifest, out, centroid_size=None):
    """The two new manifests refer to exactly the same ordered set of full images."""
    samples = read_manifest(Path(manifest))
    if centroid_size is not None and any(s.roi is not None for s in samples):
        raise ValueError("Уже заданы координаты ROI. Не заменяйте их центром яркости")
    if centroid_size is None and any(s.roi is None for s in samples):
        raise ValueError("Нужна roi для каждого кадра. Готовый cropped может уже содержать нормировку. "
                         "Для восстановления из full можно указать --centroid-size 381.")
    out.mkdir(exist_ok=False, parents=True)
    for d in ("full","raw","norm"):
        (out/d).mkdir()
    manifests = {"raw": [], "norm": []}
    audit = []
    seen = {}
    for i, (s, _, full, digest) in enumerate(stream_frames(samples, ("full",))):
        raw, (x,y,w,h), padded = region(full, s.roi, centroid_size)
        norm = stretch(raw)
        name = f"{i:07d}.png"
        meta = [s.sample_id,s.subject,s.presentation,s.split,
                "bona_fide" if s.label else "attack",s.attack_type,"full/"+name]
        for kind, a in (("full",full),("raw",raw),("norm",norm)):
            key = sha256(str(a.shape).encode()+a.tobytes()).hexdigest()
            if seen.setdefault(key, i) != i:
                raise ValueError(f"{s.sample_id}/{kind}: дубликат пикселей на разных кадрах")
            Image.fromarray(a).save(out/kind/name, compress_level=2)
            if kind != "full":
                manifests[kind].append(meta+[kind+"/"+name,""])
        audit.append(dict(sample_id=s.sample_id, sha256_full=digest, x=x, y=y, w=w, h=h,
                          edge_padding=int(padded), minimum=int(raw.min()), maximum=int(raw.max()),
                          changed_pixels=int(np.count_nonzero(raw != norm))))
    for view, records in manifests.items():
        write_manifest(out/(view+".csv"),records)
    save_csv(out/"geometry.csv",audit)
    return out/"raw.csv", out/"norm.csv"


def native_manifest(samples, path, view="full"):
    """Export a one-frame-per-attempt CSV only for the two original attack labels."""
    if view not in ("full", "cropped"):
        raise ValueError("Неизвестный вид кадра")
    if {s.attack_type for s in samples if s.split=="test"} != {"","print","display"}:
        raise ValueError("Для ноутбуков нужны print и display в test. Типы не подменяются.")
    chosen = {}
    for s in sorted(samples, key=lambda x:x.sample_id):
        if s.attack_type not in {"","print","display"}:
            raise ValueError("Ноутбуки поддерживают только print и display. Типы не подменяются.")
        chosen.setdefault(s.presentation,s)
    records = []
    for key, s in chosen.items():
        image = s.full if view=="full" else s.cropped
        if image is None:
            raise ValueError("Подайте подготовленный манифест с файлами фрагментов")
        relative = image.relative_to(path.parent.resolve()).as_posix()
        records.append(dict(sample_id=key, image_path=relative, group_id=s.subject,
                            label="bona_fide" if s.label else "attack",
                            attack_type=s.attack_type or "none",split="val" if s.split=="dev" else s.split))
    save_csv(path,records)
    return records
