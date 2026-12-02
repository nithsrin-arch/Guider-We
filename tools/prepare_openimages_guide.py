#!/usr/bin/env python3
"""Build an indoor + outdoor YOLO dataset for Guide Mode from Google Open Images.

Open Images V6 (CC BY 4.0) has box labels for most guide classes: door,
stairs, stop sign, traffic light/sign, vehicles, people, furniture, etc.
This script picks images from the validation + test splits that contain those
classes (rare classes first), downloads them resized, and writes YOLO labels.

    python tools/prepare_openimages_guide.py --out datasets/guide_oi --per-class 220

Then train:  python tools/train_guide_vision.py train --data datasets/guide_oi/data.yaml
Classes Open Images does not have (crosswalk, curb, elevator, exit sign,
traffic cone, wet-floor sign) need your own labelled photos (see `merge`).
"""

from __future__ import annotations

import argparse
import csv
import io
import random
import sys
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BOX_CSV = "https://storage.googleapis.com/openimages/v5/{split}-annotations-bbox.csv"
TRAIN_BOX_CSV = "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv"
CLASS_CSV = "https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv"
IMG_URL = "https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg"

# Open Images class name -> Guide Mode class name.
CLASS_MAP: dict[str, str] = {
    "Person": "person", "Man": "person", "Woman": "person", "Boy": "person", "Girl": "person",
    "Bicycle": "bicycle", "Car": "car", "Taxi": "car", "Van": "car", "Motorcycle": "motorcycle",
    "Bus": "bus", "Truck": "truck", "Traffic light": "traffic light", "Stop sign": "stop sign",
    "Traffic sign": "traffic sign", "Fire hydrant": "fire hydrant", "Bench": "bench",
    "Waste container": "trash can", "Dog": "dog", "Street light": "street light",
    "Parking meter": "parking meter", "Wheelchair": "wheelchair",
    "Door": "door", "Stairs": "stairs", "Chair": "chair", "Couch": "couch", "Sofa bed": "couch",
    "Table": "table", "Coffee table": "table", "Kitchen & dining room table": "table", "Desk": "table",
    "Bed": "bed", "Toilet": "toilet", "Sink": "sink", "Refrigerator": "refrigerator",
    "Television": "tv", "Laptop": "laptop", "Backpack": "backpack", "Bottle": "bottle",
    "Mug": "cup", "Coffee cup": "cup", "Book": "book", "Houseplant": "potted plant",
}
CLASSES: list[str] = sorted(set(CLASS_MAP.values()), key=list(dict.fromkeys(CLASS_MAP.values())).index)


def fetch_csv(url: str) -> list[list[str]]:
    with urllib.request.urlopen(url, timeout=120) as resp:
        text = resp.read().decode("utf-8")
    return list(csv.reader(io.StringIO(text)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="datasets/guide_oi")
    ap.add_argument("--per-class", type=int, default=220, help="Target images per class")
    ap.add_argument("--val-frac", type=float, default=0.12)
    ap.add_argument("--size", type=int, default=640, help="Resize longest side to this")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rare-from-train", type=int, default=0,
                    help="Also stream the (2 GB) train split to top up classes below this many images")
    args = ap.parse_args()
    random.seed(args.seed)

    from PIL import Image  # pillow ships with ultralytics

    mid_to_name = {mid: name for mid, name in fetch_csv(CLASS_CSV)}
    wanted = {mid: CLASS_MAP[name] for mid, name in mid_to_name.items() if name in CLASS_MAP}
    cls_idx = {c: i for i, c in enumerate(CLASSES)}

    # image -> list of (class_idx, cx, cy, w, h); class -> images
    boxes: dict[tuple[str, str], list[tuple[int, float, float, float, float]]] = defaultdict(list)
    by_class: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for split in ("validation", "test"):
        print(f"[oi] reading {split} boxes ...", flush=True)
        rows = fetch_csv(BOX_CSV.format(split=split))
        head = rows[0]
        i_img, i_lab = head.index("ImageID"), head.index("LabelName")
        i_x0, i_x1, i_y0, i_y1 = (head.index(k) for k in ("XMin", "XMax", "YMin", "YMax"))
        for r in rows[1:]:
            name = wanted.get(r[i_lab])
            if name is None:
                continue
            x0, x1, y0, y1 = float(r[i_x0]), float(r[i_x1]), float(r[i_y0]), float(r[i_y1])
            key = (split, r[i_img])
            boxes[key].append((cls_idx[name], (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0))
            by_class[name].add(key)

    if args.rare_from_train:
        rare = {c for c in CLASSES if len(by_class[c]) < args.rare_from_train}
        need = {c: args.rare_from_train - len(by_class[c]) for c in rare}
        print(f"[oi] topping up from train split: {sorted(rare)}", flush=True)
        train_boxes: dict[tuple[str, str], list[tuple[int, float, float, float, float]]] = defaultdict(list)
        with urllib.request.urlopen(TRAIN_BOX_CSV, timeout=300) as resp:
            reader = csv.reader(io.TextIOWrapper(resp, encoding="utf-8"))
            head = next(reader)
            i_img, i_lab = head.index("ImageID"), head.index("LabelName")
            i_x0, i_x1, i_y0, i_y1 = (head.index(k) for k in ("XMin", "XMax", "YMin", "YMax"))
            for n, r in enumerate(reader):
                name = wanted.get(r[i_lab])
                if name is None:
                    continue
                x0, x1, y0, y1 = float(r[i_x0]), float(r[i_x1]), float(r[i_y0]), float(r[i_y1])
                train_boxes[("train", r[i_img])].append((cls_idx[name], (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0))
                if n % 2_000_000 == 0:
                    print(f"[oi]   train rows {n:,}", flush=True)
        # Take whole images (all their guide-class boxes) for the rare classes.
        keys = list(train_boxes)
        random.shuffle(keys)
        for key in keys:
            names_here = {CLASSES[b[0]] for b in train_boxes[key]}
            hit = [c for c in names_here if need.get(c, 0) > 0]
            if not hit:
                continue
            boxes[key] = train_boxes[key]
            for c in names_here:
                by_class[c].add(key)
                if c in need:
                    need[c] -= 1
            if all(v <= 0 for v in need.values()):
                break
        del train_boxes

    # Rare classes first so every class gets its quota; frequent ones fill in.
    chosen: set[tuple[str, str]] = set()
    for name in sorted(CLASSES, key=lambda c: len(by_class[c])):
        pool = sorted(by_class[name] - chosen)
        random.shuffle(pool)
        have = sum(1 for k in chosen if any(b[0] == cls_idx[name] for b in boxes[k]))
        chosen.update(pool[: max(0, args.per_class - have)])
        print(f"[oi] {name:15s} available {len(by_class[name]):6d}", flush=True)
    chosen_list = sorted(chosen)
    random.shuffle(chosen_list)
    n_val = int(len(chosen_list) * args.val_frac)
    print(f"[oi] selected {len(chosen_list)} images ({n_val} val)", flush=True)

    out = Path(args.out)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    def job(item: tuple[int, tuple[str, str]]) -> bool:
        i, (split, image_id) = item
        part = "val" if i < n_val else "train"
        img_path = out / "images" / part / f"{image_id}.jpg"
        lbl_path = out / "labels" / part / f"{image_id}.txt"
        if not img_path.exists():
            try:
                with urllib.request.urlopen(IMG_URL.format(split=split, image_id=image_id), timeout=60) as resp:
                    data = resp.read()
                im = Image.open(io.BytesIO(data)).convert("RGB")
                im.thumbnail((args.size, args.size))
                im.save(img_path, quality=90)
            except Exception as exc:  # skip unavailable images
                print(f"[oi] skip {image_id}: {exc}", flush=True)
                return False
        lbl_path.write_text("\n".join(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in boxes[(split, image_id)]))
        return True

    done = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for ok in pool.map(job, enumerate(chosen_list)):
            done += ok
            if done % 250 == 0:
                print(f"[oi] downloaded {done}/{len(chosen_list)}", flush=True)

    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n", encoding="utf-8"
    )
    print(f"[oi] done: {done} images, {len(CLASSES)} classes -> {out / 'data.yaml'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
