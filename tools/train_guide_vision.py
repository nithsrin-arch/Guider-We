#!/usr/bin/env python3
"""Build Gigi's indoor + outdoor guide-vision model (run on a PC/GPU, not the robot).

Three ways to get a model, from fastest to most accurate:

1. ``openvocab`` - **no training**. Bakes Gigi's guide class list (door,
   stairs, elevator, exit sign, stop sign, traffic light, crosswalk, car,
   person, ...) into an open-vocabulary YOLO-World v2 model and exports ONNX::

       python tools/train_guide_vision.py openvocab --weights yolov8s-worldv2.pt

2. ``train`` - **fine-tune YOLO11** (COCO-pretrained, so it already knows
   stop sign / traffic light / car / person / chair ...) on one or more
   YOLO-format datasets merged into the unified guide classes. Good sources
   (download in "YOLOv8" format): Roboflow Universe *indoor objects* (door,
   stairs, elevator, exit sign...), *crosswalk* / *curb* / *traffic sign*
   datasets, plus your own photos of your building labelled in Roboflow/CVAT::

       python tools/train_guide_vision.py merge \
           --dataset ~/data/indoor_objects/data.yaml \
           --dataset ~/data/crosswalk/data.yaml \
           --out datasets/guide_merged
       python tools/train_guide_vision.py train --data datasets/guide_merged/data.yaml \
           --model yolo11n.pt --epochs 100 --imgsz 640

3. ``export`` - export any trained ``best.pt`` to ONNX (+ optional RKNN for
   the Orange Pi 5 Pro NPU; needs ``rknn-toolkit2`` on an x86 Linux PC)::

       python tools/train_guide_vision.py export --weights runs/detect/train/weights/best.pt --rknn

Every command writes ``guide_vision.onnx`` and ``guide_vision.labels.json``
into ``Resources/``; copy both (and ``guide_vision.rknn`` if built) to the
robot's ``~/Code/gigi/Resources/`` (``python tools/sync_to_robot.py`` does
this). Guide mode picks them up automatically on the next start.

Requires: ``pip install ultralytics`` (and ``rknn-toolkit2`` for --rknn).
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RESOURCES = ROOT / "Resources"

# Keep in sync with gigi.guide.detector.GUIDE_CLASSES (imported when possible).
try:
    from gigi.guide.detector import GUIDE_CLASSES  # noqa: E402
except Exception:  # pragma: no cover - allows running without package deps
    GUIDE_CLASSES = [
        "person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic light",
        "stop sign", "crosswalk", "curb", "pole", "fire hydrant", "bench",
        "trash can", "dog", "construction cone", "door", "stairs", "elevator",
        "exit sign", "chair", "couch", "table", "bed", "toilet", "sink",
        "refrigerator", "tv", "laptop", "backpack", "bottle", "cup", "book",
        "potted plant", "wet floor sign",
    ]

# Common names in public datasets -> unified guide class.
ALIASES = {
    "doors": "door", "door_open": "door", "door_closed": "door", "opened door": "door",
    "closed door": "door", "stair": "stairs", "staircase": "stairs", "steps": "stairs",
    "lift": "elevator", "elevator door": "elevator", "exit": "exit sign", "exit_sign": "exit sign",
    "stop": "stop sign", "stop_sign": "stop sign", "stopsign": "stop sign",
    "traffic_light": "traffic light", "trafficlight": "traffic light", "traffic signal": "traffic light",
    "zebra crossing": "crosswalk", "zebra_crossing": "crosswalk", "crossing": "crosswalk",
    "pedestrian crossing": "crosswalk", "kerb": "curb", "sidewalk curb": "curb",
    "pedestrian": "person", "people": "person", "bike": "bicycle", "motorbike": "motorcycle",
    "dining table": "table", "desk": "table", "sofa": "couch", "tvmonitor": "tv", "monitor": "tv",
    "fridge": "refrigerator", "bin": "trash can", "garbage can": "trash can", "trash_can": "trash can",
    "trashcan": "trash can", "cone": "construction cone", "traffic cone": "construction cone",
    "pottedplant": "potted plant", "plant": "potted plant", "post": "pole", "bollard": "pole",
    "hydrant": "fire hydrant", "wet floor": "wet floor sign",
}


def _write_labels(path_onnx: Path, names: list[str]) -> Path:
    labels = path_onnx.with_suffix(".labels.json")
    labels.write_text(json.dumps(names, indent=2), encoding="utf-8")
    return labels


def _install_outputs(exported: Path, names: list[str], name: str = "guide_vision") -> Path:
    RESOURCES.mkdir(exist_ok=True)
    dest = RESOURCES / f"{name}.onnx"
    shutil.copy2(exported, dest)
    labels = _write_labels(dest, names)
    print(f"[guide-vision] Installed {dest}\n[guide-vision] Labels    {labels}")
    return dest


def _names_list(names) -> list[str]:
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names)]
    return [str(n) for n in names]


# ---------------------------------------------------------------------------
def cmd_openvocab(args: argparse.Namespace) -> None:
    from ultralytics import YOLOWorld

    classes = args.classes.split(",") if args.classes else list(GUIDE_CLASSES)
    model = YOLOWorld(args.weights)
    model.set_classes(classes)
    out = Path(model.export(format="onnx", imgsz=args.imgsz, opset=12, simplify=True))
    dest = _install_outputs(out, classes)
    if args.rknn:
        build_rknn(dest, args.calib or "")


def cmd_merge(args: argparse.Namespace) -> None:
    """Merge YOLO-format datasets, remapping class names to GUIDE_CLASSES."""
    import yaml  # provided by ultralytics' dependencies

    out = Path(args.out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    index = {n: i for i, n in enumerate(GUIDE_CLASSES)}
    stats: dict[str, int] = {}
    for ds_i, ds_yaml in enumerate(args.dataset):
        ds_yaml = Path(ds_yaml).expanduser()
        cfg = yaml.safe_load(ds_yaml.read_text())
        base = Path(cfg.get("path") or ds_yaml.parent)
        if not base.is_absolute():
            base = (ds_yaml.parent / base).resolve()
        names = _names_list(cfg["names"])
        remap: dict[int, int] = {}
        for i, n in enumerate(names):
            key = ALIASES.get(n.lower().strip(), n.lower().strip())
            if key in index:
                remap[i] = index[key]
        print(f"[merge] {ds_yaml}: keeping {len(remap)}/{len(names)} classes")
        for split_key, split in (("train", "train"), ("val", "val"), ("valid", "val")):
            rel = cfg.get(split_key)
            if not rel:
                continue
            img_dir = (base / rel) if not Path(rel).is_absolute() else Path(rel)
            lbl_dir = Path(str(img_dir).replace("images", "labels"))
            for img in sorted(img_dir.glob("*")):
                if img.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                    continue
                lbl = lbl_dir / (img.stem + ".txt")
                lines = []
                if lbl.exists():
                    for row in lbl.read_text().splitlines():
                        parts = row.split()
                        if len(parts) >= 5 and int(parts[0]) in remap:
                            new_id = remap[int(parts[0])]
                            lines.append(" ".join([str(new_id)] + parts[1:5]))
                            stats[GUIDE_CLASSES[new_id]] = stats.get(GUIDE_CLASSES[new_id], 0) + 1
                if not lines and random.random() > args.keep_empty:
                    continue
                stem = f"d{ds_i}_{img.stem}"
                shutil.copy2(img, out / "images" / split / f"{stem}{img.suffix}")
                (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))
    data = {"path": str(out.resolve()), "train": "images/train", "val": "images/val",
            "names": {i: n for i, n in enumerate(GUIDE_CLASSES)}}
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    print(f"[merge] wrote {out / 'data.yaml'}")
    for k in sorted(stats, key=lambda k: -stats[k]):
        print(f"   {k:20s} {stats[k]}")
    missing = [c for c in GUIDE_CLASSES if c not in stats]
    if missing:
        print(f"[merge] NOTE: no boxes for {missing}. COCO-pretrained weights still help for "
              "COCO classes, but add data for the others (e.g. label your own photos).")


def cmd_train(args: argparse.Namespace) -> None:
    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device, patience=25, mosaic=1.0, mixup=0.1,
                hsv_v=0.5, degrees=5.0, fliplr=0.5, project=args.project, name="guide")
    best = Path(model.trainer.best)
    print(f"[train] best weights: {best}")
    args.weights = str(best)
    cmd_export(args)


def cmd_export(args: argparse.Namespace) -> None:
    from ultralytics import YOLO

    model = YOLO(args.weights)
    out = Path(model.export(format="onnx", imgsz=args.imgsz, opset=12, simplify=True))
    dest = _install_outputs(out, _names_list(model.names))
    if getattr(args, "rknn", False):
        build_rknn(dest, getattr(args, "calib", "") or "")


def build_rknn(onnx_path: Path, calib_images: str) -> None:
    """Convert ONNX -> RKNN for the RK3588 NPU (run on x86 Linux)."""
    from rknn.api import RKNN

    rknn = RKNN()
    rknn.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]], target_platform="rk3588")
    if rknn.load_onnx(model=str(onnx_path)) != 0:
        raise SystemExit("RKNN: load_onnx failed")
    do_quant = bool(calib_images)
    if rknn.build(do_quantization=do_quant, dataset=calib_images or None) != 0:
        raise SystemExit("RKNN: build failed")
    dest = onnx_path.with_suffix(".rknn")
    rknn.export_rknn(str(dest))
    shutil.copy2(onnx_path.with_suffix(".labels.json"), dest.parent / (dest.stem + ".labels.json"))
    print(f"[rknn] wrote {dest} ({'INT8' if do_quant else 'FP16'})")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    o = sub.add_parser("openvocab", help="YOLO-World with guide classes, no training")
    o.add_argument("--weights", default="yolov8s-worldv2.pt")
    o.add_argument("--classes", help="Comma-separated override of the class list")
    o.add_argument("--imgsz", type=int, default=640)
    o.add_argument("--rknn", action="store_true")
    o.add_argument("--calib", help="Text file listing calibration images for INT8 RKNN")
    o.set_defaults(func=cmd_openvocab)

    m = sub.add_parser("merge", help="Merge YOLO datasets into the guide class list")
    m.add_argument("--dataset", action="append", required=True, help="data.yaml of a YOLO dataset (repeatable)")
    m.add_argument("--out", default="datasets/guide_merged")
    m.add_argument("--keep-empty", type=float, default=0.1, help="Fraction of background images to keep")
    m.set_defaults(func=cmd_merge)

    t = sub.add_parser("train", help="Fine-tune YOLO11 and export")
    t.add_argument("--data", required=True)
    t.add_argument("--model", default="yolo11n.pt", help="yolo11n.pt (fast, robot) or yolo11s.pt (more accurate)")
    t.add_argument("--epochs", type=int, default=100)
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--device", default=None)
    t.add_argument("--project", default="runs/guide")
    t.add_argument("--rknn", action="store_true")
    t.add_argument("--calib")
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("export", help="Export trained weights to ONNX (+RKNN)")
    e.add_argument("--weights", required=True)
    e.add_argument("--imgsz", type=int, default=640)
    e.add_argument("--rknn", action="store_true")
    e.add_argument("--calib")
    e.set_defaults(func=cmd_export)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
