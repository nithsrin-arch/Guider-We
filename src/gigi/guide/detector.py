"""Indoor + outdoor scene detection for Gigi's guide mode.

Two complementary detectors run on every camera frame:

1. **YOLO object detector** (YOLO11 / YOLOv8 / YOLO-World exports). The
   output layout ``(1, 4 + num_classes, N)`` is decoded generically, so the
   stock 80-class COCO ``yolo11n.onnx`` (already shipped for Story Quest and
   covering *stop sign, traffic light, person, car, bus, bicycle, chair, bench,
   couch, bed, dining table, toilet, tv, refrigerator, sink ...*) works out of
   the box, and a fine-tuned indoor + outdoor model from
   ``tools/train_guide_vision.py`` (adds *door, stairs, elevator, exit sign,
   crosswalk, curb, pole, trash can ...*) is picked up automatically when it is
   placed at ``Resources/guide_vision.onnx`` (or ``.rknn`` for the RK3588 NPU).
   Class names come from ``<model>.labels.json`` next to the model.

2. **ArUco markers** for exact, repeatable "correct location" targets indoors.
   Print one with ``python -m gigi.guide.detector --make-marker 3`` and map it
   to a place name in the guide config.

Backends: ``.rknn`` -> RKNNLite (NPU), ``.onnx`` -> onnxruntime when installed,
otherwise OpenCV DNN. Everything degrades gracefully: with no model the guide
still works with ArUco markers only.

CLI::

    python -m gigi.guide.detector --image street.jpg      # print detections
    python -m gigi.guide.detector --camera 0              # live preview
    python -m gigi.guide.detector --make-marker 1         # marker_1.png
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:  # OpenCV is a core dependency, but keep pure-logic imports test-friendly.
    import cv2
except Exception:  # pragma: no cover - exercised only without OpenCV
    cv2 = None  # type: ignore[assignment]

logger = logging.getLogger("gigi.guide.detector")

COCO_NAMES: list[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]

# Classes of the trained indoor + outdoor guide model (Resources/
# guide_vision.onnx, built from Open Images by tools/prepare_openimages_guide.py
# + tools/train_guide_vision.py). Also used for the open-vocabulary export.
GUIDE_CLASSES: list[str] = [
    # outdoor / traffic
    "person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic light",
    "stop sign", "traffic sign", "fire hydrant", "bench", "trash can", "dog",
    "street light", "parking meter", "wheelchair",
    # indoor / building
    "door", "stairs", "chair", "couch", "table", "bed", "toilet", "sink",
    "refrigerator", "tv", "laptop", "backpack", "bottle", "cup", "book",
    "potted plant",
]


@dataclass
class Detection:
    """One detected object or marker in image pixel coordinates."""

    label: str
    confidence: float
    box: tuple[int, int, int, int]          # x, y, w, h (pixels)
    frame_size: tuple[int, int]             # width, height
    source: str = "yolo"                    # "yolo" | "aruco"
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def center_offset(self) -> float:
        """Horizontal offset of the box centre: -1 (far left) .. +1 (far right)."""
        x, _, w, _ = self.box
        fw = max(1, self.frame_size[0])
        return float(np.clip(((x + w / 2.0) / fw) * 2.0 - 1.0, -1.0, 1.0))

    @property
    def vertical_offset(self) -> float:
        _, y, _, h = self.box
        fh = max(1, self.frame_size[1])
        return float(np.clip(((y + h / 2.0) / fh) * 2.0 - 1.0, -1.0, 1.0))

    @property
    def area_ratio(self) -> float:
        """Box area as a fraction of the frame (a proxy for closeness)."""
        _, _, w, h = self.box
        fw, fh = self.frame_size
        return float(max(0, w) * max(0, h)) / float(max(1, fw * fh))

    @property
    def bottom_ratio(self) -> float:
        """How low the box reaches in the frame (1.0 = touches the bottom)."""
        _, y, _, h = self.box
        return float(np.clip((y + h) / max(1, self.frame_size[1]), 0.0, 1.0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 3),
            "box": list(self.box),
            "offset": round(self.center_offset, 3),
            "area": round(self.area_ratio, 4),
            "source": self.source,
        }


# --------------------------------------------------------------------------
# Pure helpers (unit-tested without a model)
# --------------------------------------------------------------------------

def load_labels(model_path: Path | None, labels_path: str | Path | None = None) -> list[str]:
    """Load class names from an explicit file, a model sidecar, or COCO."""
    candidates: list[Path] = []
    if labels_path:
        candidates.append(Path(labels_path))
    if model_path is not None:
        candidates.append(model_path.with_suffix(".labels.json"))
        candidates.append(model_path.parent / (model_path.stem + ".labels.json"))
    for path in candidates:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):  # {"0": "person", ...} (ultralytics names)
                return [str(data[k]) for k in sorted(data, key=lambda s: int(s))]
            if isinstance(data, list):
                return [str(x) for x in data]
        except (OSError, ValueError):
            continue
    return list(COCO_NAMES)


def letterbox(image: np.ndarray, size: int = 640, color: int = 114) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize keeping aspect ratio and pad to ``size`` x ``size``.

    Returns the padded image, the scale factor and the (pad_x, pad_y) offsets.
    """
    h, w = image.shape[:2]
    scale = min(size / float(w), size / float(h))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    if cv2 is not None:
        resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    else:  # pragma: no cover
        ys = (np.arange(nh) / scale).astype(int).clip(0, h - 1)
        xs = (np.arange(nw) / scale).astype(int).clip(0, w - 1)
        resized = image[ys][:, xs]
    canvas = np.full((size, size, image.shape[2] if image.ndim == 3 else 1), color, dtype=image.dtype)
    if image.ndim == 2:
        canvas = canvas[..., 0]
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    return canvas, scale, (pad_x, pad_y)


def _nms(boxes: list[list[int]], scores: list[float], iou_thr: float) -> list[int]:
    """Plain NumPy non-maximum suppression (per call; caller groups classes)."""
    if not boxes:
        return []
    b = np.asarray(boxes, dtype=np.float32)
    s = np.asarray(scores, dtype=np.float32)
    x1, y1 = b[:, 0], b[:, 1]
    x2, y2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = s.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_thr]
    return keep


def decode_yolo_output(
    output: np.ndarray,
    labels: Sequence[str],
    frame_size: tuple[int, int],
    scale: float,
    pad: tuple[int, int],
    conf_threshold: float = 0.4,
    nms_threshold: float = 0.45,
    label_thresholds: dict[str, float] | None = None,
) -> list[Detection]:
    """Decode a YOLOv8/YOLO11/YOLO-World head ``(1, 4+nc, N)`` into detections.

    Boxes are mapped back from the letterboxed model input to frame pixels and
    suppressed per class (so a person standing next to a car keeps both).
    """
    out = np.asarray(output)
    if out.ndim == 3:
        out = out[0]
    if out.ndim != 2:
        raise ValueError(f"Unexpected YOLO output shape {output.shape}")
    # Accept both (4+nc, N) and (N, 4+nc).
    channels = 4 + len(labels)
    if out.shape[0] == channels and out.shape[1] != channels:
        out = out.T
    elif out.shape[1] != channels and out.shape[0] < out.shape[1]:
        out = out.T
    if out.shape[1] < 5:
        return []
    scores_all = out[:, 4:]
    class_ids = scores_all.argmax(axis=1)
    confs = scores_all[np.arange(len(out)), class_ids]
    if label_thresholds:
        # Per-class thresholds (e.g. the destination is accepted at a lower score).
        per_class = np.full(len(labels), float(conf_threshold), dtype=np.float32)
        for i, name in enumerate(labels):
            if name in label_thresholds:
                per_class[i] = float(label_thresholds[name])
        mask = confs >= per_class[np.clip(class_ids, 0, len(labels) - 1)]
    else:
        mask = confs >= conf_threshold
    if not np.any(mask):
        return []
    rows, class_ids, confs = out[mask], class_ids[mask], confs[mask]

    fw, fh = frame_size
    px, py = pad
    by_class: dict[int, tuple[list[list[int]], list[float]]] = {}
    for row, cid, conf in zip(rows, class_ids, confs):
        cx, cy, bw, bh = (float(v) for v in row[:4])
        x = (cx - bw / 2.0 - px) / scale
        y = (cy - bh / 2.0 - py) / scale
        w, h = bw / scale, bh / scale
        x0, y0 = max(0.0, x), max(0.0, y)
        x1, y1 = min(float(fw), x + w), min(float(fh), y + h)
        if x1 <= x0 or y1 <= y0:
            continue
        boxes, scores = by_class.setdefault(int(cid), ([], []))
        boxes.append([int(x0), int(y0), int(x1 - x0), int(y1 - y0)])
        scores.append(float(conf))

    detections: list[Detection] = []
    for cid, (boxes, scores) in by_class.items():
        label = labels[cid] if 0 <= cid < len(labels) else f"class_{cid}"
        for i in _nms(boxes, scores, nms_threshold):
            detections.append(Detection(label, scores[i], tuple(boxes[i]), (fw, fh)))  # type: ignore[arg-type]
    detections.sort(key=lambda d: d.confidence, reverse=True)
    return detections


# --------------------------------------------------------------------------
# Detector
# --------------------------------------------------------------------------

class GuideDetector:
    """Run YOLO + ArUco on BGR frames and return :class:`Detection` objects.

    Several model files may be known (``model_paths``, original model first),
    but only ONE is loaded at a time to save memory and power.
    :meth:`prepare_for` switches to another known model only when the active
    one cannot see what the person asked for; :meth:`use_primary` goes back.
    """

    def __init__(
        self,
        model_path: Path | None = None,
        labels_path: str | None = None,
        conf_threshold: float = 0.4,
        nms_threshold: float = 0.45,
        input_size: int = 640,
        aruco_enabled: bool = True,
        aruco_dict: str = "DICT_4X4_50",
        model_paths: list[Path] | None = None,
        threads: int = 2,
    ) -> None:
        paths = [Path(p) for p in (model_paths or ([model_path] if model_path else []))]
        self.model_paths: list[Path] = paths
        self.labels_path = labels_path
        self.model_path = paths[0] if paths else None
        self.labels = load_labels(self.model_path, labels_path)
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.default_input_size = input_size
        self.input_size = input_size
        self.threads = max(1, int(threads))
        self.backend = "none"
        self._net: Any = None
        self._ort: Any = None
        self._ort_input: str | None = None
        self._rknn: Any = None
        self._aruco: Any = None
        # Model switches (conversation thread) vs. detection (camera thread).
        self._lock = threading.RLock()
        if cv2 is not None:
            try:
                cv2.setNumThreads(self.threads)  # fewer busy cores = less current draw
            except Exception:
                pass
        if self.model_path is not None:
            self._load_model()
        if aruco_enabled:
            self._init_aruco(aruco_dict)

    @classmethod
    def from_config(cls, cfg: Any) -> "GuideDetector":
        return cls(
            model_paths=cfg.resolve_model_paths(),
            labels_path=cfg.labels_path or None,
            conf_threshold=cfg.conf_threshold,
            nms_threshold=cfg.nms_threshold,
            input_size=cfg.input_size,
            aruco_enabled=cfg.aruco_enabled,
            aruco_dict=cfg.aruco_dict,
            threads=getattr(cfg, "model_threads", 2),
        )

    # -- choosing between the original and the new model --------------------
    def labels_for(self, path: Path) -> list[str]:
        if path == self.model_path:
            return list(self.labels)
        return load_labels(path, self.labels_path if path == self.model_paths[0] else None)

    def all_labels(self) -> set[str]:
        """Everything any known model can see (used to understand requests)."""
        out: set[str] = set(self.labels)
        for p in self.model_paths:
            out.update(self.labels_for(p))
        return out

    def role(self, path: Path | None = None) -> str:
        path = path or self.model_path
        if path is None:
            return "none"
        return "new" if path.stem.startswith("guide_vision") else "original"

    def prepare_for(self, labels: set[str]) -> bool:
        """Make sure the active model can see one of ``labels``.

        Keeps the active (original-first) model when it can; otherwise loads
        the first known model that can, releasing the current one. Returns
        False if no model can see any of them.
        """
        labels = set(labels)
        if not labels:
            return True
        if self.has_model and labels & set(self.labels):
            return True
        for path in self.model_paths:
            if path != self.model_path and labels & set(self.labels_for(path)):
                self._switch(path)
                return self.has_model
        return False

    def use_primary(self) -> None:
        """Go back to the preferred (original) model, if another one is active."""
        if self.model_paths and self.model_path != self.model_paths[0]:
            self._switch(self.model_paths[0])

    def _release(self) -> None:
        if self._rknn is not None:
            try:
                self._rknn.release()
            except Exception:
                pass
        self._rknn = self._ort = self._net = None
        self._ort_input = None
        self.backend = "none"

    def _switch(self, path: Path) -> None:
        with self._lock:
            logger.info("Switching vision model %s -> %s", self.model_path, path)
            self._release()
            self.model_path = path
            self.input_size = self.default_input_size
            self.labels = load_labels(path, self.labels_path if path == self.model_paths[0] else None)
            self._load_model()

    # -- loading -----------------------------------------------------------
    def _load_model(self) -> None:
        path = self.model_path
        assert path is not None
        if not path.exists():
            logger.warning("Guide model %s not found; running markers-only.", path)
            return
        if path.stat().st_size < 1024:
            logger.warning("Guide model %s looks like a Git LFS pointer; run `git lfs pull`.", path)
            return
        try:
            if path.suffix == ".rknn":
                from gigi.hardware.npu import RKNNModelRunner

                runner = RKNNModelRunner(path)
                if runner.is_available:
                    self._rknn = runner
                    self.backend = "rknn"
                    return
                onnx_twin = path.with_suffix(".onnx")
                logger.warning("RKNN runtime unavailable; trying %s", onnx_twin)
                if not onnx_twin.exists():
                    return
                self.model_path = path = onnx_twin
            try:
                import onnxruntime as ort  # type: ignore

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = self.threads   # low power: few cores
                opts.inter_op_num_threads = 1
                opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                self._ort = ort.InferenceSession(str(path), sess_options=opts,
                                                 providers=["CPUExecutionProvider"])
                inp = self._ort.get_inputs()[0]
                self._ort_input = inp.name
                self._adopt_model_metadata(inp.shape, self._ort.get_modelmeta().custom_metadata_map)
                self.backend = "onnxruntime"
                return
            except ImportError:
                pass
            if cv2 is not None:
                self._net = cv2.dnn.readNetFromONNX(str(path))
                self.backend = "opencv-dnn"
        except Exception as exc:  # keep the guide alive with markers only
            logger.error("Could not load guide model %s: %s", path, exc)
            self.backend = "none"

    def _adopt_model_metadata(self, shape: Any, meta: dict[str, str]) -> None:
        """Use the model's own input size, and its class names if no labels file."""
        try:
            h = shape[2] if len(shape) == 4 else None
            if isinstance(h, int) and h > 0 and h != self.input_size:
                logger.info("Model input is %dpx; using that instead of %dpx.", h, self.input_size)
                self.input_size = h
        except Exception:
            pass
        names = (meta or {}).get("names")
        if names and self.labels == COCO_NAMES and self.model_path is not None \
                and not self.model_path.with_suffix(".labels.json").exists():
            try:
                import ast

                parsed = ast.literal_eval(names)
                if isinstance(parsed, dict):
                    self.labels = [str(parsed[k]) for k in sorted(parsed)]
            except (ValueError, SyntaxError):
                pass

    def _init_aruco(self, dict_name: str) -> None:
        if cv2 is None or not hasattr(cv2, "aruco"):
            return
        try:
            dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
            params = cv2.aruco.DetectorParameters()
            self._aruco = cv2.aruco.ArucoDetector(dictionary, params)
        except Exception as exc:  # pragma: no cover - old OpenCV builds
            logger.warning("ArUco unavailable: %s", exc)
            self._aruco = None

    # -- inference ---------------------------------------------------------
    @property
    def has_model(self) -> bool:
        return self.backend != "none"

    def info(self) -> dict[str, Any]:
        return {
            "model": str(self.model_path) if self.model_path else None,
            "role": self.role(),
            "known_models": [p.name for p in self.model_paths],
            "threads": self.threads,
            "backend": self.backend,
            "classes": len(self.labels),
            "input_size": self.input_size,
            "aruco": self._aruco is not None,
            "has_stop_sign": "stop sign" in self.labels,
        }

    # Destination focus (set by the guide session): the destination's labels are
    # accepted at a lower score, and when it is lost up close a second,
    # zoomed-out look is taken (a door filling the picture is hard to see).
    focus_labels: frozenset = frozenset()
    focus_conf: float = 0.20
    zoom_out: bool = False
    ZOOM_SCALE = 0.6

    def set_focus(self, labels: Any = (), zoom_out: bool = False) -> None:
        self.focus_labels = frozenset(labels or ())
        self.zoom_out = bool(zoom_out) and bool(self.focus_labels)

    def detect(self, frame: np.ndarray | None) -> list[Detection]:
        if frame is None:
            return []
        results: list[Detection] = []
        with self._lock:
            if self.has_model:
                try:
                    results.extend(self._detect_yolo(frame))
                    if self.zoom_out and not any(d.label in self.focus_labels for d in results):
                        results.extend(self._detect_zoomed_out(frame))
                except Exception as exc:
                    logger.error("YOLO inference failed: %s", exc)
        results.extend(self.detect_markers(frame))
        return results

    def _detect_zoomed_out(self, frame: np.ndarray) -> list[Detection]:
        """Look again with the picture shrunk in the middle of a grey canvas.

        Very close, a door fills (and overflows) the picture, so the model no
        longer sees its outline. Shrinking the picture shows it whole again.
        """
        if cv2 is None:
            return []
        h, w = frame.shape[:2]
        s = self.ZOOM_SCALE
        nw, nh = max(1, int(w * s)), max(1, int(h * s))
        ox, oy = (w - nw) // 2, (h - nh) // 2
        canvas = np.full_like(frame, 114)
        canvas[oy:oy + nh, ox:ox + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        found = []
        for d in self._detect_yolo(canvas):
            if d.label not in self.focus_labels:
                continue
            x, y, bw, bh = d.box
            x0, y0 = max(0.0, (x - ox) / s), max(0.0, (y - oy) / s)
            x1, y1 = min(float(w), (x + bw - ox) / s), min(float(h), (y + bh - oy) / s)
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            found.append(Detection(d.label, d.confidence, (int(x0), int(y0), int(x1 - x0), int(y1 - y0)), (w, h),
                                   source=d.source, extra={**d.extra, "zoomed_out": True}))
        return found

    def _detect_yolo(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        padded, scale, pad = letterbox(frame, self.input_size)
        rgb = padded[..., ::-1]
        if self.backend == "rknn":
            # RKNN models are exported with mean/std baked in and take NHWC uint8.
            outputs = self._rknn.inference([np.ascontiguousarray(rgb[None, ...])])
            if not outputs:
                return []
            output = outputs[0]
        else:
            blob = (np.ascontiguousarray(rgb.transpose(2, 0, 1))[None].astype(np.float32)) / 255.0
            if self.backend == "onnxruntime":
                output = self._ort.run(None, {self._ort_input: blob})[0]
            else:
                self._net.setInput(blob)
                output = self._net.forward()
        thresholds = {name: min(self.conf_threshold, self.focus_conf) for name in self.focus_labels}
        return decode_yolo_output(
            output, self.labels, (w, h), scale, pad, self.conf_threshold, self.nms_threshold,
            label_thresholds=thresholds or None,
        )

    def detect_markers(self, frame: np.ndarray) -> list[Detection]:
        if self._aruco is None:
            return []
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        corners, ids, _ = self._aruco.detectMarkers(gray)
        found: list[Detection] = []
        if ids is None:
            return found
        for quad, marker_id in zip(corners, ids.flatten()):
            pts = quad.reshape(-1, 2)
            x0, y0 = pts.min(axis=0)
            x1, y1 = pts.max(axis=0)
            found.append(Detection(
                f"marker:{int(marker_id)}", 1.0,
                (int(x0), int(y0), int(x1 - x0), int(y1 - y0)), (w, h),
                source="aruco", extra={"id": int(marker_id)},
            ))
        return found


def draw_detections(frame: np.ndarray, detections: Sequence[Detection]) -> np.ndarray:
    """Overlay boxes and labels (for previews and debugging)."""
    if cv2 is None:
        return frame
    out = frame.copy()
    for d in detections:
        x, y, w, h = d.box
        color = (0, 0, 255) if d.label in ("stop sign", "car", "bus", "truck") else (0, 200, 0)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        cv2.putText(out, f"{d.label} {d.confidence:.2f}", (x, max(12, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out


def make_marker(marker_id: int, out_path: str | None = None, size: int = 600, dict_name: str = "DICT_4X4_50") -> str:
    """Write a printable ArUco marker PNG and return its path."""
    if cv2 is None or not hasattr(cv2, "aruco"):
        raise RuntimeError("OpenCV with the aruco module is required")
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    img = cv2.aruco.generateImageMarker(dictionary, int(marker_id), size)
    img = cv2.copyMakeBorder(img, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
    path = out_path or f"marker_{marker_id}.png"
    cv2.imwrite(path, img)
    return path


def main(argv: list[str] | None = None) -> int:
    from gigi.guide.config import load_guide_config

    parser = argparse.ArgumentParser(description="Gigi guide-mode detector utility")
    parser.add_argument("--image", help="Run detection on an image file")
    parser.add_argument("--camera", type=int, help="Live preview from a camera index")
    parser.add_argument("--model", help="Override model path")
    parser.add_argument("--make-marker", type=int, help="Write a printable ArUco marker PNG")
    args = parser.parse_args(argv)

    if args.make_marker is not None:
        print(make_marker(args.make_marker))
        return 0

    cfg = load_guide_config()
    if args.model:
        cfg.model_path = args.model
    det = GuideDetector.from_config(cfg)
    print(json.dumps(det.info(), indent=2))

    if args.image:
        frame = cv2.imread(args.image)
        for d in det.detect(frame):
            print(json.dumps(d.to_dict()))
        return 0
    if args.camera is not None:
        cap = cv2.VideoCapture(args.camera)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imshow("Gigi guide detector", draw_detections(frame, det.detect(frame)))
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
