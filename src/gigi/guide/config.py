"""Persistent configuration for Gigi's camera guide mode.

The configuration is a small JSON document stored at
``data/guide/config.json`` (``data/`` is git-ignored, so each robot keeps its
own settings). The mobile/web app edits it through the daemon's
``guide_config`` command; the running guide session re-reads it when told to.

Environment overrides (handy for testing):

* ``GIGI_GUIDE_DIR``   - directory holding config/status/control files.
* ``GIGI_GUIDE_MODEL`` - path to an ONNX/RKNN detector model.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from gigi.core.config import DATA_DIR, RESOURCES_DIR


def guide_dir() -> Path:
    """Return (and create) the directory holding guide-mode runtime files."""
    path = Path(os.environ.get("GIGI_GUIDE_DIR", str(DATA_DIR / "guide")))
    path.mkdir(parents=True, exist_ok=True)
    return path


def config_path() -> Path:
    return guide_dir() / "config.json"


def status_path() -> Path:
    return guide_dir() / "status.json"


def control_path() -> Path:
    return guide_dir() / "control.jsonl"


# Vision models, in order of preference when ``model_path`` is empty.
#
# ORIGINAL: the model the original gigi repo already uses (Story Quest's
# COCO YOLO11n: stop sign, traffic light, car, bus, bicycle, person, chair,
# bench, toilet, ...). Guide mode always prefers it.
# NEW: the indoor + outdoor model trained for Guide Mode. Used ONLY when the
# original model file is missing, or when the person asks for something the
# original model cannot see (door, stairs, street light, ...).
ORIGINAL_MODEL_CANDIDATES = ("yolo11n.rknn", "yolo11n.onnx")
NEW_MODEL_CANDIDATES = ("guide_vision.rknn", "guide_vision.onnx")
DEFAULT_MODEL_CANDIDATES = ORIGINAL_MODEL_CANDIDATES + NEW_MODEL_CANDIDATES


def _usable(p: Path) -> bool:
    return p.exists() and p.stat().st_size > 1024  # skip Git-LFS pointer stubs


@dataclass
class GuideConfig:
    """All tunables for a guide session. Unknown JSON keys are ignored."""

    # --- What to guide to -------------------------------------------------
    target: str = ""                     # detector label or place name; "" = ask the person
    places: dict[str, Any] = field(default_factory=lambda: {
        # Named locations -> ArUco marker id or detector label. Print markers
        # with ``python -m gigi.guide.detector --make-marker 1``.
        "kitchen": {"marker": 1},
        "classroom": {"marker": 2},
        "exit": {"label": "exit"},          # exit sign or door
        "seat": {"label": "chair"},
    })

    # --- Vision -----------------------------------------------------------
    model_path: str = ""                 # "" = auto (see DEFAULT_MODEL_CANDIDATES)
    labels_path: str = ""                # "" = <model>.labels.json or COCO names
    conf_threshold: float = 0.40
    nms_threshold: float = 0.45
    input_size: int = 640
    aruco_enabled: bool = True
    aruco_dict: str = "DICT_4X4_50"
    camera_port: int | None = None

    # --- Low power (Orange Pi on battery) ---------------------------------
    fps: float = 2.0                     # detections per second while guiding
    idle_fps: float = 0.5                # ... while talking / paused / waiting
    hot_celsius: float = 70.0            # CPU hotter than this: detect at half speed
    very_hot_celsius: float = 80.0       # ... hotter than this: one detection every 3 s
    pause_vision_while_speaking: bool = True   # detector rests while the speaker plays (power peaks)
    model_threads: int = 2               # CPU threads for the detector (fewer = less current)
    skip_static_frames: bool = True      # no inference when the camera view has not changed
    static_threshold: float = 4.0        # mean pixel change (0-255) below which a frame is "unchanged"
    static_max_age: float = 3.0          # still re-check at least this often (seconds)

    # --- Guidance / arrival ----------------------------------------------
    camera_facing: str = "forward"       # "forward" (camera looks where the person walks) or "user" (mirrored)
    center_tolerance: float = 0.20       # |x offset| (fraction of width) that counts as "straight ahead"
    arrival_area: float = 0.20           # target box area / frame area meaning "you are there"
    arrival_frames: int = 4              # consecutive frames needed to confirm arrival
    lost_frames: int = 15                # frames without target before "I lost it"
    speak_interval: float = 4.0          # seconds between repeated directions
    camera_hfov_deg: float = 66.0        # camera's horizontal field of view (for distance in steps)
    step_length_m: float = 0.7           # one walking step, metres

    # --- Face ---------------------------------------------------------------
    eyes_enabled: bool = True            # binocular eyes on the face screen that look at what the camera sees
    eyes_flip: bool = False              # invert left/right if the eyes look the wrong way on your robot

    # --- Hand feedback (right arm only; the left arm does the hello wave) ---
    pat_motor: str = "right_elbow"       # calibrated joint used for the pat (arrival) and tap (alerts)
    pat_count: int = 3

    # --- Safety / decisions ----------------------------------------------
    hazards_enabled: bool = True
    hazard_cooldown: float = 6.0         # seconds before repeating the same hazard
    decision_timeout: float = 15.0       # seconds to wait for a yes/no (then left/right) answer

    # --- Conversation -----------------------------------------------------
    listen_timeout: float = 10.0         # one listening window (seconds)
    listen_continuous: bool = True       # wait the whole window for the person to start talking
    end_of_speech: float = 0.8           # seconds of quiet after the person talks = they finished (was 18 s: slow)
    announce_listening: bool = True      # say "Listening mode is on. You can talk now." at each new turn
    ask_persona: bool = False            # ask "Guider-We M or Guider-We F?" at start (off: start as M, switch in the app)
    use_llm: bool = False                # free-form chat via the configured LLM client
    language: str = "en"

    # ------------------------------------------------------------------
    def resolve_model_paths(self) -> list[Path]:
        """Usable vision models, original first, then the new one."""
        env = os.environ.get("GIGI_GUIDE_MODEL")
        if env:
            return [Path(env)]
        if self.model_path:
            p = Path(self.model_path)
            return [p if p.is_absolute() else RESOURCES_DIR / p]
        found: list[Path] = []
        for group in (ORIGINAL_MODEL_CANDIDATES, NEW_MODEL_CANDIDATES):
            for name in group:  # one model per group (.rknn on the NPU beats .onnx)
                p = RESOURCES_DIR / name
                if _usable(p):
                    found.append(p)
                    break
        return found

    def resolve_model_path(self) -> Path | None:
        """The model to start with: the original one if present, else the new one."""
        paths = self.resolve_model_paths()
        return paths[0] if paths else None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "GuideConfig":
        data = dict(data or {})
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in known}
        return cls(**kwargs)

    def merged(self, updates: dict[str, Any]) -> "GuideConfig":
        """Return a copy with ``updates`` applied (``places`` is merged)."""
        base = self.to_dict()
        for key, value in (updates or {}).items():
            if key == "places" and isinstance(value, dict):
                base["places"].update(value)
            else:
                base[key] = value
        return GuideConfig.from_dict(base)


def load_guide_config() -> GuideConfig:
    """Load the saved configuration, falling back to defaults on any error."""
    path = config_path()
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return GuideConfig.from_dict(json.load(fh))
    except (OSError, ValueError, TypeError):
        return GuideConfig.from_dict({})


def atomic_write_json(path: Path, data: Any) -> None:
    """Write JSON atomically so readers never see a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def save_guide_config(cfg: GuideConfig) -> Path:
    path = config_path()
    atomic_write_json(path, cfg.to_dict())
    return path


def cold_start_enabled() -> bool:
    """Cold start is on unless ``GIGI_GUIDE_KEEP_SETTINGS=1`` is set."""
    return os.environ.get("GIGI_GUIDE_KEEP_SETTINGS", "").lower() not in ("1", "true", "yes")


def cold_start_config() -> GuideConfig:
    """Reset every guide parameter to its default and save it (cold start).

    Guide mode calls this each time it starts, so a session never inherits
    changes from an earlier one. Changes the user makes in the app while the
    session runs (``guide_config``) still apply until the next start.
    """
    cfg = GuideConfig.from_dict({})
    save_guide_config(cfg)
    return cfg
