"""Persistent configuration for Gigi's camera guide mode.

The configuration is a small JSON document stored at
``data/guide/config.json`` (``data/`` is git-ignored, so each robot keeps its
own settings). The mobile/web app edits it through the daemon's
``guide_config`` command; the running guide session re-reads it when told to.

Environment overrides (handy for testing):

* ``GIGI_GUIDE_DIR``   - directory holding config/status/control files.
* ``GIGI_GUIDE_MODEL`` - path to an ONNX/RKNN detector model.
* ``GIGI_ALERT_MOTOR`` - ``l298n`` | ``servo`` | ``none`` (alert motor driver).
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


# Model search order when ``model_path`` is empty. The fine-tuned indoor +
# outdoor model produced by ``tools/train_guide_vision.py`` wins; the stock
# COCO YOLO11n (already used by Story Quest, includes "stop sign",
# "traffic light", "car", "person", "chair", ...) is the fallback.
DEFAULT_MODEL_CANDIDATES = (
    "guide_vision.rknn",
    "guide_vision.onnx",
    "yolo11n.onnx",
)


@dataclass
class AlertMotorConfig:
    """Second ("feedback") motor used for emergency / alert / decision cues.

    ``type`` selects the driver:

    * ``l298n`` - a DC or vibration motor behind an L298N H-bridge, driven via
      libgpiod's ``gpioset`` (same wiring as ``gigi-verify dc_motor``).
    * ``servo`` - a spare PCA9685 servo channel that buzzes back and forth.
    * ``none``  - log-only (simulation / no motor fitted).
    """

    # Off by default (safety): driving a motor that shares the Orange Pi's
    # supply can brown out and power off the board. Enable "l298n" or
    # "servo" only after wiring the motor to its own supply.
    type: str = "none"
    chip: str = "/dev/gpiochip4"
    in1: int = 10
    in2: int = 11
    ena: int = 16
    servo_channel: int = 15
    servo_low: int = 260
    servo_high: int = 360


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
    fps: float = 5.0

    # --- Guidance / arrival ----------------------------------------------
    camera_facing: str = "forward"       # "forward" (camera looks where the person walks) or "user" (mirrored)
    center_tolerance: float = 0.15       # |x offset| (fraction of width) that counts as "straight ahead"
    arrival_area: float = 0.16           # target box area / frame area meaning "you are there"
    arrival_frames: int = 4              # consecutive frames needed to confirm arrival
    lost_frames: int = 15                # frames without target before "I lost it"
    speak_interval: float = 3.0          # seconds between repeated directions

    # --- Feedback motors ---------------------------------------------------
    pat_motor: str = "right_elbow"       # calibrated servo joint used for the pat
    pat_count: int = 3
    alert_motor: AlertMotorConfig = field(default_factory=AlertMotorConfig)

    # --- Safety / decisions ----------------------------------------------
    hazards_enabled: bool = True
    hazard_cooldown: float = 6.0         # seconds before repeating the same hazard
    decision_timeout: float = 10.0       # seconds to wait for a yes/no answer

    # --- Conversation -----------------------------------------------------
    listen_timeout: float = 7.0
    use_llm: bool = False                # free-form chat via the configured LLM client
    language: str = "en"

    # ------------------------------------------------------------------
    def resolve_model_path(self) -> Path | None:
        """Return the detector model to load, or ``None`` if none exists."""
        env = os.environ.get("GIGI_GUIDE_MODEL")
        if env:
            return Path(env)
        if self.model_path:
            p = Path(self.model_path)
            return p if p.is_absolute() else RESOURCES_DIR / p
        for name in DEFAULT_MODEL_CANDIDATES:
            p = RESOURCES_DIR / name
            if p.exists() and p.stat().st_size > 1024:  # skip Git-LFS pointer stubs
                return p
        return None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "GuideConfig":
        data = dict(data or {})
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in known}
        motor = kwargs.get("alert_motor")
        if isinstance(motor, dict):
            mknown = {f.name for f in fields(AlertMotorConfig)}
            kwargs["alert_motor"] = AlertMotorConfig(**{k: v for k, v in motor.items() if k in mknown})
        elif motor is not None and not isinstance(motor, AlertMotorConfig):
            kwargs.pop("alert_motor")
        cfg = cls(**kwargs)
        env_motor = os.environ.get("GIGI_ALERT_MOTOR")
        if env_motor:
            cfg.alert_motor.type = env_motor
        return cfg

    def merged(self, updates: dict[str, Any]) -> "GuideConfig":
        """Return a copy with ``updates`` applied (nested ``alert_motor`` merged)."""
        base = self.to_dict()
        for key, value in (updates or {}).items():
            if key == "alert_motor" and isinstance(value, dict):
                base["alert_motor"].update(value)
            elif key == "places" and isinstance(value, dict):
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
