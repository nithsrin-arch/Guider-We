"""Turn camera detections into directions, arrival, and hazard decisions.

This module is pure Python (no camera, no motors) so it can be unit-tested and
tuned on recorded videos. :class:`Navigator` tracks one target and answers
"which way, how far, are we there yet?"; :class:`HazardAssessor` scans every
frame for safety-relevant objects (stop signs, vehicles, stairs, ...) and rates
them as ``info`` / ``alert`` / ``emergency``.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from gigi.guide.detector import Detection

# --------------------------------------------------------------------------
# Target resolution
# --------------------------------------------------------------------------

# Spoken word -> detector labels that satisfy it (covers COCO and the
# fine-tuned guide classes).
SYNONYMS: dict[str, list[str]] = {
    "door": ["door"], "doorway": ["door"], "entrance": ["door"], "exit door": ["door"],
    "exit": ["exit sign", "door"], "exit sign": ["exit sign"],
    "chair": ["chair"], "seat": ["chair", "bench", "couch"], "bench": ["bench"],
    "sofa": ["couch"], "couch": ["couch"],
    "table": ["dining table", "table"], "desk": ["dining table", "table"],
    "stairs": ["stairs"], "staircase": ["stairs"], "steps": ["stairs"],
    "elevator": ["elevator"], "lift": ["elevator"],
    "toilet": ["toilet"], "bathroom": ["toilet", "sink"], "restroom": ["toilet", "sink"],
    "sink": ["sink"], "fridge": ["refrigerator"], "refrigerator": ["refrigerator"],
    "tv": ["tv"], "television": ["tv"], "bed": ["bed"], "laptop": ["laptop"],
    "computer": ["laptop", "tv"], "bottle": ["bottle"], "water": ["bottle", "cup", "sink"],
    "cup": ["cup"], "book": ["book"], "plant": ["potted plant"], "bag": ["backpack", "handbag"],
    "backpack": ["backpack"], "person": ["person"], "someone": ["person"], "friend": ["person"],
    "teacher": ["person"], "crosswalk": ["crosswalk"], "crossing": ["crosswalk"],
    "traffic light": ["traffic light"], "stop sign": ["stop sign"], "bus": ["bus"],
    "bus stop": ["bus", "bench"], "car": ["car"], "bike": ["bicycle"], "bicycle": ["bicycle"],
    "trash": ["trash can"], "bin": ["trash can"], "trash can": ["trash can"],
    "street light": ["street light"], "lamp post": ["street light"], "pole": ["street light", "pole"],
    "wheelchair": ["wheelchair"], "traffic sign": ["traffic sign"], "sign": ["traffic sign", "stop sign", "exit sign"],
    "parking meter": ["parking meter"], "motorcycle": ["motorcycle"], "truck": ["truck"], "dog": ["dog"],
}


@dataclass
class TargetSpec:
    """What counts as "the correct location"."""

    name: str
    labels: set[str] = field(default_factory=set)
    marker: int | None = None
    kind: dict[str, str] = field(default_factory=dict)   # door type asked for: {"material": "glass"}

    def matches(self, det: Detection) -> bool:
        if self.marker is not None and det.source == "aruco":
            return det.extra.get("id") == self.marker
        if det.label not in self.labels:
            return False
        if self.kind and det.label == "door":
            from gigi.guide.doors import matches_kind

            return matches_kind(det.extra.get("door"), self.kind)
        return True

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "labels": sorted(self.labels), "marker": self.marker, "kind": dict(self.kind)}


def resolve_target(name: str, places: dict[str, Any] | None = None,
                   known_labels: Iterable[str] | None = None) -> TargetSpec | None:
    """Map a spoken/typed destination to a :class:`TargetSpec`.

    Order: configured place names (marker or label) -> ``marker N`` ->
    synonyms -> exact detector label. Returns ``None`` when unknown.
    """
    if not name:
        return None
    key = " ".join(re.sub(r"\b(?:the|a|an|my|our)\b", " ", name.lower()).split())
    places = places or {}
    for place, spec in places.items():
        if key == place.lower():
            if isinstance(spec, dict) and spec.get("marker") is not None:
                return TargetSpec(place, marker=int(spec["marker"]))
            if isinstance(spec, dict) and spec.get("label"):
                sub = resolve_target(str(spec["label"]), None, known_labels)
                if sub:
                    sub.name = place
                    return sub
    if key.startswith("marker"):
        digits = "".join(ch for ch in key if ch.isdigit())
        if digits:
            return TargetSpec(key, marker=int(digits))
    if re.search(r"\b(door|doors|doorway)\b", key) and key not in SYNONYMS:
        # A particular kind of door: "glass door", "white double door", "open doorway".
        from gigi.guide.doors import kind_name, parse_door_kind

        wanted = parse_door_kind(key)
        if wanted:
            return TargetSpec(kind_name(wanted), labels={"door"}, kind=wanted)
    if key in SYNONYMS:
        return TargetSpec(key, labels=set(SYNONYMS[key]))
    if key.endswith("s") and key[:-1] in SYNONYMS:
        return TargetSpec(key[:-1], labels=set(SYNONYMS[key[:-1]]))
    if known_labels is not None and key in set(known_labels):
        return TargetSpec(key, labels={key})
    if known_labels is None:
        return TargetSpec(key, labels={key})
    return None


# --------------------------------------------------------------------------
# Distance in steps (one camera, known object sizes)
# --------------------------------------------------------------------------

# Typical real height in metres of things the detector finds. The distance is
# real height x focal length / height in pixels, so it needs no depth camera.
KNOWN_HEIGHTS_M: dict[str, float] = {
    "door": 2.0, "elevator": 2.1, "person": 1.7, "refrigerator": 1.75, "bus": 3.0, "truck": 3.0,
    "car": 1.5, "motorcycle": 1.1, "bicycle": 1.05, "chair": 0.9, "bench": 0.85, "couch": 0.85,
    "dining table": 0.75, "table": 0.75, "toilet": 0.75, "bed": 0.6, "tv": 0.6, "stop sign": 0.75,
    "traffic light": 0.9, "trash can": 0.9, "potted plant": 0.6, "fire hydrant": 0.75, "dog": 0.6,
    "backpack": 0.45, "suitcase": 0.65, "exit sign": 0.25, "parking meter": 1.4, "street light": 4.0,
    "construction cone": 0.7, "wet floor sign": 0.6, "wheelchair": 0.95, "sink": 0.25, "laptop": 0.25,
    "bottle": 0.25, "cup": 0.1, "book": 0.23, "handbag": 0.3, "clock": 0.3, "vase": 0.3,
}
# Widths, used when the top or bottom of the object is cut off by the picture.
KNOWN_WIDTHS_M: dict[str, float] = {
    "door": 0.9, "elevator": 1.1, "person": 0.5, "refrigerator": 0.8, "car": 1.8, "bus": 2.5,
    "truck": 2.5, "chair": 0.5, "bench": 1.5, "couch": 2.0, "dining table": 1.4, "table": 1.4,
    "toilet": 0.4, "bed": 1.6, "tv": 1.0, "stop sign": 0.75,
}


def focal_px(frame_width: int, hfov_deg: float) -> float:
    import math

    return (max(1, frame_width) / 2.0) / math.tan(math.radians(max(10.0, min(170.0, hfov_deg))) / 2.0)


def estimate_distance_m(det: Detection, hfov_deg: float = 66.0) -> float | None:
    """Rough distance to ``det`` in metres, or ``None`` for unknown object sizes."""
    x, y, w, h = det.box
    fw, fh = det.frame_size
    f = focal_px(fw, hfov_deg)
    real_h = KNOWN_HEIGHTS_M.get(det.label)
    real_w = KNOWN_WIDTHS_M.get(det.label)
    cut_vertically = y <= 2 or y + h >= fh - 2
    cut_sideways = x <= 2 or x + w >= fw - 2
    if real_h is not None and h > 0 and (not cut_vertically or real_w is None or cut_sideways or w <= 0):
        return real_h * f / h
    if real_w is not None and w > 0:
        return real_w * f / w
    return None


def bearing_rad(offset: float, hfov_deg: float = 66.0) -> float:
    """Angle to an object from its horizontal offset (-1..1) in the picture."""
    import math

    return math.atan(offset * math.tan(math.radians(hfov_deg) / 2.0))


def to_steps(metres: float, step_length: float = 0.7) -> int:
    return max(1, int(round(metres / max(0.2, step_length))))


def steps_text(n: int) -> str:
    return "one step" if n <= 1 else f"{n} steps"


def step_bucket(n: int | None) -> int | None:
    """Coarse step count, so directions are repeated only when it really changes."""
    if n is None:
        return None
    if n <= 5:
        return n
    if n <= 20:
        return (n // 3) * 3
    return (n // 5) * 5


# --------------------------------------------------------------------------
# Guidance
# --------------------------------------------------------------------------

@dataclass
class GuidanceUpdate:
    phase: str                    # "searching" | "guiding" | "arrived" | "lost"
    direction: str = ""           # "left" | "slightly left" | "straight" | "slightly right" | "right"
    distance: str = ""            # "far" | "getting closer" | "near"
    message: str = ""
    offset: float = 0.0
    area: float = 0.0
    changed: bool = False         # instruction differs from the previous one
    target: dict[str, Any] | None = None
    steps: int | None = None      # estimated steps to the target (None = size unknown)
    metres: float | None = None
    short: str = ""               # shorter reminder spoken between full instructions

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase, "direction": self.direction, "distance": self.distance,
            "message": self.message, "offset": round(self.offset, 3), "area": round(self.area, 4),
            "target": self.target, "steps": self.steps,
            "metres": round(self.metres, 1) if self.metres is not None else None,
        }


class Navigator:
    """Smoothed, hysteresis-protected guidance toward one :class:`TargetSpec`."""

    def __init__(self, target: TargetSpec, center_tolerance: float = 0.20, arrival_area: float = 0.20,
                 arrival_frames: int = 4, lost_frames: int = 15, mirror: bool = False,
                 smoothing: float = 0.5, hfov_deg: float = 66.0, step_length: float = 0.7) -> None:
        self.target = target
        self.hfov_deg = hfov_deg
        self.step_length = step_length
        self._metres: float | None = None
        self.center_tolerance = center_tolerance
        self.arrival_area = arrival_area
        self.arrival_frames = max(1, arrival_frames)
        self.lost_frames = max(1, lost_frames)
        self.mirror = mirror
        self.alpha = smoothing
        self._offset: float | None = None
        self._area: float | None = None
        self._close_count = 0
        self._missing = 0
        self._ever_seen = False
        self._last_key: tuple[str, str, str] | None = None
        self.arrived = False
        self.close_hold_frames = 8          # "too close to see" is trusted for this many frames
        self.seen_count = 0                 # most matching objects seen in one picture (2 doors -> 2)
        self.skip_big_frames = 0            # ignore a big target this many frames (the door just passed)
        self.leg = 1                        # 1 = first door, 2 = next door, ...

    def was_close(self) -> bool:
        """The target was last seen big and roughly ahead (it may now fill the whole picture)."""
        return (self._area is not None and self._offset is not None
                and self._area >= self.arrival_area * 0.5
                and abs(self._offset) <= self.center_tolerance * 2.5)

    def wants_zoom_out(self) -> bool:
        """Ask the detector for a zoomed-out second look (target lost while close)."""
        return self._missing >= 1 and self.was_close()

    @classmethod
    def from_config(cls, target: TargetSpec, cfg: Any) -> "Navigator":
        return cls(target, cfg.center_tolerance, cfg.arrival_area, cfg.arrival_frames,
                   cfg.lost_frames, mirror=(str(cfg.camera_facing).lower() == "user"),
                   hfov_deg=float(getattr(cfg, "camera_hfov_deg", 66.0)),
                   step_length=float(getattr(cfg, "step_length_m", 0.7)))

    @property
    def is_door(self) -> bool:
        return "door" in self.target.labels

    def _pick(self, detections: Sequence[Detection]) -> Detection | None:
        hits = [d for d in detections if self.target.matches(d)]
        if self.skip_big_frames > 0:
            # Just went through a door: it still fills the picture behind/around
            # the person - don't "arrive" at it again, look for the next one.
            self.skip_big_frames -= 1
            hits = [d for d in hits if d.area_ratio < self.arrival_area * 0.5]
        if not hits:
            return None
        self.seen_count = max(self.seen_count, len(hits))
        if len(hits) > 1 and self._offset is not None:
            # Several doors: stay on the one being followed (nearest to where it
            # was), so the guidance doesn't jump between doors.
            return min(hits, key=lambda d: (abs(d.center_offset - self._offset) - 0.5 * d.area_ratio))
        # The first door = the closest (largest) one, tie-broken by confidence.
        return max(hits, key=lambda d: (d.area_ratio, d.confidence))

    def next_leg(self) -> None:
        """Reached one door with another one beyond it: guide on to the next door."""
        self.leg += 1
        self.seen_count = 0
        self.skip_big_frames = 6
        self.arrived = False
        self._offset = self._area = self._metres = None
        self._close_count = 0
        self._missing = 0
        self._ever_seen = False
        self._last_key = None

    def direction_for(self, offset: float) -> str:
        if self.mirror:
            offset = -offset
        tol = self.center_tolerance
        if abs(offset) <= tol:
            return "straight"
        side = "right" if offset > 0 else "left"
        return f"slightly {side}" if abs(offset) <= 2.5 * tol else side

    def distance_for(self, area: float) -> str:
        if area >= self.arrival_area * 0.6:
            return "near"
        if area >= self.arrival_area * 0.2:
            return "getting closer"
        return "far"

    def update(self, detections: Sequence[Detection]) -> GuidanceUpdate:
        det = self._pick(detections)
        if det is None and self.was_close() and self._missing < self.close_hold_frames:
            # Very close the target fills (and overflows) the picture, so the
            # model stops seeing it. It was just big and ahead: it is right in
            # front of the person - keep counting toward arrival, not "lost".
            self._missing += 1
            self._close_count += 1
            if self._close_count >= self.arrival_frames:
                self.arrived = True
                key = ("arrived", "", "")
                changed = key != self._last_key
                self._last_key = key
                return GuidanceUpdate("arrived", "straight", "near", f"You have reached the {self.target.name}!",
                                      self._offset or 0.0, self._area or 0.0, changed, self.target.to_dict())
            key = ("guiding", "straight", "very close")
            changed = key != self._last_key
            self._last_key = key
            msg = f"The {self.target.name} is right in front of you. Take one small step forward."
            return GuidanceUpdate("guiding", "straight", "near", msg, self._offset or 0.0, self._area or 0.0,
                                  changed, self.target.to_dict(), 1, 0.5, msg)
        if det is None:
            self._missing += 1
            self._close_count = 0
            phase = "lost" if self._ever_seen and self._missing >= self.lost_frames else "searching"
            if phase == "lost":
                # Forget the old position so the next sighting starts fresh.
                self._offset = self._area = self._metres = None
            msg = (f"I lost the {self.target.name}. Please turn slowly so I can look around."
                   if phase == "lost" else f"Looking for the {self.target.name}. Turn slowly, please.")
            key = (phase, "", "")
            changed = key != self._last_key
            self._last_key = key
            return GuidanceUpdate(phase, message=msg, changed=changed, target=self.target.to_dict())

        first_sight = self._offset is None
        self._ever_seen = True
        self._missing = 0
        a = self.alpha
        metres = estimate_distance_m(det, self.hfov_deg)
        if metres is not None:
            self._metres = metres if self._metres is None else a * metres + (1 - a) * self._metres
        self._offset = det.center_offset if self._offset is None else a * det.center_offset + (1 - a) * self._offset
        self._area = det.area_ratio if self._area is None else a * det.area_ratio + (1 - a) * self._area

        direction = self.direction_for(self._offset)
        distance = self.distance_for(self._area)
        centred = abs(self._offset) <= self.center_tolerance * 1.5
        if self._area >= self.arrival_area and centred:
            self._close_count += 1
        else:
            self._close_count = 0

        if self._close_count >= self.arrival_frames:
            self.arrived = True
            key = ("arrived", "", "")
            changed = key != self._last_key
            self._last_key = key
            return GuidanceUpdate("arrived", "straight", "near",
                                  f"You have reached the {self.target.name}!",
                                  self._offset, self._area, changed, self.target.to_dict())

        name = self.target.name
        steps = to_steps(self._metres, self.step_length) if self._metres is not None else None
        side = direction.split()[-1] if direction != "straight" else ""
        if steps is None:
            if direction == "straight":
                msg = {"far": f"The {name} is straight ahead. Walk forward.",
                       "getting closer": "Keep going straight, you are getting closer.",
                       "near": "Almost there. A few more small steps."}[distance]
            else:
                turn = direction.replace("slightly", "a little")
                msg = f"Turn {turn}. The {name} is {'close' if distance == 'near' else 'ahead'} on your {side}."
            short = msg
        else:
            msg, short = self._step_directions(name, direction, side, steps)
        if first_sight:
            door = det.extra.get("door") if isinstance(det.extra, dict) else None
            seen = door.get("text") if isinstance(door, dict) and door.get("text") else f"the {name}"
            n = sum(1 for d in detections if self.target.matches(d))
            if n >= 2 and self.is_door:
                first = f" The first one is {seen}." if door else ""
                msg = (f"I can see {n} doors. I will take you through the first door, "
                       f"then to the next one.{first} {msg}")
            elif self.leg > 1:
                msg = f"I can see the next {name}. {msg}"
            else:
                msg = f"I can see {seen}. {msg}"
        key = ("guiding", direction, distance if steps is None else str(step_bucket(steps)))
        changed = key != self._last_key
        self._last_key = key
        return GuidanceUpdate("guiding", direction, distance, msg, self._offset, self._area,
                              changed, self.target.to_dict(), steps, self._metres, short)

    def _step_directions(self, name: str, direction: str, side: str, steps: int) -> tuple[str, str]:
        """Spoken directions with step counts: (full instruction, short reminder)."""
        import math

        if direction == "straight":
            if steps <= 3:
                return (f"Almost there. The {name} is about {steps_text(steps)} straight ahead.",
                        f"About {steps_text(steps)} more.")
            return (f"The {name} is about {steps_text(steps)} away. Go straight.",
                    f"Keep going straight, about {steps_text(steps)} to the {name}.")
        offset = -self._offset if self.mirror else self._offset
        ang = abs(bearing_rad(offset, self.hfov_deg))
        metres = self._metres or 0.0
        ahead = to_steps(metres * math.cos(ang), self.step_length)
        across = to_steps(metres * math.sin(ang), self.step_length)
        if metres * math.sin(ang) >= 1.2 and ahead >= 3:
            # Far off to one side: walk up to it first, then turn.
            return (f"The {name} is about {steps_text(steps)} away, on your {side}. "
                    f"Go straight about {steps_text(ahead)}, then turn {side} and walk about {steps_text(across)}.",
                    f"Go straight about {steps_text(ahead)}, then turn {side}.")
        turn = direction.replace("slightly", "a little")
        return (f"Turn {turn}. The {name} is about {steps_text(steps)} away on your {side}.",
                f"Turn {turn}, about {steps_text(steps)} to go.")


# --------------------------------------------------------------------------
# Hazards
# --------------------------------------------------------------------------

SEVERITY_RANK = {"info": 1, "alert": 2, "emergency": 3}

# Spoken first, through the speaker, for every emergency.
STOP_WARNING = "Stop! Stop! Stop!"


@dataclass
class HazardRule:
    labels: tuple[str, ...]
    alert_area: float                  # area ratio from which we warn
    emergency_area: float | None       # area ratio (when roughly in path) that is an emergency
    message: str
    decision: str | None = None        # question asked in the decision phase
    in_path_only: bool = False         # only when |offset| < 0.5
    tap: bool = True                   # warn with "Stop! Stop! Stop!" (voice only - the arm tap is off:
                                       # the servo current made the robot shut down)
    avoid: bool = False                # in the way: say how many steps away and which side to step to
    gap: bool = False                  # couch / stairs: walk through a visible gap, else go left or right


HAZARD_RULES: list[HazardRule] = [
    HazardRule(("stop sign",), 0.004, None, "Stop sign ahead. Please stop here.",
               decision="There is a stop sign. Do you want to continue? Please say yes, or no."),
    HazardRule(("traffic light",), 0.003, None, "There is a traffic light ahead.",
               decision="We are at a traffic light. Do you want to continue? Please say yes, or no."),
    HazardRule(("crosswalk",), 0.05, None, "There is a crosswalk in front of you.",
               decision="We reached a crosswalk. Do you want to cross now? Please say yes, or no."),
    HazardRule(("car", "bus", "truck", "motorcycle", "train"), 0.035, 0.12,
               "Vehicle {side}. Be careful."),
    HazardRule(("bicycle",), 0.04, 0.15, "Bicycle {side}."),
    # Couch and stairs: no question - say where the free gap is, or which way to go round.
    HazardRule(("stairs",), 0.05, 0.18, "There are stairs ahead", gap=True),
    HazardRule(("couch",), 0.05, 0.30, "There is a couch ahead", gap=True, tap=False),
    HazardRule(("curb",), 0.05, 0.2, "Curb ahead. Step carefully.", in_path_only=True),
    HazardRule(("construction cone", "wet floor sign", "pole", "street light", "parking meter",
                "fire hydrant", "trash can", "suitcase"), 0.04, 0.25,
               "There is a {label} in front of you", in_path_only=True, avoid=True),
    HazardRule(("chair", "bench", "dining table", "potted plant"), 0.06, 0.30,
               "There is a {label} in front of you", in_path_only=True, avoid=True, tap=False),
    HazardRule(("dog",), 0.04, None, "There is a dog {side}."),
    # Voice only: someone standing close to the camera must not run a motor.
    HazardRule(("person",), 0.05, 0.20, "There is a person in front of you", in_path_only=True,
               tap=False, avoid=True),
]

_THEM = {"person": "them"}

# A gap must be at least this fraction of the camera's width to walk through.
GAP_MIN_WIDTH = 0.22
# What blocks a gap (besides the couch / stairs themselves).
GAP_BLOCKERS = {"person", "chair", "bench", "couch", "dining table", "table", "potted plant", "bed",
                "suitcase", "trash can", "pole", "construction cone", "stairs", "dog", "bicycle", "tv",
                "refrigerator", "toilet", "wet floor sign"}


@dataclass
class HazardEvent:
    label: str
    severity: str                      # "info" | "alert" | "emergency"
    message: str
    decision: str | None = None
    side: str = "ahead"
    area: float = 0.0
    tap: bool = True
    timestamp: float = field(default_factory=time.time)
    steps: int | None = None           # estimated steps to the hazard
    move: str = ""                     # "left" | "right": side to step to (avoidance)
    spoken: bool = False               # already said by the session (urgent path)

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "severity": self.severity, "message": self.message,
                "decision": self.decision, "side": self.side, "area": round(self.area, 4),
                "steps": self.steps, "move": self.move}


class HazardAssessor:
    """Rate detections against :data:`HAZARD_RULES` with per-label cooldown."""

    def __init__(self, cooldown: float = 6.0, rules: Sequence[HazardRule] = HAZARD_RULES,
                 mirror: bool = False, hfov_deg: float = 66.0, step_length: float = 0.7) -> None:
        self.cooldown = cooldown
        self.rules = list(rules)
        self.mirror = mirror
        self.hfov_deg = hfov_deg
        self.step_length = step_length
        self._last: dict[str, tuple[float, str]] = {}

    def _side(self, offset: float) -> str:
        if self.mirror:
            offset = -offset
        if offset < -0.35:
            return "on your left"
        if offset > 0.35:
            return "on your right"
        return "ahead"

    def avoid_side(self, det: Detection, prefer: str = "") -> str:
        """Side the person should step to so they pass ``det``."""
        offset = -det.center_offset if self.mirror else det.center_offset
        if offset > 0.12:
            return "left"           # it is on the right: pass on the left
        if offset < -0.12:
            return "right"
        x, _, w, _ = det.box
        fw = max(1, det.frame_size[0])
        left_space, right_space = x / fw, (fw - x - w) / fw
        if self.mirror:
            left_space, right_space = right_space, left_space
        if prefer in ("left", "right") and min(left_space, right_space) > 0.15:
            return prefer           # both sides free: go the way the destination is
        return "left" if left_space > right_space else "right"

    def find_gap(self, det: Detection, others: Sequence[Detection] = (),
                 min_width: float = GAP_MIN_WIDTH) -> float | None:
        """Centre (-1 left .. +1 right, from the person's view) of the widest free
        gap beside ``det`` that is wide enough to walk through, or None.

        "Free" = not covered by ``det`` or any other obstacle the camera sees.
        """
        fw = max(1, det.frame_size[0])
        spans = []
        for d in [det, *others]:
            if d is not det and d.label not in GAP_BLOCKERS:
                continue
            x, _, w, _ = d.box
            spans.append((max(0.0, x / fw), min(1.0, (x + w) / fw)))
        spans.sort()
        gaps, edge = [], 0.0
        for a, b in spans:
            if a > edge:
                gaps.append((edge, a))
            edge = max(edge, b)
        if edge < 1.0:
            gaps.append((edge, 1.0))
        gaps = [g for g in gaps if g[1] - g[0] >= min_width]
        if not gaps:
            return None
        a, b = max(gaps, key=lambda g: g[1] - g[0])
        centre = (a + b) - 1.0                      # 0..1 -> -1..+1
        return -centre if self.mirror else centre

    @staticmethod
    def gap_direction(centre: float) -> str:
        if abs(centre) < 0.2:
            return "straight ahead"
        side = "right" if centre > 0 else "left"
        return f"a little to your {side}" if abs(centre) < 0.5 else f"on your {side}"

    def rate(self, det: Detection, ignore_labels: Iterable[str] = (), prefer_side: str = "",
             others: Sequence[Detection] = ()) -> HazardEvent | None:
        if det.label in set(ignore_labels):
            return None
        for rule in self.rules:
            if det.label not in rule.labels:
                continue
            in_path = abs(det.center_offset) < 0.5
            if rule.in_path_only and not in_path:
                return None
            if det.area_ratio < rule.alert_area:
                return None
            severity = "alert"
            if rule.emergency_area is not None and det.area_ratio >= rule.emergency_area and in_path:
                severity = "emergency"
            side = self._side(det.center_offset)
            msg = rule.message.format(side=side, label=det.label)
            metres = estimate_distance_m(det, self.hfov_deg)
            steps = to_steps(metres, self.step_length) if metres is not None else None
            move = ""
            if rule.avoid:
                move = self.avoid_side(det, prefer_side)
                it = _THEM.get(det.label, "it")
                if severity == "emergency":
                    msg = f"{msg}, very close. Step to your {move} to avoid {it}."
                elif steps is not None:
                    msg = f"{msg}, about {steps_text(steps)} away. Move a little to your {move} to avoid {it}."
                else:
                    msg = f"{msg}. Move a little to your {move} to avoid {it}."
            if rule.gap:
                where = f", about {steps_text(steps)} away" if steps is not None else ""
                centre = self.find_gap(det, others)
                if centre is not None:
                    gap_dir = self.gap_direction(centre)
                    move = "" if gap_dir == "straight ahead" else ("right" if centre > 0 else "left")
                    msg = f"{msg}{where}. There is a gap {gap_dir}. Walk through the gap to avoid it."
                else:
                    move = self.avoid_side(det, prefer_side)
                    msg = f"{msg}{where}. There is no gap. Go to your {move} to avoid it."
            if severity == "emergency" or rule.tap:
                msg = f"{STOP_WARNING} {msg}"        # replaces the old right-hand tap
            return HazardEvent(det.label, severity, msg, rule.decision, side, det.area_ratio, tap=rule.tap,
                               steps=steps, move=move)
        return None

    def snooze(self, label: str, seconds: float, now: float | None = None) -> None:
        """Suppress non-escalating repeats of ``label`` for ``seconds``."""
        now = time.time() if now is None else now
        prev = self._last.get(label, (now, "info"))[1]
        self._last[label] = (now + max(0.0, seconds - self.cooldown), prev)

    def assess(self, detections: Sequence[Detection], now: float | None = None,
               ignore_labels: Iterable[str] = (), prefer_side: str = "") -> HazardEvent | None:
        """Return the most severe *new* hazard in this frame (or ``None``).

        A hazard already reported for the same label is suppressed for
        ``cooldown`` seconds unless its severity escalated.
        """
        now = time.time() if now is None else now
        events = [ev for ev in (self.rate(d, ignore_labels, prefer_side, others=[o for o in detections if o is not d])
                                for d in detections) if ev is not None]
        # Most severe / closest first; a hazard still in its cooldown must not
        # hide a different, new one in the same frame.
        events.sort(key=lambda ev: (SEVERITY_RANK[ev.severity], ev.area), reverse=True)
        for ev in events:
            last = self._last.get(ev.label)
            if last is not None:
                last_t, last_sev = last
                escalated = SEVERITY_RANK[ev.severity] > SEVERITY_RANK[last_sev]
                if now - last_t < self.cooldown and not escalated:
                    continue
            self._last[ev.label] = (now, ev.severity)
            ev.timestamp = now
            return ev
        return None


# --------------------------------------------------------------------------
# Route summary (shown in the app after arriving)
# --------------------------------------------------------------------------

_TURN_DEGREES = {"left": -45.0, "slightly left": -20.0, "straight": 0.0,
                 "slightly right": 20.0, "right": 45.0}


def _instruction(entry: dict[str, Any]) -> str:
    phase, direction, distance = entry.get("phase"), entry.get("direction", ""), entry.get("distance", "")
    if phase == "searching":
        return "Looking around for the target"
    if phase == "lost":
        return "Lost sight of it - turning to find it again"
    if direction == "straight":
        return {"far": "Walk straight ahead", "getting closer": "Keep going straight",
                "near": "A few small steps forward"}.get(distance, "Walk straight ahead")
    return f"Turn {direction.replace('slightly', 'a little')}" if direction else "Walk"


def summarize_route(entries: Sequence[dict[str, Any]], end_t: float, target: str = "") -> dict[str, Any]:
    """Turn the guidance log of one trip into steps + a schematic path.

    ``entries`` are ``{"t", "phase", "direction", "distance"}`` with ``t`` in
    seconds since the trip started. Consecutive identical instructions are
    merged. ``points`` is a rough top-down sketch (no odometry): each turn
    instruction rotates the heading, walking time moves forward.
    """
    entries = sorted(entries, key=lambda e: e.get("t", 0.0))
    steps: list[dict[str, Any]] = []
    for i, e in enumerate(entries):
        start = float(e.get("t", 0.0))
        end = float(entries[i + 1].get("t", end_t)) if i + 1 < len(entries) else float(end_t)
        text = _instruction(e)
        if steps and steps[-1]["instruction"] == text:
            steps[-1]["seconds"] = round(steps[-1]["seconds"] + max(0.0, end - start), 1)
            continue
        steps.append({"instruction": text, "seconds": round(max(0.0, end - start), 1),
                      "direction": e.get("direction", ""), "phase": e.get("phase", "")})
    steps.append({"instruction": f"Arrived at the {target}" if target else "Arrived", "seconds": 0.0,
                  "direction": "", "phase": "arrived"})

    import math

    x = y = heading = 0.0
    points = [[0.0, 0.0]]
    for st in steps:
        if st["phase"] != "guiding":
            continue
        heading += _TURN_DEGREES.get(st["direction"], 0.0)
        dist = max(0.5, st["seconds"])
        x += math.sin(math.radians(heading)) * dist
        y += math.cos(math.radians(heading)) * dist
        points.append([round(x, 2), round(y, 2)])
    return {"target": target, "seconds": round(float(end_t), 1), "steps": steps, "points": points}


# --------------------------------------------------------------------------
# Where the face's binocular eyes should look
# --------------------------------------------------------------------------

def gaze_from_offset(offset: float, vertical: float = 0.0, camera_facing: str = "forward",
                     flip: bool = False) -> tuple[float, float]:
    """Camera position (-1..1, image right/down positive) -> pupil direction on screen.

    When the camera faces the same way as the screen (``camera_facing="user"``,
    as on the original robot), an object on the image's right is on the
    robot's left, i.e. the viewer's right: pupils move right. When the camera
    looks forward (away from the person reading the screen), it is reversed.
    ``flip`` inverts the result for other mountings.
    """
    sign = 1.0 if str(camera_facing).lower() == "user" else -1.0
    if flip:
        sign = -sign
    return (float(max(-1.0, min(1.0, sign * offset))), float(max(-1.0, min(1.0, vertical))))
