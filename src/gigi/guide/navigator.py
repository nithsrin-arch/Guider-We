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

    def matches(self, det: Detection) -> bool:
        if self.marker is not None and det.source == "aruco":
            return det.extra.get("id") == self.marker
        return det.label in self.labels

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "labels": sorted(self.labels), "marker": self.marker}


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase, "direction": self.direction, "distance": self.distance,
            "message": self.message, "offset": round(self.offset, 3), "area": round(self.area, 4),
            "target": self.target,
        }


class Navigator:
    """Smoothed, hysteresis-protected guidance toward one :class:`TargetSpec`."""

    def __init__(self, target: TargetSpec, center_tolerance: float = 0.15, arrival_area: float = 0.16,
                 arrival_frames: int = 4, lost_frames: int = 15, mirror: bool = False,
                 smoothing: float = 0.5) -> None:
        self.target = target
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

    @classmethod
    def from_config(cls, target: TargetSpec, cfg: Any) -> "Navigator":
        return cls(target, cfg.center_tolerance, cfg.arrival_area, cfg.arrival_frames,
                   cfg.lost_frames, mirror=(str(cfg.camera_facing).lower() == "user"))

    def _pick(self, detections: Sequence[Detection]) -> Detection | None:
        hits = [d for d in detections if self.target.matches(d)]
        if not hits:
            return None
        # Prefer the closest (largest) instance, tie-broken by confidence.
        return max(hits, key=lambda d: (d.area_ratio, d.confidence))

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
        if det is None:
            self._missing += 1
            self._close_count = 0
            phase = "lost" if self._ever_seen and self._missing >= self.lost_frames else "searching"
            if phase == "lost":
                # Forget the old position so the next sighting starts fresh.
                self._offset = self._area = None
            msg = (f"I lost the {self.target.name}. Please turn slowly so I can look around."
                   if phase == "lost" else f"Looking for the {self.target.name}. Turn slowly, please.")
            key = (phase, "", "")
            changed = key != self._last_key
            self._last_key = key
            return GuidanceUpdate(phase, message=msg, changed=changed, target=self.target.to_dict())

        self._ever_seen = True
        self._missing = 0
        a = self.alpha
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

        if direction == "straight":
            msg = {"far": f"The {self.target.name} is straight ahead. Walk forward.",
                   "getting closer": "Keep going straight, you are getting closer.",
                   "near": "Almost there. A few more small steps."}[distance]
        else:
            turn = direction.replace("slightly", "a little")
            msg = f"Turn {turn}. The {self.target.name} is {'close' if distance == 'near' else 'ahead'} on your {direction.split()[-1]}."
        key = ("guiding", direction, distance)
        changed = key != self._last_key
        self._last_key = key
        return GuidanceUpdate("guiding", direction, distance, msg, self._offset, self._area,
                              changed, self.target.to_dict())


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
    tap: bool = True                   # also tap the person with the right hand (False = voice only)


HAZARD_RULES: list[HazardRule] = [
    HazardRule(("stop sign",), 0.004, None, "Stop sign ahead. Please stop here.",
               decision="There is a stop sign. Do you want to wait here, or continue carefully?"),
    HazardRule(("traffic light",), 0.003, None, "There is a traffic light ahead.",
               decision="We are at a traffic light. Shall we wait for the signal, or continue?"),
    HazardRule(("crosswalk",), 0.05, None, "There is a crosswalk in front of you.",
               decision="We reached a crosswalk. Do you want to cross now, or wait?"),
    HazardRule(("car", "bus", "truck", "motorcycle", "train"), 0.035, 0.12,
               "Vehicle {side}. Be careful."),
    HazardRule(("bicycle",), 0.04, 0.15, "Bicycle {side}."),
    HazardRule(("stairs",), 0.05, 0.18, "Stairs ahead. Slow down.",
               decision="There are stairs ahead. Do you want to use the stairs, or find another way?"),
    HazardRule(("curb",), 0.05, 0.2, "Curb ahead. Step carefully.", in_path_only=True),
    HazardRule(("construction cone", "wet floor sign", "pole", "street light", "parking meter",
                "fire hydrant", "trash can"), 0.06, 0.25,
               "Obstacle ahead: {label}. Step around it.", in_path_only=True),
    HazardRule(("dog",), 0.04, None, "There is a dog {side}."),
    # Voice only: someone standing close to the camera must not run a motor.
    HazardRule(("person",), 0.22, None, "Someone is right in front of you.", in_path_only=True, tap=False),
]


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

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "severity": self.severity, "message": self.message,
                "decision": self.decision, "side": self.side, "area": round(self.area, 4)}


class HazardAssessor:
    """Rate detections against :data:`HAZARD_RULES` with per-label cooldown."""

    def __init__(self, cooldown: float = 6.0, rules: Sequence[HazardRule] = HAZARD_RULES,
                 mirror: bool = False) -> None:
        self.cooldown = cooldown
        self.rules = list(rules)
        self.mirror = mirror
        self._last: dict[str, tuple[float, str]] = {}

    def _side(self, offset: float) -> str:
        if self.mirror:
            offset = -offset
        if offset < -0.35:
            return "on your left"
        if offset > 0.35:
            return "on your right"
        return "ahead"

    def rate(self, det: Detection, ignore_labels: Iterable[str] = ()) -> HazardEvent | None:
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
            if severity == "emergency":
                msg = f"{STOP_WARNING} {msg}"
            return HazardEvent(det.label, severity, msg, rule.decision, side, det.area_ratio, tap=rule.tap)
        return None

    def snooze(self, label: str, seconds: float, now: float | None = None) -> None:
        """Suppress non-escalating repeats of ``label`` for ``seconds``."""
        now = time.time() if now is None else now
        prev = self._last.get(label, (now, "info"))[1]
        self._last[label] = (now + max(0.0, seconds - self.cooldown), prev)

    def assess(self, detections: Sequence[Detection], now: float | None = None,
               ignore_labels: Iterable[str] = ()) -> HazardEvent | None:
        """Return the most severe *new* hazard in this frame (or ``None``).

        A hazard already reported for the same label is suppressed for
        ``cooldown`` seconds unless its severity escalated.
        """
        now = time.time() if now is None else now
        events = [ev for ev in (self.rate(d, ignore_labels) for d in detections) if ev is not None]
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
