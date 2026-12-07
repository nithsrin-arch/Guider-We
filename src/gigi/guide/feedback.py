"""Physical feedback for guide mode: the RIGHT hand only.

There is no separate feedback motor. All touch feedback comes from Gigi's
calibrated right arm (``right_shoulder`` + ``right_elbow``); the left arm is
used for the hello wave.

* **pat** - a few gentle taps when the person reaches the destination.
* **tap** - alert / emergency: the RIGHT shoulder goes to its calibrated MIN
  position and comes back to CENTER (calibration screen: right shoulder
  85 / 476 / 565 = min / center / max). The session pairs it with the spoken
  warning "Stop! Stop! Stop!".
* **hello** - greeting: the LEFT shoulder goes to its MIN and back to CENTER
  (left shoulder 120 / 375 / 560).

Positions are normalized joint units: -1 = the joint's saved MIN, 0 = CENTER,
+1 = MAX, so the robot's own calibration values are always used.

If the motors are uncalibrated (or on a laptop), the movement is logged only,
so the voice warnings still work.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable

logger = logging.getLogger("gigi.guide.feedback")

# kind -> (lift, swing, taps, seconds per half-tap)
GESTURES: dict[str, tuple[float, float, int, float]] = {
    "pat": (0.45, 0.35, 3, 0.25),   # gentle, arrival
    "tap": (0.55, 0.50, 3, 0.15),   # alerts / emergencies (min -> center, see MIN_CENTER_GESTURES)
    "hello": (0.0, 0.0, 1, 0.0),    # greeting (left shoulder min -> center)
}

# kind -> (joint, seconds to reach MIN, seconds held at MIN, seconds back to CENTER)
MIN_CENTER_GESTURES: dict[str, tuple[str, float, float, float]] = {
    "tap": ("right_shoulder", 0.6, 0.3, 0.6),
    "hello": ("left_shoulder", 0.9, 0.5, 0.9),
}


def min_center_sequence(joint: str, to_min: float = 0.6, hold: float = 0.3,
                        back: float = 0.6) -> list[dict[str, Any]]:
    """CENTER -> calibrated MIN -> CENTER for one joint (normalized: -1 = MIN, 0 = CENTER)."""
    return [
        {"time": 0.0, "motors": {joint: 0.0}},
        {"time": to_min, "motors": {joint: -1.0}},
        {"time": to_min + hold, "motors": {joint: -1.0}},
        {"time": to_min + hold + back, "motors": {joint: 0.0}},
    ]


def pat_sequence(joint: str = "right_elbow", count: int = 3, lift_joint: str | None = "right_shoulder",
                 kind: str = "pat") -> list[dict[str, Any]]:
    """Build a tapping trajectory in normalized joint units."""
    lift, swing, _, half = GESTURES.get(kind, GESTURES["pat"])
    seq: list[dict[str, Any]] = []
    t = 0.0
    if lift_joint:
        seq.append({"time": t, "motors": {lift_joint: 0.0, joint: 0.0}})
        t += 0.4
        seq.append({"time": t, "motors": {lift_joint: lift}})
    for _ in range(max(1, count)):
        t += half
        seq.append({"time": t, "motors": {joint: swing}})
        t += half
        seq.append({"time": t, "motors": {joint: 0.0}})
    t += 0.5
    rest: dict[str, float] = {joint: 0.0}
    if lift_joint:
        rest[lift_joint] = 0.0
    seq.append({"time": t, "motors": rest})
    return seq


def arm_flag_path() -> str:
    base = os.environ.get("GIGI_GUIDE_DIR")
    if not base:
        try:
            from gigi.core.config import DATA_DIR

            base = os.path.join(str(DATA_DIR), "guide")
        except Exception:
            base = "data/guide"
    return os.path.join(base, "arm_off")


def arm_disabled() -> bool:
    """True if the arm is switched off: ``GUIDER_ARM=off`` or the file ``data/guide/arm_off`` exists."""
    if os.environ.get("GUIDER_ARM", "on").strip().lower() in ("off", "0", "no", "false"):
        return True
    try:
        return os.path.exists(arm_flag_path())
    except Exception:
        return False


class HandFeedback:
    """Pats and taps with one calibrated arm, in a background thread."""

    def __init__(self, movement: Any = None, joint: str = "right_elbow", count: int = 3) -> None:
        self.movement = movement
        self.joint = joint
        self.count = count
        self.history: list[tuple[str, float]] = []
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        if arm_disabled():
            return False                     # arm switched off (power test / demo without motors)
        mv = self.movement
        return mv is not None and getattr(mv, "is_calibrated", True) is not False and hasattr(mv, "move_sequence")

    @property
    def lift_joint(self) -> str | None:
        if self.joint.startswith("right"):
            return "right_shoulder"
        if self.joint.startswith("left"):
            return "left_shoulder"
        return None

    def gesture(self, kind: str = "pat", wait: bool = False) -> bool:
        """Run ``pat`` or ``tap``; returns False if one is already moving."""
        if kind not in GESTURES:
            raise ValueError(f"Unknown hand gesture '{kind}'")
        with self._lock:
            self.history.append((kind, time.time()))
            if self._thread is not None and self._thread.is_alive():
                return False
            if not self.available:
                logger.info("[Hand:sim] %s (%s x%d)", kind, self.joint, self.count)
                return True
            if kind in MIN_CENTER_GESTURES:
                joint, to_min, hold, back = MIN_CENTER_GESTURES[kind]
                seq = min_center_sequence(joint, to_min, hold, back)
            else:
                seq = pat_sequence(self.joint, self.count, self.lift_joint, kind)

            def _run() -> None:
                try:
                    self.movement.move_sequence(seq)
                except Exception as exc:
                    logger.error("Hand %s failed: %s", kind, exc)
                finally:
                    # Let the servos go limp again: no holding current between taps.
                    release = getattr(self.movement, "release", None)
                    if callable(release):
                        try:
                            release()
                        except Exception:
                            pass

            self._thread = threading.Thread(target=_run, name=f"hand-{kind}", daemon=True)
            self._thread.start()
            thread = self._thread
        if wait:
            thread.join()
        return True

    def pat(self, wait: bool = False) -> bool:
        return self.gesture("pat", wait)

    def tap(self, wait: bool = False) -> bool:
        return self.gesture("tap", wait)

    def hello(self, wait: bool = False) -> bool:
        return self.gesture("hello", wait)

    def wait(self, timeout: float = 5.0) -> None:
        if self._thread is not None:
            self._thread.join(timeout)


def greeting_wave(movement: Any, wait: bool = False) -> bool:
    """Greeting: left shoulder to its MIN and back to CENTER, then the servos relax."""
    return HandFeedback(movement, "left_shoulder").gesture("hello", wait)


# Backwards-compatible name used by earlier code/tests.
PatController = HandFeedback


class FeedbackController:
    """Facade used by the session: ``pat()``, ``tap()``, ``stop()``."""

    def __init__(self, movement: Any, cfg: Any,
                 on_event: Callable[[str, str], None] | None = None) -> None:
        self.hand = HandFeedback(movement, cfg.pat_motor, cfg.pat_count)
        self.on_event = on_event

    def _notify(self, kind: str) -> None:
        if self.on_event:
            self.on_event(kind, self.hand.joint)

    def pat(self) -> None:
        self.hand.pat()
        self._notify("pat")

    def tap(self) -> None:
        self.hand.tap()
        self._notify("tap")

    def info(self) -> dict[str, Any]:
        return {"hand_joint": self.hand.joint, "hand_available": self.hand.available}

    def stop(self) -> None:
        self.hand.wait(3.0)


def main(argv: list[str] | None = None) -> int:
    """``python -m gigi.guide.feedback test pat|tap`` - hardware check (needs calibration)."""
    import argparse

    from gigi.guide.config import load_guide_config

    parser = argparse.ArgumentParser(description="Test the guide-mode hand feedback")
    parser.add_argument("action", choices=["test"])
    parser.add_argument("what", choices=sorted(GESTURES))
    args = parser.parse_args(argv)
    cfg = load_guide_config()
    from gigi.expression.movement import Movement

    # auto_home=False: only the tested joint moves (no homing of every servo).
    HandFeedback(Movement(auto_home=False), cfg.pat_motor, cfg.pat_count).gesture(args.what, wait=True)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(main())
