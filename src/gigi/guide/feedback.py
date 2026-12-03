"""Physical feedback for guide mode: the RIGHT hand only.

There is no separate feedback motor. All touch feedback comes from Gigi's
calibrated right arm (``right_shoulder`` + ``right_elbow``); the left arm is
used for the hello wave.

* **pat** - a few gentle taps when the person reaches the destination.
* **tap** - quick, firmer taps for an alert or emergency. The session pairs an
  emergency tap with the spoken warning "Stop! Stop! Stop!".

If the motors are uncalibrated (or on a laptop), the movement is logged only,
so the voice warnings still work.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable

logger = logging.getLogger("gigi.guide.feedback")

# kind -> (lift, swing, taps, seconds per half-tap)
GESTURES: dict[str, tuple[float, float, int, float]] = {
    "pat": (0.45, 0.35, 3, 0.25),   # gentle, arrival
    "tap": (0.55, 0.50, 3, 0.15),   # firm and quick, alerts / emergencies
}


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

    def wait(self, timeout: float = 5.0) -> None:
        if self._thread is not None:
            self._thread.join(timeout)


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

    HandFeedback(Movement(), cfg.pat_motor, cfg.pat_count).gesture(args.what, wait=True)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(main())
