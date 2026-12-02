"""Physical feedback for guide mode: the *pat* and the *alert motor*.

Two independent actuators give the person feedback without relying on sound:

* **Pat** (:class:`PatController`) - Gigi raises its arm and gives a few gentle
  taps with a calibrated servo joint (``right_elbow`` by default) when the
  person reaches the correct location, or as reassurance.
* **Alert motor** (:class:`AlertMotor`) - a *second* motor dedicated to
  safety feedback. By default it is a DC / vibration motor on an L298N
  H-bridge (same wiring as ``gigi-verify dc_motor``: IN1=10, IN2=11, ENA=16
  on ``/dev/gpiochip4``). A spare PCA9685 servo channel can be used instead.
  Distinct rhythms mean different things:

  ============== ===================================== =====================
  pattern        meaning                               rhythm
  ============== ===================================== =====================
  ``emergency``  stop now (vehicle/stairs in path)     3 long strong buzzes
  ``alert``      hazard nearby (stop sign, bike, dog)  3 short buzzes
  ``decision``   "I need you to decide" (yes / no)     2 quick taps
  ``confirm``    decision accepted                     1 medium buzz
  ``arrived``    you reached the target                1 short buzz
  ============== ===================================== =====================

Without hardware (desktop / ``--sim``) everything is logged, so the full
state machine can be tested on a laptop.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import time
from typing import Any, Callable

from gigi.core.config import IS_ROBOT

logger = logging.getLogger("gigi.guide.feedback")

# (on_seconds, off_seconds, duty_percent) steps for each alert-motor pattern.
PATTERNS: dict[str, list[tuple[float, float, int]]] = {
    "emergency": [(0.6, 0.15, 100)] * 3,
    "alert": [(0.2, 0.2, 80)] * 3,
    "decision": [(0.12, 0.12, 70), (0.12, 0.5, 70)],
    "confirm": [(0.35, 0.1, 70)],
    "arrived": [(0.15, 0.05, 60)],
}
PATTERN_PRIORITY = {"arrived": 1, "confirm": 1, "decision": 2, "alert": 3, "emergency": 4}


# --------------------------------------------------------------------------
# Low-level drivers
# --------------------------------------------------------------------------

class _NullDriver:
    name = "none"

    def on(self, duty: int) -> None:  # noqa: D401 - trivial
        logger.info("[AlertMotor:sim] ON  duty=%s%%", duty)

    def off(self) -> None:
        logger.debug("[AlertMotor:sim] OFF")


class _L298NDriver:
    """DC/vibration motor through an L298N, using libgpiod's ``gpioset``.

    Software PWM is used for duty < 100 (same approach as verify_dc_motor).
    """

    name = "l298n"

    def __init__(self, chip: str, in1: int, in2: int, ena: int) -> None:
        if shutil.which("gpioset") is None:
            raise RuntimeError("gpioset (libgpiod) not found")
        self.chip, self.in1, self.in2, self.ena = chip, in1, in2, ena
        self.off()

    def _set(self, pairs: list[tuple[int, int]]) -> None:
        subprocess.run(["gpioset", self.chip] + [f"{l}={v}" for l, v in pairs],
                       check=True, timeout=2)

    def on(self, duty: int) -> None:
        self._set([(self.in1, 1), (self.in2, 0), (self.ena, 1)])

    def off(self) -> None:
        self._set([(self.ena, 0), (self.in1, 0), (self.in2, 0)])

    def pwm_window(self, seconds: float, duty: int, stop: threading.Event) -> None:
        if duty >= 100:
            self.on(100)
            stop.wait(seconds)
            return
        period = 0.02
        end = time.time() + seconds
        self._set([(self.in1, 1), (self.in2, 0)])
        while time.time() < end and not stop.is_set():
            self._set([(self.ena, 1)])
            time.sleep(period * duty / 100.0)
            self._set([(self.ena, 0)])
            time.sleep(period * (100 - duty) / 100.0)


class _ServoBuzzDriver:
    """Use a spare PCA9685 channel as a buzzer by flicking it back and forth."""

    name = "servo"

    def __init__(self, channel: int, low: int, high: int) -> None:
        from gigi.hardware.motors import PCA9685Controller

        self.ctrl = PCA9685Controller(freq_hz=50)
        self.channel, self.low, self.high = channel, low, high

    def on(self, duty: int) -> None:
        self.ctrl.set_pwm(self.channel, 0, self.high)

    def off(self) -> None:
        self.ctrl.set_pwm(self.channel, 0, 0)

    def pwm_window(self, seconds: float, duty: int, stop: threading.Event) -> None:
        end = time.time() + seconds
        flick = max(0.04, 0.12 - 0.08 * duty / 100.0)
        toggle = False
        while time.time() < end and not stop.is_set():
            self.ctrl.set_pwm(self.channel, 0, self.high if toggle else self.low)
            toggle = not toggle
            time.sleep(flick)


# --------------------------------------------------------------------------
# Alert motor
# --------------------------------------------------------------------------

class AlertMotor:
    """Plays vibration patterns on the feedback motor in a background thread.

    A higher-priority pattern pre-empts a lower one (an emergency always cuts
    through); an equal/lower one waits for nothing and is simply dropped while
    a stronger cue is still playing.
    """

    def __init__(self, motor_cfg: Any = None, simulate: bool | None = None) -> None:
        self.history: list[str] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._current: str | None = None
        simulate = (not IS_ROBOT) if simulate is None else simulate
        mtype = getattr(motor_cfg, "type", "none") if motor_cfg is not None else "none"
        self.driver: Any = _NullDriver()
        if not simulate and mtype != "none":
            try:
                if mtype == "l298n":
                    self.driver = _L298NDriver(motor_cfg.chip, motor_cfg.in1, motor_cfg.in2, motor_cfg.ena)
                elif mtype == "servo":
                    self.driver = _ServoBuzzDriver(motor_cfg.servo_channel, motor_cfg.servo_low, motor_cfg.servo_high)
            except Exception as exc:
                logger.warning("Alert motor '%s' unavailable (%s); using simulation.", mtype, exc)
                self.driver = _NullDriver()

    @property
    def driver_name(self) -> str:
        return getattr(self.driver, "name", "none")

    def play(self, pattern: str, wait: bool = False, queue: bool = False) -> bool:
        """Start ``pattern``.

        A pattern with priority >= the one playing pre-empts it. A weaker one
        is dropped (returns False) unless ``queue`` is True, in which case it
        plays right after the current pattern finishes.
        """
        if pattern not in PATTERNS:
            raise ValueError(f"Unknown alert pattern '{pattern}'")
        with self._lock:
            prev = self._thread if (self._thread is not None and self._thread.is_alive()) else None
            if prev is not None:
                if PATTERN_PRIORITY[pattern] >= PATTERN_PRIORITY.get(self._current or "", 0):
                    self._stop.set()  # pre-empt; new thread waits for it to wind down
                elif not queue:
                    return False
            stop = threading.Event()
            self._stop = stop
            self._current = pattern
            self.history.append(pattern)
            self._thread = threading.Thread(target=self._run, args=(pattern, stop, prev),
                                            name=f"alert-{pattern}", daemon=True)
            self._thread.start()
            thread = self._thread
        if wait:
            thread.join()
        return True

    def _run(self, pattern: str, stop: threading.Event, prev: threading.Thread | None = None) -> None:
        if prev is not None:
            prev.join(timeout=5.0)
        logger.info("[AlertMotor] pattern=%s driver=%s", pattern, self.driver_name)
        try:
            for on_s, off_s, duty in PATTERNS[pattern]:
                if stop.is_set():
                    break
                if hasattr(self.driver, "pwm_window"):
                    self.driver.pwm_window(on_s, duty, stop)
                else:
                    self.driver.on(duty)
                    stop.wait(on_s)
                self.driver.off()
                stop.wait(off_s)
        except Exception as exc:
            logger.error("Alert motor error: %s", exc)
        finally:
            try:
                self.driver.off()
            except Exception:
                pass

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        try:
            self.driver.off()
        except Exception:
            pass


# --------------------------------------------------------------------------
# Pat
# --------------------------------------------------------------------------

def pat_sequence(joint: str = "right_elbow", count: int = 3, lift_joint: str | None = "right_shoulder") -> list[dict[str, Any]]:
    """Build a gentle tapping trajectory in normalized joint units."""
    seq: list[dict[str, Any]] = []
    t = 0.0
    if lift_joint:
        seq.append({"time": t, "motors": {lift_joint: 0.0, joint: 0.0}})
        t += 0.5
        seq.append({"time": t, "motors": {lift_joint: 0.45}})
    for _ in range(max(1, count)):
        t += 0.25
        seq.append({"time": t, "motors": {joint: 0.35}})
        t += 0.25
        seq.append({"time": t, "motors": {joint: 0.0}})
    t += 0.5
    rest: dict[str, float] = {joint: 0.0}
    if lift_joint:
        rest[lift_joint] = 0.0
    seq.append({"time": t, "motors": rest})
    return seq


class PatController:
    """Gives the person a pat with a calibrated arm joint (non-blocking)."""

    def __init__(self, movement: Any = None, joint: str = "right_elbow", count: int = 3) -> None:
        self.movement = movement
        self.joint = joint
        self.count = count
        self.history: list[float] = []
        self._thread: threading.Thread | None = None

    @property
    def available(self) -> bool:
        mv = self.movement
        return mv is not None and getattr(mv, "is_calibrated", True) is not False and hasattr(mv, "move_sequence")

    def pat(self, wait: bool = False) -> None:
        self.history.append(time.time())
        if self._thread is not None and self._thread.is_alive():
            return
        if not self.available:
            logger.info("[Pat:sim] *pat pat pat* (%s x%d)", self.joint, self.count)
            return
        lift = "right_shoulder" if self.joint.startswith("right") else (
            "left_shoulder" if self.joint.startswith("left") else None)
        seq = pat_sequence(self.joint, self.count, lift)

        def _run() -> None:
            try:
                self.movement.move_sequence(seq)
            except Exception as exc:
                logger.error("Pat failed: %s", exc)

        self._thread = threading.Thread(target=_run, name="pat", daemon=True)
        self._thread.start()
        if wait:
            self._thread.join()


class FeedbackController:
    """Facade used by the session: ``pat()``, ``cue(pattern)``, ``stop()``."""

    def __init__(self, movement: Any, cfg: Any, simulate: bool | None = None,
                 on_event: Callable[[str, str], None] | None = None) -> None:
        self.pat_ctrl = PatController(movement, cfg.pat_motor, cfg.pat_count)
        self.alert = AlertMotor(cfg.alert_motor, simulate=simulate)
        self.on_event = on_event

    def pat(self) -> None:
        self.pat_ctrl.pat()
        if self.on_event:
            self.on_event("pat", self.pat_ctrl.joint)

    def cue(self, pattern: str) -> bool:
        # Safety cues pre-empt; informational cues queue behind whatever plays.
        played = self.alert.play(pattern, queue=pattern not in ("emergency", "alert"))
        if played and self.on_event:
            self.on_event("alert_motor", pattern)
        return played

    def info(self) -> dict[str, Any]:
        return {"pat_joint": self.pat_ctrl.joint, "pat_available": self.pat_ctrl.available,
                "alert_driver": self.alert.driver_name}

    def stop(self) -> None:
        self.alert.stop()


def main(argv: list[str] | None = None) -> int:
    """``python -m gigi.guide.feedback test <pattern|pat>`` - hardware check."""
    import argparse

    from gigi.guide.config import load_guide_config

    parser = argparse.ArgumentParser(description="Test guide-mode feedback motors")
    parser.add_argument("action", choices=["test"])
    parser.add_argument("what", choices=sorted(PATTERNS) + ["pat"])
    args = parser.parse_args(argv)
    cfg = load_guide_config()
    if args.what == "pat":
        from gigi.expression.movement import Movement

        PatController(Movement(), cfg.pat_motor, cfg.pat_count).pat(wait=True)
        return 0
    motor = AlertMotor(cfg.alert_motor)
    print(f"Alert motor driver: {motor.driver_name}")
    motor.play(args.what, wait=True)
    motor.stop()
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(main())
