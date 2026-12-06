"""Gigi Guide Mode - camera guidance, pat on arrival, alert motor, conversation.

Launched from the app's **Guide Mode** tab (or ``run guide_mode``) through the
daemon, or directly on the robot::

    python -m gigi.activities.guide_mode.guide_mode [--target door]

Gigi asks where the person wants to go, watches the way with its camera
(indoor + outdoor detector, ArUco place markers), speaks turn-by-turn
directions, warns about stop signs / vehicles / stairs with the alert motor,
asks the person to decide at crossings, and pats them when they arrive.
All behaviour lives in :mod:`gigi.guide`; this file only adapts it to the
activity lifecycle used by the daemon.
"""

from __future__ import annotations

import argparse
import signal
import sys
from typing import Any

from gigi.activities.base import BaseActivity


class GuideModeActivity(BaseActivity):
    def __init__(self, robot: Any = None, target: str | None = None) -> None:
        super().__init__(name="Guide Mode", robot=robot)
        self.target = target
        self.session: Any = None

    def start(self) -> None:
        super().start()
        from gigi.guide.config import cold_start_config, cold_start_enabled, load_guide_config
        from gigi.guide.events import ControlQueue
        from gigi.guide.session import GigiRobotIO, GuideSession, PowerLog, limit_power

        # Low peak power (fewer threads, low-power CPU cores) so the robot does not
        # switch off, and a temperature/load log that survives a power cut.
        limit_power()
        PowerLog().start()

        # Cold start: every run begins from the default parameters.
        cfg = cold_start_config() if cold_start_enabled() else load_guide_config()
        io = GigiRobotIO(self.robot, eyes=cfg.eyes_enabled)
        self.robot = io.robot
        self.session = GuideSession(io, cfg, control=ControlQueue())
        self.session.run(target=self.target)

    def stop(self) -> None:
        if self.session is not None:
            self.session.stop()
        super().stop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gigi Guide Mode")
    parser.add_argument("--target", help="Place to guide to immediately")
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    # The daemon stops activities with SIGTERM; turn it into KeyboardInterrupt
    # so the session's cleanup (alert motor OFF, servos released) always runs.
    def _terminate(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt

    try:
        signal.signal(signal.SIGTERM, _terminate)
    except ValueError:  # not in the main thread (e.g. embedded use)
        pass
    activity = GuideModeActivity(target=args.target)
    try:
        activity.run()
    except KeyboardInterrupt:
        print("\n[Guide Mode] Stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
