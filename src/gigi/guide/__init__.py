"""Camera guide mode for Gigi: see, guide, pat, alert and talk.

The ``gigi.guide`` package turns Gigi into a camera-based guide companion:

* :mod:`gigi.guide.detector`  - indoor + outdoor object detection (YOLO11 /
  YOLO-World ONNX or RKNN, plus ArUco location markers).
* :mod:`gigi.guide.navigator` - turns detections into spoken directions,
  decides when the person has *arrived*, and rates hazards (stop signs,
  vehicles, stairs, ...).
* :mod:`gigi.guide.feedback`  - the *pat* motor (servo arm tap on arrival) and
  the *alert* motor (a second, DC/vibration motor used for emergency,
  alerting and decision-taking cues).
* :mod:`gigi.guide.dialogue`  - the conversation between the robot and the
  person (intents such as "take me to the door", "what do you see", "stop").
* :mod:`gigi.guide.session`   - the state machine tying everything together.
* :mod:`gigi.guide.events`    - status/event reporting to the mobile/web app
  over the daemon's existing (unchanged) Bluetooth/TCP channel.

Run it on the robot through the app (``run guide_mode``) or directly::

    python -m gigi.guide.session --target door
    python -m gigi.guide.session --sim --video walk.mp4 --text   # no hardware
"""

from gigi.guide.config import GuideConfig, load_guide_config, save_guide_config

__all__ = ["GuideConfig", "load_guide_config", "save_guide_config"]
