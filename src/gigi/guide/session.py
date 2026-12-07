"""Guide-mode state machine: see -> guide -> pat, with alerts and decisions.

Phases (``GuideSession.state``)::

            +-------------+  "take me to the door"   +-----------+  arrived  +---------+
  start --> | conversation| -----------------------> |  guiding  | --------> | arrived |--+
            +-------------+ <----------------------- +-----------+           +---------+  |
                  ^   ^        "stop" / quit             |    ^                            |
                  |   |                         hazard w/|    | "yes" (continue)           |
                  |   |                         question v    |                            |
                  |   |                          +-----------+                             |
                  |   +-- "continue" ----------- | decision  | -- "no"/timeout --> paused  |
                  |                              +-----------+                             |
                  +------------------------------------------------------------------------+
            "help" from any phase -> help (right-hand tap + spoken help) -> conversation

Feedback (no extra motors): the RIGHT hand pats on arrival and taps for
alerts; every emergency is spoken as "Stop! Stop! Stop! ..." through the
speaker. The left arm is kept for the hello wave.

Threads:

* **Perception thread** - grabs frames, runs :class:`GuideDetector`, rates
  hazards and starts the right-hand tap immediately for emergencies (so the
  touch warning is never delayed by speech).
* **Main thread** - conversation, guidance speech, pat, decisions, and app
  control commands (speech/face rendering must stay on the main thread).

Run::

    python -m gigi.guide.session                       # on the robot
    python -m gigi.guide.session --target door         # skip the first question
    python -m gigi.guide.session --sim --camera 0 --text           # laptop + keyboard
    python -m gigi.guide.session --sim --video hallway.mp4 --say "take me to the door"
"""

from __future__ import annotations

import argparse
import logging
import queue
import select
import sys
import os
import threading
from pathlib import Path
import time
from typing import Any, Callable, Sequence

import numpy as np

from gigi.guide.config import GuideConfig, cold_start_config, cold_start_enabled, load_guide_config
from gigi.guide.detector import Detection, GuideDetector, draw_detections
from gigi.guide.dialogue import (ROBOT_NAME, TURN_PROMPT, YES_NO_PROMPT, GuideDialogue, Intent, describe_scene,
                                 parse_decision, parse_intent, parse_turn)

TURN_HOLD_SECONDS = 20.0
ARRIVED_QUESTION = "Do you want me to stop guide mode? Say yes to stop, or tell me where to go next."

_temp_cache: list[float] = [0.0, -1.0]   # [time read, value]


def limit_power(cpus: str | None = None, threads: int = 2) -> set[int] | None:
    """Keep Guide Mode's peak power low so the robot does not brown out.

    * Few threads for every math library (ONNX, OpenMP, BLAS, CTranslate2).
    * On the Orange Pi's 8-core RK3588 the process (and everything it starts)
      runs on "medium power": the 4 low-power A55 cores plus 2 of the 4 fast
      A76 cores (default ``GUIDER_CPUS=0-5``), so the big cores can never all
      run flat out at once. ``GUIDER_CPUS=0-3`` = low power (A55 only),
      ``GUIDER_CPUS=all`` = full power.
    """
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, str(threads))
    # Speech recognition on the CPU (faster-whisper) gets 4 threads: it only
    # runs for about a second after each sentence, and 2 threads made the
    # robot slow to understand.
    os.environ.setdefault("CT2_INTRA_THREADS", "4")
    cap_cpu_frequency()
    # Robot speaker at a third of full loudness: the amplifier's current
    # peaks while talking were the last thing logged before every power-off.
    os.environ.setdefault("GUIDER_SPEAKER_VOLUME", "0.35")
    spec = (cpus if cpus is not None else os.environ.get("GUIDER_CPUS", "")).strip().lower()
    if spec == "all" or not hasattr(os, "sched_setaffinity"):
        return None
    total = os.cpu_count() or 0
    if spec:
        chosen: set[int] = set()
        for part in spec.split(","):
            if "-" in part:
                a, b = part.split("-", 1)
                chosen.update(range(int(a), int(b) + 1))
            elif part.strip():
                chosen.add(int(part))
    elif total == 8:
        chosen = {0, 1, 2, 3, 4, 5}       # medium power (GUIDER_CPUS=0-5): 4 low-power + 2 fast cores
    else:
        return None
    chosen = {c for c in chosen if 0 <= c < max(total, 1)}
    if not chosen:
        return None
    try:
        os.sched_setaffinity(0, chosen)
        logger.info("Low power: Guide Mode runs on CPU cores %s", sorted(chosen))
        return chosen
    except OSError as exc:
        logger.warning("Could not limit CPU cores: %s", exc)
        return None


_freq_restore: dict[str, str] = {}


def cap_cpu_frequency(max_mhz: str | None = None,
                      root: str = "/sys/devices/system/cpu/cpufreq") -> dict[str, int]:
    """Lower the CPUs' top clock speed (default 1800 MHz, ``GUIDER_CPU_MAX_MHZ``).

    The RK3588's fast cores run at up to 2.4 GHz; the last 25 % of clock speed
    costs far more current than it gives speed, and those current spikes are
    what a power bank / weak supply cuts out on. Needs root (the robot service);
    otherwise nothing changes. ``GUIDER_CPU_MAX_MHZ=off`` keeps full speed.
    The old limits are restored when guide mode exits.
    """
    spec = (max_mhz if max_mhz is not None else os.environ.get("GUIDER_CPU_MAX_MHZ", "1800")).strip().lower()
    if spec in ("off", "0", "no", "full", "") or not os.path.isdir(root):
        return {}
    try:
        cap_khz = int(float(spec) * 1000)
    except ValueError:
        return {}
    done: dict[str, int] = {}
    for policy in sorted(os.listdir(root)):
        pdir = os.path.join(root, policy)
        path = os.path.join(pdir, "scaling_max_freq")
        try:
            with open(path) as fh:
                current = fh.read().strip()
            freqs: list[int] = []
            try:
                with open(os.path.join(pdir, "scaling_available_frequencies")) as fh:
                    freqs = sorted(int(x) for x in fh.read().split())
            except OSError:
                pass
            allowed = [f for f in freqs if f <= cap_khz] or ([cap_khz] if not freqs else freqs[:1])
            target = max(allowed)
            if target >= int(current):
                continue                      # this cluster is already slower (e.g. the A55 cores)
            with open(path, "w") as fh:
                fh.write(str(target))
            _freq_restore.setdefault(path, current)
            done[policy] = target
        except (OSError, ValueError) as exc:
            logger.info("CPU speed cap not applied to %s: %s", policy, exc)
    if done:
        logger.info("Low power: CPU top speed capped %s", {k: f"{v // 1000} MHz" for k, v in done.items()})
        import atexit

        atexit.register(restore_cpu_frequency)
    return done


def restore_cpu_frequency() -> None:
    for path, value in list(_freq_restore.items()):
        try:
            with open(path, "w") as fh:
                fh.write(value)
        except OSError:
            pass
    _freq_restore.clear()


class PowerLog:
    """Writes CPU temperature and load to ``Logs/guide_power.log`` every 10 s.

    Each line is flushed to disk, so after a sudden power-off the last lines
    show whether the robot was hot or busy just before it died.
    """

    ACTIVE: "PowerLog | None" = None
    NOTE_KINDS = {"stt", "said", "heard", "state", "tap", "pat", "hazard", "listening", "arrived", "decision"}

    @classmethod
    def note(cls, kind: str, fields: dict[str, Any]) -> None:
        """Log a robot action (speech, arm tap, state...) with the temperature."""
        log = cls.ACTIVE
        if log is None or kind not in cls.NOTE_KINDS:
            return
        detail = fields.get("text") or fields.get("state") or fields.get("detail") or fields.get("label") or ""
        secs = fields.get("seconds")
        extra = f"  (recognised in {secs} s)" if secs is not None else ""
        log.write(f"  {kind}: {str(detail)[:80]}{extra}")

    def __init__(self, path: str | None = None, interval: float = 3.0) -> None:
        if path is None:
            root = Path(__file__).resolve().parents[3]
            path = str(root / "Logs" / "guide_power.log")
        self.path = path
        self.interval = interval
        self._stop = threading.Event()

    def line(self) -> str:
        try:
            load = " ".join(f"{x:.2f}" for x in os.getloadavg())
        except OSError:
            load = "?"
        _temp_cache[0] = 0.0
        temp = cpu_temperature()
        return (f"{time.strftime('%Y-%m-%d %H:%M:%S')} temp={temp if temp is not None else '?'}C "
                f"load={load}{cpu_speed_text()}")

    def write(self, extra: str = "") -> None:
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "a") as fh:
                fh.write(self.line() + extra + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        except OSError:
            pass

    def start(self) -> "PowerLog":
        PowerLog.ACTIVE = self
        self.write("  guide mode started")

        def _loop() -> None:
            while not self._stop.is_set():
                self.write()
                self._stop.wait(self.interval)

        threading.Thread(target=_loop, name="guide-power-log", daemon=True).start()
        return self

    def stop(self) -> None:
        self._stop.set()


def cpu_speed_text(root: str = "/sys/devices/system/cpu/cpufreq") -> str:
    """" cpu=1800/1800MHz" - current clock of the fastest cluster (empty if unknown)."""
    try:
        best = ""
        top = -1
        for policy in sorted(os.listdir(root)):
            with open(os.path.join(root, policy, "scaling_cur_freq")) as fh:
                cur = int(fh.read().strip())
            with open(os.path.join(root, policy, "scaling_max_freq")) as fh:
                mx = int(fh.read().strip())
            if mx > top:
                top, best = mx, f" cpu={cur // 1000}/{mx // 1000}MHz"
        return best
    except (OSError, ValueError):
        return ""


def cpu_temperature() -> float | None:
    """Hottest thermal zone in °C (read at most every 5 s), or None if unknown."""
    now = time.time()
    if now - _temp_cache[0] < 5.0:
        return _temp_cache[1] if _temp_cache[1] >= 0 else None
    _temp_cache[0] = now
    best = -1.0
    try:
        import glob

        for path in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
            try:
                with open(path) as fh:
                    best = max(best, int(fh.read().strip()) / 1000.0)
            except (OSError, ValueError):
                continue
    except Exception:
        pass
    _temp_cache[1] = best
    return best if best >= 0 else None   # how long the chosen side is preferred when passing obstacles
from gigi.guide.events import ControlQueue, EventReporter
from gigi.guide.feedback import FeedbackController
from gigi.guide.persona import (PERSONA_QUESTION, STARTUP_GREETING, load_persona, parse_persona,  # noqa: F401
                                parse_switch_request, persona, save_persona)
from gigi.guide.navigator import (STOP_WARNING, GuidanceUpdate, HazardAssessor, HazardEvent, Navigator,
                                  resolve_target, summarize_route)

logger = logging.getLogger("gigi.guide.session")

OFFLINE_MESSAGE = ("I am in offline mode. Connect me to the internet to guide you "
                   "to your destination using maps. For now, I use my local planner.")
ONLINE_MESSAGE = "I am online, but maps are not set up yet. For now, I use my local planner."
SUCCESS_MESSAGE = "Lesgooooo!! We reached the {target}!"


def internet_available(timeout: float = 1.5) -> bool:
    """Quick check for an internet connection (``GUIDER_ONLINE=0/1`` overrides it)."""
    forced = os.environ.get("GUIDER_ONLINE", "").strip().lower()
    if forced in ("0", "no", "off", "false"):
        return False
    if forced in ("1", "yes", "on", "true"):
        return True
    import socket

    for host in ("1.1.1.1", "8.8.8.8"):
        try:
            with socket.create_connection((host, 53), timeout=timeout):
                return True
        except OSError:
            continue
    return False


def planner_message(online: bool) -> str:
    return ONLINE_MESSAGE if online else OFFLINE_MESSAGE


STATES = ("conversation", "guiding", "decision", "arrived", "paused", "help", "stopped")

# A hazard older than this when the main thread gets to it is not spoken:
# the scene has changed and a fresher detection will follow if it is real.
HAZARD_MAX_AGE = 4.0


# --------------------------------------------------------------------------
# Robot I/O adapters
# --------------------------------------------------------------------------

class GuideIO:
    """Interface the session needs from the robot (or a simulator)."""

    movement: Any = None
    hearing_available: bool = True

    def say(self, text: str) -> None:
        raise NotImplementedError

    def listen(self, timeout: float) -> str:
        return ""

    def get_frame(self) -> np.ndarray | None:
        return None

    def look_at(self, x: float, y: float = 0.0) -> None:
        """Point the face's eyes (no-op without a face)."""

    def pump(self, seconds: float) -> None:
        """Wait while keeping the face display alive."""
        time.sleep(seconds)

    def set_persona(self, key: str) -> None:
        """Guider-We M / F: switch face eye style and voice (no-op without a robot)."""

    def show_text(self, text: str | None) -> None:
        """Show a short text card on the face screen (``None`` clears it)."""

    def play_sound(self, name: str) -> None:
        """Play a short sound effect, e.g. ``"success"`` (no-op without a speaker)."""
        self.sounds = getattr(self, "sounds", [])
        self.sounds.append(name)

    def close(self) -> None:
        pass


def microphone_available() -> bool:
    """True if the audio system reports at least one input (microphone) device."""
    try:
        import pyaudio  # type: ignore

        pa = pyaudio.PyAudio()
        try:
            return any(
                int(pa.get_device_info_by_index(i).get("maxInputChannels", 0)) > 0
                for i in range(pa.get_device_count())
            )
        finally:
            pa.terminate()
    except Exception as exc:
        logger.warning("Could not check for a microphone: %s", exc)
        return False


def use_headset_mic(robot_module: Any) -> bool:
    """Use a connected Bluetooth headset's microphone (AirPods in "talk" mode).

    The original Hearing records through ``gigi.hardware.headset`` whenever a
    headset in call mode is connected (see ``Hearing._open_input_stream``), so
    here hearing only has to stay switched on even without a USB microphone.
    Returns True if the headset mic will be used.
    """
    try:
        from gigi.hardware import headset

        if headset.mic_state() is None:
            return False
        if not getattr(robot_module, "HAS_HEARING", True):
            robot_module.HAS_HEARING = True
        logger.info("Using the Bluetooth headset microphone.")
        return True
    except Exception as exc:
        logger.warning("Headset microphone not available: %s", exc)
        return False


def quiet_motors(robot: Any) -> None:
    """Keep every motor still in guide mode except the right-hand pat/tap.

    The original robot code moves motors on its own while listening: it turns
    the torso and neck toward the last face the camera saw, and toward a
    recognised speaker. Guide mode does not want that (and it drains the
    battery), so both are switched off and the servos' holding current is
    released after the start-up homing.
    """
    try:
        robot.disable_face_tracking = True
    except Exception:
        pass
    try:
        robot.lookat_person = lambda *args, **kwargs: False   # no turning toward a speaker
    except Exception:
        pass
    movement = getattr(robot, "movement", None)
    if movement is not None and hasattr(movement, "release"):
        try:
            movement.release()
        except Exception as exc:
            logger.warning("Could not release the servos: %s", exc)


def describe_stt(robot: Any) -> str:
    """Which of the ORIGINAL gigi speech recognisers is listening.

    Guide mode uses ``gigi.perception.hearing`` exactly as in the main gigi
    repo (``HEARING_OPTION = "whisper"``): SenseVoice on the RK3588 NPU when
    ``Resources/sense-voice-encoder.rknn`` and ``rknnlite`` are present,
    otherwise faster-whisper ("base") on the CPU.
    """
    hearing = getattr(robot, "hearing", None)
    if hearing is None:
        return "off"
    if getattr(hearing, "use_rknn", False):
        return "SenseVoice (NPU)"
    try:
        import gigi.perception.hearing as hearing_module

        option = getattr(hearing_module, "HEARING_OPTION", "")
    except Exception:
        option = ""
    return {"whisper": "faster-whisper (CPU)", "vosk": "Vosk", "sr": "SpeechRecognition"}.get(option, option or "on")


def build_robot() -> Any:
    """Create the GigiRobot with the main repo's speech recognition.

    Only the microphone choice is adjusted: a connected Bluetooth headset's
    microphone is preferred, and if no microphone works (or the original
    recogniser cannot start, e.g. faster-whisper cannot download its model
    offline) the robot starts without hearing instead of crashing - the
    person's words can then be typed in the app.
    """
    import gigi.core.robot as robot_module

    headset_mic = use_headset_mic(robot_module)
    try:
        from gigi.hardware.headset import airpods_only
    except Exception:
        airpods_only = lambda: False  # noqa: E731
    if airpods_only() and not headset_mic:
        # Only the AirPods listen; hearing switches on when they are connected.
        logger.warning("AirPods (Talk & hear) not set up - starting without hearing; the robot mic stays off.")
        robot_module.HAS_HEARING = False
    elif getattr(robot_module, "HAS_HEARING", False) and not headset_mic and not microphone_available():
        logger.warning("No microphone found - starting guide mode without hearing.")
        robot_module.HAS_HEARING = False
    # wakeup=False: Movement() already homes the servos once; a second
    # "wakeup" homing is not needed (and costs battery).
    try:
        robot = robot_module.GigiRobot(wakeup=False, activity="Guide Mode")
    except Exception as exc:
        if not getattr(robot_module, "HAS_HEARING", False):
            raise
        logger.warning("Robot start failed (%s) - retrying without speech recognition.", exc)
        robot_module.HAS_HEARING = False
        robot = robot_module.GigiRobot(wakeup=False, activity="Guide Mode")
    quiet_motors(robot)
    try:
        robot.guide_stt = describe_stt(robot)
        logger.info("Speech recognition (main gigi repo): %s", robot.guide_stt)
    except Exception:
        pass
    return robot


class GigiRobotIO(GuideIO):
    """Real robot: GigiRobot face + speech + hearing + vision + movement."""

    def __init__(self, robot: Any = None, eyes: bool = True) -> None:
        if robot is None:
            robot = build_robot()
        else:
            quiet_motors(robot)
        self.robot = robot
        self.eyes: Any = None
        self._own_eyes = False
        face = getattr(robot, "face", None)
        if eyes and face is not None:
            # The face normally has binocular eyes already; reuse them.
            self.eyes = getattr(face, "binocular_eyes", None)
            if self.eyes is None:
                try:
                    from gigi.expression.binocular_eyes import BinocularEyes

                    self.eyes = BinocularEyes().attach(face)
                    self._own_eyes = True
                except Exception as exc:
                    logger.warning("Binocular eyes not available: %s", exc)
        if self.eyes is not None and hasattr(self.eyes, "fps"):
            self.eyes.fps = min(float(self.eyes.fps), 10.0)   # low compute: 10 face frames a second
        self.hearing_available = bool(getattr(robot, "hearing", None))
        self.continuous = True
        self.end_of_speech = 1.0
        self.continuous_now = True     # False for quick yes/no answers
        self.movement = getattr(robot, "movement", None)
        self._own_vision = False
        vision = getattr(robot, "vision", None)
        # Low compute: the robot's own camera pipeline only hands frames over
        # (guide mode has its own detector) and voice-ID of speakers is off.
        robot.disable_speaker_recognition = True
        if vision is not None:
            vision.passthrough = True
        if vision is not None and hasattr(vision, "set_processing_flags"):
            # Guide mode only needs camera frames. Face recognition / emotion
            # analysis are heavy (they start as soon as a face is close to the
            # camera) and are not used here, so switch them off.
            try:
                vision.set_processing_flags(
                    {"face_detection": 0, "face_recognition": 0, "emotion": 0, "gesture": 0}
                )
            except Exception as exc:
                logger.warning("Could not reduce vision workload: %s", exc)
        if vision is not None and getattr(vision, "latest_frame", None) is None:
            try:
                vision.run_vision()
                self._own_vision = True
                time.sleep(1.0)
            except Exception as exc:
                logger.error("Could not start vision: %s", exc)

    def say(self, text: str) -> None:
        try:
            self.robot.run_character(viseme_data={"text": text, "file": None})
        except Exception as exc:
            logger.error("Speech failed (%s): %s", exc, text)

    def play_sound(self, name: str) -> None:
        super().play_sound(name)
        if name == "success":
            from gigi.guide.sounds import play_success

            play_success(wait=True)

    def _enable_headset_hearing(self) -> Any:
        """Hearing was off at start (no microphone); turn it on once AirPods can listen."""
        now = time.time()
        if now - getattr(self, "_last_hearing_try", 0.0) < 20.0:
            return None
        self._last_hearing_try = now
        try:
            from gigi.hardware import headset

            if headset.mic_state() is None:
                return None
            from gigi.perception.hearing import Hearing

            hearing = Hearing()
            hearing.face = getattr(self.robot, "face", None)
            self.robot.hearing = hearing
            self.hearing_available = True
            logger.info("AirPods connected: hearing switched on.")
            return hearing
        except Exception as exc:
            logger.warning("Could not switch hearing on for the AirPods: %s", exc)
            return None

    def interrupt_listen(self) -> None:
        """Stop the current listening window now (a warning or an app request is waiting)."""
        self._interrupt = True
        ev = getattr(self, "_listen_stop", None)
        if ev is not None:
            ev.set()

    def _capture_stop_event(self, hearing: Any) -> None:
        """Remember the stop event of each listening window, so it can be cut short."""
        if getattr(hearing, "_guide_capture", False):
            return
        original = hearing.hearing_thread

        def hearing_thread(stop_event: Any = None) -> Any:
            if stop_event is None:
                stop_event = threading.Event()
            self._listen_stop = stop_event
            if getattr(self, "_interrupt", False):
                stop_event.set()
            return original(stop_event=stop_event)

        hearing.hearing_thread = hearing_thread
        hearing._guide_capture = True

    def listen(self, timeout: float) -> str:
        hearing = getattr(self.robot, "hearing", None) or self._enable_headset_hearing()
        if not hearing:
            time.sleep(min(timeout, 1.0))
            return ""
        try:
            self._capture_stop_event(hearing)
        except Exception as exc:
            logger.warning("Listening cannot be interrupted: %s", exc)
        if getattr(self, "_interrupt", False):
            self._interrupt = False
            return ""                             # something is waiting: let the main loop handle it
        self._interrupt = False
        previous_silence = getattr(hearing, "silence_duration", None)
        try:
            hearing.texts = []
            # Recognise the whole sentence in one pass (short commands such as
            # "door" were split across 2-second slices and misheard).
            hearing.utterance_mode = True
            if previous_silence is not None:
                # The window (``timeout``, 10 s) is how long it waits for the person to
                # START talking. Once they have spoken, a short quiet means they finished,
                # so the answer is handled at once (it used to wait the whole 18 s).
                hearing.silence_duration = float(self.end_of_speech)
            self.robot.listen_backchannel(timeout=timeout, show_camera_feed=False)
            return " ".join(t for t in hearing.texts if isinstance(t, str)).strip()
        except Exception as exc:
            logger.error("Listening failed: %s", exc)
            return ""
        finally:
            self._listen_stop = None
            self._interrupt = False
            if previous_silence is not None:
                hearing.silence_duration = previous_silence

    def show_text(self, text: str | None) -> None:
        face = getattr(self.robot, "face", None)
        if face is not None:
            face.overlay_text = text

    def set_persona(self, key: str) -> None:
        from gigi.guide.persona import persona

        p = persona(key)
        speech = getattr(self.robot, "speech", None)
        if speech is not None and hasattr(speech, "set_gender"):
            try:
                speech.set_gender(p["gender"])
            except Exception as exc:
                logger.warning("Could not switch the voice: %s", exc)
        face = getattr(self.robot, "face", None)
        eyes = self.eyes if self.eyes is not None else getattr(face, "binocular_eyes", None)
        if eyes is not None and hasattr(eyes, "set_style"):
            eyes.set_style(p["eye_style"])

    def get_frame(self) -> np.ndarray | None:
        vision = getattr(self.robot, "vision", None)
        return vision.get_latest_frame() if vision is not None else None

    def look_at(self, x: float, y: float = 0.0) -> None:
        if self.eyes is not None:
            self.eyes.look(x, y)

    def pump(self, seconds: float) -> None:
        # OpenCV faces only repaint on the main thread: keep repainting while
        # guide mode waits, so the eyes (and the face) stay alive.
        wait = getattr(self.robot, "_cv_wait", None)
        if callable(wait):
            try:
                wait(seconds)
                return
            except Exception:
                pass
        time.sleep(seconds)

    def close(self) -> None:
        if self.eyes is not None and self._own_eyes:
            try:
                self.eyes.detach()
            except Exception:
                pass
        vision = getattr(self.robot, "vision", None)
        if self._own_vision and vision is not None:
            try:
                vision.stop_vision()
            except Exception:
                pass
        if self.movement is not None and hasattr(self.movement, "release"):
            try:
                self.movement.release()
            except Exception:
                pass
        face = getattr(self.robot, "face", None)
        if face is not None and hasattr(face, "stop_face"):
            try:
                face.stop_face()
            except Exception:
                pass


class SimIO(GuideIO):
    """Laptop simulator: webcam/video frames, printed speech, typed/scripted input."""

    def __init__(self, camera: int | None = None, video: str | None = None,
                 text_input: bool = False, script: Sequence[str] = (), loop_video: bool = True,
                 out: Callable[[str], None] = print) -> None:
        self.text_input = text_input
        self.script: list[str] = list(script)
        self.spoken: list[str] = []
        self.out = out
        self.loop_video = loop_video
        self.cap = None
        self._lock = threading.Lock()
        if camera is not None or video:
            import cv2

            self.cap = cv2.VideoCapture(video if video else camera)

    def show_text(self, text: str | None) -> None:
        self.screen = getattr(self, "screen", [])
        self.screen.append(text)
        if text:
            self.out(f"SCREEN 🖥: {text}")

    def say(self, text: str) -> None:
        self.spoken.append(text)
        self.out(f"GUIDER-WE 🤖: {text}")

    def play_sound(self, name: str) -> None:
        super().play_sound(name)
        self.out(f"SOUND 🔊: {name}")

    def listen(self, timeout: float) -> str:
        if self.script:
            line = self.script.pop(0)
            self.out(f"PERSON 🧑: {line}")
            return line
        if self.text_input:
            self.out(f"(type a reply within {timeout:.0f}s) > ")
            try:
                ready, _, _ = select.select([sys.stdin], [], [], timeout)
            except (ValueError, OSError):
                ready = []
            if ready:
                return sys.stdin.readline().strip()
            return ""
        time.sleep(min(timeout, 0.2))
        return ""

    def get_frame(self) -> np.ndarray | None:
        if self.cap is None:
            return np.zeros((480, 640, 3), dtype=np.uint8)
        with self._lock:
            ok, frame = self.cap.read()
            if not ok and self.loop_video:
                import cv2

                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
        return frame if ok else None

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()


# --------------------------------------------------------------------------
# Session
# --------------------------------------------------------------------------

class GuideSession:
    def __init__(self, io: GuideIO, cfg: GuideConfig | None = None, detector: Any = None,
                 reporter: EventReporter | None = None, control: ControlQueue | None = None) -> None:
        self.io = io
        self.cfg = cfg or load_guide_config()
        self.detector = detector if detector is not None else GuideDetector.from_config(self.cfg)
        self.reporter = reporter or EventReporter()
        _emit = self.reporter.emit

        def _emit_and_log(kind: str, **fields: Any) -> Any:
            PowerLog.note(kind, fields)            # what the robot was doing, kept on disk
            return _emit(kind, **fields)

        self.reporter.emit = _emit_and_log  # type: ignore[method-assign]
        self.control = control
        self.dialogue = GuideDialogue(self.cfg.use_llm)
        self.mirror = str(self.cfg.camera_facing).lower() == "user"
        self.hazards = HazardAssessor(self.cfg.hazard_cooldown, mirror=self.mirror,
                                      hfov_deg=self.cfg.camera_hfov_deg, step_length=self.cfg.step_length_m)
        self.feedback = FeedbackController(io.movement, self.cfg,
                                           on_event=lambda kind, detail: self.reporter.emit(kind, detail=detail))
        self.state = "conversation"
        self.navigator: Navigator | None = None
        self.target_name = ""
        self.last_guidance: GuidanceUpdate | None = None
        self.last_hazard: HazardEvent | None = None
        self.pending_decision: HazardEvent | None = None
        self.last_heard = ""
        self.last_said = ""
        self.pending_text: list[str] = []
        self._urgent: "queue.Queue[str]" = queue.Queue()
        self._reask = False
        self._last_speak = 0.0
        self._empty_listens = 0
        self._stop = threading.Event()
        self._dets_lock = threading.Lock()
        self._detections: list[Detection] = []
        self._det_seq = 0
        self._nav_seq = -1
        self._fps = 0.0
        self._hazard_q: "queue.Queue[HazardEvent]" = queue.Queue()
        # Live camera view for the app (off unless the app asks for it).
        self.camera_enabled = False
        self.camera_interval = 1.0
        self._last_frame_sent = 0.0
        # Route of the current trip, summarised on arrival.
        self.route: list[dict[str, Any]] = []
        self._route_start = 0.0
        self.last_route: dict[str, Any] | None = None
        self._last_thumb: np.ndarray | None = None
        self._last_infer = 0.0
        self.skipped_frames = 0
        self._perception: threading.Thread | None = None
        # App commands are read by their own thread, so a tap or pat from the
        # website happens at once even while the robot is listening/speaking.
        self._control_thread: threading.Thread | None = None
        self._deferred: "queue.Queue[dict[str, Any]]" = queue.Queue()
        self._control_lock = threading.Lock()
        self._say_lock = threading.RLock()
        # Set while the robot talks: the camera detector pauses so the CPU/NPU
        # and the speaker amplifier never draw their peak current together.
        self._speaking = threading.Event()
        self._last_listen_end = 0.0
        self.persona = "f"
        self._persona_chosen = False

    # -- helpers ----------------------------------------------------------------
    def set_state(self, state: str) -> None:
        if state != self.state:
            logger.info("[Guide] %s -> %s", self.state, state)
            self.state = state
            self.reporter.emit("state", state=state, target=self.target_name)
            self.publish(force=True)

    def say(self, text: str) -> None:
        with self._say_lock:                       # one sentence at a time, from any thread
            self.last_said = text
            self._last_speak = time.time()
            self.reporter.emit("said", text=text)
            self._speaking.set()
            try:
                self.io.say(text)
            finally:
                self._speaking.clear()

    def say_now(self, text: str, background: bool = True) -> None:
        """Speak at once, even while the main loop is listening (warnings).

        On the robot the face and audio must be driven by ONE thread: speaking
        from a second thread while the main thread listened could freeze guide
        mode (it then never asked "Where should I take you?" again and ignored
        the app). So the message is queued, listening is cut short, and the
        main thread says it straight away.
        """
        if not background:
            self.say(text)
            return
        if hasattr(self.io, "interrupt_listen"):
            self._urgent.put(text)
            self.io.interrupt_listen()
            return
        threading.Thread(target=self.say, args=(text,), name="guide-urgent-say", daemon=True).start()

    def flush_urgent(self) -> bool:
        """Main thread: say queued warnings. True if anything was said."""
        said = False
        while True:
            try:
                text = self._urgent.get_nowait()
            except queue.Empty:
                break
            self.say(text)
            said = True
        if said and self.state == "conversation" and not self.target_name:
            self._reask = True                     # then ask "Where should I take you?" again
        return said

    def announce_hazard(self, hz: HazardEvent, background: bool = True) -> None:
        """Tap (if the rule says so) and say the warning right away.

        Warnings used to wait for the main loop, which is often busy listening;
        after a few seconds they were dropped as stale, so only the arm moved.
        """
        if hz.severity not in ("alert", "emergency"):
            return
        if hz.severity != "emergency" and self.state != "guiding":
            return                                # no destination yet: obstacles only matter while guiding
        if hz.decision and hz.severity != "emergency":
            return                                # the decision phase (main loop) taps, says it and asks
        # No arm tap during alerts (the servo made the robot shut down):
        # the message itself starts with "Stop! Stop! Stop!".
        if hz.severity == "emergency" or self.state in ("guiding", "conversation", "arrived"):
            hz.spoken = True
            self.say_now(hz.message, background)

    def _target_side(self) -> str:
        """Side the destination is on ("left"/"right"/""), to pass obstacles that way."""
        choice = getattr(self, "turn_choice", None)
        if choice and time.time() < choice[1]:
            return choice[0]                       # the person chose "turn left/right" at a decision
        g = self.last_guidance
        if g is None or g.phase != "guiding" or g.direction in ("", "straight"):
            return ""
        return g.direction.split()[-1]

    def detections(self) -> tuple[list[Detection], int]:
        with self._dets_lock:
            return list(self._detections), self._det_seq

    def snapshot(self) -> dict[str, Any]:
        dets, _ = self.detections()
        return {
            "running": not self._stop.is_set(),
            "state": self.state,
            "target": self.target_name,
            "persona": self.persona,
            "guidance": self.last_guidance.to_dict() if self.last_guidance else None,
            "hazard": self.last_hazard.to_dict() if self.last_hazard else None,
            "decision": self.pending_decision.decision if self.pending_decision else None,
            "detections": [d.to_dict() for d in sorted(dets, key=lambda d: -d.area_ratio)[:10]],
            "detector": self.detector.info() if hasattr(self.detector, "info") else {},
            "feedback": self.feedback.info(),
            "fps": round(self._fps, 1),
            "last_heard": self.last_heard,
            "last_said": self.last_said,
            "places": sorted(self.cfg.places),
            "stt": getattr(getattr(self.io, "robot", None), "guide_stt", None),
            "skipped_frames": self.skipped_frames,
            "camera": self.camera_enabled,
            "route": self.last_route,
            "hearing": bool(getattr(self.io, "hearing_available", True)),
        }

    def publish(self, force: bool = False) -> None:
        self.reporter.write_status(self.snapshot(), force=force, push=force)

    # -- perception thread -----------------------------------------------------
    def _period(self) -> float:
        """Seconds between detections: fast while guiding, slow otherwise (power)."""
        fps = self.cfg.fps if self.state == "guiding" else getattr(self.cfg, "idle_fps", self.cfg.fps)
        temp = cpu_temperature()
        if temp is not None:
            if temp >= getattr(self.cfg, "very_hot_celsius", 80.0):
                fps = min(fps, 1 / 3)
            elif temp >= getattr(self.cfg, "hot_celsius", 70.0):
                fps = fps / 2
        return 1.0 / max(0.2, float(fps))

    def _frame_unchanged(self, frame: np.ndarray, now: float) -> bool:
        """True if the camera view barely changed since the last detection.

        Compares a tiny grey thumbnail (cheap) so an unchanged view does not
        cost a full model run. Still re-checks every ``static_max_age``.
        """
        if not getattr(self.cfg, "skip_static_frames", False) or frame is None:
            return False
        try:
            small = frame[:: max(1, frame.shape[0] // 48), :: max(1, frame.shape[1] // 64)]
            thumb = small.mean(axis=2) if small.ndim == 3 else small.astype(np.float32)
        except Exception:
            return False
        prev = self._last_thumb
        if prev is None or prev.shape != thumb.shape or now - self._last_infer >= self.cfg.static_max_age:
            return False
        return float(np.abs(thumb - prev).mean()) < float(self.cfg.static_threshold)

    def _remember_frame(self, frame: np.ndarray, now: float) -> None:
        try:
            small = frame[:: max(1, frame.shape[0] // 48), :: max(1, frame.shape[1] // 64)]
            self._last_thumb = small.mean(axis=2) if small.ndim == 3 else small.astype(np.float32)
        except Exception:
            self._last_thumb = None
        self._last_infer = now

    def _maybe_send_frame(self, frame: np.ndarray | None, now: float) -> bool:
        """Send a small JPEG (with detection boxes) to the app, if it asked."""
        if not self.camera_enabled or frame is None or now - self._last_frame_sent < self.camera_interval:
            return False
        try:
            import base64

            import cv2

            dets, _ = self.detections()
            img = draw_detections(frame, dets)
            h, w = img.shape[:2]
            scale = 320.0 / max(1, w)
            if scale < 1.0:
                img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 55])
            if not ok:
                return False
            self._last_frame_sent = now
            self.reporter.emit("frame", jpeg=base64.b64encode(buf.tobytes()).decode("ascii"),
                               w=int(img.shape[1]), h=int(img.shape[0]))
            return True
        except Exception as exc:
            logger.debug("Camera frame not sent: %s", exc)
            return False

    def _update_gaze(self, dets: Sequence[Detection]) -> None:
        """Make the face's eyes look at what matters most in the camera view."""
        if not getattr(self.cfg, "eyes_enabled", True) or not dets:
            return
        from gigi.guide.navigator import HAZARD_RULES, gaze_from_offset

        pick: Detection | None = None
        if self.navigator is not None:
            hits = [d for d in dets if self.navigator.target.matches(d)]
            pick = max(hits, key=lambda d: d.area_ratio) if hits else None
        if pick is None:
            hazard_labels = {lbl for rule in HAZARD_RULES for lbl in rule.labels if lbl != "person"}
            hz = [d for d in dets if d.label in hazard_labels]
            people = [d for d in dets if d.label == "person"]
            pool = hz or people or list(dets)
            pick = max(pool, key=lambda d: d.area_ratio)
        x, y = gaze_from_offset(pick.center_offset, pick.vertical_offset,
                                self.cfg.camera_facing, getattr(self.cfg, "eyes_flip", False))
        self.io.look_at(x, y)

    def _perception_loop(self) -> None:
        last = time.time()
        while not self._stop.is_set():
            start = time.time()
            if self._speaking.is_set() and getattr(self.cfg, "pause_vision_while_speaking", True):
                self._stop.wait(0.1)              # low power: no detection while the speaker plays
                continue
            frame = self.io.get_frame()
            self._maybe_send_frame(frame, start)
            if frame is not None and self._frame_unchanged(frame, start):
                self.skipped_frames += 1
                self._stop.wait(self._period())
                continue
            self._focus_detector()
            dets = self.detector.detect(frame) if frame is not None else []
            self._annotate_doors(frame, dets)
            if frame is not None:
                self._remember_frame(frame, start)
            self._update_gaze(dets)
            with self._dets_lock:
                self._detections = dets
                self._det_seq += 1
            now = time.time()
            self._fps = 0.8 * self._fps + 0.2 * (1.0 / max(1e-3, now - last))
            last = now
            if self.cfg.hazards_enabled and self.state not in ("stopped",):
                ignore = self.navigator.target.labels if self.navigator else set()
                hz = self.hazards.assess(dets, now, ignore_labels=ignore, prefer_side=self._target_side())
                if hz is not None:
                    self.announce_hazard(hz)          # tap + "Stop! Stop! Stop! ..." at once
                    self._hazard_q.put(hz)
            self._stop.wait(max(0.0, self._period() - (time.time() - start)))

    def _focus_detector(self) -> None:
        """Destination labels at a lower score; zoomed-out look when it was lost up close."""
        set_focus = getattr(self.detector, "set_focus", None)
        if not callable(set_focus):
            return
        nav = self.navigator
        try:
            if nav is None or self.state != "guiding":
                set_focus((), False)
            else:
                set_focus(nav.target.labels, nav.wants_zoom_out())
        except Exception as exc:
            logger.debug("Detector focus failed: %s", exc)

    @staticmethod
    def _annotate_doors(frame: Any, dets: Sequence[Detection]) -> None:
        """Add the kind of door (glass / wooden / double / open...) to each door detection."""
        if frame is None:
            return
        for d in dets:
            if d.label == "door" and isinstance(d.extra, dict) and "door" not in d.extra:
                try:
                    from gigi.guide.doors import classify_door

                    d.extra["door"] = classify_door(frame, d.box)
                except Exception as exc:
                    logger.debug("Door type failed: %s", exc)

    def step_perception_once(self) -> None:
        """Synchronous single perception step (used by tests)."""
        frame = self.io.get_frame()
        self._focus_detector()
        dets = self.detector.detect(frame)
        self._annotate_doors(frame, dets)
        with self._dets_lock:
            self._detections = dets
            self._det_seq += 1
        if self.cfg.hazards_enabled:
            ignore = self.navigator.target.labels if self.navigator else set()
            hz = self.hazards.assess(dets, ignore_labels=ignore, prefer_side=self._target_side())
            if hz is not None:
                self.announce_hazard(hz, background=False)
                self._hazard_q.put(hz)

    # -- target handling ------------------------------------------------------------
    def start_target(self, name: str) -> bool:
        all_labels = getattr(self.detector, "all_labels", None)
        labels = all_labels() if callable(all_labels) else getattr(self.detector, "labels", None)
        spec = resolve_target(name, self.cfg.places, labels)
        if spec is None:
            self.say(self.dialogue.unknown_target(name))
            return False
        if spec.marker is None and hasattr(self.detector, "prepare_for"):
            # Original model first; the new model is loaded only if the
            # original one cannot see this destination (e.g. a door).
            before = getattr(self.detector, "model_path", None)
            if not self.detector.prepare_for(set(spec.labels)):
                self.say(f"Sorry, I can't recognise a {spec.name} with my camera yet. "
                         "You can stick a printed place marker there and ask for the marker.")
                return False
            if getattr(self.detector, "model_path", None) != before:
                self.reporter.emit("vision_model", **self.detector.info())
        self.navigator = Navigator.from_config(spec, self.cfg)
        self.target_name = spec.name
        self.route = []
        self._route_start = time.time()
        self.last_guidance = None
        self.reporter.emit("target", target=spec.to_dict())
        self.say(self.dialogue.start_guiding(spec.name))
        self.set_state("guiding")
        return True

    def _back_to_original_model(self) -> None:
        if hasattr(self.detector, "use_primary"):
            before = getattr(self.detector, "model_path", None)
            self.detector.use_primary()
            if getattr(self.detector, "model_path", None) != before:
                self.reporter.emit("vision_model", **self.detector.info())

    # -- control commands from the app ----------------------------------------------
    def handle_control(self, cmd: dict[str, Any]) -> None:
        action = str(cmd.get("action", "")).lower()
        self.reporter.emit("control", action=action)
        if action in ("set_target", "navigate", "target"):
            self.start_target(str(cmd.get("target", "")))
        elif action == "text":  # typed utterance from the app = the person speaking
            text = str(cmd.get("text", "")).strip()
            if text:
                self.pending_text.append(text)
        elif action == "say":
            self.say(str(cmd.get("text", ""))[:400])
        elif action == "pause":
            self.say("Pausing. Say continue when you are ready.")
            self.set_state("paused")
        elif action == "resume":
            if self.navigator is not None:
                self.say(f"Continuing to the {self.target_name}.")
                self.set_state("guiding")
            else:
                self.set_state("conversation")
        elif action == "describe":
            dets, _ = self.detections()
            self.say(describe_scene(dets, self.mirror))
        elif action == "pat":
            self.feedback.pat()
        elif action == "tap":
            self.feedback.tap()
        elif action == "warn":  # operator emergency: "Stop! Stop! Stop!" (voice only, no arm)
            self.say(STOP_WARNING)
        elif action == "decision":
            answer = str(cmd.get("answer", "")).lower()
            if answer in ("yes", "no"):
                self.pending_text.append(answer)
            elif answer in ("left", "right"):          # app: "turn left" / "turn right"
                self.pending_text.append(f"turn {answer}")
        elif action == "camera":  # live camera view in the app
            self.camera_enabled = bool(cmd.get("enabled", True))
            try:
                self.camera_interval = min(5.0, max(0.5, float(cmd.get("interval", 1.0))))
            except (TypeError, ValueError):
                self.camera_interval = 1.0
            self._last_frame_sent = 0.0
        elif action == "persona":                 # Guider-We M / F chosen in the app
            key = str(cmd.get("persona", "")).lower()[:1]
            if key in ("m", "f"):
                self._persona_chosen = True
                self.set_persona(key)
        elif action == "help":
            self.enter_help()
        elif action == "reload_config":
            self.cfg = load_guide_config()
            self.hazards.cooldown = self.cfg.hazard_cooldown
            self.say("Settings updated.")
        elif action in ("stop", "quit", "end"):
            self.say("Ending guide mode. Goodbye!")
            self.stop()

    # Commands that must not wait for the robot to finish listening or talking.
    IMMEDIATE_ACTIONS = ("pat", "tap", "warn", "camera", "stop", "quit", "end")

    def handle_immediate(self, cmd: dict[str, Any]) -> bool:
        """Run a time-critical app command right away (any thread).

        Returns False when the command should wait for the main loop.
        """
        action = str(cmd.get("action", "")).lower()
        if action not in self.IMMEDIATE_ACTIONS:
            return False
        self.reporter.emit("control", action=action)
        if action == "pat":
            self.feedback.pat()
        elif action == "tap":
            self.feedback.tap()
        elif action == "warn":
            self.say_now(STOP_WARNING)                  # voice only: no arm tap during alerts
        elif action == "camera":
            self.handle_control(cmd)
        else:                                           # stop / quit / end
            self._deferred.put(cmd)
        return True

    def _read_controls(self) -> None:
        """Read new app commands: urgent ones run now, the rest wait for the main loop."""
        if self.control is None:
            return
        with self._control_lock:
            cmds = self.control.poll()
        for cmd in cmds:
            try:
                if not self.handle_immediate(cmd):
                    self._deferred.put(cmd)
                    if hasattr(self.io, "interrupt_listen"):
                        self.io.interrupt_listen()     # handle the app's request now, not after 18 s
            except Exception as exc:
                logger.error("Control command %s failed: %s", cmd, exc)

    def _control_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._read_controls()
            except Exception as exc:
                logger.error("Control reader failed: %s", exc)
            self._stop.wait(0.1)

    def start_control_thread(self) -> None:
        if self.control is None or self._control_thread is not None:
            return
        self._control_thread = threading.Thread(target=self._control_loop, name="guide-control", daemon=True)
        self._control_thread.start()

    def poll_control(self) -> None:
        self._read_controls()
        while True:
            try:
                cmd = self._deferred.get_nowait()
            except queue.Empty:
                return
            try:
                self.handle_control(cmd)
            except Exception as exc:
                logger.error("Control command %s failed: %s", cmd, exc)

    # -- listening --------------------------------------------------------------------
    LISTENING_MESSAGE = "Listening mode is on. You can talk now."

    def hear(self, timeout: float, announce: bool = False) -> str:
        if self.pending_text:
            text = self.pending_text.pop(0)
        else:
            if (announce and self.cfg.announce_listening and getattr(self.io, "hearing_available", True)
                    and self._last_speak >= self._last_listen_end):
                # A new turn: tell the person they can talk now (not repeated while it keeps listening).
                self.say(self.LISTENING_MESSAGE)
            self.reporter.emit("listening", timeout=timeout)
            if hasattr(self.io, "continuous_now"):
                self.io.continuous_now = announce   # conversation: whole window; yes/no: stop on silence
            text = self.io.listen(timeout)
            self._last_listen_end = time.time()
            self.flush_urgent()                       # a warning cut the listening short
        text = (text or "").strip()
        if text:
            self.last_heard = text
            hearing = getattr(getattr(self.io, "robot", None), "hearing", None)
            secs = getattr(hearing, "last_recognition_seconds", None)
            self.reporter.emit("heard", text=text, **({"seconds": secs} if secs is not None else {}))
        return text

    # -- phases ---------------------------------------------------------------------------
    def enter_help(self) -> None:
        self.set_state("help")
        self.reporter.emit("help", message="Person asked for help")
        self.say(self.dialogue.help_message())
        self.navigator = None
        self._back_to_original_model()
        self.target_name = ""
        self.set_state("conversation")

    def handle_intent(self, intent: Intent) -> None:
        self.reporter.emit("intent", **intent.to_dict())
        if intent.name == "navigate":
            self.start_target(intent.target)
        elif intent.name == "describe":
            dets, _ = self.detections()
            self.say(describe_scene(dets, self.mirror))
        elif intent.name == "help":
            self.enter_help()
        elif intent.name == "stop":
            self.say("Okay, I stopped. Tell me where you want to go, or say continue.")
            self.set_state("paused" if self.navigator else "conversation")
        elif intent.name == "resume":
            if self.navigator is not None:
                self.say(f"Okay, continuing to the {self.target_name}.")
                self.set_state("guiding")
            else:
                self.say(self.dialogue.ask_destination())
        elif intent.name == "repeat":
            self.say(self.last_said or self.dialogue.ask_destination())
        elif intent.name == "greet":
            self.say("Hello! " + self.dialogue.ask_destination())
        elif intent.name == "thanks":
            self.say("You're welcome! I'm happy to help.")
        elif intent.name == "quit":
            self.say("Okay, ending guide mode. Goodbye!")
            self.stop()
        elif intent.name == "chat":
            self.say(self.dialogue.chat(intent.text))

    def tick_conversation(self) -> None:
        text = self.hear(self.cfg.listen_timeout, announce=True)
        if not text:
            self._empty_listens += 1
            # Without a microphone, don't keep asking out loud: answers come from the app.
            if self._empty_listens in (2, 6) and getattr(self.io, "hearing_available", True):
                self.say(self.dialogue.ask_destination())
            return
        self._empty_listens = 0
        switch = parse_switch_request(text)
        if switch is not None:                    # "switch to Guider-We F"
            self.set_persona(switch)
            return
        self.handle_intent(parse_intent(text))

    def tick_paused(self) -> None:
        text = self.hear(self.cfg.listen_timeout)
        if text:
            self.handle_intent(parse_intent(text))

    def run_decision(self, hz: HazardEvent) -> None:
        """Decision-taking phase: ask, listen, act."""
        self.pending_decision = hz
        self.set_state("decision")
        question = hz.decision or "Do you want to continue?"
        if "yes or no" not in question.lower():
            question += " " + YES_NO_PROMPT
        self.say(question)
        deadline = time.time() + self.cfg.decision_timeout
        answer = None
        turn = None
        while time.time() < deadline and not self._stop.is_set():
            self.poll_control()
            if self.state != "decision":  # app changed the state (stop/help/new target)
                self.pending_decision = None
                return
            text = self.hear(min(self.cfg.listen_timeout, max(1.0, deadline - time.time())))
            if not text:
                continue
            turn = parse_turn(text)
            if turn:                               # "turn left" straight away = no + direction
                answer = "no"
                break
            intent = parse_intent(text)
            if intent.name in ("help", "quit", "navigate"):
                self.pending_decision = None
                self.set_state("guiding" if self.navigator else "conversation")
                self.handle_intent(intent)
                return
            answer = parse_decision(text)
            if answer:
                break
            self.say(YES_NO_PROMPT)                # heard something else: ask again
        if answer == "no" and turn is None:
            turn = self.ask_turn()
        self.reporter.emit("decision", question=hz.decision, answer=answer or "timeout", label=hz.label,
                           turn=turn or "")
        self.pending_decision = None
        # Don't ask about the same stop sign / crossing again right away.
        self.hazards.snooze(hz.label, 30.0)
        if answer == "yes":
            self.say("Okay, let's continue carefully.")
            self.set_state("guiding" if self.navigator else "conversation")
        elif turn:
            self.turn_choice = (turn, time.time() + TURN_HOLD_SECONDS)
            self.say(f"Okay. Turn {turn} now, and walk slowly. I will keep watching.")
            self.set_state("guiding" if self.navigator else "conversation")
        else:
            self.say(self.dialogue.decision_timeout() if answer is None
                     else "I didn't hear left or right, so let's wait here. Say continue when you are ready.")
            self.set_state("paused")

    def ask_turn(self) -> str | None:
        """After "no": ask "turn right, or turn left?" and listen through the AirPods."""
        for attempt in range(2):
            self.say(TURN_PROMPT if attempt == 0 else "Please say: turn left, or turn right.")
            deadline = time.time() + self.cfg.decision_timeout
            while time.time() < deadline and not self._stop.is_set():
                self.poll_control()
                if self.state != "decision":
                    return None
                text = self.hear(min(self.cfg.listen_timeout, max(1.0, deadline - time.time())))
                if not text:
                    continue
                turn = parse_turn(text)
                if turn:
                    return turn
                break                              # heard something else: ask once more
        return None

    def process_hazards(self) -> bool:
        """Speak queued hazards; returns True if a decision phase ran."""
        handled_decision = False
        while not self._hazard_q.empty():
            hz = self._hazard_q.get_nowait()
            spoken = getattr(hz, "spoken", False)
            max_age = HAZARD_MAX_AGE * (4 if hz.decision else 1)
            if not spoken and time.time() - hz.timestamp > max_age:
                continue  # stale: queued while the robot was talking or listening
            self.last_hazard = hz
            self.reporter.emit("hazard", **hz.to_dict())
            if not spoken:                        # info hazards and decision questions
                if self.state == "guiding" or hz.severity == "emergency":
                    self.say(hz.message)          # starts with "Stop! Stop! Stop!" (no arm tap)
            if hz.decision and self.state == "guiding" and not handled_decision:
                self.run_decision(hz)
                handled_decision = True
        return handled_decision

    def tick_guiding(self) -> None:
        if self.navigator is None:
            self.set_state("conversation")
            return
        if self.pending_text:  # the person typed/said something via the app
            self.handle_intent(parse_intent(self.pending_text.pop(0)))
            return
        dets, seq = self.detections()
        if seq == self._nav_seq:
            return
        self._nav_seq = seq
        update = self.navigator.update(dets)
        self.last_guidance = update
        if update.changed:
            self.reporter.emit("guidance", **update.to_dict())
            if update.phase != "arrived":
                self.route.append({"t": round(time.time() - self._route_start, 2), "phase": update.phase,
                                   "direction": update.direction, "distance": update.distance})
        if update.phase == "arrived":
            self.on_arrived()
            return
        since = time.time() - self._last_speak
        if update.phase == "searching":
            speak = since >= 2 * self.cfg.speak_interval
        elif update.changed:
            speak = True
        else:
            speak = since >= self.cfg.speak_interval
            if speak and update.short:
                self.say(update.short)        # short reminder; full directions when they change
                return
        if speak:
            self.say(update.message)

    def celebrate(self, what: str) -> None:
        """Success sound + "Lesgooooo!! We reached ..." at every destination reached."""
        try:
            self.io.play_sound("success")
        except Exception as exc:
            logger.warning("Success sound failed: %s", exc)
        self.reporter.emit("success", target=what)
        self.say(SUCCESS_MESSAGE.format(target=what))

    def on_arrived(self) -> None:
        nav = self.navigator
        if nav is not None and nav.is_door and nav.seen_count >= 2:
            # Two (or more) doors were in view: this was the first one. Go
            # through it, then on to the next door - guide mode carries on.
            self.feedback.pat()
            self.reporter.emit("waypoint", target=self.target_name, leg=nav.leg)
            self.celebrate("first door" if nav.leg == 1 else f"door number {nav.leg}")
            self.say("Walk through this door. Now I will take you to the next door.")
            nav.next_leg()
            self.last_guidance = None
            return
        self.set_state("arrived")
        self.feedback.pat()                 # gentle right-hand pat
        self.last_route = summarize_route(self.route, time.time() - self._route_start, self.target_name)
        self.reporter.emit("arrived", target=self.target_name)
        self.reporter.emit("route", **self.last_route)
        self.celebrate(self.target_name if not nav or nav.leg == 1 else f"last {self.target_name}")
        self.navigator = None
        self._back_to_original_model()
        # Wait for the person: stop guide mode, or go somewhere else.
        self._arrived_empty = 0
        self.say(ARRIVED_QUESTION)

    def tick_arrived(self) -> None:
        """After arriving: wait for the person's answer, then stop guide mode (or guide on)."""
        text = self.hear(self.cfg.listen_timeout)
        if not text:
            self._arrived_empty = getattr(self, "_arrived_empty", 0) + 1
            if self._arrived_empty % 3 == 0 and getattr(self.io, "hearing_available", True):
                self.say(ARRIVED_QUESTION)          # still waiting: ask again, never give up on its own
            return
        intent = parse_intent(text)
        if intent.name == "navigate" and intent.target:
            self.handle_intent(intent)              # "take me to the chair" = keep guiding
            return
        if intent.name == "help":
            self.handle_intent(intent)
            return
        answer = parse_decision(text)
        if answer == "yes" or intent.name in ("quit", "stop", "thanks") or "stop" in text.lower():
            self.say("Okay. Stopping guide mode. Goodbye!")
            self.reporter.emit("guide_finished", target=self.target_name)
            self.set_state("stopped")
            self._stop.set()                        # the session ends; the robot goes back to Guider-We
            return
        if answer == "no":
            self.target_name = ""
            self.say("Okay. Where should I take you next?")
            self.set_state("conversation")
            return
        self.say(ARRIVED_QUESTION)

    # -- lifecycle ----------------------------------------------------------------------
    def start(self, target: str | None = None) -> None:
        self.reporter.emit("started", detector=self.detector.info() if hasattr(self.detector, "info") else {},
                           feedback=self.feedback.info())
        self._perception = threading.Thread(target=self._perception_loop, name="guide-perception", daemon=True)
        self._perception.start()
        self.start_control_thread()
        self.publish(force=True)
        self.persona = load_persona()
        self.io.set_persona(self.persona)                  # saved face + voice until the person chooses
        self.io.show_text("Guide mode")
        robot = getattr(self.io, "robot", None)
        if robot is not None:
            self.reporter.emit("stt", detail=f"speech recognition: {describe_stt(robot)}")
        self.say("Entered guide mode.")                   # started from the website (demo)
        self.say(planner_message(internet_available()))
        self._announcer = None
        try:
            from gigi.hardware.headset import ConnectAnnouncer

            self._announcer = ConnectAnnouncer().start(self.say_now, show=self.io.show_text)
        except Exception as exc:
            logger.warning("AirPods announcer not available: %s", exc)
        if not getattr(self.io, "hearing_available", True):
            self.reporter.emit("no_microphone")
            self.say("I listen through your AirPods. Connect them in the app to talk to me, "
                     "or use the app to tell me where to go.")
        if getattr(self.cfg, "ask_persona", True):
            self.choose_persona()
        if target or self.cfg.target:
            self.start_target(target or self.cfg.target)
        else:
            self.io.show_text("Guide mode\nWhere should I take you?")
            self.say(self.dialogue.greeting())
            t = threading.Timer(10.0, self.io.show_text, args=(None,))
            t.daemon = True
            t.start()

    # -- Guider-We M / F -----------------------------------------------------------------
    def set_persona(self, key: str, announce: bool = True) -> None:
        key = save_persona(key)
        self.persona = key
        self.io.set_persona(key)
        self.reporter.emit("persona", **{"persona": key, "name": persona(key)["name"],
                                         "gender": persona(key)["gender"]})
        if announce:
            self.say(f"Okay, I am {persona(key)['spoken']}.")

    def choose_persona(self) -> None:
        """Ask "Guider-We M or Guider-We F?" and switch face and voice to the answer."""
        self.reporter.emit("persona_question", current=self.persona)
        for attempt in range(2):
            self.say(PERSONA_QUESTION if attempt == 0 else "Please say M, or F.")
            choice = parse_persona(self.hear(self.cfg.listen_timeout))
            self.poll_control()                       # the app may have answered instead
            if getattr(self, "_persona_chosen", False):
                self._persona_chosen = False
                return
            if choice is not None:
                self.set_persona(choice)
                return
            if not getattr(self.io, "hearing_available", True):
                break
        self.set_persona(self.persona, announce=False)
        self.say(f"I'll stay {persona(self.persona)['spoken']}. You can change it in the app any time.")

    def tick(self) -> None:
        self.poll_control()
        if self._stop.is_set():
            return
        self.flush_urgent()
        if self._reask and self.state == "conversation" and not self.target_name:
            self._reask = False
            self.say("Where should I take you?")
        if self.process_hazards():
            return
        if self.state == "guiding":
            self.tick_guiding()
        elif self.state == "paused":
            self.tick_paused()
        elif self.state == "arrived":
            self.tick_arrived()
        elif self.state == "conversation":
            self.tick_conversation()
        self.publish()

    def run(self, target: str | None = None, max_seconds: float | None = None) -> None:
        self.start(target)
        t0 = time.time()
        try:
            while not self._stop.is_set():
                self.tick()
                if max_seconds is not None and time.time() - t0 > max_seconds:
                    break
                self.io.pump(0.05)
        finally:
            self.shutdown()

    def stop(self) -> None:
        self._stop.set()

    def shutdown(self) -> None:
        self._stop.set()
        if self._perception is not None:
            self._perception.join(timeout=2.0)
        if self._control_thread is not None:
            self._control_thread.join(timeout=1.0)
        if getattr(self, "_announcer", None) is not None:
            self._announcer.stop()
        self.feedback.stop()
        self.state = "stopped"
        self.reporter.emit("stopped")
        self.publish(force=True)
        self.io.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gigi camera guide mode")
    parser.add_argument("--target", help="Start guiding to this place immediately (e.g. door, chair, kitchen)")
    parser.add_argument("--sim", action="store_true", help="No robot hardware: print speech, simulate the hand")
    parser.add_argument("--camera", type=int, help="Camera index for --sim")
    parser.add_argument("--video", help="Video file for --sim")
    parser.add_argument("--text", action="store_true", help="Type replies on the keyboard (--sim)")
    parser.add_argument("--say", action="append", default=[], help="Scripted utterance (repeatable, --sim)")
    parser.add_argument("--seconds", type=float, help="Stop after N seconds")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    cfg = cold_start_config() if cold_start_enabled() else load_guide_config()
    if not args.sim:
        limit_power()
        PowerLog().start()
    if args.sim:
        io: GuideIO = SimIO(camera=args.camera, video=args.video, text_input=args.text, script=args.say)
    else:
        io = GigiRobotIO(eyes=cfg.eyes_enabled)
    if hasattr(io, "continuous"):
        io.continuous = bool(cfg.listen_continuous)
        io.end_of_speech = float(cfg.end_of_speech)
    session = GuideSession(io, cfg, control=ControlQueue())
    try:
        session.run(target=args.target, max_seconds=args.seconds)
    except KeyboardInterrupt:
        session.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
