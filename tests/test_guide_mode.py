"""Tests for camera guide mode (gigi.guide) - runs without camera, mic or motors."""

import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

_TMP = tempfile.mkdtemp(prefix="gigi_guide_test_")
os.environ["GIGI_GUIDE_DIR"] = _TMP
os.environ.setdefault("GUIDER_ONLINE", "0")   # no network check in tests
os.environ.setdefault("GUIDER_CPU_MAX_MHZ", "off")   # never cap the test machine's CPU

from gigi.guide.config import GuideConfig, load_guide_config, save_guide_config  # noqa: E402
from gigi.guide.detector import COCO_NAMES, Detection, GuideDetector, decode_yolo_output, letterbox  # noqa: E402
from gigi.guide.dialogue import describe_scene, parse_decision, parse_intent  # noqa: E402
from gigi.guide.events import ControlQueue, EventReporter, append_control, parse_event_line  # noqa: E402
from gigi.guide.feedback import HandFeedback, pat_sequence  # noqa: E402
from gigi.guide.navigator import HazardAssessor, Navigator, TargetSpec, resolve_target  # noqa: E402
from gigi.guide.session import GuideIO, GuideSession  # noqa: E402

W, H = 640, 480


def det(label, cx, cy, w, h, conf=0.9, source="yolo", extra=None):
    """Detection from a normalized centre/size (0..1)."""
    box = (int((cx - w / 2) * W), int((cy - h / 2) * H), int(w * W), int(h * H))
    return Detection(label, conf, box, (W, H), source=source, extra=extra or {})


class FakeDetector:
    labels = list(COCO_NAMES) + ["door", "stairs"]

    def __init__(self, frames):
        self.frames = list(frames)
        self.i = 0

    def detect(self, frame):
        if not self.frames:
            return []
        out = self.frames[min(self.i, len(self.frames) - 1)]
        self.i += 1
        return out

    def info(self):
        return {"backend": "fake"}


class FakeIO(GuideIO):
    def __init__(self, replies=()):
        self.replies = list(replies)
        self.spoken = []
        self.movement = None

    def say(self, text):
        self.spoken.append(text)

    def listen(self, timeout):
        return self.replies.pop(0) if self.replies else ""

    def get_frame(self):
        return np.zeros((H, W, 3), dtype=np.uint8)


def hand_kinds(session):
    """Hand gestures performed so far: 'pat' / 'tap'."""
    return [kind for kind, _ in session.feedback.hand.history]


def make_session(frames, replies=(), **cfg_overrides):
    cfg = GuideConfig.from_dict({"arrival_frames": 2, "speak_interval": 0.0, "listen_timeout": 0.01,
                                 "arrival_area": 0.16, "center_tolerance": 0.15,
                                 "decision_timeout": 0.2, "ask_persona": False, "announce_listening": False,
                                 **cfg_overrides})
    sio = FakeIO(replies)
    reporter = EventReporter(stream=io.StringIO(), status_file=Path(_TMP) / "status_test.json")
    session = GuideSession(sio, cfg, detector=FakeDetector(frames), reporter=reporter,
                           control=ControlQueue(Path(_TMP) / "control_test.jsonl"))
    return session, sio


class TestDetectorDecoding(unittest.TestCase):
    def test_decode_stop_sign_from_letterboxed_output(self):
        frame = np.zeros((H, W, 3), dtype=np.uint8)
        _, scale, pad = letterbox(frame, 640)
        self.assertEqual(pad, (0, 80))
        out = np.zeros((1, 84, 3), dtype=np.float32)
        # candidate 0: stop sign centred at model (320, 320), 100x100
        out[0, :4, 0] = [320, 320, 100, 100]
        out[0, 4 + COCO_NAMES.index("stop sign"), 0] = 0.9
        # candidate 1: overlapping weaker stop sign -> suppressed
        out[0, :4, 1] = [322, 322, 100, 100]
        out[0, 4 + COCO_NAMES.index("stop sign"), 1] = 0.6
        # candidate 2: below threshold
        out[0, :4, 2] = [100, 100, 20, 20]
        out[0, 4 + COCO_NAMES.index("car"), 2] = 0.1
        dets = decode_yolo_output(out, COCO_NAMES, (W, H), scale, pad, 0.4, 0.45)
        self.assertEqual(len(dets), 1)
        d = dets[0]
        self.assertEqual(d.label, "stop sign")
        self.assertEqual(d.box, (270, 190, 100, 100))
        self.assertAlmostEqual(d.center_offset, 0.0, places=2)

    def test_detector_without_model_is_markers_only(self):
        d = GuideDetector(model_path=None, aruco_enabled=True)
        self.assertFalse(d.has_model)
        self.assertEqual(d.detect(np.zeros((H, W, 3), dtype=np.uint8)), [])

    def test_aruco_marker_detection(self):
        import cv2

        if not hasattr(cv2, "aruco"):
            self.skipTest("OpenCV without aruco")
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        marker = cv2.aruco.generateImageMarker(dictionary, 3, 200)
        frame = np.full((H, W), 255, dtype=np.uint8)
        frame[140:340, 220:420] = marker
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        found = GuideDetector(model_path=None).detect(frame)
        self.assertEqual([d.label for d in found], ["marker:3"])
        self.assertEqual(found[0].extra["id"], 3)


class TestTargetsAndNavigation(unittest.TestCase):
    def test_resolve_target(self):
        places = GuideConfig().places
        self.assertEqual(resolve_target("the door", places, COCO_NAMES + ["door"]).labels, {"door"})
        self.assertEqual(resolve_target("kitchen", places, COCO_NAMES).marker, 1)
        self.assertEqual(resolve_target("exit", places, COCO_NAMES).labels, {"exit sign", "door"})
        self.assertEqual(resolve_target("marker 7", places, COCO_NAMES).marker, 7)
        self.assertEqual(resolve_target("table", places, COCO_NAMES).labels, {"dining table", "table"})
        self.assertIsNone(resolve_target("unicorn", places, COCO_NAMES))

    def test_navigator_directions_then_arrival(self):
        nav = Navigator(TargetSpec("door", {"door"}), arrival_area=0.16, center_tolerance=0.15, arrival_frames=2,
                        smoothing=1.0)
        u = nav.update([det("door", 0.9, 0.5, 0.1, 0.2)])
        self.assertEqual((u.phase, u.direction, u.distance), ("guiding", "right", "far"))
        u = nav.update([det("door", 0.58, 0.5, 0.2, 0.4)])
        self.assertEqual(u.direction, "slightly right")
        u = nav.update([det("door", 0.5, 0.5, 0.45, 0.5)])
        self.assertEqual(u.phase, "guiding")  # first close frame
        u = nav.update([det("door", 0.5, 0.5, 0.45, 0.5)])
        self.assertEqual(u.phase, "arrived")
        self.assertTrue(nav.arrived)

    def test_navigator_mirror_and_lost(self):
        nav = Navigator(TargetSpec("chair", {"chair"}), mirror=True, lost_frames=2, smoothing=1.0)
        self.assertEqual(nav.update([det("chair", 0.1, 0.5, 0.1, 0.1)]).direction, "right")
        nav.update([])
        self.assertEqual(nav.update([]).phase, "lost")

    def test_marker_target_ignores_labels(self):
        spec = TargetSpec("kitchen", marker=1)
        self.assertTrue(spec.matches(det("marker:1", .5, .5, .1, .1, source="aruco", extra={"id": 1})))
        self.assertFalse(spec.matches(det("marker:2", .5, .5, .1, .1, source="aruco", extra={"id": 2})))


class TestHazards(unittest.TestCase):
    def test_stop_sign_alert_with_decision(self):
        hz = HazardAssessor(cooldown=5).assess([det("stop sign", 0.7, 0.4, 0.1, 0.1)], now=0)
        self.assertEqual(hz.severity, "alert")
        self.assertIn("Stop sign", hz.message)
        self.assertIsNotNone(hz.decision)

    def test_vehicle_in_path_is_emergency_and_cooldown_escalation(self):
        a = HazardAssessor(cooldown=5)
        self.assertEqual(a.assess([det("car", 0.9, 0.5, 0.25, 0.25)], now=0).severity, "alert")
        self.assertIsNone(a.assess([det("car", 0.9, 0.5, 0.25, 0.25)], now=1))
        hz = a.assess([det("car", 0.5, 0.5, 0.5, 0.5)], now=2)  # escalated
        self.assertEqual(hz.severity, "emergency")
        self.assertTrue(hz.message.startswith("Stop! Stop! Stop!"))

    def test_close_person_is_voice_only(self):
        hz = HazardAssessor().assess([det("person", 0.5, 0.5, 0.6, 0.8)], now=0)
        self.assertIsNotNone(hz)
        self.assertFalse(hz.tap)
        self.assertFalse(hasattr(GuideConfig(), "alert_motor"))
        session, sio = make_session([[det("person", 0.5, 0.5, 0.6, 0.8)]])
        session.start(target="door")
        session.step_perception_once()
        session.tick()
        self.assertEqual(hand_kinds(session), [])
        self.assertTrue(any("person in front of you" in s and "to avoid them" in s for s in sio.spoken))
        session.shutdown()

    def test_small_or_ignored_objects(self):
        a = HazardAssessor()
        self.assertIsNone(a.assess([det("car", 0.5, 0.5, 0.05, 0.05)], now=0))
        self.assertIsNone(a.assess([det("stairs", 0.5, 0.5, 0.5, 0.5)], now=0, ignore_labels={"stairs"}))


class TestReviewFixes(unittest.TestCase):
    def test_persistent_hazard_does_not_hide_a_new_one(self):
        a = HazardAssessor(cooldown=10)
        car = det("car", 0.9, 0.5, 0.3, 0.3)
        self.assertEqual(a.assess([car], now=0).label, "car")
        hz = a.assess([car, det("stop sign", 0.3, 0.3, 0.1, 0.1)], now=1)
        self.assertIsNotNone(hz)
        self.assertEqual(hz.label, "stop sign")

    def test_smoothing_resets_after_target_lost(self):
        nav = Navigator(TargetSpec("door", {"door"}), lost_frames=2, smoothing=0.5)
        nav.update([det("door", 0.95, 0.5, 0.1, 0.2)])
        nav.update([])
        nav.update([])  # lost
        u = nav.update([det("door", 0.05, 0.5, 0.1, 0.2)])
        self.assertEqual(u.direction, "left")  # not blended with the old right-hand position

    def test_help_request_is_not_an_emergency(self):
        self.assertEqual(parse_intent("can you help me find the door").name, "navigate")
        self.assertEqual(parse_intent("help me I fell").name, "help")

    def test_not_right_now_is_no(self):
        self.assertEqual(parse_decision("not right now"), "no")
        self.assertEqual(parse_decision("not yet"), "no")

    def test_bare_destination_navigates(self):
        self.assertEqual((parse_intent("exit").name, parse_intent("exit").target), ("navigate", "exit"))
        self.assertEqual(parse_intent("the door").target, "door")
        self.assertEqual(parse_intent("exit guide").name, "quit")

    def test_article_stripping_keeps_words(self):
        self.assertEqual(resolve_target("the bathroom", {}, COCO_NAMES).labels, {"toilet", "sink"})

    def test_stale_hazard_is_not_spoken(self):
        session, sio = make_session([[]])
        session.start(target="door")
        from gigi.guide.navigator import HazardEvent
        old = HazardEvent("car", "alert", "Vehicle ahead.", timestamp=0.0)
        session._hazard_q.put(old)
        session.tick()
        self.assertFalse(any("Vehicle" in s for s in sio.spoken))
        session.shutdown()

    def test_guide_vision_does_not_start_face_analysis(self):
        from gigi.guide.session import GigiRobotIO

        class Vision:
            latest_frame = np.zeros((2, 2, 3))
            flags = None

            def set_processing_flags(self, f):
                Vision.flags = f

        robot = type("R", (), {"vision": Vision(), "movement": None})()
        GigiRobotIO(robot)
        self.assertEqual(Vision.flags, {"face_detection": 0, "face_recognition": 0, "emotion": 0, "gesture": 0})


class TestNoMicrophone(unittest.TestCase):
    def test_robot_starts_without_hearing_when_mic_open_fails(self):
        import types
        import gigi.guide.session as sess

        attempts = []

        class FakeRobot:
            def __init__(self, **kw):
                attempts.append(fake_module.HAS_HEARING)
                if fake_module.HAS_HEARING:
                    raise OSError("[Errno -9996] Invalid input device (no default output device)")
                self.hearing = None
                self.vision = None
                self.movement = None

        fake_module = types.SimpleNamespace(HAS_HEARING=True, GigiRobot=FakeRobot)
        fake_calib = types.SimpleNamespace(is_motor_calibrated=lambda: False)
        saved = {k: sys.modules.get(k) for k in ("gigi.core.robot", "gigi.hardware.calibration")}
        sys.modules["gigi.core.robot"] = fake_module
        sys.modules["gigi.hardware.calibration"] = fake_calib
        orig = sess.microphone_available
        sess.microphone_available = lambda: True  # mic "listed" but opening it fails
        os.environ["GUIDER_MIC"] = "any"          # robot microphone allowed (not the default)
        try:
            io_ = sess.GigiRobotIO()
        finally:
            sess.microphone_available = orig
            os.environ.pop("GUIDER_MIC", None)
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
        self.assertEqual(attempts, [True, False])
        self.assertFalse(io_.hearing_available)

    def test_session_without_microphone_says_so_once_and_does_not_nag(self):
        session, sio = make_session([[]])
        session.io.hearing_available = False
        session.start()
        for _ in range(8):
            session.tick()
        notices = [s for s in sio.spoken if "listen through your AirPods" in s]
        self.assertEqual(len(notices), 1)
        self.assertFalse(any("Where would you like to go? For example" in s for s in sio.spoken))
        self.assertFalse(session.snapshot()["hearing"])
        append_control({"action": "text", "text": "take me to the door"}, session.control.path)
        session.tick()
        self.assertEqual(session.state, "guiding")
        session.shutdown()


class TestOriginalModelsAndLowPower(unittest.TestCase):
    def _detector(self, monkey_labels):
        """Detector with two fake model files whose 'loading' is stubbed."""
        tmp = Path(tempfile.mkdtemp())
        orig = tmp / "yolo11n.onnx"
        new = tmp / "guide_vision.onnx"
        for p in (orig, new):
            p.write_bytes(b"x" * 2048)
        (tmp / "guide_vision.labels.json").write_text(json.dumps(monkey_labels))
        loads = []

        def fake_load(self):
            loads.append(self.model_path.name)
            self.backend = "fake"

        orig_load = GuideDetector._load_model
        GuideDetector._load_model = fake_load
        try:
            d = GuideDetector(model_paths=[orig, new], aruco_enabled=False)
        finally:
            GuideDetector._load_model = orig_load
        d._load_model = fake_load.__get__(d)
        return d, loads

    def test_original_model_is_preferred_and_new_only_when_needed(self):
        from gigi.guide.detector import GUIDE_CLASSES

        d, loads = self._detector(GUIDE_CLASSES)
        self.assertEqual(d.role(), "original")
        self.assertEqual(loads, ["yolo11n.onnx"])
        self.assertTrue(d.prepare_for({"stop sign"}))      # original (COCO) has it
        self.assertEqual(d.role(), "original")
        self.assertTrue(d.prepare_for({"door"}))           # only the new model has doors
        self.assertEqual(d.role(), "new")
        self.assertEqual(loads, ["yolo11n.onnx", "guide_vision.onnx"])  # one at a time
        d.use_primary()
        self.assertEqual(d.role(), "original")
        self.assertFalse(d.prepare_for({"unicorn"}))
        self.assertIn("door", d.all_labels())

    def test_config_orders_original_before_new(self):
        import gigi.guide.config as gc

        tmp = Path(tempfile.mkdtemp())
        saved = gc.RESOURCES_DIR
        gc.RESOURCES_DIR = tmp
        try:
            (tmp / "guide_vision.onnx").write_bytes(b"x" * 2048)
            self.assertEqual([p.name for p in GuideConfig().resolve_model_paths()], ["guide_vision.onnx"])
            (tmp / "yolo11n.onnx").write_bytes(b"x" * 2048)
            self.assertEqual([p.name for p in GuideConfig().resolve_model_paths()],
                             ["yolo11n.onnx", "guide_vision.onnx"])
            self.assertEqual(GuideConfig().resolve_model_path().name, "yolo11n.onnx")
        finally:
            gc.RESOURCES_DIR = saved

    def test_session_switches_model_only_for_targets_the_original_lacks(self):
        from gigi.guide.detector import GUIDE_CLASSES

        d, loads = self._detector(GUIDE_CLASSES)
        cfg = GuideConfig.from_dict({"listen_timeout": 0.01})
        sio = FakeIO()
        session = GuideSession(sio, cfg, detector=d,
                               reporter=EventReporter(stream=io.StringIO(), status_file=Path(_TMP) / "s2.json"),
                               control=ControlQueue(Path(_TMP) / "c2.jsonl"))
        session.start()
        session.start_target("chair")
        self.assertEqual(d.role(), "original")
        session.start_target("door")
        self.assertEqual(d.role(), "new")
        session.on_arrived()
        self.assertEqual(d.role(), "original")   # back to the original model
        session.shutdown()

    def test_unsupported_destination_suggests_marker(self):
        session, sio = make_session([[]])
        session.detector = GuideDetector(model_path=None, aruco_enabled=False)
        session.start()
        self.assertFalse(session.start_target("door"))
        self.assertTrue(any("place marker" in s for s in sio.spoken))
        session.shutdown()

    def test_speech_recognition_is_the_main_repos(self):
        import types
        import gigi.guide.session as sess

        # Guide mode no longer replaces the original backend.
        for name in ("select_stt", "apply_stt"):
            self.assertFalse(hasattr(sess, name), name)
        self.assertFalse(hasattr(GuideConfig(), "stt"))
        src = (PROJECT_ROOT / "src/gigi/guide/session.py").read_text()
        self.assertIsNone(__import__("re").search(r"\.HEARING_OPTION\s*=", src))   # never reassigned
        self.assertNotIn("hearing.words", src)
        # Reporting which original recogniser runs.
        self.assertEqual(sess.describe_stt(types.SimpleNamespace(hearing=None)), "off")
        self.assertEqual(sess.describe_stt(types.SimpleNamespace(hearing=types.SimpleNamespace(use_rknn=True))),
                         "SenseVoice (NPU)")

    def test_spanish_model_removed(self):
        self.assertFalse((PROJECT_ROOT / "Resources/vosk-model-small-es-0.42").exists())

    def test_low_power_defaults_and_idle_rate(self):
        cfg = GuideConfig()
        self.assertLessEqual(cfg.fps, 3.0)
        self.assertLessEqual(cfg.idle_fps, 1.0)
        self.assertEqual(cfg.model_threads, 2)
        session, _ = make_session([[]])
        session.state = "conversation"
        self.assertAlmostEqual(session._period(), 1.0 / cfg.idle_fps)
        session.state = "guiding"
        self.assertAlmostEqual(session._period(), 1.0 / session.cfg.fps)

    def test_unchanged_camera_view_skips_inference(self):
        session, _ = make_session([[]])
        frame = np.full((H, W, 3), 100, dtype=np.uint8)
        self.assertFalse(session._frame_unchanged(frame, 10.0))
        session._remember_frame(frame, 10.0)
        self.assertTrue(session._frame_unchanged(frame.copy(), 10.5))        # same view -> skip
        moved = frame.copy()
        moved[:, : W // 2] = 200
        self.assertFalse(session._frame_unchanged(moved, 10.6))             # scene changed
        self.assertFalse(session._frame_unchanged(frame, 10.0 + session.cfg.static_max_age))  # periodic re-check


class TestHeadsetCameraRoute(unittest.TestCase):
    def test_parse_bluetoothctl_devices_and_info(self):
        from gigi.hardware.headset import parse_devices, parse_info

        devs = parse_devices("Device AA:BB:CC:DD:EE:01 Nithish's AirPods Pro\nDevice 11:22:33:44:55:66 MacBook\n"
                             "[NEW] Device AA:BB:CC:DD:EE:01 Nithish's AirPods Pro")
        self.assertEqual([d["mac"] for d in devs], ["AA:BB:CC:DD:EE:01", "11:22:33:44:55:66"])
        info = parse_info("Device AA:BB:CC:DD:EE:01 (public)\n\tName: AirPods Pro\n\tIcon: audio-headphones\n"
                          "\tPaired: yes\n\tTrusted: yes\n\tConnected: no\n"
                          "\tUUID: Audio Sink                (0000110b-0000-1000-8000-00805f9b34fb)\n"
                          "\tUUID: Handsfree                 (0000111e-0000-1000-8000-00805f9b34fb)")
        self.assertTrue(info["paired"])
        self.assertFalse(info["connected"])
        self.assertTrue(info["audio"])
        laptop = parse_info("\tName: MacBook\n\tIcon: computer\n\tPaired: yes")
        self.assertFalse(laptop["audio"])

    def test_alsa_conf_and_state(self):
        import gigi.hardware.headset as hs

        conf = hs.alsa_conf_text("AA:BB:CC:DD:EE:01", "talk")
        self.assertIn('device "AA:BB:CC:DD:EE:01"', conf)
        self.assertIn('profile "sco"', conf)
        self.assertIn('profile "a2dp"', hs.alsa_conf_text("AA:BB:CC:DD:EE:01", "listen"))
        self.assertIn("pcm.guider_headset", conf)
        os.environ["GIGI_HEADSET_DIR"] = tempfile.mkdtemp()
        try:
            self.assertIsNone(hs.active())
            hs.save_state({"mac": "AA:BB:CC:DD:EE:01", "mode": "talk", "mirror": False, "enabled": True})
            self.assertEqual(hs.active()["mac"], "AA:BB:CC:DD:EE:01")
            self.assertTrue(hs.speaker_muted())
            self.assertEqual(hs.output_device(hs.active()), "plug:'bluealsa:DEV=AA:BB:CC:DD:EE:01,PROFILE=sco'")
            self.assertFalse(hs.valid_mac("not-a-mac"))
            self.assertFalse(hs.connect("bad")["ok"])
        finally:
            del os.environ["GIGI_HEADSET_DIR"]

    def test_ensure_service_creates_unit_when_package_has_none(self):
        import gigi.hardware.headset as hs

        root = Path(tempfile.mkdtemp())
        (root / "etc/systemd/system/bluealsa.service.d").mkdir(parents=True)   # leftover from a failed try
        saved = (hs.SYSTEMD_ROOT, hs.shutil.which, hs._run, hs.bluealsa_running)
        ran = []
        hs.SYSTEMD_ROOT = root
        hs.shutil.which = lambda name: "/usr/bin/bluealsa" if name == "bluealsa" else None
        hs._run = lambda args, timeout=30.0: ran.append(args) or (0, "")
        hs.bluealsa_running = lambda: True
        try:
            self.assertTrue(hs.ensure_service()["ok"])
            unit = (root / "etc/systemd/system/bluealsa.service").read_text()
            self.assertIn("ExecStart=/usr/bin/bluealsa -p a2dp-source -p hfp-ag -p hsp-ag", unit)
            self.assertIn("WantedBy=bluetooth.target", unit)
            self.assertFalse((root / "etc/systemd/system/bluealsa.service.d").exists())
            self.assertIn(["systemctl", "start", "bluealsa"], ran)
            # D-Bus name conflict fix: stop every copy, reload (not restart) D-Bus.
            self.assertIn(["pkill", "-x", "bluealsa"], ran)
            self.assertIn(["systemctl", "reload", "dbus"], ran)
            self.assertNotIn(["systemctl", "restart", "dbus"], ran)
            policy = (root / "etc/dbus-1/system.d/guider-bluealsa.conf").read_text()
            self.assertIn('<allow own_prefix="org.bluealsa"/>', policy)
            # Packaged unit present -> only a drop-in.
            (root / "usr/lib/systemd/system").mkdir(parents=True)
            (root / "usr/lib/systemd/system/bluealsa.service").write_text("[Unit]\n")
            (root / "etc/systemd/system/bluealsa.service").unlink()
            self.assertTrue(hs.ensure_service()["ok"])
            self.assertIn("hfp-ag", (root / "etc/systemd/system/bluealsa.service.d/guider-headset.conf").read_text())
        finally:
            hs.SYSTEMD_ROOT, hs.shutil.which, hs._run, hs.bluealsa_running = saved

    def test_headset_volume_test_sound_and_converter(self):
        import wave
        import gigi.hardware.headset as hs

        os.environ["GIGI_HEADSET_DIR"] = tempfile.mkdtemp()
        try:
            self.assertFalse(hs.test_sound()["ok"])                     # nothing connected
            hs.save_state({"mac": "AA:BB:CC:DD:EE:01", "mode": "talk", "enabled": True})
            self.assertEqual(hs.get_volume(), hs.DEFAULT_VOLUME)
            self.assertTrue(hs.update(volume=150)["ok"])
            self.assertEqual(hs.get_volume(), 100)                      # clamped
            hs.update(volume=50)
            self.assertEqual(hs.status()["volume"], 50)
            self.assertTrue(hs.output_device(hs.active()).startswith("plug:'bluealsa:DEV=AA:BB:CC:DD:EE:01"))
            chime = hs.make_test_wav(str(Path(tempfile.mkdtemp()) / "t.wav"))
            half = hs.scaled_wav(chime, 50)

            def peak(path):
                with wave.open(path) as w:
                    return int(np.abs(np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")).max())

            self.assertAlmostEqual(peak(half) / peak(chime), 0.5, places=2)
            self.assertEqual(hs.scaled_wav(chime, 100), chime)
        finally:
            del os.environ["GIGI_HEADSET_DIR"]

    def test_speech_hook_mirrors_and_mutes(self):
        import ast
        import types
        import gigi.hardware.headset as hs

        # speech.py needs TTS packages that may be missing here; load just the helper.
        src = (PROJECT_ROOT / "src/gigi/expression/speech.py").read_text()
        fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_route_to_headset")
        speech = types.SimpleNamespace()
        ns = {"Any": object}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "speech.py", "exec"), ns)
        speech._route_to_headset = ns["_route_to_headset"]

        class Sound:
            volume = None

            def set_volume(self, v):
                Sound.volume = v

        calls = []
        saved = (hs.speaker_muted, hs.mirror_play)
        hs.mirror_play = lambda f: calls.append(f) or True
        try:
            hs.speaker_muted = lambda: True
            speech._route_to_headset(Sound(), "/tmp/x.wav")
            self.assertEqual((calls, Sound.volume), (["/tmp/x.wav"], 0.0))
            hs.speaker_muted = lambda: False
            speech._route_to_headset(Sound(), "/tmp/y.wav")
            self.assertEqual(Sound.volume, 1.0)
            hs.mirror_play = lambda f: (_ for _ in ()).throw(RuntimeError("boom"))
            speech._route_to_headset(Sound(), "/tmp/z.wav")   # never raises
        finally:
            hs.speaker_muted, hs.mirror_play = saved

    def test_route_summary(self):
        from gigi.guide.navigator import summarize_route

        r = summarize_route([
            {"t": 0, "phase": "searching", "direction": "", "distance": ""},
            {"t": 2, "phase": "guiding", "direction": "left", "distance": "far"},
            {"t": 4, "phase": "guiding", "direction": "straight", "distance": "far"},
            {"t": 6, "phase": "guiding", "direction": "straight", "distance": "far"},
            {"t": 9, "phase": "guiding", "direction": "straight", "distance": "near"},
        ], end_t=12, target="door")
        texts = [s["instruction"] for s in r["steps"]]
        self.assertEqual(texts, ["Looking around for the target", "Turn left", "Walk straight ahead",
                                 "A few small steps forward", "Arrived at the door"])
        self.assertEqual(r["steps"][2]["seconds"], 5.0)   # merged 4->6->9
        self.assertEqual(r["seconds"], 12)
        self.assertGreater(len(r["points"]), 2)
        self.assertLess(r["points"][1][0], 0)            # first move went left

    def test_session_records_route_and_streams_camera_on_request(self):
        frames = [[det("door", 0.8, 0.5, 0.1, 0.2)]] * 2 + [[det("door", 0.5, 0.5, 0.5, 0.6)]] * 4
        buf = io.StringIO()
        session, sio = make_session(frames, replies=["take me to the door"])
        session.reporter.stream = buf
        session.start()
        session.tick()
        frame = np.full((H, W, 3), 90, dtype=np.uint8)
        self.assertFalse(session._maybe_send_frame(frame, 100.0))          # camera off by default
        session.handle_control({"action": "camera", "enabled": True, "interval": 1})
        self.assertTrue(session._maybe_send_frame(frame, 100.0))
        self.assertFalse(session._maybe_send_frame(frame, 100.3))          # rate limited
        for _ in range(6):
            session.step_perception_once()
            session.tick()
        events = [parse_event_line(l) for l in buf.getvalue().splitlines()]
        kinds = [e["event"] for e in events if e]
        self.assertIn("frame", kinds)
        self.assertIn("route", kinds)
        route = [e for e in events if e and e["event"] == "route"][0]
        self.assertEqual(route["target"], "door")
        self.assertTrue(route["steps"][-1]["instruction"].startswith("Arrived"))
        frame_ev = [e for e in events if e and e["event"] == "frame"][0]
        import base64
        self.assertTrue(base64.b64decode(frame_ev["jpeg"]).startswith(b"\xff\xd8"))  # JPEG
        session.publish(force=True)
        status = json.loads((Path(_TMP) / "status_test.json").read_text())
        self.assertNotIn("frame", [e["event"] for e in status["events"]])  # never stored
        self.assertIsNotNone(status["route"])
        session.shutdown()

    def test_daemon_headset_status_command(self):
        import gigi.core.daemon as daemon

        sent = []
        original = daemon.send_to_active_client
        daemon.send_to_active_client = sent.append
        os.environ["GIGI_HEADSET_DIR"] = tempfile.mkdtemp()
        try:
            daemon.process_command_line(json.dumps({"command": "headset_status"}))
            self.assertEqual(sent[-1]["status"], "headset_status")
            self.assertIn("installed", sent[-1]["headset"])
            daemon.process_command_line(json.dumps({"command": "headset_set", "mode": "listen"}))
            self.assertEqual(sent[-1]["status"], "headset_result")
            self.assertFalse(sent[-1]["ok"])     # nothing connected yet
        finally:
            daemon.send_to_active_client = original
            del os.environ["GIGI_HEADSET_DIR"]


class TestBinocularEyes(unittest.TestCase):
    def setUp(self):
        import runpy
        self.mod = runpy.run_path(str(PROJECT_ROOT / "src/gigi/expression/binocular_eyes.py"))

    def test_gaze_moves_smoothly_and_blinks(self):
        eyes = self.mod["BinocularEyes"](smoothing=0.5)
        eyes.look(2.0, -3.0)                       # clamped
        self.assertEqual(eyes.target, (1.0, -1.0))
        eyes.step(now=0.0)
        self.assertAlmostEqual(eyes.current[0], 0.5)
        for _ in range(12):
            eyes.step(now=0.1)
        self.assertGreater(eyes.current[0], 0.99)
        eyes.blink(duration=10)
        eyes.step(now=__import__("time").time())
        self.assertLess(eyes.openness, 1.0)       # lids closing
        eyes._blink_until = 0
        for _ in range(5):
            eyes.step(now=__import__("time").time())
        self.assertEqual(eyes.openness, 1.0)      # open again

    def test_draws_only_in_the_eye_area(self):
        img = np.full((800, 480, 3), (0, 240, 255), dtype=np.uint8)
        img[500:700, 150:330] = (20, 20, 20)     # "mouth"
        before = img.copy()
        eyes = self.mod["BinocularEyes"]()
        eyes.current = (0.7, 0.0)
        eyes.draw_cv(img)
        band = int(800 * self.mod["EYE_BAND"])
        self.assertTrue((img[band + 2:] == before[band + 2:]).all())   # mouth/nose untouched
        self.assertFalse((img[:band] == before[:band]).all())          # eyes drawn
        g = eyes.geometry(480, 800)
        cx, cy = g["centers"][0]
        self.assertGreater(int(img[cy, cx - int(g["r"] * 0.75)].sum()), 600)   # white of the eye (looking right)
        self.assertLess(int(img[cy, cx + int(g["pupil_offset"][0])].sum()), 120)  # dark pupil moved right

    def test_attach_requests_redraws_and_detach(self):
        class Face:
            IMAGE_OPTION = "cv"
            face_update_counter = 0

        face = Face()
        eyes = self.mod["BinocularEyes"](fps=50).attach(face)
        self.assertIs(face.binocular_eyes, eyes)
        eyes.look(1.0, 0.0)
        __import__("time").sleep(0.3)
        self.assertGreater(face.face_update_counter, 0)
        eyes.detach()
        self.assertIsNone(face.binocular_eyes)

    def test_gaze_direction_rule(self):
        from gigi.guide.navigator import gaze_from_offset as g
        self.assertEqual(g(0.5, 0.1, "user"), (0.5, 0.1))
        self.assertEqual(g(0.5, 0.1, "forward"), (-0.5, 0.1))
        self.assertEqual(g(0.5, 0.0, "forward", flip=True), (0.5, 0.0))

    def test_face_display_draws_the_eyes(self):
        src = (PROJECT_ROOT / "src/gigi/expression/face_display.py").read_text()
        self.assertIn("eyes.draw_cv(image_resized)", src)
        self.assertIn("eyes.draw_pygame(image_resized)", src)

    def test_guide_mode_looks_at_the_target_first(self):
        looks = []
        session, sio = make_session([[]])
        sio.look_at = lambda x, y=0.0: looks.append((round(x, 2), round(y, 2)))
        session.start()
        session.start_target("door")
        dets = [det("car", 0.9, 0.5, 0.4, 0.4), det("door", 0.2, 0.5, 0.1, 0.2)]
        session._update_gaze(dets)
        self.assertEqual(looks[-1][0], round(-det("door", 0.2, 0.5, 0.1, 0.2).center_offset, 2))  # forward camera
        session.navigator = None
        session._update_gaze([det("person", 0.8, 0.5, 0.2, 0.5), det("car", 0.1, 0.5, 0.2, 0.2)])
        self.assertEqual(looks[-1][0], round(-det("car", 0.1, 0.5, 0.2, 0.2).center_offset, 2))   # hazard before person
        session.shutdown()


HAZARD_WAIT = 0.05


class TestStepsAndAvoidance(unittest.TestCase):
    """Directions in steps ("25 steps, go straight, then turn left") and obstacle avoidance."""

    def test_distance_from_known_size(self):
        from gigi.guide.navigator import estimate_distance_m, focal_px
        f = focal_px(W, 66.0)
        h_px = 2.0 * f / 10.0                      # a 2 m door 10 m away
        d = Detection("door", 0.9, (300, 100, 40, int(h_px)), (W, H))
        self.assertAlmostEqual(estimate_distance_m(d, 66.0), 10.0, delta=0.3)
        self.assertIsNone(estimate_distance_m(Detection("zebra", 0.9, (1, 2, 3, 4), (W, H))))

    def nav_update(self, d, frames=3):
        from gigi.guide.navigator import Navigator
        nav = Navigator(TargetSpec("door", {"door"}))
        for _ in range(frames):
            u = nav.update([d])
        return u

    def test_far_door_straight_ahead_in_steps(self):
        from gigi.guide.navigator import focal_px
        f = focal_px(W, 66.0)
        h = int(2.0 * f / 17.5)                    # 17.5 m = 25 steps
        u = self.nav_update(Detection("door", 0.9, (W // 2 - 10, 60, 20, h), (W, H)))
        self.assertEqual(u.direction, "straight")
        self.assertEqual(u.steps, 25)
        self.assertIn("about 25 steps away. Go straight", u.message)

    def test_door_off_to_the_side_go_straight_then_turn(self):
        from gigi.guide.navigator import focal_px
        f = focal_px(W, 66.0)
        h = int(2.0 * f / 8.0)                     # 8 m away, far to the left
        u = self.nav_update(Detection("door", 0.9, (int(W * 0.05), 80, 20, h), (W, H)))
        self.assertEqual(u.direction, "left")
        self.assertRegex(u.message, r"Go straight about \d+ steps, then turn left and walk about \d+ steps")
        self.assertTrue(u.short.startswith("Go straight about"))

    def test_person_ahead_says_steps_and_side(self):
        a = HazardAssessor()
        hz = a.assess([det("person", 0.60, 0.5, 0.15, 0.45)], now=0)   # a bit right of centre
        self.assertEqual(hz.move, "left")
        self.assertIsNotNone(hz.steps)
        self.assertIn("Move a little to your left to avoid them", hz.message)
        hz = HazardAssessor().assess([det("person", 0.40, 0.5, 0.15, 0.45)], now=0)
        self.assertEqual(hz.move, "right")

    def test_centred_obstacle_passes_on_the_destination_side(self):
        a = HazardAssessor()
        hz = a.assess([det("person", 0.5, 0.5, 0.15, 0.45)], now=0, prefer_side="left")
        self.assertEqual(hz.move, "left")
        hz = HazardAssessor().assess([det("person", 0.5, 0.5, 0.15, 0.45)], now=0, prefer_side="right")
        self.assertEqual(hz.move, "right")

    def test_very_close_person_is_stop_warning(self):
        hz = HazardAssessor().assess([det("person", 0.5, 0.5, 0.5, 0.9)], now=0)
        self.assertEqual(hz.severity, "emergency")
        self.assertTrue(hz.message.startswith("Stop! Stop! Stop!"))
        self.assertFalse(hz.tap)

    def test_emergency_is_spoken_at_once_not_only_the_arm(self):
        session, sio = make_session([[det("car", 0.5, 0.5, 0.5, 0.5)]])
        session.start(target="door")
        session.step_perception_once()                     # main loop not ticking (listening)
        self.assertEqual(hand_kinds(session), [])           # no arm tap during alerts (voice only)
        self.assertTrue(any(t.startswith("Stop! Stop! Stop!") for t in sio.spoken))
        n = len(sio.spoken)
        __import__("time").sleep(HAZARD_WAIT)
        session.tick()                                      # not said twice, not dropped
        self.assertEqual(sum(t.startswith("Stop! Stop! Stop!") for t in sio.spoken[n:]), 0)
        session.shutdown()

    def test_warn_button_speaks_while_listening(self):
        session, sio = make_session([[]])
        session.start()
        append_control({"action": "warn"}, session.control.path)
        deadline = __import__("time").time() + 2
        while "Stop! Stop! Stop!" not in sio.spoken and __import__("time").time() < deadline:
            __import__("time").sleep(0.05)
        self.assertIn("Stop! Stop! Stop!", sio.spoken)
        self.assertEqual(hand_kinds(session), [])
        session.shutdown()

    def test_app_tap_runs_while_the_robot_is_listening(self):
        session, sio = make_session([[]])
        session.start()
        append_control({"action": "tap"}, session.control.path)
        deadline = __import__("time").time() + 2
        while not hand_kinds(session) and __import__("time").time() < deadline:
            __import__("time").sleep(0.05)              # main loop is NOT ticking (as when listening)
        self.assertEqual(hand_kinds(session), ["tap"])
        session.shutdown()


class FakePersonaIO(FakeIO):
    def __init__(self, replies=()):
        super().__init__(replies)
        self.personas = []

    def set_persona(self, key):
        self.personas.append(key)

    def show_text(self, text):
        self.screen = getattr(self, "screen", [])
        self.screen.append(text)


class TestPersona(unittest.TestCase):
    """Guider-We M / F: asked at start, switches face + voice, remembered."""

    def setUp(self):
        from gigi.guide.persona import persona_path
        persona_path().unlink(missing_ok=True)

    def session(self, replies):
        cfg = GuideConfig.from_dict({"listen_timeout": 0.01, "speak_interval": 0.0, "ask_persona": True})
        sio = FakePersonaIO(replies)
        reporter = EventReporter(stream=io.StringIO(), status_file=Path(_TMP) / "status_p.json")
        s = GuideSession(sio, cfg, detector=FakeDetector([[]]), reporter=reporter,
                         control=ControlQueue(Path(_TMP) / "control_p.jsonl"))
        return s, sio

    def test_parse(self):
        from gigi.guide.persona import parse_persona as p
        self.assertEqual(p("Guider-We M"), "m")
        self.assertEqual(p("guider we f please"), "f")
        self.assertEqual(p("the male one"), "m")
        self.assertEqual(p("female"), "f")
        self.assertEqual(p("em"), "m")
        self.assertIsNone(p("I don't know if I want it"))
        self.assertIsNone(p("take me to the door"))

    def test_start_greets_as_m_without_asking(self):
        from gigi.guide.persona import load_persona
        s, sio = self.session(["Guider-We F"])
        s.cfg.ask_persona = GuideConfig().ask_persona          # default: do not ask
        s.start()
        self.assertEqual(sio.spoken[0], "Entered guide mode.")
        self.assertIn("Where should I take you?", " ".join(sio.spoken))
        self.assertIn("Guide mode", sio.screen)
        self.assertNotIn("Do you want Guider-We M, or Guider-We F?", sio.spoken)
        self.assertEqual(sio.personas, ["m"])                 # starts as Guider-We M
        self.assertEqual(load_persona(), "m")
        self.assertFalse(any("Gigi" in t for t in sio.spoken))
        s.shutdown()

    def test_switch_by_voice_and_remembered(self):
        from gigi.guide.persona import load_persona, persona_path
        import json
        persona_path().write_text(json.dumps({"persona": "f"}))  # old start-up answer: ignored
        self.assertEqual(load_persona(), "m")
        s, sio = self.session(["switch to Guider-We F"])
        s.cfg.ask_persona = False
        s.start()
        s.tick_conversation()
        self.assertEqual(sio.personas[-1], "f")
        self.assertIn("Okay, I am Guider-We F.", sio.spoken)
        self.assertEqual(load_persona(), "f")                   # chosen -> kept for next start
        s.shutdown()

    def test_optional_question_still_works(self):
        s, sio = self.session(["Guider-We F"])
        s.start()                                               # session() turns ask_persona on
        self.assertIn("Do you want Guider-We M, or Guider-We F?", sio.spoken)
        self.assertEqual(sio.personas, ["m", "f"])
        s.shutdown()

    def test_no_answer_keeps_the_saved_persona(self):
        from gigi.guide.persona import save_persona
        save_persona("m")
        s, sio = self.session([])
        s.start()
        self.assertIn("Please say M, or F.", sio.spoken)
        self.assertTrue(any("I'll stay Guider-We M" in t for t in sio.spoken))
        self.assertEqual(sio.personas[-1], "m")
        s.shutdown()

    def test_app_can_choose(self):
        s, sio = self.session([])
        s.handle_control({"action": "persona", "persona": "F"})
        self.assertEqual(sio.personas, ["f"])
        self.assertEqual(s.snapshot()["persona"], "f")

    def test_boot_starts_as_guider_we_not_guide_mode_and_no_motor_wakeup(self):
        daemon = (PROJECT_ROOT / "src/gigi/core/daemon.py").read_text()
        self.assertIn('os.environ.get("GUIDER_BOOT_ACTIVITY", "alive")', daemon)   # Guide Mode from the web
        self.assertIn("speak_greeting(", (PROJECT_ROOT / "src/gigi/activities/alive_mode/alive_mode.py").read_text())
        robot = (PROJECT_ROOT / "src/gigi/core/robot.py").read_text()
        self.assertIn("Movement(auto_home=False)", robot)
        alive = (PROJECT_ROOT / "src/gigi/activities/alive_mode/alive_mode.py").read_text()
        self.assertNotIn("I am Gigi", alive)
        self.assertNotIn('movement_data="wave_hello"', alive)            # only the left-shoulder greeting
        self.assertNotIn("home_position()", alive)

    def test_greeting_parts_with_two_second_pauses(self):
        from gigi.guide.persona import speak_greeting
        said, slept = [], []
        speak_greeting(said.append, sleep=slept.append)
        self.assertEqual(said, ["I am Guider-We.", "Your eye.", "Trust me, I am there."])
        self.assertEqual(slept, [2.0, 2.0])

    def test_airpods_connected_is_announced_once(self):
        import gigi.hardware.headset as hs
        os.environ["GIGI_HEADSET_DIR"] = tempfile.mkdtemp()
        try:
            hs.save_state({"mac": "AA:BB:CC:DD:EE:FF", "mode": "talk", "enabled": True, "connected_at": 100.0})
            ann = hs.ConnectAnnouncer()
            self.assertIsNone(ann.check())                        # old connection: quiet
            hs.save_state({**hs.load_state(), "connected_at": 200.0})
            self.assertTrue(ann.check().startswith("AirPods are connected."))
            self.assertIsNone(ann.check())                        # only once
            # Said through the ROBOT speaker (even if AirPods-only output) and shown on screen.
            hs.save_state({**hs.load_state(), "mirror": False})
            self.assertTrue(hs.speaker_muted())
            said, shown = [], []
            hs.announce_on_robot("AirPods are connected.",
                                 lambda t: said.append((t, hs.speaker_muted())), shown.append, seconds=0.05)
            self.assertEqual(said, [("AirPods are connected.", False)])
            self.assertEqual(shown, ["AirPods connected"])
            time.sleep(0.2)
            self.assertEqual(shown, ["AirPods connected", None])        # screen card cleared
            hs._speaker_forced_until = 0.0
        finally:
            del os.environ["GIGI_HEADSET_DIR"]

    def test_listening_mode_is_announced_per_turn_and_window_is_long(self):
        self.assertEqual(GuideConfig().listen_timeout, 10.0)
        session, sio = make_session([[]], announce_listening=True)
        session.say("Where would you like to go?")
        session.tick_conversation()
        session.tick_conversation()                                # still nothing said by the robot
        self.assertEqual(sio.spoken.count("Listening mode is on. You can talk now."), 1)
        session.say("Sorry?")
        session.tick_conversation()
        self.assertEqual(sio.spoken.count("Listening mode is on. You can talk now."), 2)

    def test_eye_styles_and_faces(self):
        import runpy
        chars = runpy.run_path(str(PROJECT_ROOT / "src/gigi/expression/face_definitions.py"))["CHARACTERS"]
        self.assertEqual(chars["guider_m"]["eye_style"], "male")
        self.assertEqual(chars["guider_f"]["eye_style"], "female")
        mod = runpy.run_path(str(PROJECT_ROOT / "src/gigi/expression/binocular_eyes.py"))
        imgs = {}
        for style in ("female", "male"):
            img = np.full((720, 1280, 3), (0, 242, 255), dtype=np.uint8)
            mod["BinocularEyes"](band=0.85, style=style).draw_cv(img)
            imgs[style] = img
        self.assertFalse((imgs["female"] == imgs["male"]).all())

    def test_male_voice_is_lower_and_same_length(self):
        src = (PROJECT_ROOT / "src/gigi/expression/speech.py").read_text()
        ns = {"np": np}
        exec(src[src.index("def _wsola("):src.index("MALE_PITCH = ")], ns)
        sr = 16000
        t = np.arange(sr) / sr
        y = (0.5 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
        z = ns["pitch_shift"](y, 0.78, sr)
        self.assertLess(abs(len(z) - len(y)), 10)
        freq = np.fft.rfftfreq(len(z), 1 / sr)[np.argmax(np.abs(np.fft.rfft(z * np.hanning(len(z)))))]
        self.assertAlmostEqual(freq, 156, delta=6)
        self.assertIn('activity_name = f"{activity_name} M"', src)   # male recordings cached apart


class TestDecisionAndMic(unittest.TestCase):
    """Decision: yes/no through the AirPods; after "no" ask turn right / turn left. Faster, more sensitive mic."""

    def test_parse_turn(self):
        from gigi.guide.dialogue import parse_turn
        self.assertEqual(parse_turn("turn left"), "left")
        self.assertEqual(parse_turn("Turn right please"), "right")
        self.assertEqual(parse_turn("lift"), "left")
        self.assertIsNone(parse_turn("not right now"))
        self.assertIsNone(parse_turn("yes"))

    def decide(self, replies):
        frames = [[det("traffic light", 0.2, 0.2, 0.08, 0.1)]]
        session, sio = make_session(frames, replies=replies)
        session.start(target="door")
        TestSessionFlow.run_ticks(None, session, 1)
        return session, sio

    def test_question_asks_yes_or_no(self):
        session, sio = self.decide(["yes"])
        self.assertTrue(any("Please say yes, or no." in s for s in sio.spoken))
        self.assertEqual(session.state, "guiding")
        session.shutdown()

    def test_no_then_turn_left(self):
        session, sio = self.decide(["no", "turn left"])
        self.assertTrue(any("turn right, or turn left" in s for s in sio.spoken))
        self.assertTrue(any(s.startswith("Okay. Turn left now") for s in sio.spoken))
        self.assertEqual(session.state, "guiding")
        self.assertEqual(session._target_side(), "left")   # obstacles are passed on the chosen side
        session.shutdown()

    def test_turn_right_as_the_answer(self):
        session, sio = self.decide(["turn right"])
        self.assertTrue(any(s.startswith("Okay. Turn right now") for s in sio.spoken))
        session.shutdown()

    def test_no_and_no_direction_waits(self):
        session, sio = self.decide(["no"])
        self.assertEqual(session.state, "paused")
        session.shutdown()

    def test_mic_boost_amplifies_soft_speech_without_clipping_loud(self):
        from gigi.hardware.headset import MicBoost
        b = MicBoost(max_gain=6)
        t = np.arange(4800) / 48000.0
        soft = (800 * np.sin(2 * np.pi * 200 * t)).astype(np.int16)
        for _ in range(5):
            out = b.process(soft)
        self.assertGreater(np.max(np.abs(out)), 3000)        # soft voice made louder
        loud = (20000 * np.sin(2 * np.pi * 200 * t)).astype(np.int16)
        out = b.process(loud)
        self.assertLessEqual(np.max(np.abs(out.astype(np.int32))), 32767)
        self.assertLessEqual(np.max(np.abs(out)), 20000)     # loud voice not boosted
        quiet = np.full(4800, 10, dtype=np.int16)
        b2 = MicBoost(max_gain=6)
        self.assertLessEqual(np.max(np.abs(b2.process(quiet))), 20)   # hiss not blown up

    def test_listening_ends_soon_after_the_person_stops(self):
        from gigi.guide.session import GigiRobotIO
        self.assertLessEqual(GuideConfig().end_of_speech, 1.5)
        seen = {}

        class H:
            silence_duration = 3.5
            texts = []

        class R:
            hearing = H()

            def listen_backchannel(self, timeout, show_camera_feed=False):
                seen["silence"] = self.hearing.silence_duration
                self.hearing.texts.append("take me to the door")

        io = GigiRobotIO.__new__(GigiRobotIO)
        io.robot, io.continuous, io.continuous_now, io.end_of_speech = R(), True, True, 1.0
        self.assertEqual(io.listen(18.0), "take me to the door")
        self.assertEqual(seen["silence"], 1.0)               # not 18 s any more
        self.assertEqual(R.hearing.silence_duration, 3.5)


class TestGapsAndLowCompute(unittest.TestCase):
    """Couch / stairs: walk through a visible gap, else go left or right. No question asked."""

    def test_couch_with_gap_on_the_right(self):
        hz = HazardAssessor().assess([det("couch", 0.3, 0.6, 0.5, 0.3)])
        self.assertIsNotNone(hz)
        self.assertIsNone(hz.decision)
        self.assertIn("There is a gap", hz.message)
        self.assertIn("right", hz.message)
        self.assertEqual(hz.move, "right")

    def test_stairs_without_gap_says_left_or_right(self):
        hz = HazardAssessor().assess([det("stairs", 0.5, 0.6, 0.95, 0.3)])
        self.assertIsNotNone(hz)
        self.assertIsNone(hz.decision)                       # no waiting for an answer
        self.assertIn("There is no gap. Go to your", hz.message)
        self.assertIn(hz.move, ("left", "right"))

    def test_gap_blocked_by_a_person(self):
        a = HazardAssessor()
        free = a.find_gap(det("couch", 0.25, 0.6, 0.5, 0.3))
        self.assertGreater(free, 0.2)
        blocked = a.find_gap(det("couch", 0.25, 0.6, 0.5, 0.3), [det("person", 0.75, 0.5, 0.5, 0.8)])
        self.assertIsNone(blocked)

    def test_stairs_in_session_do_not_start_a_decision(self):
        frames = [[det("stairs", 0.3, 0.6, 0.4, 0.2)]]
        session, sio = make_session(frames, replies=[])
        session.start(target="door")
        TestSessionFlow.run_ticks(None, session, 1)
        self.assertEqual(session.state, "guiding")
        self.assertTrue(any("Walk through the gap" in s for s in sio.spoken))
        session.shutdown()

    def test_low_compute_defaults(self):
        cfg = GuideConfig()
        self.assertLessEqual(cfg.fps, 2.0)
        self.assertLessEqual(cfg.idle_fps, 0.5)
        vision = (PROJECT_ROOT / "src/gigi/perception/vision.py").read_text()
        self.assertIn('getattr(self, "passthrough", False)', vision)
        self.assertNotIn("time.sleep(0.001)", vision)

    def test_hot_cpu_slows_detection(self):
        import gigi.guide.session as gs
        session, _ = make_session([[]])
        session.state = "guiding"
        saved = gs.cpu_temperature
        try:
            gs.cpu_temperature = lambda: 50.0
            normal = session._period()
            gs.cpu_temperature = lambda: 75.0
            self.assertAlmostEqual(session._period(), normal * 2)
            gs.cpu_temperature = lambda: 85.0
            self.assertGreaterEqual(session._period(), 3.0)
        finally:
            gs.cpu_temperature = saved
        session.shutdown()


class TestDemoFixes(unittest.TestCase):
    """Misheard 'take me to the door' and Guide Mode power limits."""

    def test_misheard_take_me_to_the_door(self):
        for text in ("takement to the door", "tick me to the door", "the door please", "door"):
            intent = parse_intent(text)
            self.assertEqual((intent.name, intent.target), ("navigate", "door"), text)
        self.assertEqual(parse_intent("help").name, "help")
        self.assertEqual(parse_intent("stop").name, "stop")
        self.assertEqual(parse_intent("how are you").name, "chat")

    def test_limit_power_threads_and_cores(self):
        from gigi.guide.session import limit_power
        if not hasattr(os, "sched_getaffinity"):
            self.skipTest("no CPU affinity on this OS")
        before = os.sched_getaffinity(0)
        saved = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "GUIDER_SPEAKER_VOLUME", "OPENBLAS_NUM_THREADS",
                                                "MKL_NUM_THREADS", "CT2_INTRA_THREADS", "NUMEXPR_NUM_THREADS")}
        try:
            os.environ.pop("OMP_NUM_THREADS", None)
            one = min(before)
            self.assertEqual(limit_power(str(one)), {one})
            self.assertEqual(os.sched_getaffinity(0), {one})
            self.assertEqual(os.environ["OMP_NUM_THREADS"], "2")
            self.assertIsNone(limit_power("all"))
        finally:
            os.sched_setaffinity(0, before)
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_power_log_survives_on_disk(self):
        from gigi.guide.session import PowerLog
        path = os.path.join(tempfile.mkdtemp(), "Logs", "guide_power.log")
        PowerLog(path).write()
        with open(path) as fh:
            line = fh.read()
        self.assertIn("temp=", line)
        self.assertIn("load=", line)
        src = (PROJECT_ROOT / "src/gigi/activities/guide_mode/guide_mode.py").read_text()
        self.assertIn("limit_power()", src)
        sess = (PROJECT_ROOT / "src/gigi/guide/session.py").read_text()
        self.assertIn("chosen = {0, 1, 2, 3, 4, 5}", sess)           # medium power (GUIDER_CPUS=0-5) by default


class TestPowerDiagnosis(unittest.TestCase):
    def test_arm_can_be_switched_off(self):
        from gigi.guide.feedback import arm_disabled, arm_flag_path
        d = tempfile.mkdtemp()
        old = os.environ.get("GIGI_GUIDE_DIR")
        os.environ["GIGI_GUIDE_DIR"] = d
        try:
            mv = TestMinCenterGestures.Mv()
            self.assertFalse(arm_disabled())
            open(arm_flag_path(), "w").close()
            self.assertTrue(arm_disabled())
            HandFeedback(mv, "right_elbow").tap(wait=True)
            self.assertEqual(mv.seqs, [])                        # no motor moved
        finally:
            if old is None:
                os.environ.pop("GIGI_GUIDE_DIR", None)
            else:
                os.environ["GIGI_GUIDE_DIR"] = old

    def test_power_log_records_actions(self):
        from gigi.guide.session import PowerLog
        path = os.path.join(tempfile.mkdtemp(), "p.log")
        log = PowerLog(path)
        PowerLog.ACTIVE = log
        try:
            PowerLog.note("tap", {"detail": "right_shoulder"})
            PowerLog.note("said", {"text": "Entered guide mode."})
            PowerLog.note("frame", {"x": 1})                     # not logged
        finally:
            PowerLog.ACTIVE = None
        text = open(path).read()
        self.assertIn("tap: right_shoulder", text)
        self.assertIn("said: Entered guide mode.", text)
        self.assertNotIn("frame", text)


class TestSpeakerVolume(unittest.TestCase):
    def test_volume_cap_and_speaker_off(self):
        import gigi.hardware.headset as hs
        d = tempfile.mkdtemp()
        saved = {k: os.environ.get(k) for k in ("GIGI_GUIDE_DIR", "GUIDER_SPEAKER_VOLUME")}
        os.environ["GIGI_GUIDE_DIR"] = d
        hs._speaker_forced_until = 0.0
        try:
            os.environ.pop("GUIDER_SPEAKER_VOLUME", None)
            self.assertEqual(hs.robot_speaker_volume(), 1.0)
            os.environ["GUIDER_SPEAKER_VOLUME"] = "0.5"
            self.assertEqual(hs.robot_speaker_volume(), 0.5)
            with open(os.path.join(d, "speaker_volume"), "w") as fh:
                fh.write("0.3")
            self.assertEqual(hs.robot_speaker_volume(), 0.3)
            open(os.path.join(d, "speaker_off"), "w").close()
            self.assertEqual(hs.robot_speaker_volume(headset_playing=True), 0.0)
            self.assertEqual(hs.robot_speaker_volume(headset_playing=False), 0.3)   # no AirPods: still audible
            hs.force_robot_speaker(5)
            self.assertEqual(hs.robot_speaker_volume(True), 1.0)
        finally:
            hs._speaker_forced_until = 0.0
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


class InterruptIO(FakeIO):
    """Like the robot: speech must come from the main thread; listening can be cut short."""

    def __init__(self, replies=()):
        super().__init__(replies)
        self.interrupts = 0
        self.say_threads = []

    def say(self, text):
        self.say_threads.append(threading.current_thread().name)
        super().say(text)

    def interrupt_listen(self):
        self.interrupts += 1


class TestNoFreezeAfterHazard(unittest.TestCase):
    def session(self, frames, replies=()):
        session, _ = make_session(frames, replies=replies)
        sio = InterruptIO(replies)
        session.io = sio
        return session, sio

    def test_couch_before_a_destination_is_not_announced(self):
        session, sio = make_session([[det("couch", 0.5, 0.6, 0.5, 0.3)]])
        session.start()
        session.step_perception_once()
        session.tick()
        self.assertFalse(any("couch" in s.lower() for s in sio.spoken))
        self.assertEqual(session.state, "conversation")
        session.shutdown()

    def test_warning_is_said_by_the_main_thread_then_asks_again(self):
        session, sio = self.session([[]])
        session.start()
        session.say_now("Stop! Stop! Stop! Vehicle ahead.")              # e.g. from the camera thread
        self.assertEqual(sio.interrupts, 1)                               # listening cut short
        self.assertNotIn("Stop! Stop! Stop! Vehicle ahead.", sio.spoken)  # not from this thread
        session.tick()
        self.assertIn("Stop! Stop! Stop! Vehicle ahead.", sio.spoken)
        self.assertIn("Where should I take you?", sio.spoken)             # back to the start question
        self.assertTrue(all(t == threading.current_thread().name for t in sio.say_threads))
        session.shutdown()

    def test_app_text_interrupts_listening_and_is_handled(self):
        session, sio = self.session([[det("door", 0.8, 0.5, 0.1, 0.2)]])
        session.start()
        append_control({"action": "text", "text": "take me to the door"}, session.control.path)
        session._read_controls()
        self.assertGreaterEqual(sio.interrupts, 1)
        session.tick()
        self.assertEqual(session.state, "guiding")
        session.shutdown()

    def test_robot_listen_window_can_be_cut_short(self):
        from gigi.guide.session import GigiRobotIO
        started = threading.Event()

        class H:
            silence_duration = 3.5
            texts = []

            def hearing_thread(self, stop_event=None):
                return threading.Thread(target=lambda: stop_event.wait(30))

        class R:
            hearing = H()

            def listen_backchannel(self, timeout, show_camera_feed=False):
                t = self.hearing.hearing_thread(stop_event=threading.Event())
                t.start()
                started.set()
                t.join()

        io = GigiRobotIO.__new__(GigiRobotIO)
        io.robot, io.continuous, io.continuous_now, io.end_of_speech = R(), True, True, 1.0
        result = []
        th = threading.Thread(target=lambda: result.append(io.listen(30)))
        t0 = time.time()
        th.start()
        started.wait(2)
        io.interrupt_listen()
        th.join(3)
        self.assertFalse(th.is_alive())
        self.assertLess(time.time() - t0, 3)

    def test_demo_defaults(self):
        cfg = GuideConfig()
        self.assertEqual((cfg.arrival_area, cfg.center_tolerance, cfg.speak_interval), (0.2, 0.2, 4.0))


class TestSpeechUnderstanding(unittest.TestCase):
    """'take me to the door', 'door', misheard versions -> the same request; whole-sentence recognition."""

    def test_all_door_requests_are_the_same(self):
        for text in ("take me to the door", "Take me to the door.", "door", "the door", "Door!",
                     "takement to the door", "take me to the dor", "tick me to door", "go to the door",
                     "bring me to the door", "where is the door", "doore", "take me to door please"):
            intent = parse_intent(text)
            self.assertEqual((intent.name, intent.target), ("navigate", "door"), text)

    def test_other_places_and_commands_still_work(self):
        self.assertEqual(parse_intent("chair").target, "chair")
        self.assertEqual(parse_intent("take me to the exit").target, "exit")
        self.assertEqual(parse_intent("stop").name, "stop")
        self.assertEqual(parse_intent("help me").name, "help")
        self.assertEqual(parse_intent("what do you see").name, "describe")

    def hearing(self):
        import gigi.perception.hearing as hm
        h = hm.Hearing.__new__(hm.Hearing)
        h.silence_duration = 0.2
        h.use_rknn = False
        h.texts = []
        h.heard = []

        def transcribe(audio, language="en"):
            h.heard.append(len(audio))
            return "take me to the door"
        h.transcribe_with_dedup = transcribe
        return h, hm

    def test_whole_sentence_is_recognised_once_with_the_start_kept(self):
        h, hm = self.hearing()
        h._reset_utterance()
        sr = hm.TARGET_SAMPLE_RATE
        quiet, speech = np.zeros(sr // 2, np.float32), np.full(sr // 2, 0.2, np.float32)
        h._add_utterance_chunk(quiet, False)
        h._add_utterance_chunk(quiet, False)          # only the last quiet chunk is kept (word start)
        h._add_utterance_chunk(speech, True)
        h._add_utterance_chunk(quiet, False)          # a pause inside the sentence is kept
        h._add_utterance_chunk(speech, True)
        text = h._wait_and_recognise(threading.Event())
        self.assertEqual(text, "take me to the door")
        self.assertEqual(h.heard, [4 * (sr // 2)])    # one recognition of the whole sentence

    def test_no_speech_returns_nothing_when_the_window_ends(self):
        h, _ = self.hearing()
        h._reset_utterance()
        stop = threading.Event()
        stop.set()
        self.assertEqual(h._wait_and_recognise(stop), "")
        self.assertEqual(h.heard, [])

    def test_guide_mode_uses_whole_sentences_and_a_10_second_window(self):
        self.assertEqual(GuideConfig().listen_timeout, 10.0)
        src = (PROJECT_ROOT / "src/gigi/guide/session.py").read_text()
        self.assertIn("hearing.utterance_mode = True", src)


# ---------------------------------------------------------------------------
# Test data: synthetic camera pictures of different kinds of doors
# ---------------------------------------------------------------------------
WALL_BGR = (170, 200, 215)          # light beige wall


def door_picture(kind, w=W, h=H):
    """A wall with one door of the given kind; returns (BGR frame, door box)."""
    import cv2
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = WALL_BGR
    rng = np.random.default_rng(1)
    img = np.clip(img.astype(int) + rng.integers(-6, 7, img.shape), 0, 255).astype(np.uint8)
    bw, bh = (int(w * 0.42), int(h * 0.78)) if kind.startswith("double") else (int(w * 0.24), int(h * 0.78))
    x, y = (w - bw) // 2, int(h * 0.12)
    door = img[y:y + bh, x:x + bw]
    if kind in ("white", "double white"):
        door[:] = (238, 240, 242)
    elif kind in ("wooden", "double wooden"):
        door[:] = (35, 75, 125)                 # brown (BGR)
        for i in range(0, bw, 9):               # wood grain
            door[:, i:i + 2] = (28, 62, 105)
    elif kind == "metal":
        door[:] = (140, 140, 138)
    elif kind == "red":
        door[:] = (40, 40, 200)
    elif kind == "glass":
        door[:] = (190, 195, 195)               # see-through: a busy scene behind, little colour
        for i in range(0, bw, 6):
            cv2.line(door, (i, 0), (i, bh), (80, 85, 85), 1)
        for j in range(0, bh, 7):
            cv2.line(door, (0, j), (bw, j), (110, 112, 112), 1)
    elif kind == "open":
        door[:] = (22, 22, 25)                  # dark room behind an open doorway
    if kind.startswith("double"):
        cv2.line(door, (bw // 2, 0), (bw // 2, bh), (60, 60, 60), 2)
    cv2.rectangle(img, (x, y), (x + bw, y + bh), (90, 90, 90), 3)   # door frame
    return img, (x, y, bw, bh)


class TestDoorKinds(unittest.TestCase):
    """Different kinds of doors are told apart (test pictures above)."""

    def classify(self, kind):
        from gigi.guide.doors import classify_door
        frame, box = door_picture(kind)
        return classify_door(frame, box)

    def test_each_kind_of_door(self):
        expected = {
            "white": ("white", "single", "closed", "a white door"),
            "wooden": ("wooden", "single", "closed", "a brown wooden door"),
            "metal": ("metal", "single", "closed", "a metal door"),
            "red": ("red", "single", "closed", "a red door"),
            "glass": ("glass", "single", "closed", "a glass door"),
            "open": ("", "single", "open", "an open doorway"),
            "double white": ("white", "double", "closed", "a white double door"),
            "double wooden": ("wooden", "double", "closed", "a brown wooden double door"),
        }
        for kind, (material, shape, state, text) in expected.items():
            info = self.classify(kind)
            self.assertEqual((info["material"], info["shape"], info["state"], info["text"]),
                             (material, shape, state, text), kind)

    def test_requests_for_a_kind_of_door(self):
        cases = {"take me to the glass door": ("glass door", {"material": "glass"}),
                 "brown door": ("wooden door", {"material": "wooden"}),
                 "the white double door": ("white double door", {"material": "white", "shape": "double"}),
                 "open doorway": ("open doorway", {"state": "open"}),
                 "door": ("door", {})}
        for text, (name, kind) in cases.items():
            intent = parse_intent(text)
            spec = resolve_target(intent.target)
            self.assertEqual((intent.name, spec.name, spec.kind, spec.labels), ("navigate", name, kind, {"door"}), text)

    def test_the_asked_for_door_is_chosen(self):
        from gigi.guide.doors import classify_door
        white_frame, white_box = door_picture("white")
        glass_frame, glass_box = door_picture("glass")
        white = det("door", 0.15, 0.5, 0.2, 0.6, extra={"door": classify_door(white_frame, white_box)})
        glass = det("door", 0.85, 0.5, 0.2, 0.6, extra={"door": classify_door(glass_frame, glass_box)})
        nav = Navigator(resolve_target("glass door"), smoothing=1.0)
        u = nav.update([white, glass])
        self.assertEqual(u.direction, "right")                  # the glass one, not the white one
        self.assertTrue(u.message.startswith("I can see a glass door."))
        nav = Navigator(resolve_target("door"), smoothing=1.0)
        self.assertEqual(nav.update([white, glass]).phase, "guiding")   # any door

    def test_session_labels_doors_with_their_kind(self):
        frame, box = door_picture("wooden")
        d = Detection("door", 0.9, box, (W, H))
        GuideSession._annotate_doors(frame, [d])
        self.assertEqual(d.extra["door"]["text"], "a brown wooden door")


class TestDoorUpClose(unittest.TestCase):
    """Found from far, but lost when very close: no longer 'lost'."""

    def test_close_door_that_fills_the_view_counts_as_arrived(self):
        nav = Navigator(TargetSpec("door", {"door"}), arrival_area=0.2, arrival_frames=3, smoothing=1.0)
        nav.update([det("door", 0.5, 0.5, 0.3, 0.6)])           # big (0.18) and ahead
        u = nav.update([])                                      # model loses it up close
        self.assertEqual(u.phase, "guiding")
        self.assertIn("right in front of you", u.message)
        self.assertTrue(nav.wants_zoom_out())
        nav.update([])
        self.assertEqual(nav.update([]).phase, "arrived")

    def test_far_door_that_disappears_is_still_searched(self):
        nav = Navigator(TargetSpec("door", {"door"}), arrival_area=0.2, arrival_frames=3, smoothing=1.0)
        nav.update([det("door", 0.5, 0.5, 0.05, 0.1)])          # small = far away
        for _ in range(3):
            u = nav.update([])
        self.assertEqual(u.phase, "searching")
        self.assertFalse(nav.arrived)

    def test_door_seen_close_off_to_the_side_is_not_arrival(self):
        nav = Navigator(TargetSpec("door", {"door"}), arrival_area=0.2, arrival_frames=2, smoothing=1.0)
        nav.update([det("door", 0.95, 0.5, 0.1, 0.9)])
        self.assertNotEqual(nav.update([]).phase, "arrived")

    def test_target_label_accepted_at_lower_score(self):
        from gigi.guide.detector import decode_yolo_output
        labels = ["person", "door"]
        out = np.zeros((1, 6, 2), np.float32)
        out[0, :4, 0] = [320, 240, 100, 200]
        out[0, 5, 0] = 0.25                                     # a weak door (close up)
        out[0, :4, 1] = [100, 100, 50, 100]
        out[0, 4, 1] = 0.25                                     # a weak person
        plain = decode_yolo_output(out, labels, (640, 480), 1.0, (0, 0), 0.4)
        self.assertEqual(plain, [])
        focused = decode_yolo_output(out, labels, (640, 480), 1.0, (0, 0), 0.4, label_thresholds={"door": 0.2})
        self.assertEqual([d.label for d in focused], ["door"])

    def test_zoomed_out_second_look_maps_boxes_back(self):
        from gigi.guide.detector import GuideDetector
        det_ = GuideDetector.__new__(GuideDetector)
        frame = np.zeros((480, 640, 3), np.uint8)
        s = GuideDetector.ZOOM_SCALE
        ox, oy = (640 - int(640 * s)) // 2, (480 - int(480 * s)) // 2
        det_._detect_yolo = lambda img: [Detection("door", 0.5, (ox, oy, int(640 * s), int(480 * s)), (640, 480))]
        det_.set_focus({"door"}, zoom_out=True)
        found = det_._detect_zoomed_out(frame)
        self.assertEqual(len(found), 1)
        x, y, w, h = found[0].box
        self.assertLessEqual(abs(x) + abs(y), 4)
        self.assertGreaterEqual(w, 630)                         # the door fills the whole picture
        self.assertTrue(found[0].extra.get("zoomed_out"))

    def test_session_asks_detector_for_focus_while_guiding(self):
        calls = []

        class FocusDetector(FakeDetector):
            def set_focus(self, labels=(), zoom_out=False):
                calls.append((set(labels), zoom_out))
        session, _ = make_session([[]])
        session.detector = FocusDetector([[]])
        session.state = "guiding"
        session.navigator = Navigator(TargetSpec("door", {"door"}), arrival_area=0.2, arrival_frames=5,
                                      smoothing=1.0)
        session._focus_detector()
        self.assertEqual(calls[-1], ({"door"}, False))          # lower score for the door
        session.navigator.update([det("door", 0.5, 0.5, 0.3, 0.6)])
        session.navigator.update([])                            # lost while close
        session._focus_detector()
        self.assertEqual(calls[-1], ({"door"}, True))           # + zoomed-out second look
        session.state = "conversation"
        session._focus_detector()
        self.assertEqual(calls[-1], (set(), False))             # nothing special when not guiding
        session.shutdown()


class TestArrivalThenStop(unittest.TestCase):
    """Once the door is reached: wait for the person, then stop guide mode."""

    def arrive(self, replies):
        frames = [[det("door", 0.5, 0.5, 0.5, 0.6)]] * 4
        session, sio = make_session(frames, replies=replies)
        session.start(target="door")
        for _ in range(3):
            session.step_perception_once()
            session.tick()
        self.assertEqual(session.state, "arrived")
        return session, sio

    def test_waits_and_asks(self):
        from gigi.guide.session import ARRIVED_QUESTION
        session, sio = self.arrive([])
        self.assertIn(ARRIVED_QUESTION, sio.spoken)
        for _ in range(4):
            session.tick()                                       # no answer yet: keeps waiting
        self.assertEqual(session.state, "arrived")
        self.assertFalse(session._stop.is_set())
        session.shutdown()

    def test_yes_stops_guide_mode(self):
        session, sio = self.arrive([])
        sio.replies.append("yes")
        session.tick()
        self.assertIn("Okay. Stopping guide mode. Goodbye!", sio.spoken)
        self.assertTrue(session._stop.is_set())
        session.shutdown()

    def test_no_goes_back_to_asking_where(self):
        session, sio = self.arrive([])
        sio.replies.append("no")
        session.tick()
        self.assertEqual(session.state, "conversation")
        self.assertFalse(session._stop.is_set())
        session.shutdown()

    def test_new_destination_keeps_guiding(self):
        session, sio = self.arrive([])
        sio.replies.append("take me to the chair")
        session.tick()
        self.assertEqual(session.state, "guiding")
        session.shutdown()


class TestMinCenterGestures(unittest.TestCase):
    """Alert tap: right shoulder MIN -> CENTER. Greeting: left shoulder MIN -> CENTER."""

    class Mv:
        is_calibrated = True

        def __init__(self):
            self.seqs, self.released = [], 0

        def move_sequence(self, seq):
            self.seqs.append(seq)

        def release(self):
            self.released += 1

    def test_tap_uses_right_shoulder_min_then_center(self):
        mv = self.Mv()
        HandFeedback(mv, "right_elbow").tap(wait=True)
        seq = mv.seqs[0]
        self.assertEqual({j for f in seq for j in f["motors"]}, {"right_shoulder"})
        values = [f["motors"]["right_shoulder"] for f in seq]
        self.assertEqual(values[0], 0.0)
        self.assertIn(-1.0, values)                 # -1 = calibrated MIN (85 on this robot)
        self.assertEqual(values[-1], 0.0)           # back to CENTER (476)
        self.assertEqual(mv.released, 1)

    def test_greeting_uses_left_shoulder_min_then_center(self):
        from gigi.guide.feedback import greeting_wave
        mv = self.Mv()
        greeting_wave(mv, wait=True)
        seq = mv.seqs[0]
        self.assertEqual({j for f in seq for j in f["motors"]}, {"left_shoulder"})
        values = [f["motors"]["left_shoulder"] for f in seq]
        self.assertEqual((values[0], min(values), values[-1]), (0.0, -1.0, 0.0))

    def test_normalized_units_map_to_calibration(self):
        src = (PROJECT_ROOT / "src/gigi/expression/movement.py").read_text()
        self.assertIn("(angle - m_center) / (m_center - m_min)", src)   # -1 = MIN, 0 = CENTER
        alive = (PROJECT_ROOT / "src/gigi/activities/alive_mode/alive_mode.py").read_text()
        self.assertIn("greeting_wave(gigi.movement)", alive)


class TestGuiderFace(unittest.TestCase):
    """Eyes-only face: no nose, no lips."""

    def setUp(self):
        import runpy
        self.chars = runpy.run_path(str(PROJECT_ROOT / "src/gigi/expression/face_definitions.py"))["CHARACTERS"]

    def test_character_and_frames(self):
        c = self.chars["guider"]
        self.assertEqual(c["base_image_name"], "guider face.")
        self.assertEqual(c["part_slices"]["Eyes"], [0, 0.85])
        frames = set()
        for seqs in c["part_sequence"].values():
            for _, idx in seqs:
                frames.update(idx)
        for i in frames:
            self.assertTrue((PROJECT_ROOT / f"Assets/face/guider face.{i:03}.png").exists(), i)

    def test_frames_have_no_nose_or_mouth(self):
        import cv2
        img = cv2.imread(str(PROJECT_ROOT / "Assets/face/guider face.001.png"))
        self.assertEqual(img.shape[:2], (720, 1280))
        below = img[int(720 * 0.85):]
        self.assertTrue((below == below[0, 0]).all())       # plain background under the eyes
        closed = cv2.imread(str(PROJECT_ROOT / "Assets/face/guider face.004.png"))
        self.assertFalse((closed == img).all())             # blink frame differs

    def test_guider_is_the_default_face(self):
        src = (PROJECT_ROOT / "src/gigi/expression/face_display.py").read_text()
        self.assertIn('os.environ.get("GIGI_FACE", "")', src)
        self.assertIn("saved_face()", src)

    def test_eyes_use_the_characters_eye_band(self):
        import runpy
        mod = runpy.run_path(str(PROJECT_ROOT / "src/gigi/expression/binocular_eyes.py"))

        class Face:
            IMAGE_OPTION = "cv"
            face_update_counter = 0
            character = self.chars["guider"]

        eyes = mod["BinocularEyes"](fps=50).attach(Face())
        self.assertAlmostEqual(eyes.band, 0.85)
        eyes.detach()

    def test_installer_ships_the_face(self):
        ts = (PROJECT_ROOT / "webapp/src/update/robotFiles.ts").read_text()
        self.assertIn("face_definitions.py?raw", ts)
        for i in range(1, 16):
            self.assertIn(f"guider face.{i:03}.png?url", ts)


class TestMotorsHeadsetEyesFixes(unittest.TestCase):
    def test_guide_mode_keeps_motors_quiet(self):
        from gigi.guide.session import quiet_motors

        class Mv:
            released = 0

            def release(self):
                Mv.released += 1

        robot = type("R", (), {})()
        robot.movement = Mv()
        robot.lookat_person = lambda name: True
        quiet_motors(robot)
        self.assertTrue(robot.disable_face_tracking)       # no torso/neck face tracking while listening
        self.assertFalse(robot.lookat_person("anyone"))    # no turning toward a speaker
        self.assertEqual(Mv.released, 1)                   # holding current released

    def test_arm_released_after_pat(self):
        class Mv:
            is_calibrated = True
            released = 0

            def move_sequence(self, seq):
                pass

            def release(self):
                Mv.released += 1

        HandFeedback(Mv()).tap(wait=True)
        self.assertEqual(Mv.released, 1)

    def test_test_sound_allowed_when_connected_but_off(self):
        import gigi.hardware.headset as hs

        os.environ["GIGI_HEADSET_DIR"] = tempfile.mkdtemp()
        saved = (hs.bluealsa_running, hs.shutil.which, hs._play)
        played = []

        class Proc:
            returncode = 0

            def communicate(self, timeout=None):
                return b"", b""

        try:
            hs.save_state({"mac": "AA:BB:CC:DD:EE:01", "mode": "talk", "enabled": False})
            hs.bluealsa_running = lambda: True
            hs.shutil.which = lambda name: "/usr/bin/" + name
            hs._play = lambda st, path: played.append(st["mac"]) or Proc()
            self.assertTrue(hs.test_sound()["ok"])
            self.assertEqual(played, ["AA:BB:CC:DD:EE:01"])
        finally:
            hs.bluealsa_running, hs.shutil.which, hs._play = saved
            del os.environ["GIGI_HEADSET_DIR"]

    def test_robots_and_computers_are_not_headsets(self):
        from gigi.hardware.headset import parse_info

        self.assertFalse(parse_info("\tName: gigi-220\n\tIcon: audio-card\n"
                                    "\tUUID: Audio Sink (0000110b-0000-1000-8000-00805f9b34fb)")["audio"])
        self.assertFalse(parse_info("\tName: JACKASS\n\tIcon: computer")["audio"])
        self.assertTrue(parse_info("\tName: Nithish Sriram's AirPods\n")["audio"])
        self.assertTrue(parse_info("\tName: WH-1000XM4\n\tIcon: audio-headphones")["audio"])

    def test_eyes_follow_activity_animations_but_not_idle(self):
        import runpy

        mod = runpy.run_path(str(PROJECT_ROOT / "src/gigi/expression/binocular_eyes.py"))
        eyes = mod["BinocularEyes"]()
        eyes.look(0.3, 0.2)
        eyes.play_sequence("idle")
        self.assertEqual(eyes.target, (0.3, 0.2))          # talking's "idle" keeps the gaze
        eyes.play_sequence("look_left")
        self.assertLess(eyes.target[0], 0)
        eyes.play_sequence("blink")
        self.assertGreater(eyes._blink_until, 0)

    def test_every_face_gets_binocular_eyes(self):
        src = (PROJECT_ROOT / "src/gigi/expression/face_display.py").read_text()
        self.assertIn("BinocularEyes().attach(self)", src)
        self.assertIn("eyes.play_sequence(", src)
        self.assertIn("GIGI_BINOCULAR_EYES", src)

    def test_guide_io_reuses_face_eyes(self):
        from gigi.guide.session import GigiRobotIO

        existing = object()
        face = type("F", (), {"binocular_eyes": existing})()
        robot = type("R", (), {"face": face, "vision": None, "movement": None})()
        io_ = GigiRobotIO(robot)
        self.assertIs(io_.eyes, existing)
        self.assertFalse(io_._own_eyes)


class TestHeadsetProfiles(unittest.TestCase):
    MAC = "EC:46:54:B3:EB:A7"

    def test_parse_pcm_lists(self):
        from gigi.hardware.headset import parse_pcm_list

        aplay_l = ("bluealsa:DEV=EC:46:54:B3:EB:A7,PROFILE=a2dp,SRV=org.bluealsa\n"
                   "    Nithish's AirPods, trusted audio-headphones, playback\n"
                   "bluealsa:DEV=11:22:33:44:55:66,PROFILE=sco,SRV=org.bluealsa\n")
        self.assertEqual(parse_pcm_list(aplay_l, self.MAC), {"a2dp"})
        cli = ("/org/bluealsa/hci0/dev_EC_46_54_B3_EB_A7/a2dpsrc/sink\n"
               "/org/bluealsa/hci0/dev_EC_46_54_B3_EB_A7/hfpag/sink\n"
               "/org/bluealsa/hci0/dev_EC_46_54_B3_EB_A7/hfpag/source\n")
        self.assertEqual(parse_pcm_list(cli, self.MAC), {"a2dp", "sco"})
        self.assertEqual(parse_pcm_list("", self.MAC), set())

    def _patch(self, hs, avail_sequence):
        seq = list(avail_sequence)
        calls = {"reconnect": 0}
        saved = (hs.available_profiles, hs.reconnect, hs.desktop_audio_conflict)
        hs.available_profiles = lambda mac: seq.pop(0) if len(seq) > 1 else seq[0]
        hs.reconnect = lambda mac: calls.__setitem__("reconnect", calls["reconnect"] + 1)
        hs.desktop_audio_conflict = lambda: None
        return saved, calls

    def _restore(self, hs, saved):
        hs.available_profiles, hs.reconnect, hs.desktop_audio_conflict = saved

    def test_resolve_profile_reconnects_then_falls_back(self):
        import gigi.hardware.headset as hs

        st = {"mac": self.MAC, "mode": "talk"}
        saved, calls = self._patch(hs, [{"sco", "a2dp"}])
        try:
            self.assertEqual(hs.resolve_profile(st), ("sco", ""))
            self.assertEqual(calls["reconnect"], 0)
        finally:
            self._restore(hs, saved)
        saved, calls = self._patch(hs, [set(), {"sco"}])            # missing until reconnect
        try:
            self.assertEqual(hs.resolve_profile(st)[0], "sco")
            self.assertEqual(calls["reconnect"], 1)
        finally:
            self._restore(hs, saved)
        saved, calls = self._patch(hs, [{"a2dp"}])                  # no call audio on this robot
        try:
            profile, note = hs.resolve_profile(st)
            self.assertEqual(profile, "a2dp")
            self.assertIn("microphone", note)
        finally:
            self._restore(hs, saved)
        saved, calls = self._patch(hs, [set()])                     # nothing at all
        try:
            profile, note = hs.resolve_profile(st)
            self.assertIsNone(profile)
            self.assertIn("Connect again", note)
        finally:
            self._restore(hs, saved)
        saved, calls = self._patch(hs, [None])                      # cannot list -> just try
        try:
            self.assertEqual(hs.resolve_profile(st), ("sco", ""))
        finally:
            self._restore(hs, saved)

    def test_test_sound_retries_after_pcm_not_found(self):
        import gigi.hardware.headset as hs

        os.environ["GIGI_HEADSET_DIR"] = tempfile.mkdtemp()
        results = [b"ALSA lib bluealsa-pcm.c:897:(_snd_pcm_bluealsa_open) Couldn't get BlueALSA PCM: PCM not found", b""]

        class Proc:
            def __init__(self, err):
                self.returncode = 1 if err else 0
                self.err = err

            def communicate(self, timeout=None):
                return b"", self.err

        saved, calls = self._patch(hs, [None])
        saved2 = (hs.bluealsa_running, hs.shutil.which, hs._play)
        try:
            hs.save_state({"mac": self.MAC, "mode": "talk", "enabled": True})
            hs.bluealsa_running = lambda: True
            hs.shutil.which = lambda name: "/usr/bin/" + name
            hs._play = lambda st, path: Proc(results.pop(0))
            out = hs.test_sound()
            self.assertTrue(out["ok"], out)
            self.assertEqual(calls["reconnect"], 1)
            self.assertEqual(hs.load_state()["active_profile"], "sco")
        finally:
            self._restore(hs, saved)
            hs.bluealsa_running, hs.shutil.which, hs._play = saved2
            del os.environ["GIGI_HEADSET_DIR"]

    def test_no_headset_mic_without_call_audio(self):
        import gigi.hardware.headset as hs

        os.environ["GIGI_HEADSET_DIR"] = tempfile.mkdtemp()
        try:
            hs.save_state({"mac": self.MAC, "mode": "talk", "enabled": True, "active_profile": "a2dp"})
            self.assertIsNone(hs.headset_input_index())
            self.assertIn("PROFILE=a2dp", hs.output_device(hs.active()))
            hs.update(mode="listen")
            self.assertNotIn("active_profile", hs.load_state())       # re-checked after a mode change
        finally:
            del os.environ["GIGI_HEADSET_DIR"]

    def _fake_arecord(self, body):
        d = tempfile.mkdtemp()
        path = Path(d) / "arecord"
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o755)
        return d

    def test_airpods_microphone_feeds_hearing(self):
        import gigi.hardware.headset as hs
        hs._last_mic_reconnect = __import__("time").time()       # no real reconnects in tests

        os.environ["GIGI_HEADSET_DIR"] = tempfile.mkdtemp()
        old_path = os.environ["PATH"]
        # Fake arecord: prints its arguments to a file, then streams silence.
        bindir = self._fake_arecord('echo "$@" > "$(dirname "$0")/args"; exec cat /dev/zero')
        os.environ["PATH"] = bindir + os.pathsep + old_path
        try:
            hs.save_state({"mac": self.MAC, "name": "AirPods", "mode": "talk", "enabled": True,
                           "active_profile": "sco"})
            blocks = []
            stream = hs.open_input_stream(48000, lambda data, n, t, st: blocks.append((data.shape, data.dtype)),
                                          blocksize=1024, probe_seconds=0.2)
            self.assertIsNotNone(stream)
            with stream:
                deadline = __import__("time").time() + 2
                while len(blocks) < 3 and __import__("time").time() < deadline:
                    __import__("time").sleep(0.02)
            self.assertGreaterEqual(len(blocks), 3)
            self.assertEqual(blocks[0], ((1024, 1), np.dtype("int16")))
            args = (Path(bindir) / "args").read_text()
            self.assertIn(f"bluealsa:DEV={self.MAC},PROFILE=sco", args)
            self.assertIn("-r 48000", args)
            self.assertFalse(stream.active)
            # "Hear only" (A2DP) has no microphone: nothing from the AirPods.
            hs.save_state({"mac": self.MAC, "mode": "listen", "enabled": True, "active_profile": "a2dp"})
            self.assertIsNone(hs.open_input_stream(48000, lambda *a: None, probe_seconds=0.1))
        finally:
            os.environ["PATH"] = old_path
            del os.environ["GIGI_HEADSET_DIR"]

    def test_mic_retried_after_a_stereo_only_connection(self):
        import gigi.hardware.headset as hs
        hs._last_mic_reconnect = __import__("time").time()
        os.environ["GIGI_HEADSET_DIR"] = tempfile.mkdtemp()
        old_path = os.environ["PATH"]
        os.environ["PATH"] = self._fake_arecord("exec cat /dev/zero") + os.pathsep + old_path
        try:
            # Connected at boot before the AirPods were ready: "a2dp" was recorded.
            hs.save_state({"mac": self.MAC, "mode": "talk", "enabled": True, "active_profile": "a2dp"})
            stream = hs.open_input_stream(48000, lambda *a: None, blocksize=512, probe_seconds=0.1)
            self.assertIsNotNone(stream)
            stream.close()
            self.assertEqual(hs.load_state()["active_profile"], "sco")
        finally:
            os.environ["PATH"] = old_path
            del os.environ["GIGI_HEADSET_DIR"]

    def test_robot_microphone_never_used(self):
        import gigi.hardware.headset as hs
        os.environ["GIGI_HEADSET_DIR"] = tempfile.mkdtemp()
        try:
            self.assertTrue(hs.airpods_only())                    # default: AirPods only
            os.environ["GUIDER_MIC"] = "any"
            self.assertFalse(hs.airpods_only())
        finally:
            os.environ.pop("GUIDER_MIC", None)
            del os.environ["GIGI_HEADSET_DIR"]
        src = (PROJECT_ROOT / "src/gigi/perception/hearing.py").read_text()
        body = src[src.index("def _open_input_stream"):]
        self.assertLess(body.index("_headset.airpods_only()"), body.index("sd.InputStream("))

    def test_airpods_microphone_falls_back_when_unavailable(self):
        import gigi.hardware.headset as hs
        hs._last_mic_reconnect = __import__("time").time()

        os.environ["GIGI_HEADSET_DIR"] = tempfile.mkdtemp()
        old_path = os.environ["PATH"]
        os.environ["PATH"] = self._fake_arecord('echo "PCM not found" >&2; exit 1') + os.pathsep + old_path
        try:
            hs.save_state({"mac": self.MAC, "mode": "talk", "enabled": True, "active_profile": "sco"})
            self.assertIsNone(hs.open_input_stream(48000, lambda *a: None, probe_seconds=0.3))
        finally:
            os.environ["PATH"] = old_path
            del os.environ["GIGI_HEADSET_DIR"]

    def test_mic_test_records_and_reports_level(self):
        import gigi.hardware.headset as hs

        os.environ["GIGI_HEADSET_DIR"] = tempfile.mkdtemp()
        old_path = os.environ["PATH"]
        # Fake arecord writes a WAV with a loud tone to its last argument.
        script = ('python3 -c "import sys,wave,struct,math;w=wave.open(sys.argv[-1],\'wb\');w.setnchannels(1);'
                  'w.setsampwidth(2);w.setframerate(16000);'
                  'w.writeframes(b\'\'.join(struct.pack(\'<h\',int(12000*math.sin(i/5))) for i in range(16000)))" "$@"')
        os.environ["PATH"] = self._fake_arecord(script) + os.pathsep + old_path
        saved = (hs.bluealsa_running, hs.resolve_profile, hs._play)
        played = []
        try:
            hs.bluealsa_running = lambda: True
            hs.resolve_profile = lambda st, allow_reconnect=True: ("sco", "")
            hs._play = lambda st, path: (played.append(path), type("P", (), {"communicate": lambda self, timeout=None: (b"", b"")})())[1]
            hs.save_state({"mac": self.MAC, "mode": "listen", "enabled": True})
            self.assertIn("Talk & hear", hs.mic_test(seconds=1)["message"])
            hs.save_state({"mac": self.MAC, "mode": "talk", "enabled": True})
            out = hs.mic_test(seconds=1, path=str(Path(tempfile.mkdtemp()) / "m.wav"))
            self.assertTrue(out["ok"], out)
            self.assertGreater(out["level"], 30)
            self.assertEqual(len(played), 1)                  # played back to the AirPods
            self.assertEqual(hs.load_state()["active_profile"], "sco")
        finally:
            hs.bluealsa_running, hs.resolve_profile, hs._play = saved
            os.environ["PATH"] = old_path
            del os.environ["GIGI_HEADSET_DIR"]

    def test_hearing_uses_the_headset_stream_first(self):
        src = (PROJECT_ROOT / "src/gigi/perception/hearing.py").read_text()
        i = src.index("def _open_input_stream")
        body = src[i:i + 3000]
        self.assertLess(body.index("_headset.open_input_stream"), body.index("sd.InputStream("))


class TestDialogue(unittest.TestCase):
    def test_intents(self):
        cases = {
            "Gigi, take me to the door please": ("navigate", "door"),
            "where is the kitchen": ("navigate", "kitchen"),
            "I want to go to the exit": ("navigate", "exit"),
            "what do you see?": ("describe", ""),
            "stop": ("stop", ""),
            "help me I fell": ("help", ""),
            "keep going": ("resume", ""),
            "goodbye": ("quit", ""),
            "tell me a joke": ("chat", ""),
        }
        for text, (name, target) in cases.items():
            intent = parse_intent(text)
            self.assertEqual((intent.name, intent.target), (name, target), text)

    def test_decisions(self):
        self.assertEqual(parse_decision("yes let's cross"), "yes")
        self.assertEqual(parse_decision("no, wait"), "no")
        self.assertEqual(parse_decision("let's wait here"), "no")
        self.assertIsNone(parse_decision("banana"))

    def test_describe_scene(self):
        text = describe_scene([det("chair", 0.1, 0.5, 0.2, 0.2), det("door", 0.5, 0.5, 0.3, 0.6)])
        self.assertIn("a door in front of you", text)
        self.assertIn("a chair on your left", text)


class TestFeedback(unittest.TestCase):
    def test_no_feedback_motor_left(self):
        import gigi.guide.feedback as fb

        for name in ("AlertMotor", "PATTERNS", "_L298NDriver", "_ServoBuzzDriver"):
            self.assertFalse(hasattr(fb, name), name)

    def test_pat_and_tap_sequences_use_right_arm(self):
        pat = pat_sequence("right_elbow", 3, "right_shoulder", "pat")
        tap = pat_sequence("right_elbow", 3, "right_shoulder", "tap")
        self.assertEqual(len([f for f in pat if f["motors"].get("right_elbow") == 0.35]), 3)
        self.assertEqual(len([f for f in tap if f["motors"].get("right_elbow") == 0.5]), 3)
        self.assertLess(tap[-1]["time"], pat[-1]["time"])   # taps are quicker
        for seq in (pat, tap):
            self.assertEqual(seq[-1]["motors"], {"right_elbow": 0.0, "right_shoulder": 0.0})
            joints = {j for f in seq for j in f["motors"]}
            self.assertEqual(joints, {"right_elbow", "right_shoulder"})
        h = HandFeedback(None)
        h.pat()
        h.tap()
        self.assertEqual([k for k, _ in h.history], ["pat", "tap"])
        with self.assertRaises(ValueError):
            h.gesture("buzz")

    def test_hello_wave_is_left_arm(self):
        import runpy

        g = runpy.run_path(str(PROJECT_ROOT / "src/gigi/expression/gesture_definitions.py"))["BASIC_GESTURES"]
        joints = {j for f in g["wave_hello"] for j in f["motors"]}
        self.assertEqual(joints, {"left_shoulder", "left_elbow"})
        self.assertEqual({j for f in g["wave_right"] for j in f["motors"]}, {"right_shoulder", "right_elbow"})

    def test_pat_uses_movement_when_calibrated(self):
        class Mv:
            is_calibrated = True
            seqs = []

            def move_sequence(self, seq):
                self.seqs.append(seq)

        mv = Mv()
        HandFeedback(mv).pat(wait=True)
        self.assertEqual(len(mv.seqs), 1)


class TestSessionFlow(unittest.TestCase):
    def run_ticks(self, session, n):
        for _ in range(n):
            session.step_perception_once()
            session.tick()

    def test_conversation_guide_and_pat_on_arrival(self):
        frames = [[det("door", 0.8, 0.5, 0.1, 0.2)]] * 2 + [[det("door", 0.5, 0.5, 0.5, 0.6)]] * 4
        session, sio = make_session(frames, replies=["take me to the door"])
        session.start()
        self.assertEqual(session.state, "conversation")
        session.tick()  # hears the request
        self.assertEqual(session.state, "guiding")
        self.run_ticks(session, 6)
        self.assertEqual(session.state, "arrived")          # waits for the person's answer
        self.assertEqual(hand_kinds(session), ["pat"])
        self.assertTrue(any("Lesgooooo!! We reached the door" in s for s in sio.spoken))
        self.assertTrue(any(s.startswith("Turn") for s in sio.spoken))
        session.shutdown()

    def test_stop_sign_triggers_decision_phase(self):
        frames = [[det("stop sign", 0.5, 0.4, 0.1, 0.1), det("door", 0.9, 0.5, 0.1, 0.2)]]
        session, sio = make_session(frames, replies=["yes"])
        session.start(target="door")
        self.run_ticks(session, 1)
        self.assertEqual(hand_kinds(session), [])       # stop sign = alert -> "Stop! Stop! Stop!", no arm
        self.assertEqual(session.state, "guiding")
        self.assertTrue(any("stop sign" in s.lower() for s in sio.spoken))
        self.assertTrue(any(s.startswith("Stop! Stop! Stop! Stop sign") for s in sio.spoken))
        session.shutdown()

    def test_decision_no_pauses_and_emergency_from_vehicle(self):
        frames = [[det("car", 0.5, 0.5, 0.6, 0.6), det("traffic light", 0.2, 0.2, 0.08, 0.1)]]
        session, sio = make_session(frames, replies=["no"])
        session.start(target="door")
        self.run_ticks(session, 1)
        self.assertEqual(hand_kinds(session), [])
        self.assertTrue(any(s.startswith("Stop! Stop! Stop!") for s in sio.spoken))
        session.shutdown()

        frames = [[det("traffic light", 0.2, 0.2, 0.08, 0.1)]]
        session, _ = make_session(frames, replies=["no"])
        session.start(target="door")
        self.run_ticks(session, 1)
        self.assertEqual(session.state, "paused")
        session.shutdown()

    def test_help_intent_no_arm_tap(self):
        session, sio = make_session([[]], replies=["help"])
        session.start()
        session.tick()
        self.assertNotIn("tap", hand_kinds(session))
        self.assertTrue(any("help" in s.lower() for s in sio.spoken))
        session.shutdown()

    def test_app_control_queue(self):
        session, sio = make_session([[]])
        session.start()
        append_control({"action": "set_target", "target": "kitchen"}, session.control.path)
        append_control({"action": "pat"}, session.control.path)
        append_control({"action": "warn"}, session.control.path)
        session.tick()
        self.assertEqual(session.state, "guiding")
        self.assertEqual(session.target_name, "kitchen")
        self.assertEqual(hand_kinds(session), ["pat"])         # "warn" = voice only
        self.assertIn("Stop! Stop! Stop!", sio.spoken)
        append_control({"action": "stop"}, session.control.path)
        session.tick()
        self.assertTrue(session._stop.is_set())
        session.shutdown()

    def test_events_are_emitted_as_prefixed_json(self):
        buf = io.StringIO()
        rep = EventReporter(stream=buf, status_file=Path(_TMP) / "s.json")
        rep.emit("hazard", label="stop sign", severity="alert")
        line = buf.getvalue().strip()
        ev = parse_event_line(line)
        self.assertEqual(ev["event"], "hazard")
        self.assertIsNone(parse_event_line("ordinary log line"))
        self.assertTrue(rep.write_status({"state": "guiding"}, force=True))
        self.assertEqual(json.loads((Path(_TMP) / "s.json").read_text())["state"], "guiding")


class TestConfigAndDaemon(unittest.TestCase):
    def test_config_roundtrip_and_merge(self):
        cfg = GuideConfig().merged({"target": "door", "pat_motor": "right_elbow", "bogus": 1})
        save_guide_config(cfg)
        loaded = load_guide_config()
        self.assertEqual(loaded.target, "door")
        self.assertEqual(loaded.pat_motor, "right_elbow")
        # Settings saved by the old version (with alert_motor) still load.
        self.assertEqual(GuideConfig.from_dict({"alert_motor": {"type": "l298n"}, "target": "x"}).target, "x")

    def test_cold_start_resets_every_parameter(self):
        from gigi.guide.config import cold_start_config, cold_start_enabled

        save_guide_config(GuideConfig().merged({"target": "door", "arrival_area": 0.4,
                                                }))
        self.assertTrue(cold_start_enabled())
        cfg = cold_start_config()
        self.assertEqual(cfg.to_dict(), GuideConfig().to_dict())
        self.assertEqual(load_guide_config().to_dict(), GuideConfig().to_dict())
        os.environ["GIGI_GUIDE_KEEP_SETTINGS"] = "1"
        try:
            self.assertFalse(cold_start_enabled())
        finally:
            del os.environ["GIGI_GUIDE_KEEP_SETTINGS"]

    def test_robot_name_is_guider_we(self):
        from gigi.guide.dialogue import ROBOT_NAME, GuideDialogue

        self.assertEqual(ROBOT_NAME, "Guider-We")
        self.assertIn("Where should I take you?", GuideDialogue.greeting())
        self.assertEqual(parse_intent("hey guider, take me to the door").target, "door")

    def test_daemon_guide_commands(self):
        import gigi.core.daemon as daemon

        sent = []
        original = daemon.send_to_active_client
        daemon.send_to_active_client = sent.append
        try:
            daemon.process_command_line(json.dumps({"command": "guide_config", "config": {"target": "stairs"}}))
            self.assertEqual(sent[-1]["status"], "guide_config")
            self.assertEqual(sent[-1]["config"]["target"], "stairs")
            daemon.process_command_line(json.dumps({"command": "guide_status"}))
            self.assertEqual(sent[-1]["status"], "guide_status")
            self.assertFalse(sent[-1]["running"])
            daemon.process_command_line(json.dumps({"command": "guide_control", "action": "set_target", "target": "door"}))
            self.assertEqual(sent[-1]["status"], "error")
            self.assertEqual(daemon._parse_guide_event('@@GIGI_GUIDE {"event": "pat"}'), {"event": "pat"})
        finally:
            daemon.send_to_active_client = original

    def test_guide_mode_is_discoverable(self):
        from gigi.core.daemon import scan_files

        demos, _, _ = scan_files()
        self.assertIn("guide_mode", demos)
        self.assertIn("guide", demos)


if __name__ == "__main__":
    unittest.main()


class TestTwoDoorsOfflineAndSuccess(unittest.TestCase):
    def run_ticks(self, session, n):
        for _ in range(n):
            session.step_perception_once()
            session.tick()

    def test_two_doors_first_door_then_next_door(self):
        # Two doors: the near one (left, bigger) and a far one (right).
        both = [det("door", 0.3, 0.5, 0.15, 0.3), det("door", 0.8, 0.5, 0.05, 0.1)]
        near = [det("door", 0.5, 0.5, 0.5, 0.6), det("door", 0.85, 0.5, 0.05, 0.1)]
        passed = [det("door", 0.5, 0.5, 0.9, 0.95)]          # the first door, still filling the picture
        nxt = [det("door", 0.5, 0.5, 0.5, 0.6)]              # the next door, reached
        frames = [both] * 2 + [near] * 3 + [passed] * 3 + [nxt] * 4
        session, sio = make_session(frames, replies=[])
        session.start(target="door")
        self.run_ticks(session, 5)
        self.assertTrue(any("I can see 2 doors" in s and "first door" in s for s in sio.spoken), sio.spoken)
        self.assertTrue(any("Lesgooooo!! We reached the first door" in s for s in sio.spoken), sio.spoken)
        self.assertEqual(session.state, "guiding")          # carries on to the next door
        self.assertEqual(session.navigator.leg, 2)
        self.run_ticks(session, 7)
        self.assertEqual(session.state, "arrived")
        self.assertEqual(sio.sounds.count("success"), 2)
        self.assertTrue(any("We reached the last door" in s for s in sio.spoken), sio.spoken)
        session.shutdown()

    def test_follows_first_door_not_jumping(self):
        nav = Navigator(resolve_target("door"), 0.15, 0.16, 2)
        nav.update([det("door", 0.3, 0.5, 0.15, 0.3), det("door", 0.8, 0.5, 0.1, 0.2)])
        # Now the far door looks a bit bigger for one frame: keep following the first one.
        u = nav.update([det("door", 0.3, 0.5, 0.12, 0.25), det("door", 0.8, 0.5, 0.15, 0.3)])
        self.assertLess(u.offset, 0)

    def test_offline_message_after_entering_guide_mode(self):
        session, sio = make_session([[]])
        session.start()
        i = sio.spoken.index("Entered guide mode.")
        self.assertIn("offline mode", sio.spoken[i + 1])
        self.assertIn("local planner", sio.spoken[i + 1])
        self.assertIn("Where should I take you", " ".join(sio.spoken[i + 2:]))
        session.shutdown()

    def test_planner_message_online(self):
        from gigi.guide.session import planner_message
        self.assertIn("online", planner_message(True))
        self.assertIn("Connect me to the internet", planner_message(False))

    def test_success_chime_file(self):
        from gigi.guide import sounds
        path = sounds.success_wav(os.path.join(_TMP, "chime.wav"))
        self.assertTrue(1.0 > sounds.duration(path) > 0.5)
        self.assertGreater(int(np.abs(sounds.success_samples()).max()), 5000)


class TestQuietWhileSpeaking(unittest.TestCase):
    def test_detector_rests_while_the_robot_talks(self):
        import time as _t
        session, sio = make_session([[]], fps=50.0, idle_fps=50.0, skip_static_frames=False)
        talking = threading.Event()
        counts = {}

        def slow_say(text):
            sio.spoken.append(text)
            if text == "long sentence":
                talking.set()
                before = session.detector.i
                _t.sleep(0.4)
                counts["during"] = session.detector.i - before

        sio.say = slow_say
        session.start()
        _t.sleep(0.2)
        session.say("long sentence")
        self.assertTrue(talking.is_set())
        self.assertLessEqual(counts["during"], 1)            # at most the frame already in progress
        before = session.detector.i
        _t.sleep(0.3)
        self.assertGreater(session.detector.i - before, 2)   # detection runs again afterwards
        session.shutdown()

    def test_default_speaker_volume_is_lower(self):
        from gigi.guide.session import limit_power
        saved = os.environ.pop("GUIDER_SPEAKER_VOLUME", None)
        try:
            limit_power("all")
            self.assertEqual(os.environ["GUIDER_SPEAKER_VOLUME"], "0.35")
        finally:
            os.environ.pop("GUIDER_SPEAKER_VOLUME", None)
            if saved is not None:
                os.environ["GUIDER_SPEAKER_VOLUME"] = saved


class TestCpuSpeedCapAndFastHearing(unittest.TestCase):
    def fake_sysfs(self):
        root = tempfile.mkdtemp()
        for pol, mx, avail in (("policy0", 1800000, "408000 1008000 1416000 1800000"),
                               ("policy4", 2400000, "408000 1200000 1800000 2208000 2400000"),
                               ("policy6", 2400000, "408000 1200000 1800000 2208000 2400000")):
            d = os.path.join(root, pol)
            os.makedirs(d)
            for name, val in (("scaling_max_freq", mx), ("scaling_cur_freq", mx),
                              ("scaling_available_frequencies", avail)):
                with open(os.path.join(d, name), "w") as fh:
                    fh.write(str(val))
        return root

    def read(self, root, pol):
        with open(os.path.join(root, pol, "scaling_max_freq")) as fh:
            return int(fh.read())

    def test_fast_cores_capped_and_restored(self):
        from gigi.guide.session import cap_cpu_frequency, cpu_speed_text, restore_cpu_frequency
        root = self.fake_sysfs()
        done = cap_cpu_frequency("1800", root)
        self.assertEqual(set(done), {"policy4", "policy6"})          # A55 cores already at 1.8 GHz
        self.assertEqual(self.read(root, "policy4"), 1800000)
        self.assertIn("MHz", cpu_speed_text(root))
        restore_cpu_frequency()
        self.assertEqual(self.read(root, "policy6"), 2400000)

    def test_cap_off(self):
        from gigi.guide.session import cap_cpu_frequency
        root = self.fake_sysfs()
        self.assertEqual(cap_cpu_frequency("off", root), {})
        self.assertEqual(self.read(root, "policy4"), 2400000)

    def test_quicker_end_of_speech(self):
        self.assertLessEqual(GuideConfig().end_of_speech, 0.8)

    def test_whisper_short_sentence_is_greedy_without_timestamps(self):
        from gigi.perception import hearing as hm
        calls = {}

        class Seg:
            text = " take me to the door"

        class Model:
            def transcribe(self, audio, **kw):
                calls.update(kw)
                return [Seg()], None

        h = hm.Hearing.__new__(hm.Hearing)
        h.model, h.use_rknn, h.verbose = Model(), False, False
        h.last_segment_words = []
        h._fast_decode = True
        text = h.transcribe_with_dedup(np.zeros(16000, dtype=np.float32), language="en")
        self.assertEqual(text, "take me to the door")
        self.assertEqual(calls["beam_size"], 1)
        self.assertFalse(calls["word_timestamps"])
        self.assertFalse(calls["vad_filter"])
