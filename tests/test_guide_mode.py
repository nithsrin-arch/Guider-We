"""Tests for camera guide mode (gigi.guide) - runs without camera, mic or motors."""

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

_TMP = tempfile.mkdtemp(prefix="gigi_guide_test_")
os.environ["GIGI_GUIDE_DIR"] = _TMP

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
                                 "decision_timeout": 0.2, **cfg_overrides})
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
        nav = Navigator(TargetSpec("door", {"door"}), arrival_area=0.16, arrival_frames=2, smoothing=1.0)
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
        self.assertTrue(any("right in front of you" in s for s in sio.spoken))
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
        orig = (sess.microphone_available, sess.select_stt, sess.apply_stt)
        sess.microphone_available = lambda: True  # mic "listed" but opening it fails
        sess.select_stt = lambda pref="auto": "npu"
        sess.apply_stt = lambda choice: None
        try:
            io_ = sess.GigiRobotIO()
        finally:
            sess.microphone_available, sess.select_stt, sess.apply_stt = orig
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
        notices = [s for s in sio.spoken if "no microphone" in s]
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

    def test_select_stt_prefers_npu_then_vosk_never_whisper(self):
        import importlib.util
        import gigi.core.config as core_cfg
        import gigi.guide.session as sess

        tmp = Path(tempfile.mkdtemp())
        saved = (core_cfg.RESOURCES_DIR, core_cfg.USE_NPU_TRANSCRIPTION, importlib.util.find_spec)
        have = set()
        importlib.util.find_spec = lambda name, *a: object() if name in have else None
        core_cfg.RESOURCES_DIR = tmp
        try:
            core_cfg.USE_NPU_TRANSCRIPTION = True
            self.assertEqual(sess.select_stt(), "off")
            have.add("vosk")
            (tmp / "vosk-model-small-en-us-0.15" / "am").mkdir(parents=True)
            self.assertEqual(sess.select_stt(), "vosk")
            have.add("rknnlite")
            (tmp / "sense-voice-encoder.rknn").write_bytes(b"x")
            self.assertEqual(sess.select_stt(), "npu")
            self.assertEqual(sess.select_stt("vosk"), "vosk")
            self.assertEqual(sess.select_stt("whisper"), "whisper")
        finally:
            core_cfg.RESOURCES_DIR, core_cfg.USE_NPU_TRANSCRIPTION, importlib.util.find_spec = saved

    def test_guide_vocabulary_covers_commands(self):
        from gigi.guide.dialogue import guide_vocabulary

        vocab = set(guide_vocabulary())
        for w in ("take", "me", "to", "door", "stairs", "stop", "help", "yes", "no", "what", "see", "[unk]"):
            self.assertIn(w, vocab)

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
        self.assertEqual(session.state, "conversation")
        self.assertEqual(hand_kinds(session), ["pat"])
        self.assertTrue(any("We made it" in s for s in sio.spoken))
        self.assertTrue(any(s.startswith("Turn") for s in sio.spoken))
        session.shutdown()

    def test_stop_sign_triggers_decision_phase(self):
        frames = [[det("stop sign", 0.5, 0.4, 0.1, 0.1), det("door", 0.9, 0.5, 0.1, 0.2)]]
        session, sio = make_session(frames, replies=["yes"])
        session.start(target="door")
        self.run_ticks(session, 1)
        self.assertEqual(hand_kinds(session), ["tap"])  # stop sign = alert -> right-hand tap
        self.assertEqual(session.state, "guiding")
        self.assertTrue(any("stop sign" in s.lower() for s in sio.spoken))
        session.shutdown()

    def test_decision_no_pauses_and_emergency_from_vehicle(self):
        frames = [[det("car", 0.5, 0.5, 0.6, 0.6), det("traffic light", 0.2, 0.2, 0.08, 0.1)]]
        session, sio = make_session(frames, replies=["no"])
        session.start(target="door")
        self.run_ticks(session, 1)
        self.assertEqual(hand_kinds(session)[0], "tap")
        self.assertTrue(any(s.startswith("Stop! Stop! Stop!") for s in sio.spoken))
        session.shutdown()

        frames = [[det("traffic light", 0.2, 0.2, 0.08, 0.1)]]
        session, _ = make_session(frames, replies=["no"])
        session.start(target="door")
        self.run_ticks(session, 1)
        self.assertEqual(session.state, "paused")
        session.shutdown()

    def test_help_intent_taps(self):
        session, sio = make_session([[]], replies=["help"])
        session.start()
        session.tick()
        self.assertIn("tap", hand_kinds(session))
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
        self.assertEqual(hand_kinds(session), ["pat", "tap"])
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
        self.assertIn("Guider-We", GuideDialogue.greeting())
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
