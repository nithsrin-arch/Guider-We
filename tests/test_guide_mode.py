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
from gigi.guide.feedback import AlertMotor, PatController, pat_sequence  # noqa: E402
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


def make_session(frames, replies=(), **cfg_overrides):
    cfg = GuideConfig.from_dict({"arrival_frames": 2, "speak_interval": 0.0, "listen_timeout": 0.01,
                                 "decision_timeout": 0.2, **cfg_overrides})
    sio = FakeIO(replies)
    reporter = EventReporter(stream=io.StringIO(), status_file=Path(_TMP) / "status_test.json")
    session = GuideSession(sio, cfg, detector=FakeDetector(frames), reporter=reporter,
                           control=ControlQueue(Path(_TMP) / "control_test.jsonl"), simulate_motors=True)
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
        self.assertTrue(hz.message.startswith("Stop!"))

    def test_close_person_is_voice_only_and_motor_off_by_default(self):
        hz = HazardAssessor().assess([det("person", 0.5, 0.5, 0.6, 0.8)], now=0)
        self.assertIsNotNone(hz)
        self.assertFalse(hz.buzz)
        self.assertEqual(GuideConfig().alert_motor.type, "none")
        session, _ = make_session([[det("person", 0.5, 0.5, 0.6, 0.8)]])
        session.start(target="door")
        session.step_perception_once()
        session.tick()
        self.assertNotIn("alert", session.feedback.alert.history)
        session.shutdown()

    def test_small_or_ignored_objects(self):
        a = HazardAssessor()
        self.assertIsNone(a.assess([det("car", 0.5, 0.5, 0.05, 0.05)], now=0))
        self.assertIsNone(a.assess([det("stairs", 0.5, 0.5, 0.5, 0.5)], now=0, ignore_labels={"stairs"}))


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
    def test_alert_motor_priority(self):
        m = AlertMotor(simulate=True)
        self.assertTrue(m.play("alert"))
        self.assertTrue(m.play("emergency"))         # pre-empts
        self.assertFalse(m.play("arrived"))          # dropped while emergency plays
        m.stop()
        self.assertEqual(m.history, ["alert", "emergency"])
        with self.assertRaises(ValueError):
            m.play("disco")

    def test_pat_sequence_and_sim(self):
        seq = pat_sequence("right_elbow", 3, "right_shoulder")
        taps = [f for f in seq if f["motors"].get("right_elbow") == 0.35]
        self.assertEqual(len(taps), 3)
        self.assertEqual(seq[-1]["motors"], {"right_elbow": 0.0, "right_shoulder": 0.0})
        p = PatController(None)
        p.pat()
        self.assertEqual(len(p.history), 1)

    def test_pat_uses_movement_when_calibrated(self):
        class Mv:
            is_calibrated = True
            seqs = []

            def move_sequence(self, seq):
                self.seqs.append(seq)

        mv = Mv()
        PatController(mv).pat(wait=True)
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
        self.assertEqual(len(session.feedback.pat_ctrl.history), 1)
        self.assertIn("arrived", session.feedback.alert.history)
        self.assertTrue(any("We made it" in s for s in sio.spoken))
        self.assertTrue(any(s.startswith("Turn") for s in sio.spoken))
        session.shutdown()

    def test_stop_sign_triggers_decision_phase(self):
        frames = [[det("stop sign", 0.5, 0.4, 0.1, 0.1), det("door", 0.9, 0.5, 0.1, 0.2)]]
        session, sio = make_session(frames, replies=["yes"])
        session.start(target="door")
        self.run_ticks(session, 1)
        self.assertEqual(session.feedback.alert.history[:2], ["alert", "decision"])
        self.assertIn("confirm", session.feedback.alert.history)
        self.assertEqual(session.state, "guiding")
        self.assertTrue(any("stop sign" in s.lower() for s in sio.spoken))
        session.shutdown()

    def test_decision_no_pauses_and_emergency_from_vehicle(self):
        frames = [[det("car", 0.5, 0.5, 0.6, 0.6), det("traffic light", 0.2, 0.2, 0.08, 0.1)]]
        session, _ = make_session(frames, replies=["no"])
        session.start(target="door")
        self.run_ticks(session, 1)
        self.assertEqual(session.feedback.alert.history[0], "emergency")
        session.shutdown()

        frames = [[det("traffic light", 0.2, 0.2, 0.08, 0.1)]]
        session, _ = make_session(frames, replies=["no"])
        session.start(target="door")
        self.run_ticks(session, 1)
        self.assertEqual(session.state, "paused")
        session.shutdown()

    def test_help_intent_fires_emergency_motor(self):
        session, sio = make_session([[]], replies=["help"])
        session.start()
        session.tick()
        self.assertIn("emergency", session.feedback.alert.history)
        self.assertTrue(any("help" in s.lower() for s in sio.spoken))
        session.shutdown()

    def test_app_control_queue(self):
        session, sio = make_session([[]])
        session.start()
        append_control({"action": "set_target", "target": "kitchen"}, session.control.path)
        append_control({"action": "pat"}, session.control.path)
        append_control({"action": "cue", "pattern": "alert"}, session.control.path)
        session.tick()
        self.assertEqual(session.state, "guiding")
        self.assertEqual(session.target_name, "kitchen")
        self.assertEqual(len(session.feedback.pat_ctrl.history), 1)
        self.assertIn("alert", session.feedback.alert.history)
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
        cfg = GuideConfig().merged({"target": "door", "alert_motor": {"type": "none"}, "bogus": 1})
        save_guide_config(cfg)
        loaded = load_guide_config()
        self.assertEqual(loaded.target, "door")
        self.assertEqual(loaded.alert_motor.type, "none")
        self.assertEqual(loaded.alert_motor.in1, 10)

    def test_cold_start_resets_every_parameter(self):
        from gigi.guide.config import cold_start_config, cold_start_enabled

        save_guide_config(GuideConfig().merged({"target": "door", "arrival_area": 0.4,
                                                "alert_motor": {"type": "none"}}))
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
