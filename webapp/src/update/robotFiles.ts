/**
 * Robot-side files of the Guide Mode update, bundled into the website at build
 * time straight from this repository (../../../ = Guider-We root), so the site
 * can install them on the robot over Bluetooth without the robot needing
 * internet. Keep this list in sync with the files Guide Mode changes.
 */
import f0 from '../../../docs/GUIDE_MODE.md?raw';
import f1 from '../../../pyproject.toml?raw';
import f2 from '../../../src/gigi/activities/guide_mode/__init__.py?raw';
import f3 from '../../../src/gigi/activities/guide_mode/guide_mode.py?raw';
import f4 from '../../../src/gigi/core/daemon.py?raw';
import f5 from '../../../src/gigi/guide/__init__.py?raw';
import f6 from '../../../src/gigi/guide/config.py?raw';
import f7 from '../../../src/gigi/guide/detector.py?raw';
import f8 from '../../../src/gigi/guide/dialogue.py?raw';
import f9 from '../../../src/gigi/guide/events.py?raw';
import f10 from '../../../src/gigi/guide/feedback.py?raw';
import f11 from '../../../src/gigi/guide/navigator.py?raw';
import f12 from '../../../src/gigi/guide/session.py?raw';
import f13 from '../../../tests/test_guide_mode.py?raw';
import f14 from '../../../tools/train_guide_vision.py?raw';
import f15 from '../../../src/gigi/expression/gesture_definitions.py?raw';
import f16 from '../../../src/gigi/hardware/headset.py?raw';
import f17 from '../../../src/gigi/expression/speech.py?raw';
import f18 from '../../../src/gigi/expression/binocular_eyes.py?raw';
import f19 from '../../../src/gigi/expression/face_display.py?raw';
import f20 from '../../../src/gigi/expression/face_definitions.py?raw';
import f21 from '../../../tools/make_binocular_face.py?raw';
import f22 from '../../../src/gigi/perception/hearing.py?raw';
import f23 from '../../../src/gigi/guide/persona.py?raw';
import f24 from '../../../src/gigi/core/robot.py?raw';
import f25 from '../../../src/gigi/activities/alive_mode/alive_mode.py?raw';
import f26 from '../../../src/gigi/perception/vision.py?raw';
import f27 from '../../../src/gigi/guide/doors.py?raw';
import f28 from '../../../src/gigi/guide/sounds.py?raw';

// Eyes-only "guider" face frames (binary PNGs: sent as bytes, never as text).
import g1 from '../../../Assets/face/guider face.001.png?url';
import g2 from '../../../Assets/face/guider face.002.png?url';
import g3 from '../../../Assets/face/guider face.003.png?url';
import g4 from '../../../Assets/face/guider face.004.png?url';
import g5 from '../../../Assets/face/guider face.005.png?url';
import g6 from '../../../Assets/face/guider face.006.png?url';
import g7 from '../../../Assets/face/guider face.007.png?url';
import g8 from '../../../Assets/face/guider face.008.png?url';
import g9 from '../../../Assets/face/guider face.009.png?url';
import g10 from '../../../Assets/face/guider face.010.png?url';
import g11 from '../../../Assets/face/guider face.011.png?url';
import g12 from '../../../Assets/face/guider face.012.png?url';
import g13 from '../../../Assets/face/guider face.013.png?url';
import g14 from '../../../Assets/face/guider face.014.png?url';
import g15 from '../../../Assets/face/guider face.015.png?url';
const FACE_FRAMES = [g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15];

export interface RobotFile {
  path: string;
  /** Text file contents (bundled with ?raw). */
  content?: string;
  /** Binary file served by the website (bundled with ?url); fetched as bytes. */
  url?: string;
}

export const ROBOT_UPDATE_FILES: RobotFile[] = [
  { path: 'docs/GUIDE_MODE.md', content: f0 },
  { path: 'pyproject.toml', content: f1 },
  { path: 'src/gigi/activities/guide_mode/__init__.py', content: f2 },
  { path: 'src/gigi/activities/guide_mode/guide_mode.py', content: f3 },
  { path: 'src/gigi/core/daemon.py', content: f4 },
  { path: 'src/gigi/guide/__init__.py', content: f5 },
  { path: 'src/gigi/guide/config.py', content: f6 },
  { path: 'src/gigi/guide/detector.py', content: f7 },
  { path: 'src/gigi/guide/dialogue.py', content: f8 },
  { path: 'src/gigi/guide/events.py', content: f9 },
  { path: 'src/gigi/guide/feedback.py', content: f10 },
  { path: 'src/gigi/guide/navigator.py', content: f11 },
  { path: 'src/gigi/guide/session.py', content: f12 },
  { path: 'tests/test_guide_mode.py', content: f13 },
  { path: 'tools/train_guide_vision.py', content: f14 },
  { path: 'src/gigi/expression/gesture_definitions.py', content: f15 },
  { path: 'src/gigi/hardware/headset.py', content: f16 },
  { path: 'src/gigi/expression/speech.py', content: f17 },
  { path: 'src/gigi/expression/binocular_eyes.py', content: f18 },
  { path: 'src/gigi/expression/face_display.py', content: f19 },
  { path: 'src/gigi/expression/face_definitions.py', content: f20 },
  { path: 'tools/make_binocular_face.py', content: f21 },
  { path: 'src/gigi/perception/hearing.py', content: f22 },
  { path: 'src/gigi/guide/persona.py', content: f23 },
  { path: 'src/gigi/core/robot.py', content: f24 },
  { path: 'src/gigi/activities/alive_mode/alive_mode.py', content: f25 },
  { path: 'src/gigi/perception/vision.py', content: f26 },
  { path: 'src/gigi/guide/doors.py', content: f27 },
  { path: 'src/gigi/guide/sounds.py', content: f28 },
  ...FACE_FRAMES.map((url, i) => ({ path: `Assets/face/guider face.${String(i + 1).padStart(3, '0')}.png`, url })),
];
