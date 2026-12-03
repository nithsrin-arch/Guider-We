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

export interface RobotFile {
  path: string;
  content: string;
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
];
