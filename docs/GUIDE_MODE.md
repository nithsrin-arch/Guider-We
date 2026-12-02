# 🧭 Guider-We Guide Mode

Camera guidance, a right-hand pat when you arrive, a right-hand tap plus a
spoken **"Stop! Stop! Stop!"** for emergencies, and a conversation between the
robot and the person. **No extra motors** are used.

| Feature | What happens |
|---|---|
| **Camera guidance** | The robot finds the destination in its camera and says *"Turn a little left… keep going straight… almost there"*. |
| **Pat on arrival** | When the target is centred and close for a few frames, the **right arm** gives a gentle pat and the robot says *"You have reached the door!"*. |
| **Alerts** | Stop sign, traffic light, bicycle, dog, obstacle → quick **right-hand taps** + a spoken warning. |
| **Emergencies** | Vehicle or stairs right in the path, or the person says *"help"* → right-hand taps (start immediately, even while talking) + **"Stop! Stop! Stop!"** through the speaker. |
| **Decision phase** | At a stop sign, traffic light or stairs the robot asks *"Do you want to wait here, or continue carefully?"*. The person answers by voice (or the operator taps YES/NO in the app). |
| **Indoor + outdoor vision** | `Resources/guide_vision.onnx`, a YOLO11n trained on Google Open Images for 32 indoor + outdoor classes (door, stairs, stop sign, traffic light & sign, vehicles, people, furniture …). Falls back to COCO `yolo11n.onnx`. |
| **Exact locations** | Printable ArUco markers mapped to place names (`kitchen` = marker 1, `classroom` = marker 2). |
| **Conversation** | *"take me to the door"*, *"door"*, *"where is the exit"*, *"what do you see"*, *"stop"*, *"continue"*, *"help"*, *"goodbye"*. Optional LLM small talk. |
| **Arms** | Right arm = pat / tap feedback. Left arm = the hello wave at start-up. |

## State machine

```
conversation ──"take me to the door"──▶ guiding ──target close & centred──▶ arrived (right-hand pat) ──▶ conversation
     ▲                                     │  ▲
     │                     hazard w/ question│  │"yes"
     │                                     ▼  │
     └──── "continue" ◀── paused ◀──"no"/timeout── decision
"help" from anywhere ──▶ right-hand tap + spoken help ──▶ conversation
emergency hazard (any phase) ──▶ right-hand tap + "Stop! Stop! Stop! …"
```

---

## Requirements

**Hardware**

* The robot (Orange Pi 5 Pro) with **calibrated** arm servos. Without
  calibration the pat/tap are skipped but all voice warnings still work.
* USB camera pointing where the person walks. If the camera faces the person
  instead, set *Camera points → At the person* in the app (mirrors left/right).
* Speaker + microphone (already on the robot).
* **No extra feedback motor, L298N or GPIO wiring.**

**Software (on the robot)**

* This version of the code (`src/gigi/guide`, `src/gigi/activities/guide_mode`).
* `pip install onnxruntime` (recommended; OpenCV DNN is the fallback).
* The vision model `Resources/guide_vision.onnx` + `guide_vision.labels.json`.
  Without a model, guide mode still works with ArUco markers.

Bluetooth settings are **unchanged**; the new features use new JSON commands
on the existing link (`guide_status`, `guide_config`, `guide_control`).

---

## How to run this version

### 1. Update the robot

From your PC (in this repo, on branch `claude/wonderful-tesla-2065p0`):

```bash
git pull
```

```bash
ROBOT_IP=<robot-ip> python tools/sync_to_robot.py
```

This copies `src/`, `Setup/` and `docs/` and restarts `gigi-bluetooth.service`.
Or on the robot itself:

```bash
cd ~/Code/gigi && git fetch origin claude/wonderful-tesla-2065p0 && git checkout claude/wonderful-tesla-2065p0 && git pull
```

```bash
pip install onnxruntime
```

```bash
sudo systemctl restart gigi-bluetooth.service
```

### 2. Install a vision model

Quickest (stock COCO YOLO11n – includes stop sign, traffic light, cars, people, chairs…):

```bash
cd ~/Code/gigi && PYTHONPATH=src python -c "from gigi.activities.story_game.story_game import download_model_if_needed as d; print(d())"
```

Best (indoor + outdoor guide classes) – on a PC with a GPU:

```bash
pip install ultralytics
```

```bash
python tools/train_guide_vision.py openvocab
```

(no training: YOLO-World with Gigi's class list), or fine-tune YOLO11 on
indoor + outdoor datasets:

```bash
python tools/train_guide_vision.py merge --dataset ~/data/indoor_objects/data.yaml --dataset ~/data/crosswalk/data.yaml --out datasets/guide_merged
```

```bash
python tools/train_guide_vision.py train --data datasets/guide_merged/data.yaml --model yolo11n.pt --epochs 100
```

Add `--rknn` (on x86 Linux with `rknn-toolkit2`) to also build `guide_vision.rknn`
for the NPU. Then copy the outputs to the robot:

```bash
scp Resources/guide_vision.* orangepi@<robot-ip>:~/Code/gigi/Resources/
```

Check what the robot will load:

```bash
python -m gigi.guide.detector --image some_photo.jpg
```

### 3. Test the right-hand feedback (needs calibrated motors)

```bash
python -m gigi.guide.feedback test pat
```

```bash
python -m gigi.guide.feedback test tap
```

(or use the *✋ Right-hand feedback* buttons in the app's **🧭 Guide Mode** tab;
*🚨 Stop warning* there taps and says "Stop! Stop! Stop!" while guide mode runs).

### 4. Print location markers (optional)

```bash
python -m gigi.guide.detector --make-marker 1
```

Stick `marker_1.png` at the kitchen (`kitchen` = marker 1, `classroom` = marker 2;
add more places in the app settings or `data/guide/config.json`).

### 5. Start guide mode

* **From the app**: connect to Gigi (Bluetooth, as before) → **🧭 Guide Mode**
  tab → **START GUIDE MODE**, or tap a destination chip (door, exit, chair…).
* **From the robot terminal**:

```bash
python -m gigi.activities.guide_mode.guide_mode --target door
```

* **Over the existing protocol**: `{"command": "run", "name": "guide_mode"}`.

Then talk to Gigi: *"take me to the door"*. Walk/turn slowly; Gigi gives
directions, warns about hazards, asks for decisions and pats you on arrival.

### 6. Try it on a laptop without the robot

```bash
pip install -e . onnxruntime
```

```bash
GIGI_IS_ROBOT=false python -m gigi.guide.session --sim --camera 0 --text
```

```bash
GIGI_IS_ROBOT=false python -m gigi.guide.session --sim --video hallway.mp4 --say "take me to the door"
```

Speech is printed, the hand is simulated, `--text` lets you type replies.

### 7. Run the tests

```bash
python -m unittest tests/test_guide_mode.py
```

---

## App ↔ robot protocol (new commands)

| Command | Purpose |
|---|---|
| `{"command":"guide_status"}` | Current state, target, guidance, hazard, detections, config, model info. |
| `{"command":"guide_config","config":{...}}` | Read (no `config`) or merge-and-save settings. |
| `{"command":"guide_control","action":"set_target","target":"door"}` | Actions: `set_target`, `text` (person's words), `say`, `pause`, `resume`, `describe`, `pat`, `tap`, `warn` (tap + "Stop! Stop! Stop!"), `decision` (`answer`: yes/no), `help`, `stop`. `pat`/`tap` also work when guide mode isn't running (hand test). |

While guide mode runs, the robot pushes `{"status":"guide_event","event":...}`
messages (`state`, `said`, `heard`, `guidance`, `hazard`, `decision`, `arrived`,
`pat`, `tap`, `status`, …) which the app's Guide tab displays live.

## Files

| Path | Role |
|---|---|
| `src/gigi/guide/detector.py` | YOLO (ONNX/RKNN) + ArUco detection, generic YOLOv8/11/World decoding |
| `src/gigi/guide/navigator.py` | Directions, arrival detection, hazard rules |
| `src/gigi/guide/feedback.py` | Right-hand pat (arrival) and tap (alerts) |
| `src/gigi/guide/dialogue.py` | Intent parsing, scene description, LLM fallback |
| `src/gigi/guide/session.py` | State machine, robot/sim I/O |
| `src/gigi/guide/events.py` | Events to the app, control queue |
| `src/gigi/activities/guide_mode/guide_mode.py` | Daemon-launchable activity |
| `src/gigi/core/daemon.py` | New `guide_*` commands + event relay (BT code untouched) |
| `tools/prepare_openimages_guide.py` | Build the indoor + outdoor dataset from Open Images |
| `tools/train_guide_vision.py` | Train / export the indoor+outdoor model |
| `src/gigi/expression/gesture_definitions.py` | `wave_hello` = left-arm wave |
| `webapp/` | Updated gigi-app website with the **🧭 Guide Mode** tab |

## Installing on the robot over Bluetooth (from the website)

Works from a Mac, and the robot does not need internet:

1. Run the website locally (`cd webapp && npm install && npm run web`) and
   open `http://localhost:3000/gigi-app/` in Chrome.
2. Connect to the robot over Bluetooth as usual.
3. Open **🧭 Guide Mode** → **⬆️ INSTALL UPDATE OVER BLUETOOTH**.

The site bundles the robot files from this repository
(`webapp/src/update/robotFiles.ts`), turns on the robot's Bluetooth terminal,
sends each file gzipped in small pieces, checks SHA-256 on the robot, backs
up the old files to `/home/orangepi/gigi_backup_<time>.tgz`, installs, checks
that the code loads, and restarts `gigi-bluetooth.service`. Reconnect after
about 30 seconds. Bluetooth settings (`Setup/`) are never touched.
`webapp/GUIDE_TAB.patch` (for the upstream gigi-app repo) does not include
this updater, because it needs the robot files from this repository.

## Connecting the website over Wi-Fi

If Bluetooth won't connect, put the robot on the same Wi-Fi as your computer,
open **Chat & Manual Control**, type the robot's IP address under
**📶 Or connect over Wi-Fi** and press **Connect over Wi-Fi**. This uses the
robot's existing WebSocket listener on port 5007 with the same commands as
Bluetooth. It works from `http://localhost:3000/gigi-app/`; browsers block it
from the `https://` GitHub Pages site.

## Cold start

Every time guide mode starts, **all guide parameters are reset to their
defaults** (`data/guide/config.json` is rewritten). Settings changed in the
app's Guide tab apply to the running session only. To keep saved settings
between runs instead, start the robot service with
`GIGI_GUIDE_KEEP_SETTINGS=1`.

## Robot name

In guide mode the robot introduces itself as **Guider-We** (`ROBOT_NAME` in
`src/gigi/guide/dialogue.py`), and the website header reads **Guider-We**.

## Tuning

`data/guide/config.json` (or the app's settings card): `arrival_area`
(bigger = must get closer before the pat), `center_tolerance`,
`speak_interval`, `hazard_cooldown`, `camera_facing`, `pat_motor`
(right-arm joint), `places`, `use_llm`.

> ⚠️ Guide mode is an assistive **prototype**. Always test with a sighted
> helper nearby; it does not replace a cane, a guide dog or traffic judgement.
