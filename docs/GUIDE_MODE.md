# 🧭 Gigi Guide Mode

Camera guidance, a pat when you arrive, an alert motor for emergencies, and
a conversation between Gigi and the person.

| Feature | What happens |
|---|---|
| **Camera guidance** | Gigi finds the destination in its camera and says *"Turn a little left… keep going straight… almost there"*. |
| **Pat on arrival** | When the target is centred and close for a few frames, Gigi raises its arm and pats the person (calibrated `right_elbow` + `right_shoulder` servos), and says *"You have reached the door!"*. |
| **Indoor + outdoor vision** | YOLO11 (COCO: stop sign, traffic light, car, bus, bicycle, person, chair, bench, toilet, …) or the fine-tuned guide model (adds door, stairs, elevator, exit sign, crosswalk, curb, pole, trash can, wet-floor sign …). Uses the RK3588 NPU with an `.rknn` model. |
| **Exact locations** | Printable ArUco markers mapped to place names (`kitchen` = marker 1, `classroom` = marker 2). |
| **Conversation** | *"take me to the door"*, *"where is the exit"*, *"what do you see"*, *"stop"*, *"continue"*, *"help"*, *"goodbye"*. Optional LLM small talk. |
| **Alert motor** (second motor) | Distinct vibration patterns for the **emergency**, **alerting**, and **decision-taking** phases. |
| **Decision phase** | At a stop sign, traffic light, crosswalk or stairs, Gigi buzzes the *decision* pattern and asks *"Do you want to wait here, or continue carefully?"*. The person answers by voice (or the operator taps YES/NO in the app). |

## Alert-motor patterns

| Pattern | When | Rhythm |
|---|---|---|
| `emergency` | Vehicle or stairs right in the path, or the person says "help" | 3 long, strong buzzes (fires immediately, even while Gigi is talking) |
| `alert` | Stop sign, traffic light, bicycle, dog, obstacle | 3 short buzzes |
| `decision` | Gigi needs a yes/no decision | 2 quick taps |
| `confirm` | Decision accepted ("yes, continue") | 1 medium buzz |
| `arrived` | Destination reached (together with the pat) | 1 short buzz |

## State machine

```
conversation ──"take me to the door"──▶ guiding ──target close & centred──▶ arrived (pat + buzz) ──▶ conversation
     ▲                                     │  ▲
     │                     hazard w/ question│  │"yes"
     │                                     ▼  │
     └──── "continue" ◀── paused ◀──"no"/timeout── decision
"help" from anywhere ──▶ emergency buzz + spoken help ──▶ conversation
```

---

## Requirements

**Hardware**

* Gigi (Orange Pi 5 Pro) with **calibrated** arm servos (the pat uses them).
* USB camera pointing where the person walks. If the camera faces the person
  instead, set *Camera points → At the person* in the app (mirrors left/right).
* **Alert motor** (pick one; **off by default** – choose it under *Guide settings →
  Alert motor driver* only after the motor has its **own power supply** with a
  shared ground, otherwise the current draw can power off the Orange Pi):
  * *L298N + small DC/vibration motor*: IN1 → GPIO line 10 (GPIO4_B2),
    IN2 → line 11 (GPIO4_B3), ENA → line 16 (GPIO4_C0) on `/dev/gpiochip4`.
    Remove the ENA jumper, share ground with the Orange Pi, power the motor
    from its own supply. Same wiring as `gigi-verify dc_motor`.
  * *Spare servo*: PCA9685 channel 15 (set *Alert motor driver → Spare servo* in the app).
* Speaker + microphone (already on Gigi).

**Software (on the robot)**

* This version of the Gigi code (`src/gigi/guide`, `src/gigi/activities/guide_mode`).
* `sudo apt install gpiod` (provides `gpioset` for the L298N).
* `pip install onnxruntime` (recommended; OpenCV DNN is the fallback).
* A vision model in `~/Code/gigi/Resources/` (see below). Without one, guide
  mode still works with ArUco markers.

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
sudo apt install -y gpiod && pip install onnxruntime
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

### 3. Test the motors

```bash
python -m gigi.guide.feedback test alert
```

```bash
python -m gigi.guide.feedback test emergency
```

```bash
python -m gigi.guide.feedback test pat
```

(or use the *Feedback motors* buttons in the app's **🧭 Guide Mode** tab).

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

Speech is printed, motors are simulated, `--text` lets you type replies.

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
| `{"command":"guide_control","action":"set_target","target":"door"}` | Actions: `set_target`, `text` (person's words), `say`, `pause`, `resume`, `describe`, `pat`, `cue` (`pattern`), `decision` (`answer`: yes/no), `help`, `stop`. `pat`/`cue` also work when guide mode isn't running (motor test). |

While guide mode runs, the robot pushes `{"status":"guide_event","event":...}`
messages (`state`, `said`, `heard`, `guidance`, `hazard`, `decision`, `arrived`,
`pat`, `alert_motor`, `status`, …) which the app's Guide tab displays live.

## Files

| Path | Role |
|---|---|
| `src/gigi/guide/detector.py` | YOLO (ONNX/RKNN) + ArUco detection, generic YOLOv8/11/World decoding |
| `src/gigi/guide/navigator.py` | Directions, arrival detection, hazard rules |
| `src/gigi/guide/feedback.py` | Pat (servo) + alert motor (L298N / servo) patterns |
| `src/gigi/guide/dialogue.py` | Intent parsing, scene description, LLM fallback |
| `src/gigi/guide/session.py` | State machine, robot/sim I/O |
| `src/gigi/guide/events.py` | Events to the app, control queue |
| `src/gigi/activities/guide_mode/guide_mode.py` | Daemon-launchable activity |
| `src/gigi/core/daemon.py` | New `guide_*` commands + event relay (BT code untouched) |
| `tools/train_guide_vision.py` | Train / export the indoor+outdoor model |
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
`speak_interval`, `hazard_cooldown`, `camera_facing`, `pat_motor`,
`alert_motor`, `places`, `use_llm`.

> ⚠️ Guide mode is an assistive **prototype**. Always test with a sighted
> helper nearby; it does not replace a cane, a guide dog or traffic judgement.
