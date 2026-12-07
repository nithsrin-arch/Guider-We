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
| **Decision phase** | At a stop sign, traffic light or crosswalk the robot asks *"Do you want to continue? Please say yes, or no."* (answer through the AirPods, or YES/NO in the app). **Yes** → continue carefully. **No** → *"Do you want to turn right, or turn left?"*; the person says *"turn right"* / *"turn left"* and the robot guides that way (obstacles are passed on that side for 20 s). No direction heard → it waits. |
| **Vision** | The **original gigi model** first (`yolo11n.onnx`, COCO: stop sign, traffic light, vehicles, people, chairs …). The new indoor + outdoor model (`guide_vision.onnx`: door, stairs, street light …) is loaded **only** when the original is missing or cannot see the requested destination. One model at a time. |
| **Speech-to-text** | The **main gigi repo's recogniser, unchanged**: SenseVoice on the NPU if `sense-voice-encoder.rknn` is on the robot, otherwise faster-whisper on the CPU. |
| **Low power** | Detection 3×/s while guiding, 1×/s otherwise, on 2 CPU threads, skipped when the camera view has not changed. |
| **Exact locations** | Printable ArUco markers mapped to place names (`kitchen` = marker 1, `classroom` = marker 2). |
| **Conversation** | *"take me to the door"*, *"door"*, *"where is the exit"*, *"what do you see"*, *"stop"*, *"continue"*, *"help"*, *"goodbye"*. Optional LLM small talk. |
| **Arms** | Alert tap = right shoulder to its calibrated MIN, back to CENTER. Greeting = left shoulder to MIN, back to CENTER. |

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

### 2. Models: original first, new only when needed

**Vision.** Guide mode looks in `~/Code/gigi/Resources/` for:

1. **Original:** `yolo11n.onnx` – the model the original gigi repo already uses
   (Story Quest downloads it on first use). Used whenever it is there.
2. **New:** `guide_vision.onnx` – used only if the original file is missing,
   or for a destination the original cannot see (door, stairs, street light,
   trash can, wheelchair, traffic sign, parking meter). After arriving, guide
   mode goes back to the original model. Only one model is loaded at a time.

If the robot has internet once, fetch the original model with:

```bash
cd ~/Code/gigi && PYTHONPATH=src python3 -c "from gigi.activities.story_game.story_game import download_model_if_needed as d; print(d())"
```

**Speech-to-text** is the main gigi repo's recogniser, unchanged
(`src/gigi/perception/hearing.py`, `HEARING_OPTION = "whisper"`):

* **SenseVoice on the NPU** when `Resources/sense-voice-encoder.rknn` and
  `rknnlite` are on the robot (lowest CPU/power), otherwise
* **faster-whisper "base" on the CPU** (it downloads its model the first time,
  so the robot needs internet once for this).

Guide mode only chooses the microphone (a connected AirPods "Talk & hear"
microphone first). If no microphone works or the recogniser cannot start, guide
mode runs without hearing and the person's words can be typed in the app. The
Guide tab shows which recogniser is active (🎤 badge). The Spanish Vosk model
has been removed from the repo.

**The new model.** `Resources/guide_vision.onnx` + `guide_vision.labels.json` are in this repo.
Install them on the robot with **🧭 Guide Mode → 🧠 INSTALL VISION MODEL** in
the website (over Bluetooth, ~10 MB, a few minutes), or copy them:

```bash
scp Resources/guide_vision.onnx Resources/guide_vision.labels.json orangepi@<robot-ip>:~/Code/gigi/Resources/
```

**How it was trained:** YOLO11n (COCO-pretrained) fine-tuned on 7,730 images
from Google Open Images V6 (CC BY 4.0; 6,803 train / 927 validation), 32
indoor + outdoor classes, 416 px, 13 epochs on CPU (no GPU was available; the
planned 25-epoch run hit the 2-hour job limit). Dataset builder:
`tools/prepare_openimages_guide.py`.

**Validation accuracy (mAP50, 927 held-out images): 0.60 overall.**

| Quality | Classes (mAP50) |
|---|---|
| Strong | stop sign 0.98, fire hydrant 0.98, dog 0.89, bus 0.84, trash can 0.84, bed 0.82, parking meter 0.80, wheelchair 0.78, truck 0.75, cup 0.72, refrigerator 0.71 |
| Medium | motorcycle 0.69, tv 0.68, toilet 0.65, couch 0.62, laptop 0.61, backpack 0.61, stairs 0.54, bench 0.54, bicycle 0.53, sink 0.52, potted plant 0.52, car 0.51 |
| Weak | traffic sign 0.49, table 0.45, person 0.43, book 0.40, traffic light 0.40, bottle 0.35, chair 0.27, **door 0.20**, street light 0.13 |

Not covered at all (no open data reachable): crosswalk, curb, elevator, exit
sign, traffic cone, wet-floor sign. Use printed ArUco markers for exact places.

**To improve it** (especially door / chair / person / traffic light), continue
training on a PC with a GPU from the included weights:

```bash
python tools/prepare_openimages_guide.py --out datasets/guide_oi --per-class 1500 --rare-from-train 1500
```

```bash
yolo detect train data=datasets/guide_oi/data.yaml model=Resources/guide_vision.pt epochs=60 imgsz=416
```

```bash
python tools/train_guide_vision.py export --weights runs/detect/train/weights/best.pt
```

Add your own labelled photos of your building (e.g. its doors) with
`tools/train_guide_vision.py merge` for the biggest gain.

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
| `{"command":"guide_control","action":"set_target","target":"door"}` | Actions: `set_target`, `text` (person's words), `say`, `pause`, `resume`, `describe`, `pat`, `tap`, `warn` (tap + "Stop! Stop! Stop!"), `decision` (`answer`: yes/no/left/right), `help`, `stop`. `pat`/`tap` also work when guide mode isn't running (hand test). |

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

## AirPods / Bluetooth headset (talk and hear)

The robot plays sound straight to ALSA, so Bluetooth audio goes through
**BlueALSA**. The robot's own Bluetooth settings are not changed.

1. **Install support once** – Guide Mode tab → *🎧 AirPods* card →
   **⬇️ INSTALL AIRPODS SUPPORT**. The robot's apt lists the exact packages it
   needs (`bluez-alsa-utils`, `libasound2-plugin-bluez` + missing
   dependencies) for its own OS/CPU; your computer downloads them (the local
   website helper `/__guider_fetch`, so run the site with `npm run web`), sends
   them over Bluetooth, the robot checks each checksum and installs them, and
   BlueALSA starts with the A2DP and headset (HFP/HSP) profiles. The robot
   needs no Wi-Fi. If it says the package lists are missing, connect the robot
   to Wi-Fi once and run `sudo apt-get update`.
2. **Pair** – AirPods in the case, lid open, hold the case button until the
   light flashes white → **🔍 Scan for AirPods** → **Connect**.
3. **Choose** – *🎙️ Talk & hear* uses the AirPods microphone and speaker
   (phone-call quality); *🔊 Hear only* gives better sound and keeps the
   robot's microphone. *Also play on robot speaker* plays speech on both.
4. **Start Guide Mode after connecting** so it listens through the AirPods
   microphone.
   If BlueALSA does not start ("Couldn't acquire D-Bus name: org.bluealsa"),
   press **🔧 Repair / start AirPods support**: it stops any other BlueALSA
   copy, adds the D-Bus permission and reloads D-Bus (Bluetooth stays up).
   "Couldn't get BlueALSA PCM: PCM not found" means BlueALSA has no audio
   channel for the AirPods – usually because they connected before BlueALSA
   was running, or the desktop sound system (PulseAudio/PipeWire) took them.
   Connect / Play test sound now handle this: they free Bluetooth audio from
   PulseAudio, reconnect the AirPods, and if the call channel (microphone)
   still is not available they fall back to stereo "Hear only" sound.
5. **Test and adjust** – **🔊 Play test sound** plays a short chime on the
   AirPods only; the **volume bar** (−/+) sets how loud robot speech is on the
   AirPods (software volume, saved on the robot, default 80 %).

Robot side: `src/gigi/hardware/headset.py` (pairing via `bluetoothctl`, ALSA
device `guider_headset` in `/etc/alsa/conf.d/60-guider-headset.conf` –
`/etc/asound.conf` is untouched), a guarded hook in
`src/gigi/expression/speech.py` that also plays each sentence on the headset,
and daemon commands `headset_status|scan|connect|set|disconnect`.

Limits: expect ~0.1–0.3 s delay between the speaker and the AirPods. The
AirPods microphone needs the robot's Bluetooth chip to route call audio over
HCI; if *Talk & hear* connects but the robot hears nothing, use *Hear only*
and the robot's microphone. The robot's Bluetooth link to your computer and
the AirPods share one radio, so audio can occasionally stutter.

**AirPods only.** The robot's own microphone is never used: the robot hears
you only through the AirPods (*🎙️ Talk & hear*). Without them it says "I listen
through your AirPods…" and you can type in the app. `GUIDER_MIC=any` in the
robot service's environment allows the robot microphone again.

**AirPods microphone.** In *🎙️ Talk & hear* mode the robot listens through
the AirPods microphone in every activity (it retries the AirPods' call channel
on every listen and reconnects them at most every 90 s if it is missing, e.g.
when the robot started before the AirPods; if the robot started with no
microphone at all, hearing switches on as soon as the AirPods can listen): `Hearing._open_input_stream`
records with `arecord -D plug:'bluealsa:DEV=<mac>,PROFILE=sco'` (the same
device naming as playback) and feeds the original speech recogniser. If the
call channel is not available it prints `[Headset] AirPods microphone not
available` and uses the robot's own microphone. *Hear only* (stereo) has no
microphone – that is a Bluetooth limit: AirPods can't send the mic while
playing stereo music sound.

## Binocular eyes on the face screen

The face now always shows **binocular eyes** (every activity and the idle
face; set `GIGI_BINOCULAR_EYES=0` for the old sprite eyes). Activities'
blink / look-left / look-right animations move them. In Guide Mode they **look
at what the camera sees**:
the destination when it is in view, otherwise the nearest hazard (vehicle,
stop sign, stairs …), then a person, then the biggest object; with nothing in
view they drift gently. They blink on their own. The eyes are drawn over the
eye area of the normal face (`src/gigi/expression/binocular_eyes.py`, hooked
into `Face.display_face`), so the mouth and talking animation are unchanged.
Settings: `eyes_enabled` (on), `eyes_flip` (swap left/right if they look the
wrong way for how your camera is mounted).

### Eyes-only face ("guider", the default)

The robot's face is now **just the two eyes**: no nose, no lips, on the same
yellow background. The face files are `Assets/face/guider face.001.png` …
`guider face.015.png` (1280×720, same frame numbers as the old face: 1 idle,
1-7 blink, 10-11 look right, 12-13 look left, 14 up, 15 down) and the
`guider` entry in `src/gigi/expression/face_definitions.py`. The robot cuts
them into `Assets/face/guider/` the first time the face starts.

* Load it: **INSTALL UPDATE OVER BLUETOOTH** on the website (it sends the
  face pictures too), then restart the robot program.
* Old face back: `GIGI_FACE=fuzzy` (any other character name works too).
* Change the look (colours, size): edit `binocular_eyes.py`, then run
  `python3 tools/make_binocular_face.py` to redraw the 15 frames and
  `Assets/face/guider_preview.png`.

## Motors in Guide Mode

Only the right-hand pat/tap moves a motor. The original robot code moves the
torso and neck on its own while listening (face tracking, turning toward a
recognised speaker) and homes all servos twice at start-up; Guide Mode turns
that off, homes once, and releases the servos (no holding current) after
start-up and after every pat/tap.

## Live camera and route

* **📷 Live camera** (Guide Mode tab, while guide mode runs): about one small
  JPEG per second with the detected objects boxed. Sent only while the card
  is on, to spare Bluetooth bandwidth and the battery.
* **🗺️ Path** (appears after arriving): the steps taken ("Turn left · 3 s",
  "Walk straight ahead · 8 s", …), the total time, and a rough top-down
  sketch built from the directions given (not measured – the robot has no
  odometry).

## Low power (battery)

| Setting | Default | Effect |
|---|---|---|
| `fps` | 3 | detections per second while guiding (was 5) |
| `idle_fps` | 1 | detections per second while talking, paused or deciding |
| `model_threads` | 2 | CPU threads for the detector (was all cores) |
| `skip_static_frames` | on | no detection when the camera view has not changed (re-checks every 3 s) |
| face analysis | off | the robot's face recognition / emotion workers stay off in guide mode |

Measured on a 4-core x86 test machine with 2 threads: the original
`yolo11n.onnx` costs about 100 ms of CPU per frame, the new model about 46 ms.
At the new rates this is roughly 60 % less detection CPU while guiding and
80–90 % less while talking than before, plus the skipped unchanged frames.
Lower `fps` further if the robot still browns out; a weak battery remains the
most likely cause of sudden power-offs.

## Start-up: Guider-We (Guide Mode from the website), M or F

When the robot starts it shows the Guider-We face (no Gigi greeting, no motor
wake-up – the servos stay still until a pat or tap is needed), as
**Guider-We M**, and says, with a 2-second pause between the parts:

> "I am Guider-We." … "Your eye." … "Trust me, I am there."

It does **not** go into Guide Mode by itself: start Guide Mode from the
website (Guide tab) when you want to demo it; it then says "Guide mode is on."
(`GUIDER_BOOT_ACTIVITY=guide_mode` makes the robot start straight in Guide Mode.)

**AirPods.** When you connect the AirPods from the website the robot says
"AirPods are connected. You can talk to me through them."

**Listening.** In Guide Mode, at each new turn the robot says "Listening mode
is on. You can talk now." and then listens continuously for 18 seconds
(`listen_timeout`, `listen_continuous`, `announce_listening`); quick yes/no
questions still stop as soon as you finish speaking.

It does not ask M or F. To change, press **👨 Guider-We M / 👩 Guider-We F** in
the website's Guide tab (any time, also when Guide Mode is not running), or
say "switch to Guider-We F" / "change your voice to male". The robot answers
"Okay, I am Guider-We F." and switches face and voice:

| | Guider-We M (start) | Guider-We F |
|---|---|---|
| Face | brown eyes, thick straight brows | blue eyes, lashes, thin arched brows |
| Voice | the robot's voice pitched down (deeper) | the robot's voice |

A choice you make is saved (`data/guide/persona.json`) and used at the next
start and by every activity. `ask_persona` (off) brings the start-up question
back. `GUIDER_BOOT_ACTIVITY=alive` restores the old start in Alive Mode,
`GIGI_FACE=fuzzy` the old face, `GUIDER_PERSONA=m|f` forces one persona.

**Warnings** ("Stop! Stop! Stop! …", "There is a person in front of you …")
are spoken the moment the camera sees the danger, together with the tap –
even while the robot is listening. (Before, the tap came at once but the words
waited for the robot to finish listening and were then dropped as too old.)

## Directions in steps and avoiding people

Distance comes from the camera picture: the detector's box height is
compared with the object's usual size (a door is ~2 m tall, a person ~1.7 m),
`distance = real height × focal length / box height`, and turned into steps
(`step_length_m`, 0.7 m). `camera_hfov_deg` (66°) is your camera's horizontal
field of view – set it from the camera's data sheet for better numbers.
Examples of what the robot says:

* "I can see the door. The door is about 25 steps away. Go straight."
* "The door is about 11 steps away, on your left. Go straight about 10 steps,
  then turn left and walk about 5 steps."
* "Turn a little right. The door is about 6 steps away on your right."
* "There is a person in front of you, about 5 steps away. Move a little to
  your left to avoid them." (people: voice only, no tap)
* "Stop! Stop! Stop! There is a person in front of you, very close. Step to
  your right to avoid them."

It steps around obstacles (people, chairs, benches, bins, cones, poles …) on
the free side, and when both sides are free, on the side the destination is.
Full directions are spoken when they change (e.g. every few steps); in
between, a short reminder ("Keep going straight, about 12 steps to the door.").
The camera only sees what is in front of it – a door around a corner can't be
counted; the robot then asks you to turn slowly until it sees it.

App buttons (*Test tap*, *Pat*, *Warn*, camera on/off, *Stop*) are handled on
their own thread, so they work at once even while the robot is listening.

## Tuning

`data/guide/config.json` (or the app's settings card): `arrival_area`
(bigger = must get closer before the pat), `center_tolerance`,
`speak_interval`, `hazard_cooldown`, `camera_facing`, `camera_hfov_deg`, `step_length_m`, `pat_motor`
(right-arm joint), `places`, `use_llm`, `fps`, `idle_fps`, `model_threads`,
`skip_static_frames`.

> ⚠️ Guide mode is an assistive **prototype**. Always test with a sighted
> helper nearby; it does not replace a cane, a guide dog or traffic judgement.

## Calibrated gestures

Both gestures use the calibration saved on the robot (normalized -1 = MIN,
0 = CENTER), so with the current calibration:

| Gesture | Joint | Path (PWM) |
|---|---|---|
| Alert / tap | Right shoulder (CH6) | 476 → **85** (MIN) → 476 (CENTER) |
| Greeting | Left shoulder (CH8) | 375 → **120** (MIN) → 375 (CENTER) |

The greeting runs while the robot says "I am Guider-We … Your eye … Trust me,
I am there." After each gesture the servos are released (no holding torque).
If you recalibrate, the gestures follow the new MIN/CENTER automatically.

## Announcements

* **AirPods connected** – when the AirPods connect, the robot says "AirPods are
  connected." through its **own speaker** (even when the AirPods are set as the
  only output) and shows **"AirPods connected"** on the face screen for 8 s.
* **Entering guide mode** – when Guide Mode is started from the website the
  robot says "Entered guide mode." and asks "Where should I take you? For
  example, say: the door, a chair, or the exit." The screen shows
  "Guide mode / Where should I take you?" for about 10 s.

## Listening speed and AirPods sensitivity

* **Faster answers** – the robot waits up to 18 s for you to *start*
  talking, but once you have spoken it only waits **1 s** of quiet
  (`end_of_speech`) before it acts. (Before, it waited the full 18 s after you
  finished, which is why answers felt slow.)
* **More sensitive AirPods microphone** – the AirPods' call microphone is
  quiet, so the robot boosts it automatically (up to 6×, set
  `GUIDER_MIC_GAIN` in the robot service environment to change it, e.g. `8`
  for even more), and uses a more sensitive voice detector while listening
  through the AirPods. Loud speech is turned down so it does not distort, and
  near-silence is not boosted, so background hiss is not taken as speech.

## Couch and stairs: walk through the gap

For a **couch** or **stairs** in front of you the robot does not ask a
question or wait for an answer. It looks for a free gap next to it (not
blocked by the couch/stairs or by other things the camera sees, e.g. a
person or a chair) that is wide enough to walk through:

* gap found – "There is a couch ahead, about 4 steps away. There is a gap a
  little to your right. Walk through the gap to avoid it."
* no gap – "There are stairs ahead, about 3 steps away. There is no gap. Go
  to your left to avoid it." (the side with more room)

Very close stairs still start with "Stop! Stop! Stop!".

## Low compute (robot switching off in Guide Mode)

Guide Mode was using far more CPU than needed, which on the Orange Pi's power
supply can make the robot switch off. Fixed:

* The robot's camera thread re-processed the same picture ~1000 times a
  second (one CPU core always at 100 %). It now only handles new camera
  frames, and in Guide Mode it just hands the picture over (no face, hand or
  motion processing – Guide Mode has its own detector).
* Speaker voice-recognition while listening is off in Guide Mode.
* Object detection: 2 per second while guiding, one every 2 s otherwise; if
  the CPU is hotter than 70 °C it halves that, above 80 °C one every 3 s.
* The face eyes are drawn 10 times a second instead of 20.

If the robot still switches off, check the power supply (the Orange Pi 5 Pro
needs a 5 V / 4 A+ USB-C supply; the servos should have their own supply) –
a servo pushing against its end stop also draws a lot of current, so make
sure the calibrated MIN/MAX are not past the arm's mechanical limits.

## Before a demo: power

Guide Mode now limits its own peak power:

* It runs at **medium power**: the 4 low-power cores + 2 of the 4 fast cores
  of the RK3588 (default `GUIDER_CPUS=0-5`; `GUIDER_CPUS=0-3` = low power,
  `GUIDER_CPUS=all` = full power),
  and every math library uses at most 2 threads.
* `Logs/guide_power.log` gets the CPU temperature and load every 10 s, written
  straight to disk. After a sudden power-off, look at its last lines:
  - temperature above ~85 °C → overheating: add a fan / heatsink;
  - normal temperature and load → the power supply dropped out.

Misheard requests such as "takement to the door" are now understood: any
known place in the sentence means "take me there".

### Reading `guide_power.log`

Every 3 s: temperature and load. Between those lines, each action is logged
as it happens (`said:`, `heard:`, `tap:`, `pat:`, `state:`, `hazard:`), so the
last line before a power-off shows what the robot was doing. If the temperature
is normal (< 80 °C) and the load low (< 2), the CPU is not the cause: it is the
power supply, usually a current spike from the servos or the speaker.

Switch the arm off to test (or for a demo without motors):

    touch ~/Code/gigi/data/guide/arm_off      # arm off
    rm ~/Code/gigi/data/guide/arm_off         # arm on again

(or set `GUIDER_ARM=off` in the robot service environment).

### Speaker loudness (power)

The log showed the robot switching off while it was talking (normal
temperature, low load), so Guide Mode plays the robot speaker at **35 %
loudness** (`GUIDER_SPEAKER_VOLUME=0.35`). The AirPods are not affected.

    echo 0.3 > ~/Code/gigi/data/guide/speaker_volume   # quieter (0.0-1.0)
    rm ~/Code/gigi/data/guide/speaker_volume           # back to the default
    touch ~/Code/gigi/data/guide/speaker_off           # robot speaker silent while the AirPods play

## No freeze after a warning; app requests handled at once

* All speech now comes from guide mode's main thread. Warnings found by the
  camera (and the app's *Stop warning*) cut the current listening window short
  and are said straight away; before, a second thread spoke while the main
  thread was listening, which could freeze guide mode (it stopped asking
  "Where should I take you?" and ignored the app).
* Before a destination is chosen, obstacles such as a couch are not announced
  (only emergencies are). After a warning in that state the robot asks
  "Where should I take you?" again.
* Typed text, a destination chip or YES/NO from the app interrupts listening,
  so the robot reacts at once instead of after the 18 s window.
* Start-up values: arrival size **0.20**, "straight" tolerance **0.20**,
  repeat every **4 s**.

## Speech: whole sentences, 10-second window

* **Whole-sentence recognition** – the robot used to cut what you said into
  2-second slices and recognise each slice on its own, so a short word like
  "door" on a slice boundary was split in half and misheard. In Guide Mode it
  now collects your whole sentence (plus a moment before it, so the first word
  is not clipped) and recognises it in one pass when you stop talking.
* **Same meaning, many ways** – "take me to the door", "door", "the door",
  "go to the door", "where is the door" and common mis-hearings ("takement to
  the door", "tick me to door", "dor", "doore") all start guiding to the door.
  The same works for chair, exit, etc.
* **Listening window: 10 s** (`listen_timeout`) to start talking; it then
  stops 1 s after you finish.

## Doors: up close, kinds of doors, and stopping at the door

**Up close.** A door that fills the camera picture loses its outline, and the
model stops seeing it (tested: it called a close-up door a "book"). Now, while
guiding:

* the destination's label is accepted at a lower score (0.20 instead of 0.40);
* when it disappears after being big and ahead, the detector takes a second,
  **zoomed-out look** (the picture shrunk inside a grey border) – the same
  close-up door is then found at 0.85;
* if it is still not seen, the robot knows it was just in front of the person:
  "The door is right in front of you. Take one small step forward." and
  counts that toward arrival instead of saying "I lost the door".

**Kinds of doors** (`src/gigi/guide/doors.py`, no extra model): double / single,
open doorway, glass, brown wooden, white, metal, black, red, blue, green,
yellow. The robot says what it sees ("I can see a white double door.") and you
can ask for one: "take me to the glass door", "the brown door", "the double
door", "open doorway". Test pictures of each kind are generated in
`tests/test_guide_mode.py` (`door_picture`).

**At the door.** After the pat the robot asks: "Do you want me to stop guide
mode? Say yes to stop, or tell me where to go next." and waits (it asks again
every few listening windows, but never gives up on its own):

* "yes" / "stop" / "thank you" → "Okay. Stopping guide mode. Goodbye!" – guide
  mode ends and the robot goes back to Guider-We;
* "no" → "Where should I take you next?";
* a new place ("take me to the chair") → guides there.

### Two doors, offline planner message, success sound

* **Two doors in view:** the robot says "I can see 2 doors. I will take you
  through the first door, then to the next one." It guides to the nearest
  door and stays on it (it does not jump to the other door). At the first
  door it plays the success sound, says "Lesgooooo!! We reached the first
  door!" and "Walk through this door. Now I will take you to the next door.",
  ignores the door just passed for a few frames, and guides on. At the last
  door it plays the sound again and asks whether to stop guide mode.
* **After "Entered guide mode."** the robot checks for internet. Offline it
  says "I am in offline mode. Connect me to the internet to guide you to your
  destination using maps. For now, I use my local planner." (Online: "I am
  online, but maps are not set up yet ..."). `GUIDER_ONLINE=0/1` skips the check.
* **Success sound:** a short rising chime made by `src/gigi/guide/sounds.py`
  (saved once as `data/guide/success.wav`), played on the robot speaker at the
  guide-mode loudness cap and on the AirPods, followed by
  "Lesgooooo!! We reached the <destination>!" at every destination.

### No arm tap during alerts

The servo current of the alert tap made the robot shut down, so alerts and
emergencies no longer move the arm. Every hazard that used to tap now starts
with **"Stop! Stop! Stop!"** through the speaker (and the AirPods); the
*🚨 Stop warning* button and "help" are voice only too. The arrival pat and
the *✋ Test tap* button (arm test) are unchanged; switch the whole arm off
with `touch ~/Code/gigi/data/guide/arm_off` if the pat causes problems too.

### Camera rests while the robot talks

The power log of a shut-down (temperature 71 °C, load 1.9, no arm movement)
ended while the robot was speaking during guiding. To keep the speaker
amplifier and the detector from drawing their peak current together, the
detector pauses for the length of every sentence (`pause_vision_while_speaking`,
on by default) and the robot speaker default is 35 %. The AirPods are not
affected. If it still switches off, the power supply is too weak (see above).

### CPU top-speed cap and faster speech recognition

* **CPU speed cap:** guide mode lowers the fast A76 cores' top clock from
  2.4 GHz to 1.8 GHz (`GUIDER_CPU_MAX_MHZ`, default `1800`; `off` = full
  speed). The last part of the clock range costs the most current, and short
  current spikes are what make a power bank or weak supply cut out. Needs the
  robot service to run as root; restored when guide mode exits. Every power-log
  line now shows the clock, e.g. `cpu=1800/1800MHz`.
* **Faster recognition:** on the CPU recogniser (faster-whisper) the sentence
  end is noticed in 0.5 s pieces instead of 2 s pieces, a short command is
  decoded greedily without word timestamps or a second VAD pass, and it gets
  4 threads (`CT2_INTRA_THREADS`). The end-of-speech pause is 0.8 s. The power
  log shows which recogniser runs (`stt: speech recognition: ...`) and
  `heard: ... (recognised in N s)` for every sentence.
