"""Bluetooth headset (e.g. AirPods) for the robot: hear the robot and talk to it.

The robot plays sound straight to ALSA (no desktop sound server), so Bluetooth
audio goes through **BlueALSA** (packages ``bluez-alsa-utils`` +
``libasound2-plugin-bluez``; the website can install them over Bluetooth).
Pairing uses ``bluetoothctl`` and the robot's existing pairing agent; the
robot's own Bluetooth settings are not changed.

Two ways to use the headset:

* ``talk`` (default) - HFP/HSP "phone call" link: the headset's **microphone
  and speaker**. Speech quality is phone-like (16 kHz mSBC or 8 kHz CVSD).
* ``listen`` - A2DP: good-quality sound **to** the headset; the robot keeps
  using its own microphone.

``mirror`` (default on) plays robot speech on the robot's speaker too, so both
the headset and the room hear it (Bluetooth adds ~0.1-0.3 s delay).

The connected device is described by ``data/headset/state.json`` and an ALSA
device ``guider_headset`` written to ``/etc/alsa/conf.d/60-guider-headset.conf``
(``/etc/asound.conf`` - managed by the Bluetooth start-up script - is not
touched). Speech (``gigi.expression.speech``) and guide mode's hearing read
these to use the headset.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from gigi.core.config import DATA_DIR

ALSA_CONF = Path(os.environ.get("GIGI_HEADSET_ALSA_CONF", "/etc/alsa/conf.d/60-guider-headset.conf"))
ALSA_DEVICE = "guider_headset"
PROFILES = {"talk": "sco", "listen": "a2dp"}
MAC_RE = re.compile(r"^[0-9A-F]{2}(?::[0-9A-F]{2}){5}$")
AUDIO_ICONS = ("audio-headset", "audio-headphones")
AUDIO_UUID_HINTS = ("0000110b", "0000111e", "00001108")  # A2DP sink, HFP, HSP

_state_cache: dict[str, Any] = {"mtime": None, "data": None}
_mirror_lock = threading.Lock()
_mirror_procs: list[subprocess.Popen] = []


def state_path() -> Path:
    path = Path(os.environ.get("GIGI_HEADSET_DIR", str(DATA_DIR / "headset"))) / "state.json"
    return path


def load_state() -> dict[str, Any]:
    """Saved headset settings ({} if none). Cached by file modification time."""
    path = state_path()
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return {}
    if _state_cache["mtime"] == mtime and _state_cache["data"] is not None:
        return dict(_state_cache["data"])
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        data = data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        data = {}
    _state_cache.update(mtime=mtime, data=data)
    return dict(data)


def save_state(data: dict[str, Any]) -> None:
    path = state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def valid_mac(mac: str) -> bool:
    return bool(MAC_RE.match((mac or "").upper()))


# --------------------------------------------------------------------------
# Shell helpers
# --------------------------------------------------------------------------

def _run(args: list[str], timeout: float = 30.0) -> tuple[int, str]:
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, (proc.stdout or "") + (proc.stderr or "")
    except FileNotFoundError:
        return 127, f"{args[0]} not found"
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else ""
        return 124, out or "timed out"


def btctl(*args: str, timeout: float = 30.0) -> tuple[int, str]:
    return _run(["bluetoothctl", *args], timeout=timeout)


def bluealsa_installed() -> bool:
    return shutil.which("bluealsa") is not None and (
        Path("/usr/share/alsa/alsa.conf.d/20-bluealsa.conf").exists()
        or any(Path(p).exists() for p in ("/usr/lib/aarch64-linux-gnu/alsa-lib/libasound_module_pcm_bluealsa.so",
                                          "/usr/lib/x86_64-linux-gnu/alsa-lib/libasound_module_pcm_bluealsa.so",
                                          "/usr/lib/arm-linux-gnueabihf/alsa-lib/libasound_module_pcm_bluealsa.so"))
    )


def bluealsa_running() -> bool:
    code, out = _run(["systemctl", "is-active", "bluealsa"], timeout=5)
    return code == 0 and out.strip() == "active"


BLUEALSA_ARGS = "-p a2dp-source -p hfp-ag -p hsp-ag"
SYSTEMD_ROOT = Path(os.environ.get("GIGI_SYSTEMD_ROOT", "/"))


def bluealsa_unit_text(binary: str) -> str:
    return (
        "[Unit]\nDescription=BlueALSA Bluetooth audio (Guider-We headset)\n"
        "Requires=bluetooth.service\nAfter=bluetooth.service\n\n"
        f"[Service]\nType=simple\nExecStart={binary} {BLUEALSA_ARGS}\nRestart=on-failure\nRestartSec=3\n\n"
        "[Install]\nWantedBy=bluetooth.target\n"
    )


DBUS_POLICY = """<!DOCTYPE busconfig PUBLIC "-//freedesktop//DTD D-BUS Bus Configuration 1.0//EN"
 "http://www.freedesktop.org/standards/dbus/1.0/busconfig.dtd">
<busconfig>
  <policy user="root"><allow own_prefix="org.bluealsa"/><allow send_destination="org.bluealsa"/></policy>
  <policy group="audio"><allow send_destination="org.bluealsa"/></policy>
</busconfig>
"""


def ensure_service() -> dict[str, Any]:
    """Make sure BlueALSA runs with the headset profiles (needs root).

    Older Ubuntu releases ship BlueALSA without a systemd unit ("Unit
    bluealsa.service not found"); then a unit is created. Otherwise a drop-in
    sets the profiles. The robot daemon runs as root, so this works from the
    headset commands too.
    """
    binary = shutil.which("bluealsa")
    if not binary:
        return {"ok": False, "message": "BlueALSA is not installed."}
    packaged = any((SYSTEMD_ROOT / p).exists() for p in ("lib/systemd/system/bluealsa.service",
                                                       "usr/lib/systemd/system/bluealsa.service"))
    etc = SYSTEMD_ROOT / "etc/systemd/system"
    try:
        if packaged:
            (etc / "bluealsa.service.d").mkdir(parents=True, exist_ok=True)
            (etc / "bluealsa.service.d" / "guider-headset.conf").write_text(
                f"[Service]\nExecStart=\nExecStart={binary} {BLUEALSA_ARGS}\n", encoding="utf-8")
        else:
            shutil.rmtree(etc / "bluealsa.service.d", ignore_errors=True)
            etc.mkdir(parents=True, exist_ok=True)
            (etc / "bluealsa.service").write_text(bluealsa_unit_text(binary), encoding="utf-8")
            # Our unit runs as root: allow root to own the org.bluealsa D-Bus name.
            policy_dir = SYSTEMD_ROOT / "etc/dbus-1/system.d"
            policy_dir.mkdir(parents=True, exist_ok=True)
            (policy_dir / "guider-bluealsa.conf").write_text(DBUS_POLICY, encoding="utf-8")
    except OSError as exc:
        return {"ok": False, "message": f"Could not write the BlueALSA service: {exc}"}
    # "Couldn't acquire D-Bus name: org.bluealsa": another copy holds the name,
    # or D-Bus has not loaded the permission file. Stop every copy and reload
    # (not restart) D-Bus so the Bluetooth link stays up.
    _run(["systemctl", "stop", "bluealsa"], timeout=20)
    _run(["pkill", "-x", "bluealsa"], timeout=10)
    time.sleep(1.0)
    code, _ = _run(["systemctl", "reload", "dbus"], timeout=20)
    if code != 0:
        _run(["dbus-send", "--system", "--type=method_call", "--dest=org.freedesktop.DBus", "/",
              "org.freedesktop.DBus.ReloadConfig"], timeout=10)
    _run(["systemctl", "daemon-reload"], timeout=20)
    _run(["systemctl", "enable", "bluealsa"], timeout=20)
    _run(["systemctl", "reset-failed", "bluealsa"], timeout=10)
    _run(["systemctl", "start", "bluealsa"], timeout=20)
    time.sleep(2.0)
    if bluealsa_running():
        return {"ok": True, "message": "BlueALSA is running."}
    _, log = _run(["journalctl", "-u", "bluealsa", "-n", "12", "--no-pager"], timeout=10)
    _, others = _run(["pgrep", "-a", "bluealsa"], timeout=5)
    _, owner = _run(["busctl", "--system", "status", "org.bluealsa"], timeout=5)
    return {"ok": False, "message": "BlueALSA did not start. " + log.strip()[-400:]
            + (f" | Other BlueALSA: {others.strip()[:150]}" if others.strip() else "")
            + (f" | Name owner: {owner.strip()[:150]}" if owner.strip() and "not found" not in owner.lower() else "")}


# --------------------------------------------------------------------------
# Parsing bluetoothctl output (pure, unit-tested)
# --------------------------------------------------------------------------

def parse_devices(text: str) -> list[dict[str, str]]:
    """``Device AA:BB:.. Name`` lines -> [{"mac", "name"}] (first occurrence wins)."""
    seen: dict[str, dict[str, str]] = {}
    for line in text.splitlines():
        m = re.search(r"Device\s+([0-9A-Fa-f:]{17})\s*(.*)$", line.strip())
        if m:
            mac = m.group(1).upper()
            if mac not in seen:
                seen[mac] = {"mac": mac, "name": m.group(2).strip() or mac}
    return list(seen.values())


def parse_info(text: str) -> dict[str, Any]:
    """``bluetoothctl info`` -> name, paired, connected, trusted, icon, audio."""
    info: dict[str, Any] = {"uuids": []}
    for line in text.splitlines():
        line = line.strip()
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key, value = key.strip().lower(), value.strip()
        if key == "name":
            info["name"] = value
        elif key in ("paired", "connected", "trusted", "bonded"):
            info[key] = value.lower().startswith("yes")
        elif key == "icon":
            info["icon"] = value
        elif key == "uuid":
            m = re.search(r"\(([0-9a-fA-F-]{8,})\)", value)
            info["uuids"].append((m.group(1) if m else value).lower())
    icon = str(info.get("icon", ""))
    name = str(info.get("name", "")).lower()
    looks_like_headset = any(k in name for k in ("airpods", "buds", "headphone", "headset", "earbud", "beats"))
    is_robot_or_computer = name.startswith("gigi-") or icon.startswith(("computer", "phone"))
    info["audio"] = (not is_robot_or_computer) and (
        icon.startswith(AUDIO_ICONS) or looks_like_headset
        or any(u.startswith(h) for u in info["uuids"] for h in AUDIO_UUID_HINTS[:2])   # A2DP sink / HFP
    )
    return info


def alsa_conf_text(mac: str, profile: str) -> str:
    """ALSA config defining the ``guider_headset`` device for this headset."""
    prof = PROFILES.get(profile, profile)
    return (
        "# Written by Guider-We (gigi.hardware.headset). Safe to delete.\n"
        f"pcm.{ALSA_DEVICE} {{\n"
        "    type plug\n"
        "    slave.pcm {\n"
        "        type bluealsa\n"
        f"        device \"{mac}\"\n"
        f"        profile \"{prof}\"\n"
        "    }\n"
        "    hint {\n"
        "        show on\n"
        "        description \"Guider-We Bluetooth headset\"\n"
        "    }\n"
        "}\n"
    )


# --------------------------------------------------------------------------
# Actions (used by the daemon's headset_* commands)
# --------------------------------------------------------------------------

def status() -> dict[str, Any]:
    st = load_state()
    out: dict[str, Any] = {
        "installed": bluealsa_installed(),
        "running": bluealsa_running(),
        "mac": st.get("mac"),
        "name": st.get("name"),
        "mode": st.get("mode", "talk"),
        "mirror": bool(st.get("mirror", True)),
        "enabled": bool(st.get("enabled", False)),
        "volume": get_volume(st),
        "connected": False,
    }
    if st.get("mac") and shutil.which("bluetoothctl"):
        code, text = btctl("info", st["mac"], timeout=8)
        if code == 0:
            info = parse_info(text)
            out["connected"] = bool(info.get("connected"))
            out["name"] = info.get("name", out["name"])
    return out


def scan(seconds: float = 12.0) -> dict[str, Any]:
    """Look for nearby Bluetooth audio devices (put AirPods in pairing mode first)."""
    if shutil.which("bluetoothctl") is None:
        return {"ok": False, "message": "bluetoothctl is not installed on the robot.", "devices": []}
    seconds = max(4.0, min(float(seconds), 30.0))
    btctl("--timeout", str(int(seconds)), "scan", "on", timeout=seconds + 10)
    _, text = btctl("devices", timeout=10)
    devices = []
    for dev in parse_devices(text):
        code, info_text = btctl("info", dev["mac"], timeout=8)
        info = parse_info(info_text) if code == 0 else {}
        if info.get("audio") or "airpods" in dev["name"].lower():
            devices.append({**dev, "paired": bool(info.get("paired")), "connected": bool(info.get("connected"))})
    return {"ok": True, "devices": devices,
            "message": f"Found {len(devices)} audio device(s)." if devices else
            "No headphones found. Open the AirPods case lid, hold the case button until the light flashes white, then scan again."}


def connect(mac: str, mode: str = "talk", mirror: bool = True) -> dict[str, Any]:
    """Pair (if needed), trust and connect the headset, then route audio to it."""
    mac = (mac or "").upper()
    if not valid_mac(mac):
        return {"ok": False, "message": "Invalid Bluetooth address."}
    if mode not in PROFILES:
        mode = "talk"
    if not bluealsa_installed():
        return {"ok": False, "message": "AirPods support (BlueALSA) is not installed yet. Use 'Install AirPods support' first."}
    if not bluealsa_running():
        started = ensure_service()
        if not started["ok"]:
            return {"ok": False, "message": started["message"]}
    code, info_text = btctl("info", mac, timeout=8)
    info = parse_info(info_text) if code == 0 else {}
    log: list[str] = []
    if not info.get("paired"):
        code, out = btctl("pair", mac, timeout=40)
        log.append(out.strip()[-200:])
        if code != 0 and "AlreadyExists" not in out:
            return {"ok": False, "message": "Pairing failed. Put the AirPods in pairing mode (lid open, hold the case button) and try again.", "log": log}
    btctl("trust", mac, timeout=10)
    code, out = btctl("connect", mac, timeout=30)
    log.append(out.strip()[-200:])
    if code != 0 and "Connection successful" not in out:
        return {"ok": False, "message": "Could not connect. Take the AirPods out of the case (or close and reopen it) and try again.", "log": log}
    time.sleep(3.0)  # let the audio profiles attach
    profile, note = resolve_profile({"mac": mac, "mode": mode})
    if profile is None:
        return {"ok": False, "message": note, "log": log}
    try:
        ALSA_CONF.parent.mkdir(parents=True, exist_ok=True)
        ALSA_CONF.write_text(alsa_conf_text(mac, profile if profile == "a2dp" else mode), encoding="utf-8")
    except OSError as exc:
        return {"ok": False, "message": f"Connected, but could not write the audio settings: {exc}", "log": log}
    name = parse_info(btctl("info", mac, timeout=8)[1]).get("name", mac)
    save_state({"mac": mac, "name": name, "mode": mode, "active_profile": profile, "mirror": bool(mirror),
                "enabled": True, "volume": get_volume(), "updated": time.time(), "connected_at": time.time()})
    what = "microphone + speaker" if profile == "sco" else "sound only"
    return {"ok": True, "message": f"{name} connected ({what}). {note}".strip(), "log": log}


def update(mode: str | None = None, mirror: bool | None = None, enabled: bool | None = None,
           volume: int | None = None) -> dict[str, Any]:
    st = load_state()
    if not st.get("mac"):
        return {"ok": False, "message": "No headset connected yet."}
    if mode in PROFILES and mode != st.get("mode"):
        st["mode"] = mode
        st.pop("active_profile", None)   # re-check which audio channel exists for the new mode
        try:
            ALSA_CONF.write_text(alsa_conf_text(st["mac"], mode), encoding="utf-8")
        except OSError as exc:
            return {"ok": False, "message": f"Could not update audio settings: {exc}"}
    if mirror is not None:
        st["mirror"] = bool(mirror)
    if enabled is not None:
        st["enabled"] = bool(enabled)
    if volume is not None:
        try:
            st["volume"] = max(0, min(100, int(volume)))
        except (TypeError, ValueError):
            return {"ok": False, "message": "Volume must be 0-100."}
    st["updated"] = time.time()
    save_state(st)
    return {"ok": True, "message": "Headset settings saved."}


def disconnect() -> dict[str, Any]:
    st = load_state()
    if st.get("mac"):
        btctl("disconnect", st["mac"], timeout=15)
    st["enabled"] = False
    save_state(st)
    return {"ok": True, "message": "Headset disconnected; sound is back on the robot speaker."}


# --------------------------------------------------------------------------
# Used by speech (output) and guide mode (microphone)
# --------------------------------------------------------------------------

def active() -> dict[str, Any] | None:
    """The headset to use right now, or None (not set up / switched off)."""
    st = load_state()
    if not st.get("enabled") or not valid_mac(str(st.get("mac", ""))):
        return None
    return st


# --------------------------------------------------------------------------
# Which audio channels BlueALSA really has for the headset
# --------------------------------------------------------------------------

def parse_pcm_list(text: str, mac: str) -> set[str]:
    """Profiles ("a2dp" / "sco") BlueALSA lists for ``mac``.

    Understands ``bluealsa-aplay -L`` (``bluealsa:DEV=..,PROFILE=..``) and
    ``bluealsactl``/``bluealsa-cli list-pcms`` (``/org/bluealsa/hci0/dev_XX_../a2dpsrc/sink``).
    """
    mac = mac.upper()
    dev_path = "dev_" + mac.replace(":", "_")
    found: set[str] = set()
    for line in text.splitlines():
        line = line.strip()
        m = re.search(r"DEV=([0-9A-Fa-f:]{17}).*?PROFILE=(\w+)", line)
        if m and m.group(1).upper() == mac:
            prof = m.group(2).lower()
            found.add("a2dp" if prof.startswith("a2dp") else "sco" if prof in ("sco", "hfp", "hsp") else prof)
            continue
        if dev_path in line.upper().replace("DEV_", "dev_"):
            low = line.lower()
            if "a2dp" in low:
                found.add("a2dp")
            if any(k in low for k in ("hfp", "hsp", "sco")):
                found.add("sco")
    return found


def available_profiles(mac: str) -> set[str] | None:
    """Audio channels BlueALSA currently has for ``mac`` (None = cannot tell)."""
    for cmd in (["bluealsactl", "list-pcms"], ["bluealsa-cli", "list-pcms"], ["bluealsa-aplay", "-L"]):
        if shutil.which(cmd[0]) is None:
            continue
        code, out = _run(cmd, timeout=8)
        if code == 0:
            return parse_pcm_list(out, mac)
    return None


def desktop_audio_conflict() -> str | None:
    """'pulseaudio' / 'pipewire' if the desktop sound system is running.

    On desktop images it also claims Bluetooth headphones, leaving BlueALSA
    without an audio channel ("Couldn't get BlueALSA PCM: PCM not found").
    """
    for name in ("pulseaudio", "pipewire"):
        code, _ = _run(["pgrep", "-x", name], timeout=5)
        if code == 0:
            return name
    return None


def free_bluetooth_from_pulseaudio() -> bool:
    """Unload PulseAudio's Bluetooth modules for each logged-in user (best effort).

    Only Bluetooth audio is affected; the robot speaker keeps working. Lasts
    until that user's PulseAudio restarts (e.g. next login).
    """
    freed = False
    run_root = Path("/run/user")
    try:
        users = [d for d in run_root.iterdir() if (d / "pulse" / "native").exists()]
    except OSError:
        users = []
    for d in users:
        try:
            import pwd

            user = pwd.getpwuid(d.stat().st_uid).pw_name
        except Exception:
            continue
        for module in ("module-bluetooth-discover", "module-bluetooth-policy"):
            code, _ = _run(["runuser", "-u", user, "--", "env", f"XDG_RUNTIME_DIR={d}", "pactl",
                            "unload-module", module], timeout=10)
            freed = freed or code == 0
    return freed


def reconnect(mac: str) -> None:
    """Disconnect and reconnect so the headset attaches to BlueALSA's profiles.

    BlueALSA only offers its headset/audio profiles to devices that connect
    while it is running; AirPods connected earlier have no BlueALSA audio.
    """
    btctl("disconnect", mac, timeout=15)
    time.sleep(2.0)
    btctl("connect", mac, timeout=30)
    time.sleep(4.0)


def resolve_profile(st: dict[str, Any], allow_reconnect: bool = True) -> tuple[str | None, str]:
    """Pick the audio channel to use now; returns (profile or None, note for the user).

    Prefers the chosen mode's profile; reconnects once if BlueALSA lacks it;
    falls back to the other profile (e.g. A2DP sound when the AirPods' call
    audio/microphone is not available on this robot).
    """
    mac = str(st.get("mac", ""))
    wanted = PROFILES.get(st.get("mode", "talk"), "sco")
    other = "a2dp" if wanted == "sco" else "sco"
    avail = available_profiles(mac)
    if avail is None:
        return wanted, ""
    conflict = None
    if wanted not in avail and allow_reconnect:
        conflict = desktop_audio_conflict()
        if conflict == "pulseaudio":
            free_bluetooth_from_pulseaudio()
        reconnect(mac)
        avail = available_profiles(mac) or set()
    if wanted in avail:
        return wanted, ""
    if other in avail:
        if wanted == "sco":
            return other, ("The AirPods' call audio (microphone) is not available on this robot, so sound goes "
                           "through normal stereo audio (\"Hear only\"); the robot keeps using its own microphone.")
        return other, "Stereo audio is not available; using the AirPods' call audio instead."
    hint = ""
    if conflict == "pipewire":
        hint = (" The robot's desktop sound system (PipeWire) is running and may be holding the AirPods' audio;"
                " log out of the robot's desktop session or disable PipeWire's Bluetooth support, then retry.")
    elif conflict == "pulseaudio":
        hint = " (PulseAudio's Bluetooth support was switched off for this; if it keeps failing, restart the robot.)"
    return None, ("BlueALSA has no audio channel for the AirPods. Put them back in the case for 10 seconds, take them "
                  "out, press Connect again, then test. If it still fails, turn the robot off and on once." + hint)


def output_device(st: dict[str, Any]) -> str:
    """ALSA device for the headset, through ALSA's converter.

    Headset links only accept fixed formats (call mode: 8/16 kHz mono; A2DP:
    44.1/48 kHz stereo). ``plug:`` converts the robot's speech files to
    whatever the link needs, so they play instead of failing silently.
    """
    profile = st.get("active_profile") or PROFILES.get(st.get("mode", "talk"), "sco")
    return f"plug:'bluealsa:DEV={st['mac']},PROFILE={profile}'"


DEFAULT_VOLUME = 80


def get_volume(st: dict[str, Any] | None = None) -> int:
    st = st if st is not None else load_state()
    try:
        return max(0, min(100, int(st.get("volume", DEFAULT_VOLUME))))
    except (TypeError, ValueError):
        return DEFAULT_VOLUME


def scaled_wav(wav_path: str, volume: int) -> str:
    """Return a copy of ``wav_path`` at ``volume`` % (or the original at 100 %).

    Software volume works the same in every headset mode and on every
    BlueALSA version (hardware volume controls differ between them).
    """
    if volume >= 100:
        return wav_path
    import wave

    import numpy as np

    with wave.open(wav_path, "rb") as src:
        params = src.getparams()
        frames = src.readframes(params.nframes)
    if params.sampwidth != 2:
        return wav_path  # only 16-bit PCM is scaled; others play unchanged
    data = (np.frombuffer(frames, dtype="<i2").astype(np.float32) * (volume / 100.0)).clip(-32768, 32767)
    out = Path("/tmp") / f"guider_headset_{os.getpid()}_{threading.get_ident()}.wav"
    with wave.open(str(out), "wb") as dst:
        dst.setparams(params)
        dst.writeframes(data.astype("<i2").tobytes())
    return str(out)


def _play(st: dict[str, Any], wav_path: str) -> subprocess.Popen:
    path = scaled_wav(wav_path, get_volume(st))
    return subprocess.Popen(["aplay", "-q", "-D", output_device(st), path],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def make_test_wav(path: str = "/tmp/guider_headset_test.wav") -> str:
    """A short, friendly three-note chime (16-bit, 48 kHz, mono)."""
    import math
    import wave

    import numpy as np

    rate = 48000
    parts = []
    for freq in (660.0, 880.0, 1320.0):
        t = np.arange(int(rate * 0.22)) / rate
        env = np.minimum(1.0, t / 0.01) * np.exp(-4.0 * t)          # soft attack, decay
        parts.append(np.sin(2 * math.pi * freq * t) * env * 0.6)
        parts.append(np.zeros(int(rate * 0.05)))
    samples = (np.concatenate(parts) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.tobytes())
    return path


def test_sound() -> dict[str, Any]:
    """Play the test chime on the connected headset only (blocking, ~1 s).

    Works whenever a headset is known and connected, even if it is switched
    off for robot speech ("connected · off" in the app).
    """
    st = load_state()
    if not valid_mac(str(st.get("mac", ""))):
        return {"ok": False, "message": "Connect your AirPods first (Scan → Connect)."}
    if not bluealsa_running():
        started = ensure_service()
        if not started["ok"]:
            return {"ok": False, "message": started["message"]}
    if shutil.which("aplay") is None:
        return {"ok": False, "message": "aplay is missing on the robot (package alsa-utils)."}
    wav = make_test_wav()
    note = ""
    detail = ""
    for attempt in range(2):
        profile, note = resolve_profile(st, allow_reconnect=True)
        if profile is None:
            return {"ok": False, "message": note}
        if profile != st.get("active_profile"):
            st["active_profile"] = profile
            save_state(st)
        try:
            proc = _play(st, wav)
            _, err = proc.communicate(timeout=15)
        except Exception as exc:
            return {"ok": False, "message": f"Test sound failed: {exc}"}
        if proc.returncode == 0:
            what = "call audio" if profile == "sco" else "stereo audio"
            return {"ok": True, "message": f"Played the test sound ({what}) at volume {get_volume(st)} %. "
                                           f"Did you hear it? {note}".strip()}
        detail = (err or b"").decode(errors="replace").strip()[-300:]
        if "PCM not found" not in detail or attempt == 1:
            break
        reconnect(st["mac"])   # profiles were missing: attach the AirPods to BlueALSA and retry once
    return {"ok": False, "message": "The robot could not play to the AirPods. Put them in your ears, press Connect "
                                    f"again, then test. ({detail})"}


def wav_level(path: str) -> tuple[float, float]:
    """(rms, peak) of a 16-bit WAV as fractions of full scale."""
    import wave

    import numpy as np

    with wave.open(path, "rb") as w:
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32)
    if data.size == 0:
        return 0.0, 0.0
    return float(np.sqrt(np.mean(data ** 2)) / 32768.0), float(np.max(np.abs(data)) / 32768.0)


def mic_test(seconds: float = 4.0, path: str = "/tmp/guider_headset_mic.wav") -> dict[str, Any]:
    """Record a few seconds from the AirPods microphone and play it back on the AirPods."""
    st = load_state()
    if not valid_mac(str(st.get("mac", ""))):
        return {"ok": False, "message": "Connect your AirPods first (Scan → Connect)."}
    if st.get("mode", "talk") != "talk":
        return {"ok": False, "message": "The AirPods microphone only works in 🎙️ Talk & hear mode. "
                                        "Choose it, press 💾 Apply mode, then test the microphone again."}
    if shutil.which("arecord") is None:
        return {"ok": False, "message": "arecord is missing on the robot (package alsa-utils)."}
    if not bluealsa_running():
        started = ensure_service()
        if not started["ok"]:
            return {"ok": False, "message": started["message"]}
    profile, note = resolve_profile(st, allow_reconnect=True)
    if profile != "sco":
        if profile is not None:
            st["active_profile"] = profile
            save_state(st)
        return {"ok": False, "message": note or "The AirPods' call audio (microphone) is not available on this robot."}
    if st.get("active_profile") != "sco":
        st["active_profile"] = "sco"
        save_state(st)
    cmd = ["arecord", "-q", "-D", input_device(st), "-f", "S16_LE", "-r", "16000", "-c", "1",
           "-d", str(max(1, int(seconds))), path]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=seconds + 15)
    except Exception as exc:
        return {"ok": False, "message": f"Recording from the AirPods failed: {exc}"}
    if proc.returncode != 0:
        err = (proc.stderr or b"").decode(errors="replace").strip()[-300:]
        busy = " (Guide Mode may be using the microphone right now – stop it, then test.)" if "busy" in err.lower() else ""
        return {"ok": False, "message": f"Could not record from the AirPods microphone: {err}{busy}"}
    try:
        rms, peak = wav_level(path)
    except Exception as exc:
        return {"ok": False, "message": f"Recorded, but could not read the sound: {exc}"}
    try:
        _play(st, path).communicate(timeout=seconds + 10)   # let the person hear themself
    except Exception:
        pass
    level = int(round(min(1.0, peak) * 100))
    if peak < 0.02:
        return {"ok": False, "level": level,
                "message": "The AirPods microphone recorded only silence. Put both AirPods in your ears, press "
                           "Connect again, then test and speak while it records."}
    return {"ok": True, "level": level,
            "message": f"AirPods microphone works (loudest sound {level} %). You should have heard your "
                       "recording played back. Start Guide Mode and it will listen through the AirPods."}


def mirror_play(wav_path: str) -> bool:
    """Play ``wav_path`` on the headset too (non-blocking). Never raises."""
    try:
        st = active()
        if st is None or not wav_path or not os.path.exists(wav_path) or shutil.which("aplay") is None:
            return False
        with _mirror_lock:
            # Drop finished players; stop a still-running one (a new sentence replaces it).
            for p in list(_mirror_procs):
                if p.poll() is not None:
                    _mirror_procs.remove(p)
                else:
                    p.terminate()
                    _mirror_procs.remove(p)
            proc = _play(st, wav_path)
            _mirror_procs.append(proc)
        return True
    except Exception:
        return False


_speaker_forced_until = 0.0


def force_robot_speaker(seconds: float = 8.0) -> None:
    """For the next ``seconds``, speech plays on the robot's own speaker even if
    the AirPods are set to be the only output (used for "AirPods are connected")."""
    global _speaker_forced_until
    _speaker_forced_until = max(_speaker_forced_until, time.time() + seconds)


def robot_speaker_volume(headset_playing: bool = False) -> float:
    """Robot speaker loudness 0.0-1.0 (1.0 = as before).

    ``GUIDER_SPEAKER_VOLUME`` (Guide Mode sets 0.35 by default) or the number in
    ``data/guide/speaker_volume``. The file ``data/guide/speaker_off`` silences
    the robot speaker while the AirPods play the speech (AirPods only).
    """
    if time.time() < _speaker_forced_until:
        return 1.0                             # "AirPods are connected." on the robot speaker
    base = os.environ.get("GIGI_GUIDE_DIR")
    if not base:
        try:
            from gigi.core.config import DATA_DIR

            base = os.path.join(str(DATA_DIR), "guide")
        except Exception:
            base = "data/guide"
    if headset_playing and os.path.exists(os.path.join(base, "speaker_off")):
        return 0.0
    value = os.environ.get("GUIDER_SPEAKER_VOLUME", "")
    try:
        path = os.path.join(base, "speaker_volume")
        if os.path.exists(path):
            value = open(path, encoding="utf-8").read().strip() or value
    except OSError:
        pass
    try:
        return min(1.0, max(0.0, float(value))) if value else 1.0
    except ValueError:
        return 1.0


def speaker_muted() -> bool:
    """True when the headset should be the ONLY output (mirror switched off)."""
    if time.time() < _speaker_forced_until:
        return False
    st = active()
    return bool(st is not None and not st.get("mirror", True))


def mic_state(strict: bool = False) -> dict[str, Any] | None:
    """The headset whose microphone should be used now ("Talk & hear" mode), or None.

    ``strict`` also requires the call channel to have been seen last time;
    normally it is (re)tried on every listen, because a connection made while
    the AirPods were not ready leaves "stereo only" recorded and would
    otherwise switch the microphone off for good.
    """
    st = active()
    if st is None or st.get("mode", "talk") != "talk":
        return None   # "Hear only" (A2DP) has no microphone -> the robot's own microphone is used
    if strict and st.get("active_profile", "sco") != "sco":
        return None
    return st


_last_mic_reconnect = 0.0
MIC_RECONNECT_EVERY = 90.0


def _maybe_reconnect_for_mic(st: dict[str, Any]) -> bool:
    """Reconnect the AirPods (rate-limited) so BlueALSA offers the call channel again."""
    global _last_mic_reconnect
    now = time.time()
    if now - _last_mic_reconnect < MIC_RECONNECT_EVERY:
        return False
    _last_mic_reconnect = now
    print("[Headset] AirPods call channel (microphone) missing - reconnecting the AirPods...")
    try:
        if desktop_audio_conflict() == "pulseaudio":
            free_bluetooth_from_pulseaudio()
        reconnect(str(st["mac"]))
        return True
    except Exception as exc:
        print(f"[Headset] Reconnect failed: {exc}")
        return False


def input_device(st: dict[str, Any]) -> str:
    """ALSA capture device of the headset microphone (same naming as playback)."""
    return f"plug:'bluealsa:DEV={st['mac']},PROFILE=sco'"


class MicBoost:
    """Automatic gain for the AirPods microphone (makes it more sensitive).

    The AirPods' call microphone is quiet (8/16 kHz, low level), so soft
    speech was often missed by the voice detector. Each block is amplified
    up to ``max_gain`` times (``GUIDER_MIC_GAIN``, default 6) so the loudest
    recent sound reaches ``target_peak``; loud speech is turned down at once
    so it does not clip. Near-silent blocks (below ``gate``) are only lightly
    amplified so background hiss is not turned into "speech".
    """

    def __init__(self, max_gain: float | None = None, target_peak: float = 14000.0,
                 gate: float = 60.0) -> None:
        if max_gain is None:
            try:
                max_gain = float(os.environ.get("GUIDER_MIC_GAIN", "6"))
            except ValueError:
                max_gain = 6.0
        self.max_gain = max(1.0, float(max_gain))
        self.target_peak = float(target_peak)
        self.gate = float(gate)
        self.level = self.target_peak / self.max_gain    # start sensitive
        self.gain = self.max_gain

    def process(self, block: Any) -> Any:
        import numpy as np

        if self.max_gain <= 1.0 or len(block) == 0:
            return block
        x = block.astype(np.float32)
        peak = float(np.max(np.abs(x)))
        rms = float(np.sqrt(np.mean(x * x)))
        # Follow loud sounds at once, forget them slowly (~3 s).
        self.level = peak if peak > self.level else 0.93 * self.level + 0.07 * peak
        want = min(self.max_gain, self.target_peak / max(self.level, 1.0))
        if rms < self.gate:                       # silence / hiss: don't blow it up
            want = min(want, 2.0)
        # Turn down immediately, turn up gently.
        self.gain = want if want < self.gain else self.gain + 0.5 * (want - self.gain)
        self.gain = max(1.0, self.gain)
        return np.clip(x * self.gain, -32768, 32767).astype(np.int16)


class HeadsetInputStream:
    """Microphone stream from the headset, shaped like ``sounddevice.InputStream``.

    ``arecord`` reads the AirPods microphone through BlueALSA (the same ALSA
    device naming that made playback work), so it does not depend on
    PortAudio listing the headset. Each block is passed to ``callback`` as
    ``callback(indata[frames, 1] int16, frames, None, None)``.
    """

    def __init__(self, proc: subprocess.Popen, callback: Any, blocksize: int,
                 boost: "MicBoost | None" = None) -> None:
        self.proc = proc
        self.callback = callback
        self.blocksize = max(256, int(blocksize))
        self.boost = boost if boost is not None else MicBoost()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def _reader(self) -> None:
        import numpy as np

        need = self.blocksize * 2
        out = self.proc.stdout
        while not self._stop.is_set() and out is not None:
            data = out.read(need)
            if not data:
                break
            usable = len(data) - (len(data) % 2)
            block = np.frombuffer(data[:usable], dtype=np.int16)
            if self.boost is not None:
                block = self.boost.process(block)
            block = block.reshape(-1, 1)
            try:
                self.callback(block, len(block), None, None)
            except Exception:
                pass

    def start(self) -> None:
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._reader, name="headset-mic", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def close(self) -> None:
        self._stop.set()
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except Exception:
                self.proc.kill()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    @property
    def active(self) -> bool:
        return self.proc.poll() is None and not self._stop.is_set()

    def __enter__(self) -> "HeadsetInputStream":
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


CONNECTED_MESSAGE = "AirPods are connected."
CONNECTED_SCREEN_TEXT = "AirPods connected"
SCREEN_SECONDS = 8.0


class ConnectAnnouncer:
    """Lets the running activity say "AirPods are connected." after a Connect.

    The daemon connects the AirPods, but the robot's voice lives in the
    activity process, so the activity watches the saved state for a new
    ``connected_at`` time and speaks when it changes.
    """

    def __init__(self, interval: float = 1.5) -> None:
        self.interval = interval
        self._stop = threading.Event()
        self._last = float(load_state().get("connected_at", 0.0) or 0.0)   # don't announce old ones

    def check(self) -> str | None:
        st = load_state()
        ts = float(st.get("connected_at", 0.0) or 0.0)
        if ts > self._last:
            self._last = ts
            if st.get("mode", "talk") == "talk":
                return CONNECTED_MESSAGE + " You can talk to me through them."
            return CONNECTED_MESSAGE
        return None

    def start(self, speak: Any, show: Any = None) -> "ConnectAnnouncer":
        """``speak(text)`` says it (on the robot speaker); ``show(text|None)`` puts it on the screen."""
        def _loop() -> None:
            while not self._stop.wait(self.interval):
                try:
                    msg = self.check()
                    if msg:
                        print(f"[Headset] {CONNECTED_MESSAGE}")
                        announce_on_robot(msg, speak, show)
                except Exception as exc:
                    print(f"[Headset] Announcement failed: {exc}")

        threading.Thread(target=_loop, name="airpods-announcer", daemon=True).start()
        return self

    def stop(self) -> None:
        self._stop.set()


def announce_on_robot(msg: str, speak: Any, show: Any = None,
                      screen_text: str = CONNECTED_SCREEN_TEXT, seconds: float = SCREEN_SECONDS) -> None:
    """Say ``msg`` through the robot's speaker and show ``screen_text`` on the face screen."""
    if show is not None:
        try:
            show(screen_text)
            t = threading.Timer(seconds, show, args=(None,))
            t.daemon = True
            t.start()
        except Exception as exc:
            print(f"[Headset] Screen message failed: {exc}")
    force_robot_speaker(seconds)
    speak(msg)


def face_text(face: Any) -> Any:
    """``show(text)`` for a FaceDisplay: a text card on the face (``None`` clears it)."""
    def _show(text: str | None) -> None:
        if face is not None:
            face.overlay_text = text
    return _show


def airpods_only() -> bool:
    """True (default): listen ONLY through the AirPods; the robot's microphone stays off.

    Set ``GUIDER_MIC=any`` in the robot service's environment to allow the
    robot's own microphone again when no AirPods are listening.
    """
    return os.environ.get("GUIDER_MIC", "airpods").strip().lower() != "any"


_last_mic_off_note = 0.0


def note_robot_mic_off() -> None:
    """Log (at most every 30 s) that nothing is listening because the AirPods are not ready."""
    global _last_mic_off_note
    now = time.time()
    if now - _last_mic_off_note >= 30.0:
        _last_mic_off_note = now
        print("[Headset] Robot microphone is OFF (AirPods only). Connect the AirPods in 'Talk & hear' "
              "mode to talk to the robot, or type in the app.")


def open_input_stream(samplerate: int, callback: Any, blocksize: int = 8192,
                      probe_seconds: float = 0.6) -> HeadsetInputStream | None:
    """Start recording from the headset microphone, or return None to use the robot's mic."""
    st = mic_state()
    if st is None:
        known = active()
        if known is not None:
            print(f"[Headset] Not using the AirPods microphone (mode={known.get('mode', 'talk')}); "
                  "choose 'Talk & hear' to listen through them.")
        return None
    if shutil.which("arecord") is None:
        print("[Headset] arecord is missing (alsa-utils); using the robot microphone.")
        return None
    mac = str(st.get("mac", ""))
    try:
        avail = available_profiles(mac)
    except Exception:
        avail = None
    if avail is not None and "sco" not in avail and _maybe_reconnect_for_mic(st):
        avail = available_profiles(mac)
    for attempt in range(2):
        proc = _start_arecord(st, samplerate)
        if proc is None:
            return None
        time.sleep(probe_seconds)          # a missing call-audio channel fails at once
        if proc.poll() is None:
            if st.get("active_profile") != "sco":
                st["active_profile"] = "sco"   # speech goes to the AirPods' call channel too
                save_state(st)
            print(f"[Headset] Listening through the {st.get('name') or 'headset'} microphone.")
            return HeadsetInputStream(proc, callback, blocksize)
        err = (proc.stderr.read() if proc.stderr else b"").decode(errors="replace").strip()
        if attempt == 0 and _maybe_reconnect_for_mic(st):
            continue
        print(f"[Headset] AirPods microphone not available ({err[-200:] or 'arecord exited'}). "
              "Check the AirPods are out of the case and connected.")
        return None
    return None


def _start_arecord(st: dict[str, Any], samplerate: int) -> subprocess.Popen | None:
    cmd = ["arecord", "-q", "-D", input_device(st), "-f", "S16_LE", "-r", str(int(samplerate)),
           "-c", "1", "-t", "raw"]
    try:
        return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError:
        return None


def headset_input_index() -> int | None:
    """sounddevice/PortAudio index of the headset microphone, if PortAudio lists it."""
    if mic_state(strict=True) is None:
        return None
    try:
        import sounddevice as sd  # type: ignore

        for i, dev in enumerate(sd.query_devices()):
            if dev.get("max_input_channels", 0) > 0 and ALSA_DEVICE in str(dev.get("name", "")):
                return i
    except Exception:
        return None
    return None
