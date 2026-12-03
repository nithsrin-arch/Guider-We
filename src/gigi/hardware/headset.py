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
AUDIO_ICONS = ("audio-headset", "audio-headphones", "audio-card", "audio-speakers")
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
    info["audio"] = icon.startswith(AUDIO_ICONS) or any(
        u.startswith(h) for u in info["uuids"] for h in AUDIO_UUID_HINTS
    ) or "airpods" in str(info.get("name", "")).lower()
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
    _run(["systemctl", "start", "bluealsa"], timeout=15)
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
    try:
        ALSA_CONF.parent.mkdir(parents=True, exist_ok=True)
        ALSA_CONF.write_text(alsa_conf_text(mac, mode), encoding="utf-8")
    except OSError as exc:
        return {"ok": False, "message": f"Connected, but could not write the audio settings: {exc}", "log": log}
    name = parse_info(btctl("info", mac, timeout=8)[1]).get("name", mac)
    save_state({"mac": mac, "name": name, "mode": mode, "mirror": bool(mirror), "enabled": True,
                "updated": time.time()})
    return {"ok": True, "message": f"{name} connected ({'microphone + speaker' if mode == 'talk' else 'sound only'}).",
            "log": log}


def update(mode: str | None = None, mirror: bool | None = None, enabled: bool | None = None) -> dict[str, Any]:
    st = load_state()
    if not st.get("mac"):
        return {"ok": False, "message": "No headset connected yet."}
    if mode in PROFILES and mode != st.get("mode"):
        st["mode"] = mode
        try:
            ALSA_CONF.write_text(alsa_conf_text(st["mac"], mode), encoding="utf-8")
        except OSError as exc:
            return {"ok": False, "message": f"Could not update audio settings: {exc}"}
    if mirror is not None:
        st["mirror"] = bool(mirror)
    if enabled is not None:
        st["enabled"] = bool(enabled)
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


def output_device(st: dict[str, Any]) -> str:
    return f"bluealsa:DEV={st['mac']},PROFILE={PROFILES.get(st.get('mode', 'talk'), 'sco')}"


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
            proc = subprocess.Popen(["aplay", "-q", "-D", output_device(st), wav_path],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            _mirror_procs.append(proc)
        return True
    except Exception:
        return False


def speaker_muted() -> bool:
    """True when the headset should be the ONLY output (mirror switched off)."""
    st = active()
    return bool(st is not None and not st.get("mirror", True))


def headset_input_index() -> int | None:
    """sounddevice/PortAudio index of the headset microphone, if usable."""
    st = active()
    if st is None or st.get("mode", "talk") != "talk":
        return None
    try:
        import sounddevice as sd  # type: ignore

        for i, dev in enumerate(sd.query_devices()):
            if dev.get("max_input_channels", 0) > 0 and ALSA_DEVICE in str(dev.get("name", "")):
                return i
    except Exception:
        return None
    return None
