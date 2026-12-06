#!/usr/bin/env python3
"""Background command and activity service for the Gigi robot.

This module connects the mobile and web applications to the robot's activity,
interaction, speech, calibration, and movement subsystems. It provides four
transport adapters over a shared, newline-delimited command protocol:

* TCP streams, listening on all IPv4 interfaces.
* WebSocket streams, using a small subset of RFC 6455: HTTP upgrade negotiation,
  payload-length decoding, optional incoming masking, and outgoing text frames.
* Classic Bluetooth RFCOMM sockets, where the platform supports them.
* Serial streams, including Linux kernel RFCOMM devices used for Serial Port
  Profile (SPP) connections.

Only one client may own the command channel at a time. Listener threads remain
independent, while a lock protects ownership of the active client. Commands
start subprocesses rather than importing activities into the daemon, isolating
activity state and allowing the execution manager to preempt a foreground or
ambient process. Subprocess output is drained concurrently to avoid pipe
backpressure. Optional ambient ``alive_mode.py`` execution yields to foreground
activities and resumes after their completion.

Protocol:
    Clients send UTF-8 JSON objects terminated by a newline. The common fields
    are ``command`` and ``name``; command-specific fields include ``ssid``,
    ``password``, ``plan``, ``interaction``, and ``images``. For example::

        {"command": "run", "name": "reading_fluency"}
        {"command": "wifi_connect", "ssid": "RobotLab", "password": "secret"}
        {"command": "save_plan", "name": "lesson", "plan": {"steps": []}}

    Supported JSON commands are ``run``, ``calibrate``, ``stop``, ``status``,
    ``list``, ``wifi_scan`` / ``wifi-scan``, ``wifi_status`` / ``wifi-status``,
    ``wifi_connect`` / ``wifi-connect``, ``sleep`` / ``pause``, ``wake``,
    ``identify`` / ``wave``, ``save_plan``, ``save_custom_interaction``,
    ``guide_status``, ``guide_config``, ``guide_control`` (camera guide mode),
    and ``exit``. Most commands also accept a plain-text form, such as
    ``run reading_fluency``; unrecognized plain-text input is treated as a
    script name.

    Responses are newline-terminated JSON dictionaries with a ``status`` field
    and command-specific data. Foreground completion notifications additionally
    contain ``event``, ``name``, ``type``, and ``returncode``. Async Wi-Fi workers
    and subprocess callbacks report to whichever client is active at send time;
    the protocol does not assign request IDs.

Dependencies:
    Python 3.10+ and the Gigi package are required. NetworkManager's ``nmcli``
    provides Wi-Fi management. Linux Bluetooth support may require ``rfcomm``,
    ``sdptool``, suitable device permissions, and a configured SPP service.
    Serial transport requires optional ``pyserial``. Robot activity subprocesses
    may require X11, audio devices, and motor hardware. X11 authorization is
    discovered dynamically rather than hard-coded to a single user's session.
    Speech pregeneration lazily imports the speech subsystem.

Safety and deployment:
    The ``run`` command checks motor calibration before allowing non-calibration
    activities. Transport listeners do not provide authentication, encryption,
    or authorization and should only be exposed on a trusted network. This
    WebSocket adapter is not a general-purpose RFC 6455 implementation: it does
    not assemble fragmented messages or handle ping/pong control frames, and
    expects the HTTP upgrade request to arrive in one read. WebSocket commands
    must still contain the application's newline delimiter.

    Running this module starts long-lived daemon threads and a foreground idle
    loop. ``KeyboardInterrupt`` ends that loop; it is not a comprehensive
    subprocess or transport shutdown procedure.
"""

import os
import sys
import json
import time
import socket
import threading
import subprocess
import argparse
import hashlib
import base64
import struct
import logging
import signal
from typing import Any, Callable, TextIO

from gigi.core.config import (
    PROJECT_ROOT,
    ASSETS_DIR,
    DEFAULT_TCP_PORT,
    DEFAULT_RFCOMM_CHANNEL,
)
from gigi.core.remote_access import (
    get_hotspot_status,
    start_wifi_hotspot,
    stop_wifi_hotspot,
    enable_bt_ssh,
    disable_bt_ssh,
    get_bt_ssh_status,
    run_bt_shell_command,
    send_bt_shell_input,
    stop_bt_shell_command,
    get_bt_shell_status,
)
from gigi.hardware.identity import get_robot_bt_name, mark_first_bt_connection_done

logger = logging.getLogger("gigi.daemon")

# --- Shared State and Type Aliases ---
# Dictionary shapes are intentionally extensible: activity metadata and protocol
# responses contain command-specific fields beyond a fixed common schema.
ScriptInfo = dict[str, Any]
CommandResponse = dict[str, Any]
CompletionCallback = Callable[[str, str, int], None]

execution_manager: "ExecutionManager | None" = None
active_client: "ConnectionWrapper | None" = None
active_client_lock = threading.Lock()
MAX_BUFFER_SIZE = 10 * 1024 * 1024
_rfcomm_cache: dict[str, tuple[float, bool]] = {}
_rfcomm_cache_lock = threading.Lock()
_calib_controller_lock = threading.Lock()
_calib_controller: Any = None
_calib_worker_lock = threading.Lock()
_calib_gesture_stop_event: threading.Event | None = None
_calib_worker_thread: threading.Thread | None = None


def _get_calib_controller() -> Any:
    """Return a shared PCA9685Controller instance for interactive calibration."""
    global _calib_controller
    with _calib_controller_lock:
        if _calib_controller is None or not getattr(_calib_controller, "is_hardware_available", False):
            from gigi.hardware.motors import PCA9685Controller
            _calib_controller = PCA9685Controller()
        return _calib_controller


def _stop_calib_worker_locked() -> None:
    """Stop and join any active calibration worker while holding _calib_worker_lock."""
    global _calib_gesture_stop_event, _calib_worker_thread
    ev = _calib_gesture_stop_event
    worker = _calib_worker_thread
    if ev is not None:
        ev.set()
    if worker is not None and worker.is_alive() and worker is not threading.current_thread():
        worker.join(timeout=2.0)
        if worker.is_alive():
            raise RuntimeError("Previous calibration motion is still stopping; please try again.")
    _calib_gesture_stop_event = None
    _calib_worker_thread = None


import contextlib


def _pause_for_interactive_calibration() -> None:
    """Stop any active foreground script or calibration worker while keeping ambient face display alive."""
    if execution_manager is not None:
        should_stop_fg = False
        with execution_manager.lock:
            execution_manager.paused = True
            if (
                execution_manager.process
                and execution_manager.process.poll() is None
                and not execution_manager.is_ambient
            ):
                should_stop_fg = True
        if should_stop_fg:
            execution_manager.stop_current()
    with _calib_worker_lock:
        _stop_calib_worker_locked()


@contextlib.contextmanager
def _exclusive_calib_control() -> Any:
    """Stop any running ambient/foreground/calibration worker and hold _calib_worker_lock during direct PWM control."""
    _pause_for_interactive_calibration()
    with _calib_worker_lock:
        _stop_calib_worker_locked()
        yield


def _start_calib_worker(target: Callable[[threading.Event], None]) -> None:
    """Atomically stop any previous calibration worker and start a new one."""
    global _calib_gesture_stop_event, _calib_worker_thread
    _pause_for_interactive_calibration()
    with _calib_worker_lock:
        _stop_calib_worker_locked()
        stop_ev = threading.Event()
        _calib_gesture_stop_event = stop_ev
        t = threading.Thread(target=target, args=(stop_ev,), daemon=True)
        _calib_worker_thread = t
        t.start()



# --- Display Authorization and Client Ownership ---

def get_xauthority_path() -> str | None:
    """Find an existing X11 authorization file for activity subprocesses.

    The environment override takes precedence over the current user's default
    file, the historical Orange Pi account's file, and LightDM's root cookie.

    Returns:
        The first existing candidate path, or ``None`` if none exists.
    """
    for path in (
        os.environ.get("XAUTHORITY"),
        os.path.expanduser("~/.Xauthority"),
        "/home/orangepi/.Xauthority",
        "/var/run/lightdm/root/:0",
    ):
        if path and os.path.exists(path):
            return path
    return None


def _extract_xauth_cookies(xauth_file: str) -> tuple[str | None, dict[str, str]]:
    """Return ``(first_display0_cookie, {entry_display: cookie})`` from ``xauth_file``."""
    first_cookie: str | None = None
    entries: dict[str, str] = {}
    if not xauth_file or not os.path.exists(xauth_file):
        return None, entries
    try:
        result = subprocess.run(
            ["xauth", "-f", xauth_file, "list"],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        if result.returncode != 0:
            return None, entries
        for line in result.stdout.splitlines():
            parts = line.split()
            if (
                len(parts) == 3
                and parts[0].endswith(":0")
                and parts[1] == "MIT-MAGIC-COOKIE-1"
                and all(c in "0123456789abcdefABCDEF" for c in parts[2])
            ):
                entries[parts[0]] = parts[2]
                if first_cookie is None:
                    first_cookie = parts[2]
    except Exception:
        pass
    return first_cookie, entries


def sync_xauthority_hostname(xauthority_path: str | None) -> None:
    """Best-effort synchronize the active display :0 cookie to the current hostname's entry."""
    target_path = (
        xauthority_path
        or os.environ.get("XAUTHORITY")
        or "/home/orangepi/.Xauthority"
    )
    if not target_path:
        return
    try:
        display = f"{socket.gethostname()}/unix:0"
        lightdm_cookie, _ = _extract_xauth_cookies("/var/run/lightdm/root/:0")
        target_cookie, target_entries = _extract_xauth_cookies(target_path)

        authoritative_cookie = lightdm_cookie or target_cookie
        if not authoritative_cookie:
            return

        if target_entries.get(display) == authoritative_cookie:
            return

        if target_path != "/var/run/lightdm/root/:0":
            subprocess.run(
                [
                    "xauth", "-f", target_path, "add",
                    display, "MIT-MAGIC-COOKIE-1", authoritative_cookie,
                ],
                timeout=2.0,
            )
    except Exception:
        pass


def get_active_client() -> "ConnectionWrapper | None":
    """Read the current client reference under the ownership lock.

    Returns:
        The active transport wrapper, or ``None``. The returned reference is a
        snapshot; another thread may subsequently disconnect that client.
    """
    with active_client_lock:
        return active_client


def set_active_client(client: "ConnectionWrapper | None") -> None:
    """Replace the active client reference without closing the previous client.

    Args:
        client: New client wrapper, or ``None`` to clear ownership.

    Returns:
        None.
    """
    global active_client
    with active_client_lock:
        active_client = client


def close_active_client() -> None:
    """Detach and best-effort close the active client.

    Closing occurs outside the ownership lock so a slow transport close does
    not block other threads accessing the global client reference.

    Returns:
        None. Transport close errors are suppressed.
    """
    global active_client
    with active_client_lock:
        client = active_client
        active_client = None
    if client is not None:
        try:
            client.close()
        except Exception:
            pass


# --- WebSocket Protocol Helpers ---

def parse_websocket_handshake(headers_str: str) -> bytes | None:
    """Build the RFC 6455 HTTP upgrade response from a client's key header.

    Args:
        headers_str: Decoded HTTP request headers separated by CRLF.

    Returns:
        UTF-8 response bytes containing ``Sec-WebSocket-Accept``, or ``None``
        when no nonempty ``Sec-WebSocket-Key`` header is present.

    Notes:
        The accept value is Base64(SHA-1(client key + RFC 6455 GUID)). This
        helper extracts the key only; it does not validate the HTTP method,
        WebSocket version, or the decoded key's length.
    """
    key = None
    for line in headers_str.split("\r\n"):
        if line.lower().startswith("sec-websocket-key:"):
            key = line.split(":", 1)[1].strip()
            break
    if not key:
        return None
    guid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
    accept_key = base64.b64encode(
        hashlib.sha1((key + guid).encode('utf-8')).digest()
    ).decode('utf-8')
    response = (
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept_key}\r\n\r\n"
    )
    return response.encode('utf-8')


def get_websocket_frame_length(data: bytes) -> int:
    """Compute a frame's total encoded length from its available header.

    Args:
        data: Bytes beginning at a WebSocket frame boundary.

    Returns:
        Header, optional mask, and declared payload length combined. Returns
        zero if the base header or required extended length is incomplete.
        A positive result does not imply that the full frame is buffered.

    Notes:
        Length markers 126 and 127 introduce unsigned 16-bit and 64-bit
        network-order lengths, respectively. A masked frame adds four bytes
        after its length fields.
    """
    if len(data) < 2:
        return 0
    byte2 = data[1]
    payload_len = byte2 & 0x7f
    offset = 2
    if payload_len == 126:
        offset = 4
    elif payload_len == 127:
        offset = 10

    masked = (byte2 & 0x80) != 0
    if masked:
        offset += 4

    if payload_len == 126:
        if len(data) < 4:
            return 0
        actual_len = struct.unpack("!H", data[2:4])[0]
    elif payload_len == 127:
        if len(data) < 10:
            return 0
        actual_len = struct.unpack("!Q", data[2:10])[0]
    else:
        actual_len = payload_len

    return offset + actual_len


def decode_websocket_frame(data: bytes) -> tuple[str | None, bytes]:
    """Decode the first buffered WebSocket frame using the daemon's subset.

    Args:
        data: Bytes beginning at a frame boundary; may be incomplete.

    Returns:
        A ``(message_type, payload)`` pair. Incomplete frames return
        ``(None, b"")``. A close opcode returns ``("close", b"")`` as soon as
        the base header is available. Complete text frames return ``"text"``;
        all other non-close opcodes are classified as ``"binary"``.

    Notes:
        Masking is reversed by XORing each payload byte with the corresponding
        byte of the repeating four-byte mask. FIN/reserved bits and opcode
        validity are not checked, and continuation frames are not assembled.
    """
    if len(data) < 2:
        return None, b""

    byte1 = data[0]
    opcode = byte1 & 0x0f

    if opcode == 0x8:
        return "close", b""

    byte2 = data[1]
    masked = (byte2 & 0x80) != 0
    payload_len = byte2 & 0x7f

    offset = 2
    if payload_len == 126:
        if len(data) < 4:
            return None, b""
        payload_len = struct.unpack("!H", data[2:4])[0]
        offset = 4
    elif payload_len == 127:
        if len(data) < 10:
            return None, b""
        payload_len = struct.unpack("!Q", data[2:10])[0]
        offset = 10

    if masked:
        if len(data) < offset + 4:
            return None, b""
        mask_key = data[offset:offset + 4]
        offset += 4
    else:
        mask_key = None

    if len(data) < offset + payload_len:
        return None, b""

    payload = data[offset:offset + payload_len]

    if masked:
        # RFC 6455 repeats the same four mask bytes across the entire payload.
        decoded = bytearray(payload_len)
        for i in range(payload_len):
            decoded[i] = payload[i] ^ mask_key[i % 4]
        payload = bytes(decoded)

    msg_type = "text" if opcode == 0x1 else "binary"
    return msg_type, payload


def encode_websocket_frame(text: str) -> bytes:
    """Encode a complete, unmasked server-to-client WebSocket text frame.

    Args:
        text: Unicode payload to encode as UTF-8.

    Returns:
        Frame bytes with FIN set, text opcode 0x1, and the appropriate payload
        length field. Server frames are not masked.

    Raises:
        UnicodeEncodeError: If the text cannot be encoded as UTF-8.
        struct.error: If the encoded length cannot fit in the 64-bit field.
    """
    payload = text.encode('utf-8')
    payload_len = len(payload)

    header = bytearray([0x81])
    if payload_len < 126:
        header.append(payload_len)
    elif payload_len < 65536:
        header.append(126)
        header.extend(struct.pack("!H", payload_len))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", payload_len))

    return bytes(header + payload)


# --- File and Activity Discovery ---

def scan_custom_interactions() -> list[dict[str, Any]]:
    """Discover saved custom-interaction directories beneath ``ASSETS_DIR``.

    The first JSON file encountered in each matching directory supplies
    ``interaction_title`` or ``title``. Invalid content is logged and the
    directory name remains the fallback title.

    Returns:
        Dictionaries containing ``folder`` and ``title``. A missing assets
        directory produces an empty list.

    Raises:
        OSError: If directory enumeration fails. Individual JSON read failures
            are caught and printed.
    """
    assets_dir = str(ASSETS_DIR)
    interactions = []
    if os.path.isdir(assets_dir):
        for entry in os.listdir(assets_dir):
            entry_path = os.path.join(assets_dir, entry)
            if os.path.isdir(entry_path) and entry.startswith("custom_interaction_"):
                title = entry
                for f in os.listdir(entry_path):
                    if f.endswith(".json"):
                        json_path = os.path.join(entry_path, f)
                        try:
                            with open(json_path, "r", encoding="utf-8") as jf:
                                data = json.load(jf)
                                title = data.get("interaction_title") or data.get("title") or entry
                        except Exception as e:
                            print(f"[scan_custom_interactions] Error reading {json_path}: {e}")
                        break
                interactions.append({"folder": entry, "title": title})
    return interactions


def scan_activity_plans() -> list[dict[str, Any]]:
    """Discover saved activity-plan directories beneath ``ASSETS_DIR``.

    The first JSON file encountered supplies ``activity_title`` or ``title``;
    the directory name is used when neither is available or reading fails.

    Returns:
        Dictionaries containing ``folder`` and ``title``, or an empty list
        when the assets directory does not exist.

    Raises:
        OSError: If directory enumeration fails. Individual JSON read failures
            are caught and printed.
    """
    assets_dir = str(ASSETS_DIR)
    plans = []
    if os.path.isdir(assets_dir):
        for entry in os.listdir(assets_dir):
            entry_path = os.path.join(assets_dir, entry)
            if os.path.isdir(entry_path) and entry.startswith("activity_plan_"):
                title = entry
                for f in os.listdir(entry_path):
                    if f.endswith(".json"):
                        json_path = os.path.join(entry_path, f)
                        try:
                            with open(json_path, "r", encoding="utf-8") as jf:
                                data = json.load(jf)
                                title = data.get("activity_title") or data.get("title") or entry
                        except Exception as e:
                            print(f"[scan_activity_plans] Error reading {json_path}: {e}")
                        break
                plans.append({"folder": entry, "title": title})
    return plans


def scan_files() -> tuple[
    dict[str, ScriptInfo], dict[str, ScriptInfo], dict[str, ScriptInfo]
]:
    """Build executable activity, scripted-activity, and interaction indexes.

    Activities are found recursively under ``src/gigi/activities``. Hidden,
    cache, and common-support directories are excluded, as are package
    initializers, base classes, and test modules. Scripted activities retain
    the historical ``ferris``, ``halloween``, and ``lego`` allowlist.

    Returns:
        ``(demos, scripts, zhennan)`` dictionaries keyed by normalized stems or
        historical aliases. Metadata contains ``filename``, ``stem``, absolute
        ``path`` and ``dir``, and ``type``. ``zhennan`` is the retained legacy
        name for the interaction-runner index. Aliases may share metadata
        dictionaries with their canonical entries.

    Notes:
        Missing source directories or runners simply contribute no entries.
        Discovery does not execute or import the files.
    """
    base_dir = str(PROJECT_ROOT)
    activities_dir = os.path.join(base_dir, "src", "gigi", "activities")
    interaction_dir = os.path.join(base_dir, "src", "gigi", "interaction")

    demos = {}
    scripts = {}
    zhennan = {}

    # 1. Scan activities, pruning support directories before descending.
    if os.path.isdir(activities_dir):
        for root, dirs, files in os.walk(activities_dir):
            dirs[:] = [
                d for d in dirs
                if not d.startswith(".") and d != "__pycache__" and d != "common"
            ]
            for f in files:
                if f.endswith(".py") and f != "__init__.py" and f != "base.py" and not f.startswith("test_"):
                    stem = os.path.splitext(f)[0]
                    is_scripted = "scripted" in root
                    if is_scripted and stem not in ["ferris", "halloween", "lego"]:
                        continue

                    file_type = "script" if is_scripted else "demo"
                    info = {
                        "filename": f,
                        "stem": stem,
                        "path": os.path.abspath(os.path.join(root, f)),
                        "dir": os.path.abspath(root),
                        "type": file_type,
                    }
                    demos[stem.lower()] = info
                    if is_scripted:
                        scripts[stem.lower()] = info

    # 2. Preserve older runner names while using the current implementation paths.
    runner_path = os.path.join(interaction_dir, "runner.py")
    if os.path.isfile(runner_path):
        runner_info = {
            "filename": "runner.py",
            "stem": "runner",
            "path": os.path.abspath(runner_path),
            "dir": os.path.abspath(interaction_dir),
            "type": "script",
        }
        zhennan["run_activity_teacherdemo"] = dict(
            runner_info, filename="run_activity_teacherdemo.py", stem="run_activity_teacherdemo"
        )
        zhennan["runner"] = runner_info

    custom_runner_path = os.path.join(interaction_dir, "custom_runner.py")
    if os.path.isfile(custom_runner_path):
        custom_info = {
            "filename": "custom_runner.py",
            "stem": "custom_runner",
            "path": os.path.abspath(custom_runner_path),
            "dir": os.path.abspath(interaction_dir),
            "type": "script",
        }
        zhennan["run_custom_interaction"] = dict(
            custom_info, filename="run_custom_interaction.py", stem="run_custom_interaction"
        )
        zhennan["custom_runner"] = custom_info

    # 3. Calibration lives outside the activity tree but is remotely executable.
    calib_path = os.path.join(base_dir, "src", "gigi", "verification", "hardware", "calibrate_motors.py")
    if os.path.isfile(calib_path):
        calib_info = {
            "filename": "calibrate_motors.py",
            "stem": "calibrate_motors",
            "path": os.path.abspath(calib_path),
            "dir": os.path.abspath(os.path.dirname(calib_path)),
            "type": "demo",
        }
        demos["calibrate_motors"] = calib_info
        demos["calibrate"] = calib_info
        demos["motor_calibration"] = calib_info

    # 4. Existing mobile clients may still request these historical names.
    aliases = {
        "readingfluencydemo": "reading_fluency",
        "readingfluency": "reading_fluency",
        "reading_fluency_demo": "reading_fluency",
        "mastermind_game": "mastermind",
        "mathquest": "math_quest",
        "storyquest": "story_game",
        "make_friends_demo": "make_friends",
        "makefriends": "make_friends",
        "alivemode": "alive_mode",
        "alive_mode_demo": "alive_mode",
        "face_demo": "face_recognition_demo",
        "calibrate": "calibrate_motors",
        "calibrate_motors": "calibrate_motors",
        "motor_calibration": "calibrate_motors",
        "guide": "guide_mode",
        "guidemode": "guide_mode",
        "camera_guide": "guide_mode",
    }
    for alias, target in aliases.items():
        if target in demos and alias not in demos:
            demos[alias] = demos[target]

    return demos, scripts, zhennan


def find_script(target_name: str) -> tuple[ScriptInfo | None, CommandResponse | None]:
    """Resolve an executable name or saved-plan folder to launch metadata.

    Args:
        target_name: Script stem, filename, alias, ``activity_plan_*`` folder,
            or ``custom_interaction_*`` folder.

    Returns:
        ``(metadata, None)`` on success, otherwise ``(None, error_response)``.
        Saved folders are dispatched through interaction runners with an
        ``args`` list containing the requested folder. Lookup failures include
        the available demo, script, and runner filenames.

    Example:
        ``info, error = find_script("reading_fluency.py")`` resolves a normal
        activity without importing it.
    """
    if (
        not isinstance(target_name, str)
        or not target_name.strip()
        or any(part in target_name for part in ("/", "\\", "..", "\x00"))
    ):
        return None, {
            "status": "error",
            "error": "invalid_name",
            "message": "Script names must be nonempty names without path traversal.",
        }

    demos, scripts, zhennan = scan_files()

    if target_name.startswith("activity_plan_"):
        teacher_script_key = "run_activity_teacherdemo"
        if teacher_script_key in zhennan:
            info = dict(zhennan[teacher_script_key])
            info["args"] = [target_name]
            info["filename"] = f"{info['filename']} ({target_name})"
            return info, None

    if target_name.startswith("custom_interaction_"):
        custom_script_key = "run_custom_interaction"
        if custom_script_key in zhennan:
            info = dict(zhennan[custom_script_key])
            info["args"] = [target_name]
            info["filename"] = f"{info['filename']} ({target_name})"
            return info, None

    clean_name = target_name.strip()
    if clean_name.lower().endswith(".py"):
        clean_name = clean_name[:-3]

    key = clean_name.lower().replace("-", "_").replace(" ", "_")

    if key in demos:
        return demos[key], None
    if key in scripts:
        return scripts[key], None
    if key in zhennan:
        return zhennan[key], None

    available_demos = [info["filename"] for info in demos.values()]
    available_scripts = [info["filename"] for info in scripts.values()]
    available_zhennan = [info["filename"] for info in zhennan.values()]

    err_msg = f"Script, activity, or demo '{target_name}' not found."
    error_details = {
        "status": "error",
        "error": "not_found",
        "message": err_msg,
        "requested": target_name,
        "available_demos": sorted(list(set(available_demos))),
        "available_scripts": sorted(list(set(available_scripts))),
        "available_zhennan": sorted(list(set(available_zhennan))),
    }
    return None, error_details


# --- NetworkManager Wi-Fi Operations ---

def get_wifi_status() -> CommandResponse:
    """Read Wi-Fi connectivity, hostname, and hotspot access information.

    ``nmcli`` identifies the active access point; ``hostname -I`` supplies the
    first non-loopback IPv4-looking address. These independent queries do not
    verify that the selected IP belongs to the Wi-Fi interface. An active
    hotspot supplies the SSID and IP when no active access point is found.

    Returns:
        A ``wifi_status`` response containing connectivity, hostname, and
        hotspot access details. Missing information uses human-readable
        fallbacks. Subprocess errors are logged and leave the corresponding
        field unset.
    """
    ssid = None
    ip_addr = None
    hostname = socket.gethostname()

    try:
        res = subprocess.run(
            ["nmcli", "-t", "-f", "active,ssid", "dev", "wifi"],
            capture_output=True, text=True, timeout=5,
        )
        for line in res.stdout.splitlines():
            if line.startswith("yes:"):
                parts = line.split(":", 1)
                if len(parts) > 1 and parts[1].strip():
                    ssid = parts[1].strip()
                    break
    except Exception as e:
        logger.debug(f"[Daemon] Error reading active SSID: {e}")

    try:
        res_ip = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=5)
        ips = [ip for ip in res_ip.stdout.strip().split() if "." in ip and not ip.startswith("127.")]
        if ips:
            ip_addr = ips[0]
    except Exception as e:
        logger.debug(f"[Daemon] Error reading IPv4: {e}")

    hotspot = get_hotspot_status()
    if hotspot.get("active") is True and not ssid:
        ssid = hotspot.get("ssid")
        ip_addr = hotspot.get("ip")

    return {
        "status": "wifi_status",
        "connected": bool(ssid and ip_addr),
        "ssid": ssid or "Not connected",
        "ip": ip_addr or "No IP",
        "hostname": hostname,
        "hotspot_active": bool(hotspot.get("active")),
        "hotspot_ssid": hotspot.get("ssid", ""),
        "hotspot_ip": hotspot.get("ip", "No IP"),
        "hotspot_password": hotspot.get("password", ""),
        "ssh_command": hotspot.get("ssh_command", ""),
    }


def scan_wifi_networks() -> CommandResponse:
    """Ask NetworkManager for nearby access points and deduplicate by SSID.

    Returns:
        A ``wifi_scan`` response with ``networks`` and ``count``. Each network
        contains ``ssid``, numeric ``signal``, and ``security``. Results are
        sorted by descending signal after retaining the first occurrence of
        each SSID. Failures are logged and return any accumulated results.

    Notes:
        The historical parser splits terse ``nmcli`` output on colons; escaped
        delimiters in unusual SSIDs are not specially decoded.
    """
    networks = []
    seen = set()
    try:
        res = subprocess.run(
            ["nmcli", "-t", "-f", "SSID,SIGNAL,SECURITY", "dev", "wifi", "list", "--rescan", "auto"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        for line in res.stdout.splitlines():
            parts = line.rsplit(":", 2)
            if len(parts) >= 3:
                s_name = parts[0].strip().replace("\\:", ":")
                sig = parts[1].strip()
                sec = parts[2].strip()
                if s_name and s_name != "--" and s_name not in seen:
                    seen.add(s_name)
                    networks.append({
                        "ssid": s_name,
                        "signal": int(sig) if sig.isdigit() else 0,
                        "security": sec or "Open",
                    })
        networks.sort(key=lambda x: x["signal"], reverse=True)
    except Exception as e:
        logger.error(f"[Daemon] Error scanning Wi-Fi: {e}")

    return {
        "status": "wifi_scan",
        "networks": networks,
        "count": len(networks),
    }


def connect_wifi(ssid: str, password: str = "") -> CommandResponse:
    """Connect to an SSID using NetworkManager without invoking a shell.

    Args:
        ssid: Target network name; an empty value is rejected.
        password: Optional network password. Omitted for open networks.

    Returns:
        A ``wifi_connect_result`` response with ``success`` and ``message``.
        Successful connections additionally include the subsequently observed
        ``ssid`` and ``ip``. Command failures and timeouts become error results.

    Notes:
        The operation can take roughly 25 seconds plus a two-second settling
        delay and status queries. Passwords are not printed by this function,
        but are passed as arguments to the ``nmcli`` process.
    """
    if not ssid:
        return {
            "status": "wifi_connect_result",
            "success": False,
            "message": "SSID cannot be empty.",
        }

    try:
        cmd = ["nmcli", "dev", "wifi", "connect", ssid]
        if password:
            cmd.extend(["password", password])

        print(f"[Daemon] Connecting to Wi-Fi SSID '{ssid}'...")
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=25)
        if res.returncode == 0:
            time.sleep(2.0)
            status = get_wifi_status()
            return {
                "status": "wifi_connect_result",
                "success": True,
                "message": f"Successfully connected to '{ssid}'",
                "ssid": status["ssid"],
                "ip": status["ip"],
            }
        else:
            err = res.stderr.strip() or res.stdout.strip()
            return {
                "status": "wifi_connect_result",
                "success": False,
                "message": f"Failed to connect: {err}",
            }
    except Exception as e:
        return {
            "status": "wifi_connect_result",
            "success": False,
            "message": f"Connection error: {str(e)}",
        }


# --- Transport Adapter ---

class ConnectionWrapper:
    """Adapt sockets, serial devices, and WebSocket payloads to a byte stream.

    Socket-like objects must provide ``recv``, ``sendall``, and ``close``.
    Serial objects instead provide ``read``, ``write``, ``flush``, and ``close``.
    Serial mode takes precedence if both mode flags are enabled.

    Attributes:
        conn: Underlying socket or serial object.
        is_serial: Whether to use the serial interface.
        port_name: Optional serial path used for RFCOMM liveness checks.
        is_websocket: Whether to decode and encode WebSocket frames.
        closed: Logical close/error state; not proof the resource is closed.
        handshake_done: Whether the WebSocket HTTP upgrade has completed.
        websocket_buffer: Unconsumed incoming WebSocket frame bytes.

    Notes:
        WebSocket negotiation is performed lazily by ``recv``. ``sendall`` does
        not initiate or wait for the handshake. Transport failures are printed
        and mark the wrapper closed rather than propagating to callers.
    """

    def __init__(
        self,
        conn_obj: Any,
        is_serial: bool = False,
        port_name: str | None = None,
        is_websocket: bool = False,
    ) -> None:
        """Initialize transport mode and receive state.

        Args:
            conn_obj: Open socket-like or serial-like transport.
            is_serial: Select serial reads and writes.
            port_name: Serial path, especially ``/dev/rfcomm*`` on Linux.
            is_websocket: Select WebSocket framing for socket traffic.

        Returns:
            None.
        """
        self.conn = conn_obj
        self.is_serial = is_serial
        self.port_name = port_name
        self.is_websocket = is_websocket
        self.closed = False
        self.handshake_done = False
        self.websocket_buffer = b""
        self._send_lock = threading.Lock()

    def perform_websocket_handshake(self, limit: int = 4096) -> bool:
        if self.is_serial or not self.is_websocket:
            return not self.closed
        if self.closed:
            return False
        if self.handshake_done:
            return True
        try:
            request = b""
            while b"\r\n\r\n" not in request:
                data = self.conn.recv(min(limit, MAX_BUFFER_SIZE - len(request)))
                if not data or len(request) + len(data) > MAX_BUFFER_SIZE:
                    self.close()
                    return False
                request += data
                if len(request) == MAX_BUFFER_SIZE and b"\r\n\r\n" not in request:
                    self.close()
                    return False
            headers, remaining = request.split(b"\r\n\r\n", 1)
            request_str = headers.decode('utf-8', errors='ignore')
            upgrade = any(
                line.partition(":")[0].strip().lower() == "upgrade"
                and line.partition(":")[2].strip().lower() == "websocket"
                for line in request_str.split("\r\n")
            )
            handshake_resp = parse_websocket_handshake(request_str) if upgrade else None
            if not handshake_resp:
                self.close()
                return False
            with self._send_lock:
                if self.closed:
                    return False
                self.conn.sendall(handshake_resp)
                self.websocket_buffer = remaining
                self.handshake_done = True
            return True
        except Exception as e:
            print(f"[ConnectionWrapper] Recv error: {e}")
            self.close()
            return False

    def recv(self, limit: int = 4096) -> bytes:
        """Receive transport bytes or one decoded WebSocket payload.

        Args:
            limit: Maximum bytes requested per underlying read. A WebSocket
                payload assembled from multiple reads may exceed this value.

        Returns:
            Incoming bytes, or ``b""`` when closed, disconnected, or an error
            occurs. Serial timeout reads are retried while the link is alive.
            Empty WebSocket payloads also return ``b""``.

        Notes:
            WebSocket frames may span reads or share a read; decoded frames
            are consumed from the buffer one at a time. The initial HTTP
            request is handled separately and is not incrementally buffered.
        """
        if self.closed:
            return b""
        try:
            if self.is_serial:
                while not self.closed:
                    data = self.conn.read(limit)
                    if data:
                        return data
                    if self.port_name and "rfcomm" in self.port_name:
                        if not is_rfcomm_connected(self.port_name):
                            self.closed = True
                            break
                    time.sleep(0.05)
                return b""
            elif self.is_websocket:
                if not self.perform_websocket_handshake(limit):
                    return b""

                while not self.closed:
                    frame_len = get_websocket_frame_length(self.websocket_buffer)
                    if len(self.websocket_buffer) > MAX_BUFFER_SIZE or frame_len > MAX_BUFFER_SIZE:
                        self.close()
                        return b""
                    msg_type, payload = decode_websocket_frame(self.websocket_buffer)
                    if msg_type == "close":
                        self.closed = True
                        return b""
                    elif msg_type is not None:
                        opcode = self.websocket_buffer[0] & 0x0f
                        # Leave any following frames for the next recv call.
                        frame_len = get_websocket_frame_length(self.websocket_buffer)
                        if frame_len > 0:
                            self.websocket_buffer = self.websocket_buffer[frame_len:]
                        if opcode in (0x9, 0xA):
                            if len(payload) > 125:
                                self.close()
                                return b""
                            if opcode == 0x9:
                                with self._send_lock:
                                    if self.closed:
                                        return b""
                                    self.conn.sendall(bytes((0x8A, len(payload))) + payload)
                            continue
                        if not payload:
                            continue
                        return payload

                    remaining = MAX_BUFFER_SIZE - len(self.websocket_buffer)
                    if remaining <= 0:
                        self.close()
                        return b""
                    data = self.conn.recv(min(limit, remaining))
                    if not data:
                        self.closed = True
                        return b""
                    if len(self.websocket_buffer) + len(data) > MAX_BUFFER_SIZE:
                        self.close()
                        return b""
                    self.websocket_buffer += data
                return b""
            else:
                data = self.conn.recv(limit)
                return data
        except Exception as e:
            print(f"[ConnectionWrapper] Recv error: {e}")
            self.closed = True
            return b""

    def sendall(self, data: bytes) -> None:
        """Send application bytes using the configured transport representation.

        Args:
            data: Bytes to write; WebSocket mode decodes them as UTF-8 and
                places the text in one complete server frame.

        Returns:
            None. Closed wrappers ignore writes; errors mark the wrapper
            closed and are printed.

        Notes:
            Serial mode performs one write followed by a flush. No shared
            write lock is provided for concurrent callers.
        """
        if self.closed:
            return
        try:
            with self._send_lock:
                if self.closed:
                    return
                if self.is_serial:
                    self.conn.write(data)
                    self.conn.flush()
                elif self.is_websocket:
                    if not self.handshake_done:
                        return
                    text_msg = data.decode('utf-8', errors='ignore')
                    frame = encode_websocket_frame(text_msg)
                    self.conn.sendall(frame)
                else:
                    self.conn.sendall(data)
        except Exception as e:
            print(f"[ConnectionWrapper] Send error: {e}")
            self.closed = True

    def close(self) -> None:
        """Mark the wrapper closed and best-effort close its transport.

        Returns:
            None. Underlying close errors are suppressed.
        """
        self.closed = True
        try:
            self.conn.close()
        except Exception:
            pass


# --- Activity Subprocess Lifecycle ---

class ExecutionManager:
    """Serialize foreground and ambient activity subprocess management.

    A single lock protects process transitions and status snapshots. Starting a
    foreground script preempts the currently tracked process using terminate,
    a bounded polling grace period, and kill if necessary. Each launch gets a
    monitor thread plus separate stdout/stderr drain threads.

    Ambient execution is enabled unless ``GIGI_AMBIENT_MODE=0``. It can be
    paused explicitly, yields to foreground launches, and is resumed after
    non-preempted foreground completion. Failed ambient execution schedules a
    delayed retry.

    Attributes:
        process: Tracked subprocess, or ``None``.
        process_name: Display filename associated with the tracked process.
        process_type: ``demo``, ``script``, or ``ambient``.
        is_ambient: Whether the tracked process is ambient alive mode.
        ambient_enabled: Environment-controlled ambient-mode policy.
        paused: Whether automatic ambient starts are suspended.
        lock: Lock protecting lifecycle transitions.
        monitor_thread: Most recently launched lifecycle monitor.
        on_completion_callback: Most recently supplied foreground callback.

    Notes:
        Termination targets the direct child, not an entire descendant process
        group. Monitor threads can outlive preempted launches. Completion
        callbacks run outside the manager lock and may notify a newer client.
    """

    def __init__(self) -> None:
        """Initialize an idle manager and read the ambient-mode environment.

        Returns:
            None.
        """
        self.process: subprocess.Popen[str] | None = None
        self.process_name: str | None = None
        self.process_type: str | None = None
        self.is_ambient = False
        self.ambient_enabled = os.environ.get("GIGI_AMBIENT_MODE", "1") != "0"
        self.paused = False
        self.lock = threading.Lock()
        self.monitor_thread: threading.Thread | None = None
        self.on_completion_callback: CompletionCallback | None = None

    def start_ambient(
        self,
        greeting: bool = True,
        identify: bool = False,
    ) -> tuple[bool, str | CommandResponse]:
        """Start alive mode if enabled, unpaused, and no live child is tracked.

        Args:
            greeting: Whether to retain the activity's initial greeting.
                ``False`` adds ``--no-greeting`` to the child command.
            identify: Restart a running ambient child and pass ``--identify``,
                taking precedence over the greeting option.

        Returns:
            ``(True, metadata)`` with ``pid``, ``name``, and ``type`` on launch;
            otherwise ``(False, reason)`` with a human-readable string.

        Notes:
            The child uses its script directory as its working directory.
            ``PYTHONPATH`` is prepended with the project's source directory.
            Missing ``DISPLAY`` defaults to ``:0`` and a dynamically discovered
            Xauthority file is supplied when available.
        """
        with self.lock:
            if not self.ambient_enabled or self.paused:
                return False, "Ambient mode is disabled or paused."

            if identify and self.process and self.process.poll() is None and self.is_ambient:
                self.process._preempted = True
                try:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait(timeout=3.0)
                except Exception as e:
                    print(f"[ExecutionManager] Error terminating ambient alive mode: {e}")
                    return False, f"Failed to stop ambient alive mode: {e}"
                self.process = None

            if self.process and self.process.poll() is None:
                # Alive mode must never preempt a running foreground activity.
                return False, f"Process '{self.process_name}' already active."

            script_info, _ = find_script("alive_mode.py")
            if not script_info:
                print("[ExecutionManager] alive_mode.py script not found.")
                return False, "alive_mode.py not found."

            args = []
            if identify:
                args = ["--identify"]
            elif not greeting:
                args = ["--no-greeting"]

            print(f"[ExecutionManager] Spawning ambient alive mode (greeting={greeting})...")
            self.process_name = "alive_mode.py"
            self.process_type = "ambient"
            self.is_ambient = True

            try:
                cmd = [sys.executable, "-u", script_info["path"]] + args
                base_dir = str(PROJECT_ROOT)
                src_dir = os.path.join(base_dir, "src")
                sub_env = dict(os.environ)
                if "PYTHONPATH" in sub_env:
                    sub_env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{sub_env['PYTHONPATH']}"
                else:
                    sub_env["PYTHONPATH"] = src_dir

                if "DISPLAY" not in sub_env:
                    sub_env["DISPLAY"] = ":0"
                xauthority_path = get_xauthority_path()
                if xauthority_path:
                    sub_env["XAUTHORITY"] = xauthority_path

                self.process = subprocess.Popen(
                    cmd,
                    cwd=script_info["dir"],
                    env=sub_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding='utf-8',
                    bufsize=1,
                )
            except Exception as e:
                print(f"[ExecutionManager] Error launching ambient alive mode: {e}")
                self.is_ambient = False
                return False, str(e)

            self.monitor_thread = threading.Thread(
                target=self._monitor_lifecycle,
                args=(self.process, self.process_name, self.process_type, None),
                daemon=True,
            )
            self.monitor_thread.start()
            return True, {"pid": self.process.pid, "name": self.process_name, "type": "ambient"}

    def start_script(
        self,
        script_info: ScriptInfo,
        callback: CompletionCallback | None = None,
    ) -> tuple[bool, str | CommandResponse]:
        """Preempt the tracked child and launch a foreground activity.

        Args:
            script_info: Metadata containing ``filename``, ``type``, ``path``,
                and ``dir``, plus an optional iterable ``args``.
            callback: Optional callable receiving ``(name, type, return_code)``
                when this foreground child finishes, including after preemption.

        Returns:
            ``(True, metadata)`` with launch ``pid``, ``name``, and ``type``;
            otherwise ``(False, error_message)`` for a launch failure.

        Raises:
            KeyError: If required metadata accessed before launch is absent.

        Notes:
            Preempted children are marked so their monitors do not resume alive
            mode. The termination grace period is approximately two seconds.
            Starting a foreground activity clears the paused flag.
        """
        with self.lock:
            if self.process and self.process.poll() is None:
                print(f"[ExecutionManager] Terminating running script: {self.process_name} (ambient={self.is_ambient})")
                self.process._preempted = True
                try:
                    self.process.terminate()
                    for _ in range(20):
                        if self.process.poll() is not None:
                            break
                        time.sleep(0.1)
                    if self.process.poll() is None:
                        self.process.kill()
                except Exception as e:
                    print(f"[ExecutionManager] Error terminating: {e}")
                self.process = None

            self.is_ambient = False
            self.paused = False
            self.process_name = script_info["filename"]
            self.process_type = script_info["type"]
            self.on_completion_callback = callback

            print(f"[ExecutionManager] Executing script '{self.process_name}' via subprocess...")
            try:
                cmd = [sys.executable, "-u", script_info["path"]]
                if "args" in script_info:
                    cmd.extend(script_info["args"])
                base_dir = str(PROJECT_ROOT)
                src_dir = os.path.join(base_dir, "src")
                sub_env = dict(os.environ)
                if "PYTHONPATH" in sub_env:
                    sub_env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{sub_env['PYTHONPATH']}"
                else:
                    sub_env["PYTHONPATH"] = src_dir

                # GUI activities inherit a usable display and session authority.
                if "DISPLAY" not in sub_env:
                    sub_env["DISPLAY"] = ":0"
                xauthority_path = get_xauthority_path()
                if xauthority_path:
                    sub_env["XAUTHORITY"] = xauthority_path

                self.process = subprocess.Popen(
                    cmd,
                    cwd=script_info["dir"],
                    env=sub_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding='utf-8',
                    bufsize=1,
                )
            except Exception as e:
                return False, f"Failed to launch script: {e}"

            self.monitor_thread = threading.Thread(
                target=self._monitor_lifecycle,
                args=(self.process, self.process_name, self.process_type, callback),
                daemon=True,
            )
            self.monitor_thread.start()
            return True, {
                "pid": self.process.pid,
                "name": self.process_name,
                "type": self.process_type,
            }

    def stop_current(self) -> tuple[bool, str]:
        """Terminate the current child, escalating to kill after a grace period.

        Returns:
            ``(success, message)`` describing the stop or failure. Stopping
            ambient alive mode sets ``paused``; stopping a foreground activity
            leaves the pause policy unchanged.

        Notes:
            An explicitly stopped foreground activity is not marked preempted.
            Its monitor can therefore resume ambient mode unless paused.
            Motor release is dispatched by command handling, not this method.
        """
        with self.lock:
            if self.process and self.process.poll() is None:
                name = self.process_name
                was_amb = self.is_ambient
                print(f"[ExecutionManager] Terminating script '{name}' (PID {self.process.pid}, ambient={was_amb})...")
                try:
                    self.process.terminate()
                    for _ in range(20):
                        if self.process.poll() is not None:
                            break
                        time.sleep(0.1)
                    if self.process.poll() is None:
                        self.process.kill()
                    self.process.wait(timeout=3.0)
                    self.process = None
                    self.is_ambient = False
                    if was_amb:
                        self.paused = True
                        return True, "Ambient alive mode paused."
                    return True, f"Script '{name}' was stopped."
                except Exception as e:
                    return False, f"Failed to stop script '{name}': {e}"
            return False, "No script is currently running."

    def get_status(self) -> CommandResponse:
        """Return a lock-protected snapshot of the live tracked process.

        Returns:
            Fields ``running``, ``ambient``, ``name``, ``type``, and ``pid``.
            ``running`` denotes a foreground activity only; live ambient mode
            reports ``running=False`` and ``ambient=True``. Idle metadata is
            ``None``.
        """
        with self.lock:
            if self.process and self.process.poll() is None:
                if self.is_ambient:
                    return {
                        "running": False,
                        "ambient": True,
                        "name": self.process_name,
                        "type": "ambient",
                        "pid": self.process.pid,
                    }
                return {
                    "running": True,
                    "ambient": False,
                    "name": self.process_name,
                    "type": self.process_type,
                    "pid": self.process.pid,
                }
            return {
                "running": False,
                "ambient": False,
                "name": None,
                "type": None,
                "pid": None,
            }

    def _monitor_lifecycle(
        self,
        proc: subprocess.Popen[str],
        name: str,
        ptype: str,
        callback: CompletionCallback | None = None,
    ) -> None:
        """Drain child output, observe exit, notify clients, and manage fallback.

        Args:
            proc: Child process whose stdout and stderr are piped.
            name: Launch-time display name, independent of later manager state.
            ptype: Launch-time process type.
            callback: Foreground completion callback, if supplied.

        Returns:
            None after child exit and fallback scheduling.

        Notes:
            Identity checking prevents an old monitor from clearing a newer
            process. Callbacks are isolated from exceptions and run outside
            the lock. Foreground fallback waits one second; a failed ambient
            process schedules a three-second retry.
        """
        def stream_logger(stream: TextIO | None, label: str) -> None:
            """Print child output lines until EOF, tolerating stream failures.

            Args:
                stream: Child stdout or stderr text pipe.
                label: Prefix identifying the stream and activity.

            Returns:
                None.
            """
            try:
                for line in stream:
                    # Guide mode publishes live events as "@@GIGI_GUIDE {json}"
                    # lines; relay them to the connected app over the existing
                    # transport (Bluetooth/TCP/WebSocket settings are unchanged).
                    if line.startswith("@@GIGI_GUIDE "):
                        event = _parse_guide_event(line)
                        if event is not None:
                            send_to_active_client(dict(event, status="guide_event"))
                            continue
                    print(f"[{label}] {line.rstrip()}")
            except Exception:
                pass

        # Both pipes must be drained concurrently; draining only one can leave
        # the child blocked on the other and prevent proc.wait() from finishing.
        stdout_t = threading.Thread(
            target=stream_logger, args=(proc.stdout, f"Subproc OUT: {name}"), daemon=True
        )
        stderr_t = threading.Thread(
            target=stream_logger, args=(proc.stderr, f"Subproc ERR: {name}"), daemon=True
        )
        stdout_t.start()
        stderr_t.start()

        return_code = proc.wait()
        stdout_t.join(timeout=0.5)
        stderr_t.join(timeout=0.5)

        print(f"[ExecutionManager] Script '{name}' (type={ptype}) exited with return code {return_code}")
        was_ambient = (ptype == "ambient")
        was_preempted = getattr(proc, "_preempted", False)

        with self.lock:
            if self.process == proc:
                self.process = None
                self.process_name = None
                self.process_type = None
                self.is_ambient = False

        if not was_ambient and callback:
            try:
                callback(name, ptype, return_code)
            except Exception as e:
                print(f"[ExecutionManager] Callback error: {e}")

        # A superseded child's exit must not trigger an ambient replacement.
        if not was_preempted and not was_ambient and self.ambient_enabled and not self.paused:
            time.sleep(1.0)
            with self.lock:
                if self.process is not None:
                    return
            self.start_ambient(greeting=False)
        elif not was_preempted and was_ambient and return_code != 0 and self.ambient_enabled and not self.paused:
            print(f"[ExecutionManager] Ambient alive mode exited unexpectedly (code {return_code}). Retrying in 3s...")

            def retry_ambient() -> None:
                """Retry failed alive mode after a delay if the manager is idle.

                Returns:
                    None.
                """
                time.sleep(3.0)
                with self.lock:
                    should_retry = (
                        not self.process and self.ambient_enabled and not self.paused
                    )
                # start_ambient acquires the same non-reentrant lock and
                # rechecks policy/liveness; never call it while holding the lock.
                if should_retry:
                    self.start_ambient(greeting=False)

            threading.Thread(target=retry_ambient, daemon=True).start()


execution_manager = ExecutionManager()


def stop_current_process(conn=None) -> tuple[bool, str]:
    if execution_manager is None:
        return False, "No script is currently running."
    with execution_manager.lock:
        execution_manager.ambient_enabled = False
        execution_manager.paused = True
    return execution_manager.stop_current()


# --- Client Notifications and Asset Persistence ---

def send_to_active_client(msg_dict: CommandResponse) -> None:
    """Serialize a response and send it to the current active client.

    Args:
        msg_dict: JSON-serializable response dictionary.

    Returns:
        None. If no client exists, the response is discarded. Serialization
        or propagated transport errors are printed and the active client is
        closed.

    Notes:
        Async operations are not bound to the client that requested them.
        ``ConnectionWrapper`` handles most transport errors internally.
    """
    client = get_active_client()
    if client is not None:
        try:
            payload = (json.dumps(msg_dict) + "\n").encode('utf-8')
            client.sendall(payload)
        except Exception as e:
            print(f"[Daemon] Error sending to active client: {e}")
            close_active_client()


def handle_completion_callback(name: str, ptype: str, return_code: int) -> None:
    """Emit the foreground subprocess completion event.

    Args:
        name: Launch-time activity display name.
        ptype: Activity classification, usually ``demo`` or ``script``.
        return_code: Child exit code; zero is reported as success.

    Returns:
        None.
    """
    status = "success" if return_code == 0 else "failed"
    send_to_active_client({
        "status": status,
        "event": "completed",
        "name": name,
        "type": ptype,
        "returncode": return_code,
        "message": f"Script '{name}' finished with return code {return_code}",
    })


def save_plan_images(
    plan: dict[str, Any],
    plan_dir: str,
    images_dict: dict[str, str | bytes] | None,
) -> None:
    """Persist Base64 images and update step metadata in place.

    Args:
        plan: Plan or interaction dictionary containing ``steps`` and optional
            nested ``sub_steps``.
        plan_dir: Existing or intended asset directory.
        images_dict: Mapping from referenced image names to Base64 content;
            ``None`` or an empty mapping means no supplied images.

    Returns:
        None. The supplied plan is mutated with local image paths and names.

    Raises:
        OSError: If the images directory cannot be created.
        AttributeError: If plan/step structures do not provide dictionary
            operations. Individual image decoding/writing errors are caught.

    Notes:
        Images are written under ``images/`` using the host platform's basename
        interpretation. Substeps can reference images through ``image_filename``
        or a ``[image:...]`` facial token. Inline ``data:`` URLs are replaced by
        available local metadata; MIME type and image contents are not validated.
    """
    import re

    images_dir = os.path.join(plan_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    if not images_dict:
        images_dict = {}

    for step in plan.get("steps", []):
        img_filename = step.get("image_filename")
        if img_filename and img_filename in images_dict:
            filename = os.path.basename(img_filename)
            local_path = os.path.join(images_dir, filename)
            try:
                img_data = base64.b64decode(images_dict[img_filename])
                with open(local_path, "wb") as f:
                    f.write(img_data)
                step["image_path"] = f"images/{filename}"
                step["image_filename"] = filename
            except Exception as e:
                print(f"[Daemon] Error saving step image: {e}")

        if "image_url" in step and isinstance(step["image_url"], str) and step["image_url"].startswith("data:"):
            step["image_url"] = step.get("image_path", step.get("image_filename", ""))

        for sub_step in step.get("sub_steps", []):
            facial = sub_step.get("facial", "")
            img_sub = sub_step.get("image_filename")
            if not img_sub and "[image:" in facial:
                match = re.search(r"\[image:(.+?)\]", facial)
                if match:
                    img_sub = match.group(1)

            if img_sub and img_sub in images_dict:
                filename = os.path.basename(img_sub)
                local_path = os.path.join(images_dir, filename)
                try:
                    img_data = base64.b64decode(images_dict[img_sub])
                    with open(local_path, "wb") as f:
                        f.write(img_data)
                    sub_step["image_filename"] = filename
                    sub_step["image_path"] = f"images/{filename}"
                except Exception as e:
                    print(f"[Daemon] Error saving sub-step image: {e}")

            if "image_url" in sub_step and isinstance(sub_step["image_url"], str) and sub_step["image_url"].startswith("data:"):
                sub_step["image_url"] = sub_step.get("image_path", sub_step.get("image_filename", ""))


def pregenerate_activity_speech(plan_data: dict[str, Any], activity_folder: str) -> None:
    """Warm the speech subsystem's audio objects for a saved activity.

    Args:
        plan_data: Plan dictionary with ``steps`` or legacy ``phases`` and text
            on steps or their ``sub_steps``.
        activity_folder: Activity asset-folder identifier passed to ``Speech``.

    Returns:
        None. Extraction, dependency, and synthesis failures are printed rather
        than propagated.

    Notes:
        Bracketed expression tokens are removed before synthesis. Whitespace
        is normalized and text is split after sentence-ending punctuation to
        match sentence-oriented audio generation. This is a lightweight text
        heuristic, not a linguistic sentence parser. The speech engine is
        initialized only when nonempty text has been collected.
    """
    try:
        print(f"[SpeechPregen] Extracting text to pregenerate for activity '{activity_folder}'...")
        texts_to_generate = []
        steps = plan_data.get("steps", plan_data.get("phases", []))
        for step in steps:
            sub_steps = step.get("sub_steps", [])
            for sub in sub_steps:
                if isinstance(sub, dict) and isinstance(sub.get("text"), str):
                    txt = sub["text"].strip()
                    if txt:
                        texts_to_generate.append(txt)
            if "text" in step and isinstance(step["text"], str):
                txt = step["text"].strip()
                if txt:
                    texts_to_generate.append(txt)

        if not texts_to_generate:
            return

        import re
        from gigi.expression.speech import Speech

        speech_engine = Speech(activity=activity_folder)
        for txt in texts_to_generate:
            try:
                # Expression markup controls other subsystems and should not
                # become spoken words in the pregenerated audio.
                clean_txt = re.sub(r'\[.*?\]', '', txt).strip()
                clean_txt = re.sub(r'\s+', ' ', clean_txt)
                sentences = re.split(r'(?<=[.!?])\s+', clean_txt)
                for sentence in sentences:
                    sentence = sentence.strip()
                    if sentence:
                        speech_engine.update_audio_objects(text=sentence)
            except Exception as gen_err:
                print(f"[SpeechPregen] Error generating speech: {gen_err}")

        del speech_engine
        import gc
        gc.collect()
        print("[SpeechPregen] Speech pregeneration complete.")
    except Exception as e:
        print(f"[SpeechPregen] Failed to pregenerate speech: {e}")


# --- Command Protocol Dispatch ---

# --- Guide Mode (camera guidance) helpers ---

def _parse_guide_event(line: str) -> dict[str, Any] | None:
    """Return a guide-mode event dict from an activity stdout line, if any."""
    try:
        from gigi.guide.events import parse_event_line
        return parse_event_line(line)
    except Exception:
        return None


def _guide_is_running() -> bool:
    if execution_manager is None:
        return False
    info = execution_manager.get_status()
    name = str(info.get("name") or "")
    return bool(info.get("running")) and name.replace(".py", "") == "guide_mode"


def _run_guide_feedback_test(what: str) -> None:
    """Exercise the right-hand pat or tap in a short-lived subprocess."""
    base_dir = str(PROJECT_ROOT)
    src_dir = os.path.join(base_dir, "src")
    sub_env = dict(os.environ)
    sub_env["PYTHONPATH"] = (
        f"{src_dir}{os.pathsep}{sub_env['PYTHONPATH']}" if "PYTHONPATH" in sub_env else src_dir
    )

    def _worker() -> None:
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "gigi.guide.feedback", "test", what],
                cwd=base_dir, env=sub_env, capture_output=True, text=True, timeout=20,
            )
            send_to_active_client({
                "status": "guide_test",
                "what": what,
                "ok": proc.returncode == 0,
                "message": (proc.stdout or proc.stderr or "").strip()[-400:],
            })
        except Exception as e:
            send_to_active_client({"status": "guide_test", "what": what, "ok": False, "message": str(e)})

    threading.Thread(target=_worker, daemon=True).start()


def handle_guide_command(command: str, msg: dict[str, Any] | None) -> None:
    """Handle ``guide_status``, ``guide_config`` and ``guide_control``.

    * ``{"command": "guide_status"}`` -> ``{"status": "guide_status", ...}``
    * ``{"command": "guide_config"}`` returns the config; with ``"config": {...}``
      it merges and saves the changes (and tells a running session to reload).
    * ``{"command": "guide_control", "action": "set_target", "target": "door"}``
      queues an action for the running session. Actions: ``set_target``,
      ``text`` (typed utterance), ``say``, ``pause``, ``resume``, ``describe``,
      ``pat``, ``tap``, ``warn`` (tap + "Stop! Stop! Stop!"),
      ``decision`` (``answer``: yes/no), ``help``, ``stop``. ``pat``/``tap``
      also work when guide mode is not running (hardware test).
    """
    from gigi.guide.config import load_guide_config, save_guide_config
    from gigi.guide.events import append_control, read_status
    from gigi.guide.feedback import GESTURES

    msg = msg or {}
    if command == "guide_status":
        cfg = load_guide_config()
        model = cfg.resolve_model_path()
        status = read_status() or {}
        running = _guide_is_running()
        if not running:
            status["running"] = False
        send_to_active_client({
            "status": "guide_status",
            "running": running,
            "guide": status,
            "config": cfg.to_dict(),
            "model": str(model) if model else None,
            "model_present": bool(model and model.exists() and model.stat().st_size > 1024),
        })
    elif command == "guide_config":
        cfg = load_guide_config()
        updates = msg.get("config")
        if isinstance(updates, dict):
            try:
                cfg = cfg.merged(updates)
                save_guide_config(cfg)
                if _guide_is_running():
                    append_control({"action": "reload_config"})
            except Exception as e:
                send_to_active_client({"status": "error", "message": f"Invalid guide config: {e}"})
                return
        send_to_active_client({"status": "guide_config", "config": cfg.to_dict(), "saved": isinstance(updates, dict)})
    elif command == "guide_control":
        action = str(msg.get("action") or "").lower()
        if not action:
            send_to_active_client({"status": "error", "message": "guide_control needs an 'action'."})
            return
        if _guide_is_running():
            payload = {k: v for k, v in msg.items() if k != "command"}
            append_control(payload)
            send_to_active_client({"status": "guide_ack", "action": action})
            return
        if action == "persona":
            # Guider-We M / F chosen while guide mode is not running: remember it.
            from gigi.guide.persona import describe, save_persona
            try:
                key = save_persona(str(msg.get("persona", ""))[:1])
            except ValueError as e:
                send_to_active_client({"status": "error", "message": str(e)})
                return
            send_to_active_client({"status": "guide_ack", "action": action, **describe(key),
                                   "message": f"{describe(key)['name']} will be used from the next start."})
            return
        test = action if action in GESTURES else None
        if test is None:
            send_to_active_client({
                "status": "error",
                "message": "Guide mode is not running. Start it with 'run guide_mode' first.",
            })
            return
        if execution_manager is not None and execution_manager.get_status().get("running"):
            send_to_active_client({"status": "error", "message": "Another activity is running; stop it before testing motors."})
            return
        from gigi.hardware.calibration import is_motor_calibrated
        if not is_motor_calibrated():
            send_to_active_client({
                "status": "error", "error": "uncalibrated", "requires_calibration": True,
                "message": "The pat and tap use the right-arm servos; please run motor calibration first.",
            })
            return
        send_to_active_client({"status": "guide_ack", "action": action, "test": test})
        _run_guide_feedback_test(test)


def handle_headset_command(command: str, msg: dict[str, Any] | None) -> None:
    """Bluetooth headset (AirPods) commands; slow ones run in a worker thread.

    * ``headset_status`` -> ``{"status": "headset_status", ...}``
    * ``headset_scan`` (``seconds``) -> ``{"status": "headset_scan", "devices": [...]}``
    * ``headset_connect`` (``mac``, ``mode``: talk|listen, ``mirror``: bool)
    * ``headset_set`` (``mode``/``mirror``/``enabled``/``volume`` 0-100), ``headset_disconnect``
    * ``headset_test`` -> plays a short chime on the headset only
    * ``headset_mic_test`` -> records 4 s from the AirPods microphone and plays it back
    """
    from gigi.hardware import headset

    msg = msg or {}

    def _reply(kind: str, result: dict[str, Any]) -> None:
        send_to_active_client({"status": kind, **result, "headset": headset.status()})

    if command == "headset_status":
        send_to_active_client({"status": "headset_status", "headset": headset.status()})
    elif command == "headset_scan":
        seconds = float(msg.get("seconds") or 12)
        threading.Thread(target=lambda: _reply("headset_scan", headset.scan(seconds)), daemon=True).start()
    elif command == "headset_connect":
        mac, mode, mirror = str(msg.get("mac") or ""), str(msg.get("mode") or "talk"), msg.get("mirror", True) is not False
        threading.Thread(target=lambda: _reply("headset_result", headset.connect(mac, mode, mirror)), daemon=True).start()
    elif command == "headset_set":
        _reply("headset_result", headset.update(
            mode=msg.get("mode") if isinstance(msg.get("mode"), str) else None,
            mirror=msg.get("mirror") if isinstance(msg.get("mirror"), bool) else None,
            enabled=msg.get("enabled") if isinstance(msg.get("enabled"), bool) else None,
            volume=msg.get("volume") if isinstance(msg.get("volume"), (int, float)) else None,
        ))
    elif command == "headset_repair":
        threading.Thread(target=lambda: _reply("headset_result", headset.ensure_service()), daemon=True).start()
    elif command == "headset_test":
        threading.Thread(target=lambda: _reply("headset_result", headset.test_sound()), daemon=True).start()
    elif command == "headset_mic_test":
        threading.Thread(target=lambda: _reply("headset_result", headset.mic_test()), daemon=True).start()
    elif command == "headset_disconnect":
        threading.Thread(target=lambda: _reply("headset_result", headset.disconnect()), daemon=True).start()


def process_command_line(line: str) -> None:
    """Parse and dispatch one application command without its newline delimiter.

    Args:
        line: JSON command object or historical plain-text command/script name.

    Returns:
        None. Responses are delivered through ``send_to_active_client`` rather
        than returned.

    Raises:
        AttributeError: If supplied command/name values have incompatible types.
        ImportError: If a required Gigi subsystem is unavailable.
        Exception: Unhandled discovery or subsystem failures may propagate to
            the connection handler; save operations catch their own failures.

    Notes:
        Valid JSON objects use ``command`` and optional ``name``. Missing JSON
        commands fall back to plain-text parsing. This dispatcher preserves the
        existing permissive protocol and does not perform schema validation.

        Wi-Fi scanning/connection and speech pregeneration run in daemon
        threads. Activity launches and motor-release subprocess dispatch occur
        synchronously in the client handler. ``exit`` closes the client session,
        not the daemon service.
    """
    command = None
    target_name = None
    msg = None

    try:
        msg = json.loads(line)
        if isinstance(msg, dict):
            command = msg.get("command")
            target_name = msg.get("name")
    except json.JSONDecodeError:
        pass

    if command is None:
        parts = line.split(None, 1)
        if len(parts) > 0:
            first_word = parts[0].lower()
            if first_word in [
                "run", "stop", "status", "list", "exit", "calibrate",
                "calib_get", "calib-get", "calib_move", "calib-move",
                "calib_wiggle", "calib-wiggle", "calib_scan", "calib-scan",
                "calib_home", "calib-home",
                "calib_release", "calib-release", "calib_test_gesture", "calib-test-gesture",
                "calib_save", "calib-save",
                "wifi_scan", "wifi-scan", "wifi_status", "wifi-status",
                "wifi_connect", "wifi-connect", "sleep", "pause", "wake",
                "identify", "wave",
                "wifi_hotspot", "wifi-hotspot", "wifi_hotspot_stop", "wifi-hotspot-stop",
                "bt_ssh", "bt-ssh", "bt_ssh_enable", "bt-ssh-enable",
                "bt_ssh_disable", "bt-ssh-disable", "bt_ssh_status", "bt-ssh-status",
                "guide_status",
            ]:
                command = first_word
                if len(parts) > 1:
                    target_name = parts[1].strip()
            else:
                command = "run"
                target_name = line.strip()
        else:
            return

    if not isinstance(command, str) or (
        target_name is not None and not isinstance(target_name, str)
    ):
        send_to_active_client({
            "status": "error",
            "message": "Command and name must be strings.",
        })
        return

    command = command.lower()
    print(f"[Daemon] Processing command '{command}' with arg '{target_name}'")

    if command == "run":
        if not target_name:
            send_to_active_client({
                "status": "error",
                "message": "Missing script name. Usage: run <script_name>",
            })
            return

        from gigi.hardware.calibration import is_motor_calibrated

        # Calibration itself must remain executable while movement is locked.
        is_calib_target = target_name.lower().replace(".py", "").replace("_", "").replace(" ", "") in [
            "calibrate", "calibratemotors", "motorcalibration"
        ]
        if not is_motor_calibrated() and not is_calib_target:
            send_to_active_client({
                "status": "error",
                "error": "uncalibrated",
                "message": "Physical motors are UNCALIBRATED! Movement is locked for safety. Please run motor calibration first.",
                "requires_calibration": True,
            })
            return

        script_info, error_details = find_script(target_name)
        if error_details:
            send_to_active_client(error_details)
            return

        success, res = execution_manager.start_script(script_info, handle_completion_callback)
        if success:
            send_to_active_client({
                "status": "starting",
                "message": f"Successfully started '{script_info['filename']}'",
                "name": script_info["filename"],
                "type": script_info["type"],
                "pid": res["pid"],
            })
        else:
            send_to_active_client({
                "status": "error",
                "message": res,
            })

    elif command == "calibrate":
        script_info, error_details = find_script("calibrate_motors")
        if error_details:
            send_to_active_client(error_details)
            return

        success, res = execution_manager.start_script(script_info, handle_completion_callback)
        if success:
            send_to_active_client({
                "status": "starting",
                "message": "Starting interactive motor calibration wizard...",
                "name": script_info["filename"],
                "type": script_info["type"],
                "pid": res["pid"],
            })
        else:
            send_to_active_client({
                "status": "error",
                "message": res,
            })

    elif command == "stop":
        success, msg = execution_manager.stop_current()
        try:
            base_dir = str(PROJECT_ROOT)
            src_dir = os.path.join(base_dir, "src")
            sub_env = dict(os.environ)
            if "PYTHONPATH" in sub_env:
                sub_env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{sub_env['PYTHONPATH']}"
            else:
                sub_env["PYTHONPATH"] = src_dir

            # Release hardware through a separate process even if no activity
            # was running, keeping device initialization out of the daemon.
            release_process = subprocess.Popen(
                [sys.executable, "-m", "gigi.expression.movement", "release"],
                cwd=base_dir,
                env=sub_env,
            )
            release_process.wait(timeout=3.0)
        except Exception as e:
            print(f"[Daemon] Error dispatching movement release: {e}")

        send_to_active_client({
            "status": "stopped" if success else "error",
            "message": msg,
        })

    elif command == "status":
        status_info = execution_manager.get_status()
        from gigi.hardware.calibration import is_motor_calibrated
        send_to_active_client({
            "status": "status",
            "running": status_info["running"],
            "ambient": status_info.get("ambient", False),
            "name": status_info["name"],
            "type": status_info["type"],
            "pid": status_info["pid"],
            "calibrated": is_motor_calibrated(),
            "wifi": get_wifi_status(),
            "bt_name": get_robot_bt_name(),
            "bt_ssh": get_bt_ssh_status(),
        })

    elif command == "list":
        demos, scripts, zhennan = scan_files()
        plans = scan_activity_plans()
        interactions = scan_custom_interactions()
        from gigi.hardware.calibration import is_motor_calibrated
        activities_dir = os.path.join(str(PROJECT_ROOT), "src", "gigi", "activities")
        categorized_activities = []
        seen_filenames = set()
        for info in sorted(demos.values(), key=lambda x: x["stem"]):
            # Aliases share filenames and should not create duplicate UI rows.
            if info["filename"] in seen_filenames:
                continue
            seen_filenames.add(info["filename"])
            stem = info["stem"]
            rel_dir = os.path.relpath(info["dir"], activities_dir).replace("\\", "/")
            subcat = rel_dir.split("/")[0] if rel_dir != "." else "general"
            categorized_activities.append({
                "name": info["filename"],
                "stem": stem,
                "type": "core",
                "category": subcat,
                "module": f"gigi.activities.{subcat}.{stem}" if subcat != "general" else f"gigi.activities.{stem}",
            })
        send_to_active_client({
            "status": "list",
            "available_demos": sorted(list(set([info["filename"] for info in demos.values()]))),
            "available_scripts": sorted(list(set([info["filename"] for info in scripts.values()]))),
            "available_zhennan": sorted(list(set([info["filename"] for info in zhennan.values()]))),
            "available_activity_plans": plans,
            "available_custom_interactions": interactions,
            "categorized_activities": categorized_activities,
            "calibrated": is_motor_calibrated(),
            "wifi": get_wifi_status(),
            "bt_name": get_robot_bt_name(),
            "bt_ssh": get_bt_ssh_status(),
        })

    elif command in ["wifi_scan", "wifi-scan"]:
        def _scan_worker() -> None:
            """Scan access points asynchronously and publish the result.

            Returns:
                None.
            """
            send_to_active_client(scan_wifi_networks())

        threading.Thread(target=_scan_worker, daemon=True).start()

    elif command in ["wifi_status", "wifi-status"]:
        send_to_active_client(get_wifi_status())

    elif command in ["wifi_connect", "wifi-connect"]:
        ssid = None
        password = ""
        if isinstance(msg, dict):
            ssid = msg.get("ssid") or target_name
            password = msg.get("password", "")
        elif target_name:
            parts = target_name.split(None, 1)
            ssid = parts[0]
            if len(parts) > 1:
                password = parts[1]

        if not ssid:
            send_to_active_client({
                "status": "wifi_connect_result",
                "success": False,
                "message": "Missing Wi-Fi SSID.",
            })
            return

        def _connect_worker() -> None:
            """Publish connection progress, perform the join, and report outcome.

            Returns:
                None.
            """
            send_to_active_client({
                "status": "wifi_connecting",
                "ssid": ssid,
                "message": f"Connecting to Wi-Fi '{ssid}'...",
            })
            res = connect_wifi(ssid, password)
            send_to_active_client(res)

        threading.Thread(target=_connect_worker, daemon=True).start()

    elif command in ["wifi_hotspot", "wifi-hotspot", "wifi_hotspot_stop", "wifi-hotspot-stop"]:
        enabled = not (
            command in ["wifi_hotspot_stop", "wifi-hotspot-stop"]
            or (isinstance(msg, dict) and msg.get("enabled") is False)
        )
        hs_ssid = (msg.get("ssid") or target_name) if isinstance(msg, dict) else target_name
        hs_password = msg.get("password") if isinstance(msg, dict) else None

        def _hotspot_worker() -> None:
            """Start or stop the hotspot and publish updated Wi-Fi status."""
            if enabled:
                send_to_active_client({
                    "status": "wifi_hotspot_starting",
                    "ssid": hs_ssid or get_robot_bt_name(),
                    "message": "Initializing Gigi Wi-Fi router...",
                })
                res = start_wifi_hotspot(hs_ssid, hs_password)
                send_to_active_client(res)
                if res.get("success"):
                    send_to_active_client(get_wifi_status())
            else:
                res = stop_wifi_hotspot()
                send_to_active_client(res)
                send_to_active_client(get_wifi_status())

        threading.Thread(target=_hotspot_worker, daemon=True).start()

    elif command in ["bt_ssh", "bt-ssh", "bt_ssh_enable", "bt-ssh-enable", "bt_ssh_disable", "bt-ssh-disable", "bt_ssh_status", "bt-ssh-status"]:
        if command in ["bt_ssh_status", "bt-ssh-status"]:
            send_to_active_client({"status": "bt_ssh_result", "success": True, **get_bt_ssh_status()})
        else:
            enable_flag = not (
                command in ["bt_ssh_disable", "bt-ssh-disable"]
                or (isinstance(msg, dict) and msg.get("enabled") is False)
                or (
                    isinstance(target_name, str)
                    and target_name.lower() in ["off", "false", "0", "disable", "stop"]
                )
            )
            send_to_active_client(enable_bt_ssh() if enable_flag else disable_bt_ssh())

    elif command in ["bt_shell", "bt-shell", "bt_shell_exec", "bt-shell-exec"]:
        shell_cmd = ""
        if isinstance(msg, dict):
            shell_cmd = str(msg.get("cmd") or msg.get("shell_command") or msg.get("name") or target_name or "")
        elif isinstance(target_name, str):
            shell_cmd = target_name

        def _shell_worker() -> None:
            run_bt_shell_command(shell_cmd, publish=send_to_active_client)

        threading.Thread(target=_shell_worker, daemon=True).start()

    elif command in ["bt_shell_input", "bt-shell-input"]:
        input_data = ""
        if isinstance(msg, dict):
            input_data = str(msg.get("input") or msg.get("data") or msg.get("name") or target_name or "")
        elif isinstance(target_name, str):
            input_data = target_name
        send_to_active_client(send_bt_shell_input(input_data))

    elif command in ["bt_shell_stop", "bt-shell-stop", "bt_shell_kill", "bt-shell-kill", "bt_shell_interrupt", "bt-shell-interrupt"]:
        send_to_active_client(stop_bt_shell_command())

    elif command in ["bt_shell_status", "bt-shell-status"]:
        send_to_active_client(get_bt_shell_status())

    elif command in ["sleep", "pause"]:
        # Set pause before stopping so foreground completion will not
        # automatically restart ambient mode during this transition.
        execution_manager.paused = True
        execution_manager.stop_current()
        try:
            base_dir = str(PROJECT_ROOT)
            src_dir = os.path.join(base_dir, "src")
            sub_env = dict(os.environ)
            if "PYTHONPATH" in sub_env:
                sub_env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{sub_env['PYTHONPATH']}"
            else:
                sub_env["PYTHONPATH"] = src_dir

            release_process = subprocess.Popen(
                [sys.executable, "-m", "gigi.expression.movement", "release"],
                cwd=base_dir,
                env=sub_env,
            )
            release_process.wait(timeout=3.0)
        except Exception as e:
            print(f"[Daemon] Error dispatching movement release on sleep: {e}")

        send_to_active_client({
            "status": "sleeping",
            "message": "Gigi is now sleeping and resting motors.",
        })

    elif command in ["wake"]:
        execution_manager.paused = False
        success, res = execution_manager.start_ambient(greeting=False)
        send_to_active_client({
            "status": "awake",
            "message": "Gigi is awake!",
            "ambient": success,
        })

    elif command in ["identify", "wave"]:
        execution_manager.paused = False
        success, res = execution_manager.start_ambient(greeting=True, identify=True)
        send_to_active_client({
            "status": "identifying" if success else "error",
            "message": "Gigi is waving to identify itself!" if success else str(res),
            "bt_name": get_robot_bt_name(),
        })

    elif command == "save_plan":
        if not target_name:
            send_to_active_client({
                "status": "error",
                "message": "Missing plan folder name.",
            })
            return

        plan_data = msg.get("plan") if isinstance(msg, dict) else None
        images_dict = msg.get("images") if isinstance(msg, dict) else None

        if not plan_data:
            send_to_active_client({
                "status": "error",
                "message": "Missing plan content.",
            })
            return

        try:
            folder_name = os.path.basename(target_name)
            if not folder_name.startswith("activity_plan_"):
                folder_name = "activity_plan_" + folder_name

            plan_dir = os.path.join(str(ASSETS_DIR), folder_name)
            os.makedirs(plan_dir, exist_ok=True)
            plan_file = os.path.join(plan_dir, "activity_plan.json")

            try:
                save_plan_images(plan_data, plan_dir, images_dict)
            except Exception as save_err:
                print(f"[Daemon] Image save warning: {save_err}")

            with open(plan_file, "w", encoding="utf-8") as f:
                json.dump(plan_data, f, indent=2)

            # Persistence acknowledgement does not wait for audio generation.
            threading.Thread(
                target=pregenerate_activity_speech,
                args=(plan_data, folder_name),
                daemon=True,
            ).start()

            send_to_active_client({
                "status": "success",
                "message": f"Successfully saved activity plan to '{folder_name}'",
                "folder": folder_name,
            })
        except Exception as e:
            send_to_active_client({
                "status": "error",
                "message": f"Failed to save plan: {str(e)}",
            })

    elif command == "save_custom_interaction":
        if not target_name:
            send_to_active_client({
                "status": "error",
                "message": "Missing interaction folder name.",
            })
            return

        interaction_data = msg.get("interaction") if isinstance(msg, dict) else None
        images_dict = msg.get("images") if isinstance(msg, dict) else None

        if not interaction_data:
            send_to_active_client({
                "status": "error",
                "message": "Missing interaction content.",
            })
            return

        try:
            folder_name = os.path.basename(target_name)
            if not folder_name.startswith("custom_interaction_"):
                folder_name = "custom_interaction_" + folder_name

            interaction_dir = os.path.join(str(ASSETS_DIR), folder_name)
            os.makedirs(interaction_dir, exist_ok=True)
            interaction_file = os.path.join(interaction_dir, "custom_interaction.json")

            if images_dict:
                save_plan_images(interaction_data, interaction_dir, images_dict)

            with open(interaction_file, "w", encoding="utf-8") as f:
                json.dump(interaction_data, f, indent=2)

            send_to_active_client({
                "status": "success",
                "message": f"Successfully saved custom interaction to '{folder_name}'",
                "folder": folder_name,
            })
        except Exception as e:
            send_to_active_client({
                "status": "error",
                "message": f"Failed to save custom interaction: {str(e)}",
            })

    elif command in ["calib_get", "calib-get"]:
        from gigi.hardware.calibration import (
            load_motor_calibration,
            get_calibration_status,
            is_motor_calibrated,
            DEFAULT_MOTOR_MAP,
        )
        try:
            motors_map = load_motor_calibration()
            # Ensure all 6 standard joints exist in the returned dictionary.
            # If a joint only has the uncalibrated template dummy bounds (290..310),
            # expose DEFAULT_MOTOR_MAP working bounds so UI jogging/previews work out of the box.
            full_motors: dict[str, Any] = {}
            for j_name in ["neck", "torso", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow"]:
                default_j = DEFAULT_MOTOR_MAP.get(j_name, {})
                loaded_j = motors_map.get(j_name, {})
                is_dummy_uncal = (
                    not bool(loaded_j.get("calibrated", False))
                    and loaded_j.get("min") == 290
                    and loaded_j.get("max") == 310
                )
                src_j = default_j if is_dummy_uncal else loaded_j
                full_motors[j_name] = {
                    "channel": int(src_j.get("channel", default_j.get("channel", 0))),
                    "min": int(src_j.get("min", default_j.get("min", 200))),
                    "max": int(src_j.get("max", default_j.get("max", 400))),
                    "center": int(src_j.get("center", default_j.get("center", 300))),
                    "calibrated": bool(loaded_j.get("calibrated", False)),
                    "direction": str(src_j.get("direction", default_j.get("direction", ""))),
                }
            calib_status = get_calibration_status()
            send_to_active_client({
                "status": "calib_data",
                "calibrated": is_motor_calibrated(),
                "calibration_status": calib_status,
                "motors": full_motors,
            })
        except Exception as e:
            send_to_active_client({
                "status": "error",
                "message": f"Failed to load motor calibration: {e}",
            })

    elif command in ["calib_move", "calib-move"]:
        try:
            channel_val = msg.get("channel") if isinstance(msg, dict) else None
            joint_name = (msg.get("joint") or msg.get("motor") or target_name) if isinstance(msg, dict) else None
            pwm_val = msg.get("pwm") if isinstance(msg, dict) else None
            if pwm_val is None and isinstance(msg, dict):
                pwm_val = msg.get("angle")

            if channel_val is None and joint_name is None and isinstance(target_name, str):
                parts = target_name.split()
                if len(parts) >= 2:
                    if parts[0].isdigit():
                        channel_val = int(parts[0])
                    else:
                        joint_name = parts[0]
                    pwm_val = int(float(parts[1]))

            if channel_val is None and joint_name:
                from gigi.hardware.calibration import load_motor_calibration
                m_map = load_motor_calibration()
                if joint_name in m_map:
                    channel_val = m_map[joint_name].get("channel")

            if channel_val is None or pwm_val is None:
                send_to_active_client({
                    "status": "error",
                    "message": "calib_move requires 'channel' (0-15) and 'pwm' (50-600).",
                })
                return

            ch = int(channel_val)
            pwm = int(round(float(pwm_val)))
            if not (0 <= ch <= 15):
                send_to_active_client({
                    "status": "error",
                    "message": f"Invalid channel {ch}: must be between 0 and 15.",
                })
                return

            # Clamp to safe servo pulse range (approx 240us to 2900us at 50Hz)
            pwm = max(50, min(600, pwm))
            with _exclusive_calib_control():
                ctrl = _get_calib_controller()
                ctrl.set_pwm(ch, 0, pwm)
            send_to_active_client({
                "status": "calib_moved",
                "channel": ch,
                "joint": joint_name,
                "pwm": pwm,
                "hardware_available": bool(getattr(ctrl, "is_hardware_available", False)),
            })
        except Exception as e:
            send_to_active_client({
                "status": "error",
                "message": f"Failed to move motor: {e}",
            })

    elif command in ["calib_wiggle", "calib-wiggle"]:
        try:
            channel_val = msg.get("channel") if isinstance(msg, dict) else None
            base_pwm = msg.get("pwm", 300) if isinstance(msg, dict) else 300
            delta_pwm = msg.get("delta", 20) if isinstance(msg, dict) else 20

            if channel_val is None and isinstance(target_name, str) and target_name.strip().isdigit():
                channel_val = int(target_name.strip())

            if channel_val is None:
                send_to_active_client({
                    "status": "error",
                    "message": "calib_wiggle requires 'channel' (0-15).",
                })
                return

            ch = int(channel_val)
            if not (0 <= ch <= 15):
                send_to_active_client({
                    "status": "error",
                    "message": f"Invalid channel {ch}: must be between 0 and 15.",
                })
                return

            center_val = max(70, min(550, int(round(float(base_pwm)))))
            delta_val = max(5, min(60, int(round(float(delta_pwm)))))

            def _wiggle_worker(stop_ev: threading.Event) -> None:
                try:
                    ctrl = _get_calib_controller()
                    low_pwm = max(60, center_val - delta_val)
                    high_pwm = min(560, center_val + delta_val)
                    for target in (low_pwm, high_pwm, low_pwm, high_pwm, center_val):
                        if stop_ev.is_set():
                            return
                        ctrl.set_pwm(ch, 0, target)
                        if stop_ev.wait(0.18):
                            return
                    send_to_active_client({
                        "status": "calib_wiggled",
                        "channel": ch,
                        "pwm": center_val,
                        "message": f"Wiggled channel {ch} ({low_pwm} <-> {high_pwm} -> {center_val})",
                    })
                except Exception as e:
                    send_to_active_client({
                        "status": "error",
                        "message": f"Failed to wiggle channel {ch}: {e}",
                    })

            _start_calib_worker(_wiggle_worker)
        except Exception as e:
            send_to_active_client({
                "status": "error",
                "message": f"Failed to wiggle channel: {e}",
            })

    elif command in ["calib_scan", "calib-scan"]:
        def _scan_worker(stop_ev: threading.Event) -> None:
            cap = None
            ctrl = None
            try:
                import cv2
                import numpy as np

                ctrl = _get_calib_controller()
                ctrl.reset_all_motors()
                cap = cv2.VideoCapture(0)
                if not cap.isOpened():
                    send_to_active_client({
                        "status": "error",
                        "message": "Torso camera (/dev/video0) could not be opened for automatic channel detection.",
                    })
                    return

                for _ in range(8):
                    if stop_ev.is_set():
                        return
                    cap.read()
                if stop_ev.wait(0.25):
                    return

                # Derive safe probe parameters from DEFAULT_MOTOR_MAP joint families
                from gigi.hardware.calibration import DEFAULT_MOTOR_MAP
                _channel_bounds: dict[int, tuple[int, int]] = {}
                for _jcfg in DEFAULT_MOTOR_MAP.values():
                    if isinstance(_jcfg, dict) and "channel" in _jcfg and "min" in _jcfg and "max" in _jcfg:
                        _ch_i = int(_jcfg["channel"])
                        _lo_i = int(_jcfg["min"])
                        _hi_i = int(_jcfg["max"])
                        if _lo_i < _hi_i:
                            _channel_bounds[_ch_i] = (_lo_i, _hi_i)

                def _safe_channel_window(ch_idx: int, desired_center: int = 300, desired_step: int = 20) -> tuple[int, int, int]:
                    # Constrain every probe strictly within configured per-channel [min, max] bounds
                    # (or the conservative 290..310 template micro-window on unmapped channels).
                    b_min, b_max = _channel_bounds.get(ch_idx, (290, 310))
                    if b_min >= b_max:
                        return b_min, b_min, b_min
                    half_span = max(0, min(desired_step, (b_max - b_min) // 2))
                    c_val = max(b_min + half_span, min(b_max - half_span, desired_center))
                    return c_val - half_span, c_val, c_val + half_span

                def _robust_stats(vals: list[float]) -> tuple[float, float]:
                    if not vals:
                        return 0.0, 1e-4
                    arr = np.asarray(vals, dtype=np.float64)
                    med = float(np.median(arr))
                    mad = float(np.median(np.abs(arr - med)))
                    sigma = max(1.4826 * mad, 0.05 * abs(med), 1e-4)
                    return med, sigma

                def _measure_wiggle(ch_idx: int | None) -> dict[str, float]:
                    frames: list[Any] = []
                    if ch_idx is not None:
                        lo_pwm, c_pwm, hi_pwm = _safe_channel_window(ch_idx, 300, 20)
                        if lo_pwm >= hi_pwm:
                            return {"max_diff": 0.0, "mean_diff": 0.0, "dx": 0.0, "dy": 0.0, "frame_sigma": 1e-4}
                        step_seq = (c_pwm, lo_pwm, hi_pwm, lo_pwm, c_pwm)
                    else:
                        c_pwm = 300
                        step_seq = (300, 290, 310, 290, 300)
                    try:
                        for target_pwm in step_seq:
                            if stop_ev.is_set():
                                return {"max_diff": 0.0, "mean_diff": 0.0, "dx": 0.0, "dy": 0.0, "frame_sigma": 1e-4}
                            if ch_idx is not None:
                                ctrl.set_pwm(ch_idx, 0, target_pwm)
                            t0 = time.time()
                            while time.time() - t0 < 0.15:
                                if stop_ev.is_set():
                                    return {"max_diff": 0.0, "mean_diff": 0.0, "dx": 0.0, "dy": 0.0, "frame_sigma": 1e-4}
                                ok, frame = cap.read()
                                if ok and frame is not None:
                                    gray = cv2.cvtColor(
                                        cv2.resize(frame, (160, 120)),
                                        cv2.COLOR_BGR2GRAY,
                                    ).astype(np.float32)
                                    frames.append(gray)
                    finally:
                        if ch_idx is not None:
                            ctrl. set_pwm(ch_idx, 0, c_pwm)
                            ctrl.reset_motor(ch_idx)
                    if len(frames) < 2:
                        return {"max_diff": 0.0, "mean_diff": 0.0, "dx": 0.0, "dy": 0.0, "frame_sigma": 1e-4}
                    diffs: list[float] = []
                    dxs: list[float] = []
                    dys: list[float] = []
                    for idx in range(1, len(frames)):
                        diffs.append(float(np.mean(np.abs(frames[idx] - frames[idx - 1]))))
                        (dx, dy), _ = cv2.phaseCorrelate(frames[idx - 1], frames[idx])
                        dxs.append(abs(float(dx)))
                        dys.append(abs(float(dy)))
                    _, f_sigma = _robust_stats(diffs)
                    return {
                        "max_diff": max(diffs),
                        "mean_diff": float(np.mean(diffs)),
                        "dx": max(dxs),
                        "dy": max(dys),
                        "frame_sigma": f_sigma,
                    }

                send_to_active_client({
                    "status": "calib_scan_started",
                    "total": 16,
                    "message": "Scanning 16 PCA9685 channels via Torso camera optical flow...",
                })

                base_info = _measure_wiggle(None)
                if stop_ev.is_set():
                    return
                base_mean = base_info["mean_diff"]
                base_max = base_info["max_diff"]
                base_shift = float(np.hypot(base_info["dx"], base_info["dy"]))
                base_f_sigma = base_info["frame_sigma"]

                raw_results: list[dict[str, Any]] = []
                for ch_num in range(16):
                    if stop_ev.is_set():
                        return
                    send_to_active_client({
                        "status": "calib_scan_progress",
                        "channel": ch_num,
                        "progress": ch_num + 1,
                        "total": 16,
                        "message": f"Scanning Channel {ch_num} ({ch_num + 1}/16)...",
                    })
                    w_info = _measure_wiggle(ch_num)
                    if stop_ev.is_set():
                        return
                    m_max = w_info["max_diff"]
                    m_mean = w_info["mean_diff"]
                    m_dx = w_info["dx"]
                    m_dy = w_info["dy"]
                    m_shift = float(np.hypot(m_dx, m_dy))
                    raw_results.append({
                        "channel": ch_num,
                        "max_diff": round(m_max, 2),
                        "mean_diff": round(m_mean, 2),
                        "dx": round(m_dx, 2),
                        "dy": round(m_dy, 2),
                        "_raw_max": m_max,
                        "_raw_mean": m_mean,
                        "_raw_dx": m_dx,
                        "_raw_dy": m_dy,
                        "_raw_shift": m_shift,
                    })
                    moved_noticeably = (
                        m_max > base_max + 3.0 * base_f_sigma
                        or m_shift > max(base_shift * 2.5, 1e-3)
                    )
                    # Adaptive settling: drain V4L2 frames until frame-to-frame delta returns
                    # inside the live stationary noise band (base_mean + 2.5 * base_f_sigma).
                    settle_deadline = time.time() + (1.1 if moved_noticeably else 0.12)
                    prev_settle_gray = None
                    still_count = 0
                    while time.time() < settle_deadline:
                        if stop_ev.is_set():
                            return
                        ok, s_frame = cap.read()
                        if not ok or s_frame is None:
                            if stop_ev.wait(0.03):
                                return
                            continue
                        s_gray = cv2.cvtColor(cv2.resize(s_frame, (160, 120)), cv2.COLOR_BGR2GRAY).astype(np.float32)
                        if prev_settle_gray is not None:
                            s_diff = float(np.mean(np.abs(s_gray - prev_settle_gray)))
                            if s_diff <= base_mean + 2.5 * base_f_sigma:
                                still_count += 1
                                if still_count >= 4 and (not moved_noticeably or time.time() >= settle_deadline - 0.5):
                                    break
                            else:
                                still_count = 0
                        prev_settle_gray = s_gray

                # 1. LOWER ANCHOR: Empty-Channel Noise Distribution
                # At least 10 of the 16 PCA9685 channels are empty on Gigi (max 6 motors).
                # The quietest 9 channels measure this specific robot/table/room noise floor.
                sorted_by_mean = sorted(raw_results, key=lambda r: r["_raw_mean"])
                quiet_slice = sorted_by_mean[:9] if len(sorted_by_mean) >= 9 else sorted_by_mean
                noise_mean, sigma_mean = _robust_stats([r["_raw_mean"] for r in quiet_slice])
                noise_max, sigma_max = _robust_stats([r["_raw_max"] for r in quiet_slice])
                noise_shift, sigma_shift = _robust_stats([r["_raw_shift"] for r in quiet_slice])

                for r in raw_results:
                    z_mean = max(0.0, (r["_raw_mean"] - noise_mean) / sigma_mean)
                    z_max = max(0.0, (r["_raw_max"] - noise_max) / sigma_max)
                    z_shift = max(0.0, (r["_raw_shift"] - noise_shift) / sigma_shift)
                    r["_z_mean"] = z_mean
                    r["_z_max"] = z_max
                    r["_z_shift"] = z_shift
                    r["_raw_snr"] = z_mean + z_max + z_shift

                # 2. UPPER ANCHOR: Torso Response (Max channel SNR = 100%)
                torso_anchor_snr = max((r["_raw_snr"] for r in raw_results), default=0.0)
                noise_ceiling_snr = max((r["_raw_snr"] for r in quiet_slice), default=0.0)

                # Active channels must stand well above the 9-channel empty noise ceiling
                # AND represent a non-trivial fraction of the Torso anchor.
                effective_snr_gate = max(
                    noise_ceiling_snr * 2.0,
                    0.005 * torso_anchor_snr,
                    5.5,
                )

                active_records: list[dict[str, Any]] = []
                for r in raw_results:
                    raw_snr = r["_raw_snr"]
                    is_active = (
                        torso_anchor_snr >= 5.5
                        and raw_snr >= effective_snr_gate
                        and (r["_z_max"] >= 3.0 or r["_z_shift"] >= 3.0)
                    )
                    norm_score = (
                        round(100.0 * raw_snr / torso_anchor_snr, 2)
                        if (is_active and torso_anchor_snr > 0.0)
                        else 0.0
                    )
                    r["active"] = bool(is_active)
                    r["score"] = norm_score
                    r["suggested_joint"] = None
                    if is_active:
                        active_records.append(r)

                # Rank active channels relative to Torso (100.0):
                # 1st = Torso (largest pan), 2nd = Neck, 3rd & 4th = Shoulders, 5th & 6th = Elbows.
                ranked_active = sorted(active_records, key=lambda r: r["_raw_snr"], reverse=True)
                suggested_assignments: dict[str, int] = {}
                arm_pairs: list[dict[str, Any]] = []
                if len(ranked_active) >= 1:
                    suggested_assignments["torso"] = ranked_active[0]["channel"]
                    ranked_active[0]["suggested_joint"] = "torso"
                if len(ranked_active) >= 2:
                    suggested_assignments["neck"] = ranked_active[1]["channel"]
                    ranked_active[1]["suggested_joint"] = "neck"

                def _drain_cam(duration_s: float) -> bool:
                    deadline = time.time() + duration_s
                    while time.time() < deadline:
                        if stop_ev.is_set():
                            return False
                        cap.read()
                    return True

                def _measure_shoulder_pitch_signature(sh_ch: int) -> float:
                    sh_lo, sh_mid, sh_hi = _safe_channel_window(sh_ch, 240, 20)
                    if sh_lo >= sh_hi:
                        return 0.0
                    try:
                        if not _drain_cam(0.35):
                            return 0.0
                        ctrl.set_pwm(sh_ch, 0, sh_hi)
                        if not _drain_cam(0.40):
                            return 0.0
                        ok0, f0 = cap.read()
                        ctrl.set_pwm(sh_ch, 0, sh_lo)
                        if not _drain_cam(0.22):
                            return 0.0
                        ok1, f1 = cap.read()
                        ctrl.set_pwm(sh_ch, 0, sh_hi)
                        if not _drain_cam(0.22):
                            return 0.0
                        ok2, f2 = cap.read()
                        if not (ok0 and ok1 and ok2 and f0 is not None and f1 is not None and f2 is not None):
                            return 0.0
                        g0 = cv2.cvtColor(cv2.resize(f0, (160, 120)), cv2.COLOR_BGR2GRAY).astype(np.float32)
                        g1 = cv2.cvtColor(cv2.resize(f1, (160, 120)), cv2.COLOR_BGR2GRAY).astype(np.float32)
                        g2 = cv2.cvtColor(cv2.resize(f2, (160, 120)), cv2.COLOR_BGR2GRAY).astype(np.float32)
                        (_, dy_hi_to_lo), _ = cv2.phaseCorrelate(g0, g1)
                        (_, dy_lo_to_hi), _ = cv2.phaseCorrelate(g1, g2)
                        return float(dy_lo_to_hi - dy_hi_to_lo) / sigma_shift
                    finally:
                        ctrl.set_pwm(sh_ch, 0, sh_mid)
                        ctrl.reset_motor(sh_ch)

                def _measure_coupled_elbow_recoil(sh_ch: int | None, el_ch: int) -> float:
                    el_lo_c, el_mid_c, el_hi_c = _safe_channel_window(el_ch, 315, 25)
                    if el_lo_c >= el_hi_c:
                        return 0.0
                    sh_hold_c = 225
                    sh_restore_c = 240
                    if sh_ch is not None:
                        sh_lo_c, sh_mid_c, sh_hi_c = _safe_channel_window(sh_ch, 235, 15)
                        if sh_lo_c >= sh_hi_c:
                            return 0.0
                        sh_hold_c = sh_lo_c
                        sh_restore_c = sh_mid_c
                    try:
                        if not _drain_cam(0.35):
                            return 0.0
                        if sh_ch is not None:
                            ctrl.set_pwm(sh_ch, 0, sh_hold_c)
                            if not _drain_cam(0.40):
                                return 0.0
                        frames_c: list[Any] = []
                        for t_pwm in (el_mid_c, el_lo_c, el_hi_c, el_lo_c, el_mid_c):
                            if stop_ev.is_set():
                                return 0.0
                            ctrl.set_pwm(el_ch, 0, t_pwm)
                            t0 = time.time()
                            while time.time() - t0 < 0.14:
                                if stop_ev.is_set():
                                    return 0.0
                                ok_c, fr_c = cap.read()
                                if ok_c and fr_c is not None:
                                    frames_c.append(
                                        cv2.cvtColor(cv2.resize(fr_c, (160, 120)), cv2.COLOR_BGR2GRAY).astype(np.float32)
                                    )
                        if len(frames_c) < 2:
                            return 0.0
                        diffs_c = [float(np.mean(np.abs(frames_c[i] - frames_c[i - 1]))) for i in range(1, len(frames_c))]
                        dys_c = [abs(float(cv2.phaseCorrelate(frames_c[i - 1], frames_c[i])[0][1])) for i in range(1, len(frames_c))]
                        z_diff_c = (float(np.mean(diffs_c)) - noise_mean) / sigma_mean
                        z_dy_c = (float(np.mean(dys_c)) - noise_shift) / sigma_shift
                        return float(z_diff_c + z_dy_c)
                    finally:
                        ctrl.set_pwm(el_ch, 0, el_mid_c)
                        ctrl.reset_motor(el_ch)
                        if sh_ch is not None:
                            ctrl.set_pwm(sh_ch, 0, sh_restore_c)
                            ctrl.reset_motor(sh_ch)

                if len(ranked_active) >= 4:
                    send_to_active_client({
                        "status": "calib_scan_progress",
                        "channel": ranked_active[2]["channel"],
                        "progress": 16,
                        "total": 16,
                        "message": "Distinguishing Left vs. Right shoulders and pairing same-side elbows...",
                    })
                    sh_a = int(ranked_active[2]["channel"])
                    sh_b = int(ranked_active[3]["channel"])
                    sig_a = _measure_shoulder_pitch_signature(sh_a)
                    sig_b = _measure_shoulder_pitch_signature(sh_b)
                    if stop_ev.is_set():
                        return
                    right_default_up = DEFAULT_MOTOR_MAP.get("right_shoulder", {}).get("direction") == "up"
                    def_right_sh = DEFAULT_MOTOR_MAP.get("right_shoulder", {}).get("channel")
                    def_left_sh = DEFAULT_MOTOR_MAP.get("left_shoulder", {}).get("channel")
                    right_sh: int | None = None
                    left_sh: int | None = None
                    if abs(sig_a - sig_b) >= 1.0:
                        if (sig_a > sig_b) == right_default_up:
                            right_sh, left_sh = sh_a, sh_b
                        else:
                            right_sh, left_sh = sh_b, sh_a
                        side_source = "mirrored_pitch_signature"
                    elif {sh_a, sh_b} == {def_right_sh, def_left_sh}:
                        right_sh = int(def_right_sh)
                        left_sh = int(def_left_sh)
                        side_source = "default_motor_map"
                    else:
                        side_source = "unresolved"

                    if right_sh is not None and left_sh is not None:
                        suggested_assignments["right_shoulder"] = right_sh
                        suggested_assignments["left_shoulder"] = left_sh
                        for r in ranked_active[2:4]:
                            r["suggested_joint"] = (
                                "right_shoulder" if r["channel"] == right_sh else "left_shoulder"
                            )

                        if len(ranked_active) >= 6:
                            el_0 = int(ranked_active[4]["channel"])
                            el_1 = int(ranked_active[5]["channel"])
                            base_0 = _measure_coupled_elbow_recoil(None, el_0)
                            base_1 = _measure_coupled_elbow_recoil(None, el_1)
                            d_r0 = _measure_coupled_elbow_recoil(right_sh, el_0) - base_0
                            d_r1 = _measure_coupled_elbow_recoil(right_sh, el_1) - base_1
                            d_l0 = _measure_coupled_elbow_recoil(left_sh, el_0) - base_0
                            d_l1 = _measure_coupled_elbow_recoil(left_sh, el_1) - base_1
                            if stop_ev.is_set():
                                return
                            diag_01 = d_r0 + d_l1
                            diag_10 = d_r1 + d_l0
                            right_el: int | None = None
                            left_el: int | None = None
                            if abs(diag_01 - diag_10) > 0.15:
                                if diag_01 > diag_10:
                                    right_el, left_el = el_0, el_1
                                else:
                                    right_el, left_el = el_1, el_0
                            if right_el is not None and left_el is not None:
                                suggested_assignments["right_elbow"] = right_el
                                suggested_assignments["left_elbow"] = left_el
                                for r in ranked_active[4:6]:
                                    r["suggested_joint"] = (
                                        "right_elbow" if r["channel"] == right_el else "left_elbow"
                                    )
                                arm_pairs = [
                                    {"side": "left", "shoulder": left_sh, "elbow": left_el, "side_source": side_source},
                                    {"side": "right", "shoulder": right_sh, "elbow": right_el, "side_source": side_source},
                                ]
                        elif len(ranked_active) == 5:
                            el_only = int(ranked_active[4]["channel"])
                            base_only = _measure_coupled_elbow_recoil(None, el_only)
                            d_r0 = _measure_coupled_elbow_recoil(right_sh, el_only) - base_only
                            d_l0 = _measure_coupled_elbow_recoil(left_sh, el_only) - base_only
                            if stop_ev.is_set():
                                return
                            if abs(d_r0 - d_l0) > 0.15:
                                if d_r0 > d_l0:
                                    suggested_assignments["right_elbow"] = el_only
                                    ranked_active[4]["suggested_joint"] = "right_elbow"
                                    arm_pairs = [{"side": "right", "shoulder": right_sh, "elbow": el_only, "side_source": side_source}]
                                else:
                                    suggested_assignments["left_elbow"] = el_only
                                    ranked_active[4]["suggested_joint"] = "left_elbow"
                                    arm_pairs = [{"side": "left", "shoulder": left_sh, "elbow": el_only, "side_source": side_source}]

                # Strip internal helper keys before serializing channel records
                for r in raw_results:
                    for k in list(r.keys()):
                        if k.startswith("_"):
                            del r[k]

                active_channels = sorted([r["channel"] for r in active_records])
                send_to_active_client({
                    "status": "calib_scan_completed",
                    "active_channels": active_channels,
                    "channels": raw_results,
                    "suggested_assignments": suggested_assignments,
                    "arm_pairs": arm_pairs,
                    "noise_floor": {
                        "mean_diff": round(noise_mean, 2),
                        "max_diff": round(noise_max, 2),
                        "shift": round(noise_shift, 3),
                        "torso_anchor_snr": round(torso_anchor_snr, 2),
                    },
                    "message": (
                        f"Auto-detected {len(active_channels)} active servo channels: "
                        f"{active_channels if active_channels else 'None'}"
                    ),
                })
            except Exception as e:
                send_to_active_client({
                    "status": "error",
                    "message": f"Channel auto-detection failed: {e}",
                })
            finally:
                if ctrl is not None:
                    try:
                        ctrl.reset_all_motors()
                    except Exception:
                        pass
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass

        try:
            _start_calib_worker(_scan_worker)
        except Exception as e:
            send_to_active_client({
                "status": "error",
                "message": f"Failed to start channel scan: {e}",
            })

    elif command in ["calib_release", "calib-release"]:
        try:
            with _exclusive_calib_control():
                ctrl = _get_calib_controller()
                ctrl.reset_all_motors()
            send_to_active_client({
                "status": "calib_released",
                "message": "All motor PWM channels released (full-off).",
            })
        except Exception as e:
            send_to_active_client({
                "status": "error",
                "message": f"Failed to release motors: {e}",
            })

    elif command in ["calib_home", "calib-home"]:
        try:
            custom_motors = msg.get("motors") if isinstance(msg, dict) else None
            from gigi.hardware.calibration import load_motor_calibration
            motors_source = custom_motors if isinstance(custom_motors, dict) else load_motor_calibration()
            homed_joints: dict[str, int] = {}
            with _exclusive_calib_control():
                ctrl = _get_calib_controller()
                for j_name, j_cfg in motors_source.items():
                    if isinstance(j_cfg, dict) and "channel" in j_cfg:
                        ch = int(j_cfg["channel"])
                        if 0 <= ch <= 15:
                            c_pwm = int(j_cfg.get("center", (int(j_cfg.get("min", 200)) + int(j_cfg.get("max", 400))) // 2))
                            c_pwm = max(50, min(600, c_pwm))
                            ctrl.set_pwm(ch, 0, c_pwm)
                            homed_joints[j_name] = c_pwm
            send_to_active_client({
                "status": "calib_homed",
                "positions": homed_joints,
                "message": "Moved all joints to their neutral center positions.",
            })
        except Exception as e:
            send_to_active_client({
                "status": "error",
                "message": f"Failed to home motors: {e}",
            })

    elif command in ["calib_test_gesture", "calib-test-gesture"]:
        gesture_name = (
            (msg.get("gesture") or msg.get("name") or target_name or "wave_hello")
            if isinstance(msg, dict)
            else (target_name or "wave_hello")
        )
        gesture_name = str(gesture_name).strip()
        custom_motors = msg.get("motors") if isinstance(msg, dict) else None

        def _gesture_worker(stop_ev: threading.Event) -> None:
            try:
                from gigi.expression.movement import Movement
                from gigi.expression.gesture_definitions import BASIC_GESTURES

                if gesture_name not in BASIC_GESTURES:
                    send_to_active_client({
                        "status": "error",
                        "message": f"Unknown gesture '{gesture_name}'. Available: {list(BASIC_GESTURES.keys())}",
                    })
                    return

                mv = Movement(allow_uncalibrated=True, auto_home=False)
                if isinstance(custom_motors, dict):
                    for j_name, j_cfg in custom_motors.items():
                        if isinstance(j_cfg, dict) and "channel" in j_cfg:
                            ch = int(j_cfg["channel"])
                            if not (0 <= ch <= 15):
                                send_to_active_client({
                                    "status": "error",
                                    "message": f"Invalid channel {ch} for joint '{j_name}': must be 0..15.",
                                })
                                return
                            raw_min = int(round(float(j_cfg.get("min", 200))))
                            raw_max = int(round(float(j_cfg.get("max", 400))))
                            g_min = max(50, min(600, min(raw_min, raw_max)))
                            g_max = max(50, min(600, max(raw_min, raw_max)))
                            raw_c = int(round(float(j_cfg.get("center", (g_min + g_max) // 2))))
                            g_center = max(g_min, min(g_max, raw_c))
                            mv.motor_map[j_name] = {
                                "channel": ch,
                                "min": g_min,
                                "max": g_max,
                                "center": g_center,
                                "calibrated": True,
                                "direction": str(j_cfg.get("direction", "")),
                            }
                            mv.current_positions[j_name] = g_center

                send_to_active_client({
                    "status": "calib_gesture_started",
                    "gesture": gesture_name,
                    "message": f"Testing gesture '{gesture_name}'...",
                })
                mv.move_sequence(BASIC_GESTURES[gesture_name], stop_event=stop_ev)
                if stop_ev.is_set():
                    return
                if gesture_name != "home":
                    mv.move_sequence(BASIC_GESTURES["home"], stop_event=stop_ev)
                if stop_ev.is_set():
                    return
                send_to_active_client({
                    "status": "calib_gesture_completed",
                    "gesture": gesture_name,
                    "message": f"Finished testing gesture '{gesture_name}'.",
                })
            except Exception as e:
                send_to_active_client({
                    "status": "error",
                    "message": f"Gesture test failed: {e}",
                })

        try:
            _start_calib_worker(_gesture_worker)
        except Exception as e:
            send_to_active_client({
                "status": "error",
                "message": f"Gesture test failed to start: {e}",
            })

    elif command in ["calib_save", "calib-save"]:
        import datetime
        from gigi.hardware.calibration import (
            load_motor_calibration,
            save_motor_calibration,
            is_motor_calibrated,
            get_calibration_status,
            DEFAULT_MOTOR_MAP,
        )
        try:
            incoming_motors = msg.get("motors") if isinstance(msg, dict) else None
            if not isinstance(incoming_motors, dict) or not incoming_motors:
                send_to_active_client({
                    "status": "error",
                    "message": "calib_save requires a non-empty 'motors' dictionary.",
                })
                return

            existing_map = load_motor_calibration()
            save_payload: dict[str, Any] = {
                "calibrated_at": datetime.datetime.now().isoformat(),
            }

            joint_names = ["neck", "torso", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow"]
            seen_channels: dict[int, str] = {}
            for j_name in joint_names:
                incoming_j = incoming_motors.get(j_name)
                has_incoming = isinstance(incoming_j, dict)
                existing_j = existing_map.get(j_name) if isinstance(existing_map.get(j_name), dict) else {}
                default_j = DEFAULT_MOTOR_MAP.get(j_name, {})
                src = incoming_j if has_incoming else (existing_j or default_j)

                ch = int(src.get("channel", default_j.get("channel", 0)))
                if not (0 <= ch <= 15):
                    send_to_active_client({
                        "status": "error",
                        "message": f"Invalid channel {ch} for joint '{j_name}': must be between 0 and 15.",
                    })
                    return
                if ch in seen_channels:
                    send_to_active_client({
                        "status": "error",
                        "message": f"Duplicate channel {ch}: assigned to both '{seen_channels[ch]}' and '{j_name}'.",
                    })
                    return
                seen_channels[ch] = j_name

                raw_min = int(round(float(src.get("min", default_j.get("min", 200)))))
                raw_max = int(round(float(src.get("max", default_j.get("max", 400)))))
                raw_center = int(round(float(src.get("center", default_j.get("center", 300)))))
                if raw_min == 290 and raw_max == 310 and not src.get("calibrated", False):
                    raw_min = int(default_j.get("min", 200))
                    raw_max = int(default_j.get("max", 400))
                    raw_center = int(default_j.get("center", (raw_min + raw_max) // 2))
                # Ensure min <= max
                m_min = max(50, min(600, min(raw_min, raw_max)))
                m_max = max(50, min(600, max(raw_min, raw_max)))
                if m_min == m_max:
                    m_min = max(50, m_min - 10)
                    m_max = min(600, m_max + 10)
                m_center = max(m_min, min(m_max, raw_center))
                direction = str(src.get("direction") or default_j.get("direction", ""))
                is_dummy_bounds = (m_min == 290 and m_max == 310)
                if is_dummy_bounds:
                    is_joint_cal = False
                elif has_incoming and incoming_j.get("calibrated") is False:
                    is_joint_cal = False
                else:
                    is_joint_cal = True

                save_payload[j_name] = {
                    "channel": ch,
                    "min": m_min,
                    "max": m_max,
                    "center": m_center,
                    "calibrated": is_joint_cal,
                    "direction": direction,
                }

            required_joints = ("neck", "torso", "left_shoulder", "right_shoulder")
            save_payload["system_calibrated"] = all(
                bool(save_payload[j]["calibrated"])
                and (save_payload[j]["min"] != 290 or save_payload[j]["max"] != 310)
                for j in required_joints
            )

            saved_path = save_motor_calibration(save_payload)
            calibrated_now = is_motor_calibrated()
            calib_status = get_calibration_status()
            if execution_manager is not None and execution_manager.ambient_enabled:
                with execution_manager.lock:
                    execution_manager.paused = False
                    no_live_proc = (
                        execution_manager.process is None
                        or execution_manager.process.poll() is not None
                    )
                if no_live_proc:
                    execution_manager.start_ambient(greeting=False)
            send_to_active_client({
                "status": "calib_saved",
                "success": True,
                "calibrated": calibrated_now,
                "calibration_status": calib_status,
                "path": str(saved_path),
                "motors": {k: v for k, v in save_payload.items() if isinstance(v, dict) and "channel" in v},
                "message": f"Motor calibration saved to {saved_path.name} (Calibrated: {calibrated_now})",
            })
        except Exception as e:
            send_to_active_client({
                "status": "error",
                "message": f"Failed to save motor calibration: {e}",
            })

    elif command in ("headset_status", "headset_scan", "headset_connect", "headset_set", "headset_disconnect",
                     "headset_test", "headset_repair", "headset_mic_test"):
        try:
            handle_headset_command(command, msg if isinstance(msg, dict) else None)
        except Exception as e:
            send_to_active_client({"status": "error", "message": f"Headset error: {e}"})

    elif command in ("guide_status", "guide_config", "guide_control"):
        try:
            handle_guide_command(command, msg if isinstance(msg, dict) else None)
        except Exception as e:
            send_to_active_client({"status": "error", "message": f"Guide mode error: {e}"})

    elif command == "exit":
        send_to_active_client({"status": "exiting", "message": "Goodbye!"})
        close_active_client()

    else:
        send_to_active_client({"status": "error", "message": f"Unknown command: {command}"})


# --- Client Sessions and Transport Listeners ---

def handle_client_connection(client_wrapper: ConnectionWrapper) -> None:
    """Claim the single-client channel and consume newline-delimited commands.

    Args:
        client_wrapper: Accepted socket or opened serial transport adapter.

    Returns:
        None after rejection, disconnection, or command-processing failure.

    Notes:
        A second client receives ``busy`` and is closed. The accepted client
        receives ``ready`` with calibration and Wi-Fi information. Commands can
        span transport reads; only complete newline-terminated lines are
        dispatched. Any unterminated trailing line is discarded on disconnect.
        UTF-8 decoding ignores invalid bytes and occurs separately per read.
    """
    global active_client
    if client_wrapper.is_websocket and not client_wrapper.is_serial:
        if not client_wrapper.perform_websocket_handshake():
            client_wrapper.close()
            return

    with active_client_lock:
        if active_client is not None:
            try:
                client_wrapper.sendall(json.dumps({
                    "status": "busy",
                    "message": "Another client is already connected to Gigi daemon.",
                }).encode('utf-8') + b"\n")
                client_wrapper.close()
            except Exception:
                pass
            return
        active_client = client_wrapper

    try:
        mark_first_bt_connection_done()
    except Exception as e:
        print(f"[Daemon] Error marking first Bluetooth connection: {e}")

    print("[Daemon] Active client connection established.")
    from gigi.hardware.calibration import is_motor_calibrated
    send_to_active_client({
        "status": "ready",
        "message": "Connected to Gigi daemon. Ready for commands.",
        "calibrated": is_motor_calibrated(),
        "wifi": get_wifi_status(),
        "bt_name": get_robot_bt_name(),
        "bt_ssh": get_bt_ssh_status(),
    })

    buffer = ""
    try:
        while not client_wrapper.closed:
            data = client_wrapper.recv(4096)
            if not data:
                break
            if len(buffer.encode('utf-8')) + len(data) > MAX_BUFFER_SIZE:
                client_wrapper.close()
                break
            buffer += data.decode('utf-8', errors='ignore')
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                line = line.strip()
                if line:
                    process_command_line(line)
    except Exception as e:
        print(f"[Daemon] Client connection handler error: {e}")
    finally:
        with active_client_lock:
            # Do not clear ownership if another path replaced this client.
            if active_client == client_wrapper:
                active_client = None
        client_wrapper.close()
        print("[Daemon] Client connection closed.")


def tcp_listener_loop(port: int) -> None:
    """Listen indefinitely for plain TCP command sessions on all IPv4 interfaces.

    Args:
        port: TCP listening port.

    Returns:
        None if bind/listen fails; otherwise runs indefinitely.

    Raises:
        OSError: If socket creation or setting ``SO_REUSEADDR`` fails before
            listener setup enters its error handler.

    Notes:
        Each accepted connection gets a daemon handler thread. Accept failures
        are printed and retried after one second.
    """
    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        server_sock.bind(("0.0.0.0", port))
        server_sock.listen(5)
        print(f"[Daemon] TCP server listening on 0.0.0.0:{port}")
    except Exception as e:
        print(f"[Daemon] Failed to start TCP server: {e}")
        return

    while True:
        try:
            conn, addr = server_sock.accept()
            print(f"[Daemon] TCP connection accepted from {addr}")
            wrapper = ConnectionWrapper(conn, is_serial=False)
            threading.Thread(target=handle_client_connection, args=(wrapper,), daemon=True).start()
        except Exception as e:
            print(f"[Daemon] TCP accept error: {e}")
            time.sleep(1.0)


def websocket_listener_loop(port: int) -> None:
    """Listen indefinitely for WebSocket command sessions over IPv4 TCP.

    Args:
        port: WebSocket listening port; no TLS is configured.

    Returns:
        None if bind/listen fails; otherwise runs indefinitely.

    Raises:
        OSError: If socket creation or setting ``SO_REUSEADDR`` fails before
            listener setup enters its error handler.

    Notes:
        Accepted sockets use ``ConnectionWrapper`` for lazy HTTP upgrade and
        frame handling. The shared single-client admission policy is enforced
        by the handler, not by this listener.
    """
    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        server_sock.bind(("0.0.0.0", port))
        server_sock.listen(5)
        print(f"[Daemon] WebSocket server listening on ws://0.0.0.0:{port}")
    except Exception as e:
        print(f"[Daemon] Failed to start WebSocket server: {e}")
        return

    while True:
        try:
            conn, addr = server_sock.accept()
            print(f"[Daemon] WebSocket connection accepted from {addr}")
            wrapper = ConnectionWrapper(conn, is_serial=False, is_websocket=True)
            threading.Thread(target=handle_client_connection, args=(wrapper,), daemon=True).start()
        except Exception as e:
            print(f"[Daemon] WebSocket accept error: {e}")
            time.sleep(1.0)


def bluetooth_rfcomm_listener_loop(channel: int) -> None:
    """Serve Classic Bluetooth RFCOMM socket sessions when supported.

    Args:
        channel: RFCOMM server channel to bind.

    Returns:
        None on unsupported platforms or bind failure; otherwise runs
        indefinitely, assigning each accepted connection a handler thread.

    Raises:
        OSError: If Bluetooth socket creation fails before bind handling.
        AttributeError: If the platform exposes ``AF_BLUETOOTH`` without the
            required RFCOMM protocol constant.

    Notes:
        Linux address-in-use errors are treated as an indication that a kernel
        RFCOMM watcher may already service the channel through ``/dev/rfcomm0``.
        Service advertisement is attempted separately by ``main``.
    """
    if not hasattr(socket, 'AF_BLUETOOTH'):
        print("[Daemon] AF_BLUETOOTH not supported on this platform.")
        return

    server_sock = socket.socket(socket.AF_BLUETOOTH, socket.SOCK_STREAM, socket.BTPROTO_RFCOMM)
    try:
        server_sock.bind(("", channel))
        server_sock.listen(1)
        print(f"[Daemon] Classical Bluetooth RFCOMM listening on channel {channel}")
    except Exception as e:
        if isinstance(e, OSError) and getattr(e, 'errno', None) in (98, 48) and sys.platform.startswith("linux"):
            print(f"[Daemon] Bluetooth RFCOMM channel {channel} is serviced by kernel rfcomm watcher (/dev/rfcomm0).")
        else:
            print(f"[Daemon] Failed to bind Bluetooth RFCOMM socket: {e}")
        server_sock.close()
        return

    while True:
        try:
            conn, addr = server_sock.accept()
            print(f"[Daemon] Bluetooth RFCOMM accepted from {addr}")
            wrapper = ConnectionWrapper(conn, is_serial=False)
            threading.Thread(target=handle_client_connection, args=(wrapper,), daemon=True).start()
        except Exception as e:
            print(f"[Daemon] Bluetooth RFCOMM accept error: {e}")
            time.sleep(1.0)


def is_rfcomm_connected(port_name: str) -> bool:
    """Inspect ``rfcomm -a`` output for a connected serial device.

    Args:
        port_name: Device path, such as ``/dev/rfcomm0``.

    Returns:
        Whether successful command output contains the device basename and
        the word ``connected`` on the same line. Command errors return False.

    Notes:
        This preserves the historical substring-based check; it is not a
        structured parser of RFCOMM device state. No subprocess timeout is set.
    """
    if not isinstance(port_name, str) or not port_name:
        return False
    base_name = os.path.basename(port_name)
    with _rfcomm_cache_lock:
        cached = _rfcomm_cache.get(base_name)
        if cached is not None and time.monotonic() - cached[0] < 1.0:
            return cached[1]
        connected = False
        try:
            res = subprocess.run(
                ["rfcomm", "show", base_name],
                capture_output=True,
                text=True,
                timeout=2.0,
            )
            if res.returncode == 0:
                for line in res.stdout.splitlines():
                    device, separator, state = line.partition(":")
                    if (
                        separator
                        and device.strip() == base_name
                        and "connected" in state.lower().split()
                    ):
                        connected = True
                        break
        except Exception:
            pass
        _rfcomm_cache[base_name] = (time.monotonic(), connected)
        return connected


def serial_listener_loop(port_name: str) -> None:
    """Repeatedly open a serial/SPP port and serve one session at a time.

    Args:
        port_name: Serial/COM device name, including Linux ``/dev/rfcomm*``.

    Returns:
        None when ``pyserial`` is unavailable; otherwise runs indefinitely.

    Notes:
        Ports use 115200 baud and a one-second read timeout. Linux RFCOMM ports
        are opened only after the external liveness check reports connected.
        The session handler runs in this listener thread, and the serial
        context manager closes the device before reopening. Open/session
        failures are silently retried after two seconds.
    """
    try:
        import serial
    except ImportError:
        print("[Daemon] pyserial not installed. Skipping serial listener.")
        return

    print(f"[Daemon] Starting Serial listener on port {port_name}...")
    is_rfcomm = "rfcomm" in port_name and sys.platform.startswith("linux")

    while True:
        try:
            if is_rfcomm and not is_rfcomm_connected(port_name):
                time.sleep(1.0)
                continue

            with serial.Serial(port_name, baudrate=115200, timeout=1) as ser:
                print(f"[Daemon] Serial port {port_name} opened. Waiting for connection...")
                wrapper = ConnectionWrapper(ser, is_serial=True, port_name=port_name)
                handle_client_connection(wrapper)
            time.sleep(2.0)
        except Exception:
            time.sleep(2.0)


# --- Service Entry Point and Robot Bootstrap ---

def main() -> None:
    """Parse listener options, start transport threads, and keep the service alive.

    Command-line options retain configurable TCP/WebSocket ports, Bluetooth
    RFCOMM channel, and serial port. Linux defaults the serial listener to
    ``/dev/rfcomm0`` and best-effort advertises an SPP service with ``sdptool``.

    Returns:
        None after ``KeyboardInterrupt`` stops the foreground idle loop.

    Raises:
        SystemExit: For argparse help or invalid command-line arguments.

    Notes:
        Robot ambient startup waits for X11 readiness, then allows two seconds
        for desktop/audio settling. Listener and bootstrap threads are daemons;
        this function does not join them or terminate running activities when
        interrupted.
    """
    global execution_manager
    parser = argparse.ArgumentParser(description="Gigi Robot Background Daemon Service")
    parser.add_argument("--tcp-port", type=int, default=DEFAULT_TCP_PORT, help="Port for TCP socket listener")
    parser.add_argument("--ws-port", type=int, default=5007, help="Port for WebSocket listener")
    parser.add_argument("--rfcomm-channel", type=int, default=DEFAULT_RFCOMM_CHANNEL, help="RFCOMM channel for Bluetooth socket")
    parser.add_argument("--serial-port", type=str, default=None, help="Serial/COM port name for SPP")
    args = parser.parse_args()

    print("=" * 60)
    print("      Gigi Social Robot Daemon Service")
    print("=" * 60)

    execution_manager = ExecutionManager()

    def handle_sigterm(signum, frame) -> None:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            stop_current_process(conn=None)
        finally:
            close_active_client()
        sys.exit(0)

    signal.signal(signal.SIGTERM, handle_sigterm)

    if sys.platform.startswith("linux"):
        try:
            subprocess.run(["sudo", "sdptool", "add", "SP"], stderr=subprocess.DEVNULL)
        except Exception:
            pass

    # Each transport listens independently; active_client_lock centralizes
    # admission so transport choice does not change the single-client policy.
    threading.Thread(target=tcp_listener_loop, args=(args.tcp_port,), daemon=True).start()
    threading.Thread(target=websocket_listener_loop, args=(args.ws_port,), daemon=True).start()
    threading.Thread(target=bluetooth_rfcomm_listener_loop, args=(args.rfcomm_channel,), daemon=True).start()

    serial_port = args.serial_port
    if not serial_port and sys.platform.startswith("linux"):
        serial_port = "/dev/rfcomm0"

    if serial_port:
        threading.Thread(target=serial_listener_loop, args=(serial_port,), daemon=True).start()

    def ambient_bootstrap() -> None:
        """Wait for the robot desktop before attempting initial alive mode.

        Returns:
            None immediately off-robot or when ambient mode is disabled;
            otherwise after X11 becomes ready and an ambient launch is attempted.

        Notes:
            Xauthority is rediscovered on each probe because the desktop session
            may create its file after the daemon starts. The initial phase uses
            90 probes with one-second delays; subprocess timeouts can make its
            elapsed duration exceed 90 seconds. Later probes continue every
            three seconds without a fixed deadline.
        """
        from gigi.core.config import IS_ROBOT
        if not (IS_ROBOT and execution_manager.ambient_enabled):
            return

        # Probe the actual X server instead of relying on a fixed boot delay.
        x11_ready = False
        for attempt in range(1, 91):
            try:
                env = os.environ.copy()
                env["DISPLAY"] = ":0"
                sync_xauthority_hostname(os.environ.get("XAUTHORITY") or get_xauthority_path())
                xauthority_path = get_xauthority_path()
                if xauthority_path:
                    env["XAUTHORITY"] = xauthority_path
                res = subprocess.run(
                    ["xset", "q"],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=2,
                )
                if res.returncode == 0:
                    x11_ready = True
                    break
            except Exception:
                pass
            time.sleep(1.0)

        if not x11_ready:
            print("[Daemon] Warning: X11 display :0 not ready after 90s. Continuing background wait...")
            while not x11_ready:
                time.sleep(3.0)
                try:
                    env = os.environ.copy()
                    env["DISPLAY"] = ":0"
                    sync_xauthority_hostname(os.environ.get("XAUTHORITY") or get_xauthority_path())
                    xauthority_path = get_xauthority_path()
                    if xauthority_path:
                        env["XAUTHORITY"] = xauthority_path
                    res = subprocess.run(
                        ["xset", "q"],
                        env=env,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=2,
                    )
                    if res.returncode == 0:
                        x11_ready = True
                        break
                except Exception:
                    pass

        # X server availability precedes full desktop/audio readiness.
        time.sleep(2.0)
        try:
            env = os.environ.copy()
            env["DISPLAY"] = ":0"
            xauthority_path = get_xauthority_path()
            if xauthority_path:
                env["XAUTHORITY"] = xauthority_path
            subprocess.run(
                ["xrandr", "--auto"],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        except Exception:
            pass
        boot = os.environ.get("GUIDER_BOOT_ACTIVITY", "alive").strip().lower()  # Guide Mode starts from the website
        if boot in ("guide", "guide_mode"):
            # Guider-We: start straight into Guide Mode, which greets
            # ("Hi, I am Guider-We, your eye ...") and asks M or F.
            print("[Daemon] X11 display is ready. Starting Guider-We Guide Mode...")
            script_info, err = find_script("guide_mode")
            if script_info:
                ok, res = execution_manager.start_script(script_info, handle_completion_callback)
                if ok:
                    return
                print(f"[Daemon] Guide Mode did not start ({res}); starting alive mode instead.")
            else:
                print(f"[Daemon] Guide Mode not found ({err}); starting alive mode instead.")
        else:
            print("[Daemon] X11 display is ready. Starting initial wake-up and ambient alive mode...")
        execution_manager.start_ambient(greeting=True)

    threading.Thread(target=ambient_bootstrap, daemon=True).start()

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[Daemon] Shutting down...")


if __name__ == "__main__":
    main()
