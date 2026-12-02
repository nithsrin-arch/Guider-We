#!/usr/bin/env python3
"""Collect a crash/power-off report from the robot over Bluetooth (works on macOS).

Uses the robot's Bluetooth serial port (the same one the website uses) and the
robot's built-in Bluetooth terminal, runs read-only diagnostics, and saves
everything to ``robot_report_<time>.txt``. Nothing on the robot is changed
except that "SSH over Bluetooth" (the terminal) is switched on.

Usage (close the website's Bluetooth connection first – the port is exclusive)::

    python3 -m pip install --user pyserial
    python3 tools/robot_doctor.py                 # auto-detects /dev/cu.gigi-*
    python3 tools/robot_doctor.py --port /dev/cu.gigi-883
    python3 tools/robot_doctor.py --tcp 192.168.1.42:5005   # over Wi-Fi instead
"""

from __future__ import annotations

import argparse
import glob
import json
import socket
import sys
import time
from datetime import datetime

CHECKS: list[tuple[str, str]] = [
    ("Boot history (did the whole board reboot?)",
     "uptime -s; uptime; last -x reboot shutdown 2>/dev/null | head -8"),
    ("Kernel: OOM / crashes / USB / voltage / thermal (this boot)",
     "sudo dmesg -T 2>/dev/null | grep -iE 'oom|killed process|segfault|panic|usb.*(disconnect|reset|over-current)|voltage|brown|thermal|throttl|reset' | tail -40"),
    ("Kernel log of the PREVIOUS boot (last lines before it went off)",
     "sudo journalctl -k -b -1 -n 60 --no-pager 2>&1 | tail -60"),
    ("Robot service log of the PREVIOUS boot",
     "sudo journalctl -b -1 -u gigi-bluetooth.service -n 60 --no-pager 2>&1 | tail -60"),
    ("Robot program log (current)",
     "tail -n 80 /home/orangepi/Code/gigi/Logs/bt_listener.log 2>&1"),
    ("Memory, load, temperatures (milli-degC)",
     "free -h; cat /proc/loadavg; for z in /sys/class/thermal/thermal_zone*; do echo \"$(cat $z/type 2>/dev/null): $(cat $z/temp 2>/dev/null)\"; done"),
    ("Power supply info",
     "for f in /sys/class/power_supply/*/uevent; do echo \"== $f\"; cat \"$f\"; done 2>/dev/null | head -40"),
    ("USB devices (camera)",
     "lsusb 2>&1; ls -l /dev/video* 2>&1"),
    ("Guide Mode installed? settings & last events",
     "cd /home/orangepi/Code/gigi && ls src/gigi/guide 2>&1 | head; grep -n 'type: str = ' src/gigi/guide/config.py 2>&1 | head -3; "
     "cat data/guide/config.json 2>/dev/null | head -60; "
     "python3 -c \"import json;d=json.load(open('data/guide/status.json'));print('state:',d.get('state'));[print(e) for e in d.get('events',[])]\" 2>&1 | tail -15"),
    ("Running robot programs",
     "ps -eo pid,etime,%cpu,%mem,cmd | grep -E 'gigi|python' | grep -v grep | head -15"),
]


class Link:
    def __init__(self, port: str | None, tcp: str | None, signals: bool = True) -> None:
        self.buf = b""
        if tcp:
            host, _, p = tcp.partition(":")
            self.sock = socket.create_connection((host, int(p or 5005)), timeout=10)
            self.sock.settimeout(0.5)
            self.ser = None
        else:
            try:
                import serial  # type: ignore
            except ImportError:
                sys.exit("pyserial is missing. Run:  python3 -m pip install --user pyserial")
            if not port:
                found = sorted(glob.glob("/dev/cu.*gigi*") + glob.glob("/dev/cu.*Gigi*") + glob.glob("/dev/rfcomm*"))
                if not found:
                    sys.exit("No robot serial port found (/dev/cu.gigi-*). Pair the robot in Bluetooth settings, "
                             "or pass --port. Available: " + ", ".join(glob.glob("/dev/cu.*")))
                port = found[0]
            print(f"Opening {port} ... (close the website's Bluetooth connection first)")
            self.port = port
            ser = serial.Serial()
            ser.port, ser.baudrate, ser.timeout = port, 115200, 0.5
            if not signals:
                # Like the website on macOS: leave DTR/RTS low.
                ser.dtr = False
                ser.rts = False
            ser.open()
            self.ser = ser
            self.sock = None

    def close(self) -> None:
        try:
            (self.ser or self.sock).close()
        except Exception:
            pass

    def probe(self, seconds: float = 20.0) -> dict | None:
        """Wait for any reply, sending 'status' every few seconds."""
        end = time.time() + seconds
        while time.time() < end:
            self.send({"command": "status"})
            for msg in self.messages(4):
                return msg
        return None

    def send(self, obj: dict) -> None:
        data = (json.dumps(obj) + "\n").encode()
        (self.ser.write if self.ser else self.sock.sendall)(data)

    def messages(self, seconds: float):
        end = time.time() + seconds
        while time.time() < end:
            try:
                chunk = self.ser.read(4096) if self.ser else self.sock.recv(65536)
            except socket.timeout:
                chunk = b""
            if chunk:
                self.buf += chunk
            while b"\n" in self.buf:
                line, self.buf = self.buf.split(b"\n", 1)
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except ValueError:
                    continue

    def run(self, cmd: str, timeout: float = 60) -> str:
        cmd = cmd.strip()
        for _ in range(10):
            self.send({"command": "bt_shell", "cmd": cmd})
            for msg in self.messages(timeout):
                if msg.get("status") == "bt_shell_result" and str(msg.get("command", "")).strip() == cmd:
                    err = msg.get("error") or ""
                    if "Another command is still running" in err:
                        break
                    return (msg.get("output") or "") + (f"\n[error] {err}" if err else "")
            else:
                return "[timed out waiting for the robot]"
            time.sleep(2)
        return "[robot terminal stayed busy]"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="Serial port, e.g. /dev/cu.gigi-883 (auto-detected)")
    ap.add_argument("--tcp", help="host:port to use Wi-Fi instead of Bluetooth (robot port 5005)")
    args = ap.parse_args()

    link = Link(args.port, args.tcp)
    time.sleep(2.5)  # macOS opens the Bluetooth link lazily; give it time
    print("Waiting for the robot to answer (up to ~20 s) ...")
    hello = link.probe(20)
    if hello is None and not args.tcp:
        print("No answer. Retrying with macOS-style serial settings (DTR/RTS low) ...")
        port = link.port
        link.close()
        time.sleep(2)
        link = Link(port, None, signals=False)
        time.sleep(2.5)
        hello = link.probe(20)
    if hello is None:
        print(
            "\nThe Bluetooth port opened, but the robot's program did not answer at all.\n"
            "That means the program on the robot is not running (or is stuck), so it cannot\n"
            "be diagnosed over Bluetooth right now. Try:\n"
            "  1. Power the robot off/on and wait 2 minutes after boot, then run this again.\n"
            "  2. If it still does not answer: connect a keyboard + monitor to the robot, open a\n"
            "     terminal and run:  tail -n 60 ~/Code/gigi/Logs/bt_listener.log\n"
            "     and  sudo systemctl status gigi-bluetooth.service  -- paste the output to Claude."
        )
        return 2
    print("Robot says:", hello.get("message") or hello.get("status"))

    print("Switching on the robot's Bluetooth terminal ...")
    link.send({"command": "bt_ssh", "enabled": True})
    enabled = False
    for msg in link.messages(12):
        if msg.get("status") == "bt_ssh_result":
            enabled = bool(msg.get("enabled"))
            if not enabled:
                print("  ->", msg.get("message"))
            break
    if not enabled:
        print("Could not enable the robot terminal; trying anyway ...")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = f"robot_report_{stamp}.txt"
    with open(out_path, "w", encoding="utf-8") as fh:
        for title, cmd in CHECKS:
            print(f"- {title}")
            result = link.run(cmd)
            fh.write(f"\n===== {title} =====\n$ {cmd}\n{result}\n")
            fh.flush()
    print(f"\nReport saved to: {out_path}")
    print("Paste its contents to Claude (or attach the file).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
