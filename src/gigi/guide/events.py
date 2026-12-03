"""Status reporting and remote control for a running guide session.

The guide runs as a daemon-launched subprocess, so it talks to the app through
two simple channels that do **not** touch the Bluetooth/TCP transport code:

* **Events out** - each event is printed on stdout as one line
  ``@@GIGI_GUIDE {json}``. The daemon already drains activity stdout; it now
  forwards these lines to the connected app as ``{"status": "guide_event",
  ...}`` messages over whatever link is active (Bluetooth SPP, TCP or
  WebSocket). A full snapshot is also written to ``data/guide/status.json``
  for the ``guide_status`` command.
* **Commands in** - the daemon appends JSON lines to
  ``data/guide/control.jsonl`` (``guide_control`` command); the session
  polls and executes them (set target, pause, test the pat, say text, ...).
"""

from __future__ import annotations

import json
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from gigi.guide.config import atomic_write_json, control_path, status_path

EVENT_PREFIX = "@@GIGI_GUIDE "


class EventReporter:
    def __init__(self, stream: Any = None, status_file: Path | None = None,
                 status_interval: float = 0.5) -> None:
        self.stream = stream if stream is not None else sys.stdout
        self.status_file = status_file or status_path()
        self.status_interval = status_interval
        self.recent: deque[dict[str, Any]] = deque(maxlen=40)
        self._last_status_write = 0.0
        self._lock = threading.Lock()

    def emit(self, event: str, **data: Any) -> dict[str, Any]:
        payload = {"event": event, "t": round(time.time(), 2), **data}
        with self._lock:
            if event not in ("status", "frame"):   # frames are large; never kept in status.json
                self.recent.append(payload)
            try:
                self.stream.write(EVENT_PREFIX + json.dumps(payload, default=str) + "\n")
                self.stream.flush()
            except Exception:
                pass
        return payload

    def write_status(self, snapshot: dict[str, Any], force: bool = False, push: bool = False) -> bool:
        now = time.time()
        if not force and now - self._last_status_write < self.status_interval:
            return False
        self._last_status_write = now
        snapshot = dict(snapshot, updated=round(now, 2), events=list(self.recent)[-12:])
        try:
            atomic_write_json(self.status_file, snapshot)
        except OSError:
            pass
        if push:
            self.emit("status", **{k: v for k, v in snapshot.items() if k != "events"})
        return True


def parse_event_line(line: str) -> dict[str, Any] | None:
    """Used by the daemon: return the event dict if ``line`` is a guide event."""
    line = line.strip()
    if not line.startswith(EVENT_PREFIX):
        return None
    try:
        data = json.loads(line[len(EVENT_PREFIX):])
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def append_control(command: dict[str, Any], path: Path | None = None) -> Path:
    """Used by the daemon: queue a command for the running session."""
    path = path or control_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(command, queued=time.time())) + "\n")
    return path


def read_status(path: Path | None = None) -> dict[str, Any] | None:
    try:
        with open(path or status_path(), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


class ControlQueue:
    """Tail ``control.jsonl`` from the position at which the session started."""

    def __init__(self, path: Path | None = None, reset: bool = True) -> None:
        self.path = path or control_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if reset:
            self.path.write_text("", encoding="utf-8")
        self._pos = self.path.stat().st_size if self.path.exists() else 0

    def poll(self) -> list[dict[str, Any]]:
        try:
            size = self.path.stat().st_size
        except OSError:
            return []
        if size < self._pos:  # truncated by someone else
            self._pos = 0
        if size == self._pos:
            return []
        with open(self.path, "r", encoding="utf-8") as fh:
            fh.seek(self._pos)
            chunk = fh.read()
            self._pos = fh.tell()
        out: list[dict[str, Any]] = []
        for line in chunk.splitlines():
            try:
                item = json.loads(line)
                if isinstance(item, dict):
                    out.append(item)
            except ValueError:
                continue
        return out
