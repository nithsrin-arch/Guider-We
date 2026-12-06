"""Guider-We M / Guider-We F: the robot's two personas (face + voice).

* **Guider-We F** - female voice (the robot's normal voice), blue eyes with
  lashes and thin arched brows.
* **Guider-We M** - male voice (the same voice, pitched down), brown eyes
  with thick straight brows.

The robot starts as Guider-We M. The person can switch in the app (Guide tab)
or by saying "switch to Guider-We F"; that choice is saved in
``data/guide/persona.json`` and used by every activity until it is changed.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

ROBOT_NAME = "Guider-We"

PERSONAS: dict[str, dict[str, str]] = {
    "f": {"key": "f", "name": "Guider-We F", "spoken": "Guider-We F", "gender": "female",
          "face": "guider_f", "eye_style": "female"},
    "m": {"key": "m", "name": "Guider-We M", "spoken": "Guider-We M", "gender": "male",
          "face": "guider_m", "eye_style": "male"},
}
DEFAULT_PERSONA = "m"

STARTUP_GREETING = f"I am {ROBOT_NAME}. Your eye. Trust me, I am there."
# Spoken at start-up with a 2-second pause between the parts.
GREETING_PARTS = (f"I am {ROBOT_NAME}.", "Your eye.", "Trust me, I am there.")
GREETING_PAUSE = 2.0


def speak_greeting(say: Any, pause: float = GREETING_PAUSE, sleep: Any = None) -> None:
    """'I am Guider-We.' (2 s) 'Your eye.' (2 s) 'Trust me, I am there.'"""
    import time as _time

    sleep = sleep or _time.sleep
    for i, part in enumerate(GREETING_PARTS):
        if i:
            sleep(pause)
        say(part)
PERSONA_QUESTION = "Do you want Guider-We M, or Guider-We F?"


def persona_path() -> Path:
    base = os.environ.get("GIGI_GUIDE_DIR")
    if base:
        return Path(base) / "persona.json"
    from gigi.core.config import DATA_DIR

    return Path(DATA_DIR) / "guide" / "persona.json"


def load_persona() -> str:
    """Saved persona key ("f" or "m")."""
    env = os.environ.get("GUIDER_PERSONA", "").strip().lower()
    if env in PERSONAS:
        return env
    try:
        data = json.loads(persona_path().read_text(encoding="utf-8"))
        key = str(data.get("persona", "")).lower()
        # Only a choice the person made to switch counts (older files came from
        # the start-up question, which no longer exists): otherwise start as M.
        if key in PERSONAS and data.get("chosen"):
            return key
    except Exception:
        pass
    return DEFAULT_PERSONA


def save_persona(key: str) -> str:
    key = (key or "").lower()
    if key not in PERSONAS:
        raise ValueError(f"Unknown persona '{key}' (use 'm' or 'f')")
    path = persona_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"persona": key, "chosen": True}), encoding="utf-8")
    except OSError:
        pass
    return key


def persona(key: str | None = None) -> dict[str, str]:
    return PERSONAS.get((key or load_persona()).lower(), PERSONAS[DEFAULT_PERSONA])


def saved_gender() -> str:
    return persona()["gender"]


def saved_face() -> str:
    return persona()["face"]


_M_WORDS = {"m", "male", "man", "boy", "guy", "gentleman", "masculine", "mister"}
_F_WORDS = {"f", "ef", "eff", "female", "woman", "girl", "lady", "feminine"}
# How speech recognition often writes a lone "M" / "F"; only trusted in short answers.
_M_WEAK = {"em", "him", "men", "mail", "emm"}
_F_WEAK = {"if", "of", "half", "elf"}


_SWITCH_WORDS = ("switch", "change", "become", "be ", "use", "voice", "turn into")


def parse_switch_request(text: str) -> str | None:
    """'Switch to Guider-We F' / 'change your voice to male' -> "f" / "m"; else None."""
    t = (text or "").lower()
    if not any(w in t for w in _SWITCH_WORDS) and "guider" not in t:
        return None
    if "guider" not in t and not any(w in t for w in ("voice", "male", "female", "man", "woman", "girl", "boy")):
        return None
    return parse_persona(text)


def parse_persona(text: str) -> str | None:
    """'Guider-We M' / 'male' / 'the man' -> "m"; 'F' / 'female' / 'girl' -> "f"; else None."""
    t = (text or "").lower()
    t = t.replace("guider-we", " ").replace("guider we", " ").replace("glider", " ").replace("guider", " ")
    words = re.findall(r"[a-z]+", t)
    if len(words) <= 3:
        words = ["m" if w in _M_WEAK else "f" if w in _F_WEAK else w for w in words]
    has_m = any(w in _M_WORDS for w in words)
    has_f = any(w in _F_WORDS for w in words)
    if has_f and not has_m:
        return "f"
    if has_m and not has_f:
        return "m"
    if has_m and has_f:          # both mentioned: use the last one said
        for w in reversed(words):
            if w in _M_WORDS:
                return "m"
            if w in _F_WORDS:
                return "f"
    return None


def describe(key: str | None = None) -> dict[str, Any]:
    p = persona(key)
    return {"persona": p["key"], "name": p["name"], "gender": p["gender"]}
