"""What kind of door is it? (double / open doorway / glass / wooden / white / metal ...)

The vision model only knows "door". This module looks at the pixels inside
the door's box (and the wall around it) with cheap OpenCV maths - no extra
model, no extra power - and describes the door:

* **shape**   - ``double`` when the box is about as wide as it is tall;
* **state**   - ``open`` (an open doorway: much darker inside than the wall
  around it);
* **material / colour** - ``glass`` (busy, see-through, low colour),
  ``wooden`` (brown), ``white``, ``metal`` (grey), ``black`` or a colour name.

The person can then ask for a particular one: "take me to the glass door",
"the brown door", "the double door", and the robot says what it sees:
"I can see a white double door."
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None

# Words a person may use -> (attribute, value)
KIND_WORDS: dict[str, tuple[str, str]] = {
    "glass": ("material", "glass"), "see through": ("material", "glass"), "transparent": ("material", "glass"),
    "wooden": ("material", "wooden"), "wood": ("material", "wooden"), "brown": ("material", "wooden"),
    "white": ("material", "white"),
    "metal": ("material", "metal"), "steel": ("material", "metal"), "grey": ("material", "metal"),
    "gray": ("material", "metal"), "silver": ("material", "metal"),
    "black": ("material", "black"), "red": ("material", "red"), "blue": ("material", "blue"),
    "green": ("material", "green"), "yellow": ("material", "yellow"),
    "double": ("shape", "double"), "two": ("shape", "double"), "big": ("shape", "double"),
    "single": ("shape", "single"),
    "open": ("state", "open"), "opened": ("state", "open"), "doorway": ("state", "open"),
    "closed": ("state", "closed"), "shut": ("state", "closed"),
}

MATERIAL_TEXT = {"glass": "glass", "wooden": "wooden", "white": "white", "metal": "metal",
                 "black": "black", "red": "red", "blue": "blue", "green": "green", "yellow": "yellow"}


def parse_door_kind(text: str) -> dict[str, str]:
    """'the white double door' -> {'material': 'white', 'shape': 'double'}; {} if none."""
    t = " ".join(re.sub(r"[^a-z\s]", " ", (text or "").lower()).split())
    wanted: dict[str, str] = {}
    for word in sorted(KIND_WORDS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(word)}\b", t):
            attr, value = KIND_WORDS[word]
            wanted.setdefault(attr, value)
            t = re.sub(rf"\b{re.escape(word)}\b", " ", t)
    return wanted


def kind_name(wanted: dict[str, str], base: str = "door") -> str:
    """{'material': 'glass', 'shape': 'double'} -> 'glass double door'."""
    if wanted.get("state") == "open":
        return "open doorway" if not wanted.get("material") else f"open {MATERIAL_TEXT[wanted['material']]} door"
    words = [MATERIAL_TEXT.get(wanted.get("material", ""), "")]
    if wanted.get("shape") == "double":
        words.append("double")
    words.append(base)
    return " ".join(w for w in words if w)


def _colour_name(h: float, s: float, v: float) -> str:
    """OpenCV HSV (H 0-180, S/V 0-255) mean colour -> material/colour word."""
    if v < 55:
        return "black"
    if s < 45:
        return "white" if v >= 175 else "metal"
    if 5 <= h <= 25 and v < 215:
        return "wooden"                       # browns: wood
    if h < 5 or h >= 165:
        return "red"
    if h <= 35:
        return "yellow"
    if h <= 85:
        return "green"
    if h <= 135:
        return "blue"
    return "red"


def classify_door(frame: np.ndarray | None, box: tuple[int, int, int, int]) -> dict[str, Any]:
    """Describe the door inside ``box`` (x, y, w, h pixels) of a BGR ``frame``."""
    x, y, w, h = (int(v) for v in box)
    # A single door is about 0.9 x 2.1 m (width/height ~0.45), a double door ~1.8 x 2.1 m (~0.85).
    info: dict[str, Any] = {"shape": "double" if h > 0 and w / float(h) >= 0.70 else "single",
                            "state": "closed", "material": ""}
    if frame is None or cv2 is None or w < 8 or h < 8:
        info["text"] = describe(info)
        return info
    fh, fw = frame.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(fw, x + w), min(fh, y + h)
    if x1 - x0 < 8 or y1 - y0 < 8:
        info["text"] = describe(info)
        return info
    # Inside: the middle of the door (skip the frame/edges of the box).
    mx, my = (x1 - x0) // 6, (y1 - y0) // 8
    inner = frame[y0 + my:y1 - my, x0 + mx:x1 - mx]
    # Around: a band of wall around the box.
    px, py = max(4, w // 4), max(4, h // 8)
    ox0, oy0, ox1, oy1 = max(0, x0 - px), max(0, y0 - py), min(fw, x1 + px), min(fh, y1 + py)
    around = frame[oy0:oy1, ox0:ox1].astype(np.float32)
    mask = np.ones(around.shape[:2], bool)
    mask[y0 - oy0:y1 - oy0, x0 - ox0:x1 - ox0] = False
    if inner.size == 0:
        info["text"] = describe(info)
        return info

    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    s_mean, v_mean = float(hsv[:, 1].mean()), float(hsv[:, 2].mean())
    # Hue: circular mean, only of the coloured pixels.
    coloured = hsv[hsv[:, 1] > 40]
    if len(coloured):
        ang = coloured[:, 0] * (2 * np.pi / 180.0)
        h_mean = float((np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360) / 2.0)
    else:
        h_mean = 0.0
    gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 150)
    edge_density = float((edges > 0).mean())
    v_around = None
    if mask.any():
        around_gray = cv2.cvtColor(around.astype(np.uint8), cv2.COLOR_BGR2GRAY)[mask]
        v_around = float(around_gray.mean())

    info.update({"brightness": round(v_mean, 1), "saturation": round(s_mean, 1),
                 "edges": round(edge_density, 3), "around": round(v_around, 1) if v_around is not None else None})
    # Open doorway: clearly darker than the wall around it.
    if v_around is not None and v_mean < 0.55 * v_around and v_mean < 110:
        info["state"] = "open"
    # Glass: see-through = lots of detail (what is behind it), little own colour.
    if edge_density >= 0.10 and s_mean < 70 and info["state"] != "open":
        info["material"] = "glass"
    elif info["state"] != "open":
        info["material"] = _colour_name(h_mean, s_mean, v_mean)
    info["text"] = describe(info)
    return info


def describe(info: dict[str, Any]) -> str:
    """'a white double door', 'an open doorway', 'a glass door'."""
    if info.get("state") == "open":
        return "an open doorway"
    words = []
    material = info.get("material") or ""
    if material:
        words.append("brown wooden" if material == "wooden" else MATERIAL_TEXT.get(material, material))
    if info.get("shape") == "double":
        words.append("double")
    words.append("door")
    text = " ".join(words)
    return ("an " if text[0] in "aeiou" else "a ") + text


def matches_kind(info: dict[str, Any] | None, wanted: dict[str, str] | None) -> bool:
    """Does a classified door match what the person asked for?"""
    if not wanted:
        return True
    if not info:
        return False
    for attr, value in wanted.items():
        have = info.get(attr, "")
        if attr == "state" and value == "closed":
            if have == "open":
                return False
            continue
        if attr == "shape" and value == "single":
            if have == "double":
                return False
            continue
        if have != value:
            return False
    return True
