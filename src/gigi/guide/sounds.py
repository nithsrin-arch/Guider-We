"""Short sound effects for guide mode (the "we reached it" success chime).

The chime is generated once with numpy (no sound files to ship) and saved as
``data/guide/success.wav``. It plays on the robot speaker through the same
pygame mixer as speech (so the guide-mode loudness cap applies) and on the
AirPods too when they are connected. Any problem is logged and ignored.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import time
import wave

import numpy as np

logger = logging.getLogger("gigi.guide.sounds")

RATE = 22050
# Rising C-major arpeggio, then a held chord: "ta-da!"
SUCCESS_NOTES: list[tuple[list[float], float]] = [
    ([523.25], 0.12),                       # C5
    ([659.25], 0.12),                       # E5
    ([783.99], 0.12),                       # G5
    ([1046.50, 783.99, 659.25], 0.55),      # C6 + G5 + E5
]


def success_samples(rate: int = RATE, volume: float = 0.5) -> np.ndarray:
    """The success chime as int16 mono samples."""
    parts = []
    for freqs, secs in SUCCESS_NOTES:
        t = np.arange(int(rate * secs)) / rate
        tone = sum(np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t) for f in freqs)
        tone = tone / (1.3 * len(freqs))
        env = np.minimum(1.0, t / 0.01) * np.exp(-3.0 * t / max(secs, 0.1))   # quick attack, soft decay
        parts.append(tone * env)
    y = np.concatenate(parts)
    return (np.clip(y * volume, -1.0, 1.0) * 32767).astype(np.int16)


def sound_dir() -> str:
    base = os.environ.get("GIGI_GUIDE_DIR")
    if not base:
        try:
            from gigi.core.config import DATA_DIR

            base = os.path.join(str(DATA_DIR), "guide")
        except Exception:
            base = "data/guide"
    return base


def success_wav(path: str | None = None) -> str:
    """Write the chime to a WAV file once and return its path."""
    path = path or os.path.join(sound_dir(), "success.wav")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(success_samples().tobytes())
    return path


def duration(path: str) -> float:
    with wave.open(path, "rb") as w:
        return w.getnframes() / float(w.getframerate())


def play_success(wait: bool = True) -> bool:
    """Play the success chime on the robot speaker (and the AirPods). Returns True if it played."""
    try:
        path = success_wav()
        secs = duration(path)
    except Exception as exc:
        logger.warning("Success sound not available: %s", exc)
        return False
    played = False
    try:
        from pygame import mixer

        if mixer.get_init():
            snd = mixer.Sound(path)
            try:
                from gigi.expression.speech import _route_to_headset

                _route_to_headset(snd, path)     # AirPods copy + guide-mode speaker loudness
            except Exception:
                pass
            snd.play()
            played = True
    except Exception as exc:
        logger.debug("pygame chime failed: %s", exc)
    if not played and shutil.which("aplay"):
        try:
            subprocess.Popen(["aplay", "-q", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            played = True
        except Exception as exc:
            logger.warning("aplay chime failed: %s", exc)
    if played and wait:
        time.sleep(secs + 0.1)
    return played
