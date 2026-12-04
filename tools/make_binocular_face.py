#!/usr/bin/env python3
"""Generate the "guider" face: binocular eyes only (no nose, no lips).

Writes the 15 sprite frames the face engine expects to
``Assets/face/guider face.001.png`` … ``guider face.015.png`` (same size and
yellow background as the original "fuzzy" face). Frame meanings follow the
existing characters:

    1        idle (eyes open, looking ahead)
    1-7      blink (open -> closed -> open)
    10, 11   look right (a little, far)
    12, 13   look left  (a little, far)
    14       look up
    15       look down

The robot slices these into ``Assets/face/guider/{Eyes,Nose,Mouth}/`` when the
face starts. The eyes are drawn with the same code as the live binocular eyes
(``gigi.expression.binocular_eyes``), so the still face and the moving eyes
match.

    python tools/make_binocular_face.py             # (re)generate frames + preview
    python tools/make_binocular_face.py --preview-only
"""

from __future__ import annotations

import argparse
import runpy
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FACE_DIR = ROOT / "Assets" / "face"
EYES_MODULE = ROOT / "src" / "gigi" / "expression" / "binocular_eyes.py"

WIDTH, HEIGHT = 1280, 720
BACKGROUND_BGR = (0, 242, 255)          # the original face's yellow
EYE_BAND = 0.85                         # eyes use the top 85 % (must match face_definitions "guider")

# frame -> (gaze x, gaze y, openness)
FRAMES: dict[int, tuple[float, float, float]] = {
    1: (0.0, 0.0, 1.0),
    2: (0.0, 0.0, 0.75),
    3: (0.0, 0.0, 0.40),
    4: (0.0, 0.0, 0.0),
    5: (0.0, 0.0, 0.40),
    6: (0.0, 0.0, 0.75),
    7: (0.0, 0.0, 1.0),
    8: (0.0, 0.0, 1.0),      # "smile" frames (mouth band only; no mouth on this face)
    9: (0.0, 0.0, 1.0),
    10: (0.45, 0.0, 1.0),
    11: (0.90, 0.0, 1.0),
    12: (-0.45, 0.0, 1.0),
    13: (-0.90, 0.0, 1.0),
    14: (0.0, -0.85, 1.0),
    15: (0.0, 0.85, 1.0),
}


def render_frame(gaze_x: float, gaze_y: float, openness: float) -> np.ndarray:
    eyes_cls = runpy.run_path(str(EYES_MODULE))["BinocularEyes"]
    eyes = eyes_cls(band=EYE_BAND)
    eyes.current = (gaze_x, gaze_y)
    eyes.openness = openness
    img = np.full((HEIGHT, WIDTH, 3), BACKGROUND_BGR, dtype=np.uint8)
    eyes.draw_cv(img)
    return img


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preview-only", action="store_true", help="Only write the preview sheet")
    ap.add_argument("--preview", default=str(FACE_DIR / "guider_preview.png"))
    args = ap.parse_args()

    frames = {i: render_frame(*FRAMES[i]) for i in FRAMES}
    if not args.preview_only:
        for i, img in frames.items():
            rgba = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
            path = FACE_DIR / f"guider face.{i:03}.png"
            cv2.imwrite(str(path), rgba)
        print(f"Wrote {len(frames)} frames to {FACE_DIR}/guider face.0XX.png")

    labels = {1: "idle", 3: "blink", 4: "closed", 11: "look right", 13: "look left", 14: "look up", 15: "look down"}
    tiles = []
    for i, label in labels.items():
        t = cv2.resize(frames[i], (WIDTH // 3, HEIGHT // 3))
        cv2.putText(t, f"{i}: {label}", (10, HEIGHT // 3 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 2, cv2.LINE_AA)
        tiles.append(t)
    while len(tiles) % 4:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[r:r + 4]) for r in range(0, len(tiles), 4)]
    cv2.imwrite(args.preview, np.vstack(rows))
    print(f"Preview: {args.preview}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
