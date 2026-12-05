"""Binocular eyes for the robot's face screen.

Draws a pair of eyes (white eyeball, iris, pupil, highlight, eyelids) over
the eye area of the existing face, so the rest of the face (mouth, talking
animation, overlays) keeps working underneath. The pupils glide smoothly to a
gaze point; the eyes blink on their own every few seconds and drift gently
when nothing is being looked at.

Use::

    eyes = BinocularEyes()
    eyes.attach(robot.face)      # draws on every face redraw from now on
    eyes.look(0.4, -0.1)         # x, y in -1..1 (screen right / down positive)

``Face.display_face`` calls :meth:`draw_cv` / :meth:`draw_pygame` when
``face.binocular_eyes`` is set and enabled. While the eyes move, a light
ticker asks the face for a redraw (OpenCV: by bumping the update counter that
the main thread watches; pygame: by redrawing when the face is idle).
"""

from __future__ import annotations

import random
import threading
import time
from typing import Any

import numpy as np

# Eye area of the face sprites: the top 41 % of the image (see face_definitions).
EYE_BAND = 0.41

# Guider-We F / M eye styles. Colours are BGR (OpenCV).
EYE_STYLES: dict[str, dict] = {
    "plain": {"iris": (150, 95, 40), "lashes": False, "brow": None},
    "female": {"iris": (160, 100, 35), "lashes": True, "brow": "arch"},    # blue eyes, lashes, thin arched brows
    "male": {"iris": (35, 75, 125), "lashes": False, "brow": "thick"},     # brown eyes, thick straight brows
}


class BinocularEyes:
    def __init__(self, enabled: bool = True, smoothing: float = 0.35, fps: float = 20.0,
                 band: float = EYE_BAND, style: str = "plain") -> None:
        self.enabled = enabled
        self.style = style if style in EYE_STYLES else "plain"
        self.band = band              # fraction of the screen height used by the eyes
        self.smoothing = smoothing
        self.fps = fps
        self.target = (0.0, 0.0)
        self.current = (0.0, 0.0)
        self.openness = 1.0           # 1 open .. 0 closed
        self._blink_until = 0.0
        self._next_blink = time.time() + random.uniform(2.5, 5.0)
        self._last_look = 0.0
        self._wander_target = (0.0, 0.0)
        self._next_wander = 0.0
        self._lock = threading.Lock()
        self._face: Any = None
        self._ticker: threading.Thread | None = None
        self._stop = threading.Event()

    # -- control -------------------------------------------------------------
    def look(self, x: float, y: float = 0.0) -> None:
        """Look toward (x, y): -1..1, x>0 = screen right, y>0 = down."""
        with self._lock:
            self.target = (float(np.clip(x, -1, 1)), float(np.clip(y, -1, 1)))
            self._last_look = time.time()

    def look_center(self) -> None:
        self.look(0.0, 0.0)

    def set_style(self, style: str) -> None:
        """Switch the eye style ("female", "male", "plain") and redraw."""
        if style in EYE_STYLES and style != self.style:
            self.style = style
            if self._face is not None:
                self._request_redraw(self._face)

    def blink(self, duration: float = 0.18) -> None:
        self._blink_until = time.time() + duration

    # Face sprite animation names -> eye movement, so existing activities that
    # play "look_left", "blink", ... keep their expressions with these eyes.
    SEQUENCE_GAZE = {"look_left": (-0.8, 0.0), "look_right": (0.8, 0.0),
                     "look_up": (0.0, -0.7), "look_down": (0.0, 0.7)}
    # ("idle" is ignored: talking animations play it constantly and it would
    # undo the gaze set by guide mode.)

    def play_sequence(self, name: str) -> None:
        if name == "blink":
            self.blink()
        elif name in self.SEQUENCE_GAZE:
            self.look(*self.SEQUENCE_GAZE[name])

    # -- animation -------------------------------------------------------------
    def step(self, now: float | None = None) -> bool:
        """Advance gaze and blink; returns True if the picture changed."""
        now = time.time() if now is None else now
        with self._lock:
            target = self.target
            if now - self._last_look > 2.5:          # nothing to look at: gentle drift
                if now >= self._next_wander:
                    self._wander_target = (random.uniform(-0.35, 0.35), random.uniform(-0.2, 0.2))
                    self._next_wander = now + random.uniform(1.5, 3.5)
                target = self._wander_target
            cx, cy = self.current
            nx = cx + (target[0] - cx) * self.smoothing
            ny = cy + (target[1] - cy) * self.smoothing
            moved = abs(nx - cx) + abs(ny - cy) > 0.004
            self.current = (nx, ny)
        if now >= self._next_blink:
            self.blink()
            self._next_blink = now + random.uniform(3.0, 6.0)
        # Eyelids: close fast, open a bit slower.
        closing = now < self._blink_until
        new_open = max(0.0, self.openness - 0.5) if closing else min(1.0, self.openness + 0.3)
        lid_changed = abs(new_open - self.openness) > 1e-3
        self.openness = new_open
        return moved or lid_changed

    # -- geometry ------------------------------------------------------------------
    def geometry(self, w: int, h: int) -> dict[str, Any]:
        band = h * self.band
        r = int(max(6, min(w * 0.16, band * 0.40)))
        cy = int(band * 0.52)
        centers = [(int(w * 0.30), cy), (int(w * 0.70), cy)]
        travel = r * 0.42
        px = self.current[0] * travel
        py = self.current[1] * travel * 0.8
        return {"band": int(band), "r": r, "centers": centers, "pupil_offset": (px, py),
                "iris_r": int(r * 0.52), "pupil_r": int(r * 0.26), "openness": self.openness}

    @staticmethod
    def _panel_color(img: np.ndarray, w: int, h: int) -> tuple[int, int, int]:
        """Face background colour, sampled from the top-left corner of the eye band."""
        patch = img[int(h * 0.01):max(int(h * 0.01) + 2, int(h * 0.05)), int(w * 0.01):max(int(w * 0.01) + 2, int(w * 0.08))]
        if patch.size == 0:
            return (40, 40, 40)
        med = np.median(patch.reshape(-1, patch.shape[-1])[:, :3], axis=0)
        return (int(med[0]), int(med[1]), int(med[2]))

    # -- drawing: OpenCV (BGR numpy image, drawn in place) ---------------------
    def draw_cv(self, img: np.ndarray) -> None:
        import cv2

        h, w = img.shape[:2]
        g = self.geometry(w, h)
        panel = self._panel_color(img, w, h)
        cv2.rectangle(img, (0, 0), (w, g["band"]), panel, thickness=-1)   # hide the sprite's own eyes
        r, ir, pr = g["r"], g["iris_r"], g["pupil_r"]
        ox, oy = g["pupil_offset"]
        openness = float(g["openness"])
        ring = max(3, r // 14)
        ink = (40, 40, 40)
        lid_color = tuple(int(c * 0.82) for c in panel)          # skin-tone lid, a little darker than the face
        style = EYE_STYLES.get(self.style, EYE_STYLES["plain"])
        iris = style["iris"]
        for side, (cx, cy) in enumerate(g["centers"]):
            cv2.circle(img, (cx, cy), r, (250, 250, 250), -1, cv2.LINE_AA)                  # eyeball
            ix, iy = int(cx + ox), int(cy + oy)
            cv2.circle(img, (ix, iy), ir, iris, -1, cv2.LINE_AA)                             # iris (BGR)
            cv2.circle(img, (ix, iy), pr, (15, 15, 15), -1, cv2.LINE_AA)                    # pupil
            cv2.circle(img, (ix - pr // 2, iy - pr // 2), max(2, pr // 3), (255, 255, 255), -1, cv2.LINE_AA)
            if openness < 0.99:
                # Upper eyelid: fills the eye from the top down to y_lid, only inside the eye.
                y_lid = int(cy - r + 2 * r * (1.0 - openness))
                y0, y1 = max(0, cy - r), min(h, cy + r + 1)
                x0, x1 = max(0, cx - r), min(w, cx + r + 1)
                yy, xx = np.ogrid[y0:y1, x0:x1]
                inside = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
                img[y0:y1, x0:x1][inside & (yy <= y_lid)] = lid_color
                if openness <= 0.02:
                    # Closed: a soft downward-curved lash line across the middle.
                    cv2.ellipse(img, (cx, cy), (int(r * 0.78), int(r * 0.30)), 0, 15, 165, ink, ring, cv2.LINE_AA)
                else:
                    half = int(max(0.0, r * r - (y_lid - cy) ** 2) ** 0.5)
                    if half > 2:                                                            # lid edge (lashes)
                        cv2.ellipse(img, (cx, y_lid), (half, max(2, int(r * 0.10))), 0, 0, 180, ink, ring, cv2.LINE_AA)
            cv2.circle(img, (cx, cy), r + ring // 2, ink, ring, cv2.LINE_AA)                  # outline on top
            self._draw_brow_and_lashes(img, style, side, cx, cy, r, ring, openness)

    @staticmethod
    def _draw_brow_and_lashes(img: np.ndarray, style: dict, side: int, cx: int, cy: int, r: int,
                              ring: int, openness: float) -> None:
        import math

        import cv2

        brow_ink = (30, 40, 60)
        outer = -1 if side == 0 else 1            # screen-left eye: outer corner is on the left
        if style.get("lashes") and openness > 0.02:
            # Three curled lashes at the outer top of each eye.
            for k, deg in enumerate((188, 206, 224)):
                a = math.radians(deg if outer < 0 else 540 - deg)   # mirror for the right eye
                x0, y0 = cx + (r + ring) * math.cos(a), cy + (r + ring) * math.sin(a)
                length = r * (0.24 - 0.03 * k)
                x1, y1 = x0 + length * math.cos(a - outer * 0.35), y0 + length * math.sin(a - outer * 0.35)
                cv2.line(img, (int(x0), int(y0)), (int(x1), int(y1)), (25, 25, 25), max(3, ring), cv2.LINE_AA)
        brow = style.get("brow")
        if brow == "arch":
            cv2.ellipse(img, (cx + outer * int(r * 0.08), int(cy - r * 1.02)), (int(r * 0.78), int(r * 0.30)), 0, 200, 340,
                        brow_ink, max(3, ring), cv2.LINE_AA)
        elif brow == "thick":
            t = max(6, r // 6)
            y = int(cy - r * 1.12)
            tilt = -int(r * 0.03)                 # almost flat, inner end a touch higher: a calm, kind look
            inner_x, outer_x = cx - outer * int(r * 0.80), cx + outer * int(r * 0.85)
            cv2.line(img, (outer_x, max(t // 2, y - tilt)), (inner_x, max(t // 2, y + tilt)), brow_ink, t, cv2.LINE_AA)

    # -- drawing: pygame surface -------------------------------------------------------
    def draw_pygame(self, surface: Any) -> None:
        import pygame

        w, h = surface.get_size()
        g = self.geometry(w, h)
        try:
            arr = pygame.surfarray.pixels3d(surface)
            patch = arr[int(w * 0.01):max(int(w * 0.01) + 2, int(w * 0.08)), int(h * 0.01):max(int(h * 0.01) + 2, int(h * 0.05))]
            med = np.median(patch.reshape(-1, 3), axis=0)
            del arr
            panel = (int(med[0]), int(med[1]), int(med[2]))
        except Exception:
            panel = (40, 40, 40)
        pygame.draw.rect(surface, panel, (0, 0, w, g["band"]))
        r, ir, pr = g["r"], g["iris_r"], g["pupil_r"]
        ox, oy = g["pupil_offset"]
        lid = int(2 * r * (1.0 - g["openness"]))
        for (cx, cy) in g["centers"]:
            pygame.draw.circle(surface, (40, 40, 40), (cx, cy), r + max(2, r // 14))
            pygame.draw.circle(surface, (250, 250, 250), (cx, cy), r)
            ix, iy = int(cx + ox), int(cy + oy)
            b, gc, rc = EYE_STYLES.get(self.style, EYE_STYLES["plain"])["iris"]
            pygame.draw.circle(surface, (rc, gc, b), (ix, iy), ir)     # iris (RGB)
            pygame.draw.circle(surface, (15, 15, 15), (ix, iy), pr)
            pygame.draw.circle(surface, (255, 255, 255), (ix - pr // 2, iy - pr // 2), max(2, pr // 3))
            if lid > 0:
                pygame.draw.rect(surface, panel, (cx - r - 4, cy - r - 4, 2 * r + 8, lid))

    # -- attaching to the face ----------------------------------------------------------
    def attach(self, face: Any) -> "BinocularEyes":
        """Draw on ``face`` from now on and keep the eyes animated."""
        self._face = face
        try:
            # Use the face's own eye area (taller on the eyes-only "guider" face).
            self.band = float(face.character["part_slices"]["Eyes"][1])
        except Exception:
            pass
        try:
            style = face.character.get("eye_style")
            if style in EYE_STYLES:
                self.style = style
        except Exception:
            pass
        try:
            face.binocular_eyes = self
        except Exception:
            return self
        self._stop.clear()
        self._ticker = threading.Thread(target=self._tick_loop, name="binocular-eyes", daemon=True)
        self._ticker.start()
        return self

    def detach(self) -> None:
        self._stop.set()
        face = self._face
        if face is not None and getattr(face, "binocular_eyes", None) is self:
            try:
                face.binocular_eyes = None
                face.face_update_counter = getattr(face, "face_update_counter", 0) + 1
            except Exception:
                pass
        self._face = None

    def _tick_loop(self) -> None:
        period = 1.0 / max(1.0, self.fps)
        while not self._stop.is_set():
            face = self._face
            if face is not None and self.enabled and self.step():
                self._request_redraw(face)
            self._stop.wait(period)

    @staticmethod
    def _request_redraw(face: Any) -> None:
        try:
            if getattr(face, "IMAGE_OPTION", "cv") == "cv":
                # The main thread (robot display pump) repaints when this counter grows.
                face.face_update_counter = getattr(face, "face_update_counter", 0) + 1
            elif not getattr(face, "rendering_sequence", False) and getattr(face, "last_face_image", None) is not None:
                if face.lock.acquire(blocking=False):
                    try:
                        face.display_face(face.last_face_image)
                    finally:
                        face.lock.release()
        except Exception:
            pass


# The camera-to-eye direction rule lives in gigi.guide.navigator.gaze_from_offset
# (pure logic, importable without the face/speech stack).


def _demo(path: str = "binocular_eyes_demo.png") -> str:  # pragma: no cover - manual preview
    import cv2

    img = np.full((600, 1024, 3), (90, 60, 30), dtype=np.uint8)
    eyes = BinocularEyes()
    eyes.current = (0.6, -0.2)
    eyes.draw_cv(img)
    cv2.imwrite(path, img)
    return path


if __name__ == "__main__":  # pragma: no cover
    print(_demo())
