"""Render Gigi's expressive face and activity feedback on a local display.

This component is the presentation layer of the robot's expression subsystem.
A character definition supplies sprite sequences and normalized vertical slices
for face parts (typically Eyes, Nose, and Mouth). :class:`Face` prepares those
sprites, composites selected frames in ``global_parts`` order, and presents the
result using the backend selected by ``IMAGE_OPTION``.

Display backends:
    * OpenCV (the default) uses NumPy BGR images and an OpenCV HighGUI window.
      Optional ``screeninfo`` monitor discovery falls back to an 800 x 480
      display. Worker threads publish images for a main-thread redraw rather
      than calling OpenCV window functions directly.
    * Pygame uses surfaces and its display/font APIs. The support prompt is
      suppressed before importing Pygame.

On Orange Pi robot deployments, X11 window management is delegated to
``wmctrl`` (focus and fullscreen), ``xprop`` (MOTIF decoration hints), and
``unclutter`` (cursor suppression). These executables and a working graphical
session must be available when running the robot fullscreen path. Direct
OpenCV fullscreen switching is deliberately avoided there because it can cause
HDMI blanking on that platform.

Pillow loads and slices source artwork. Activity assets supply still images,
guidance images, and optional video. Robot video playback additionally requires
``python-mpv`` and the native libmpv library. Camera overlays use frames supplied
by an attached vision component; this module does not capture camera input.

Animation sequences are paced by a per-frame delay, optionally synchronized
with a wall-clock start time. Sequence combination repeats frames onto the
smallest supplied time interval; it does not interpolate sprites. Reading
fluency, listening feedback, and text are drawn onto a resized copy of the base
face so overlays do not accumulate in the cached image.

The application owns the display/event loop. For OpenCV, it must observe
``face_update_counter`` and redisplay ``last_face_image`` on the main thread
when worker threads publish changes. ``lock`` protects selected HighGUI calls,
not all expression or reading state.

Example:
    face = Face(character="fuzzy", full_screen=False)
    face.run_sequence("blink")
    face.display_text("Hello, I am Gigi!")
    face.display_text()  # Allow subsequent face animations again.
    face.stop_face()

Importing this module selects and imports the configured backend, but does not
create a display window. Constructing ``Face`` creates the window, prepares
sprite assets, and immediately renders the idle expression.
"""

from __future__ import annotations

import os
from PIL import Image
import math
from gigi.expression.face_definitions import *
from gigi.core.config import IS_ROBOT, ASSETS_DIR
import typing as t

# --- Backend selection and platform dependencies ---

base_assets_path = str(ASSETS_DIR) + "/"
if IS_ROBOT:
    try:
        from mpv import MPV
    except ImportError:
        MPV = None

IMAGE_OPTION = "cv"
if IMAGE_OPTION == "pygame":
    os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
    import pygame
elif IMAGE_OPTION == "cv":
    try:
        from screeninfo import get_monitors
    except ImportError:
        get_monitors = None
    import cv2
    import numpy as np
    import subprocess

import time
import threading


class Face:
    """Manage sprite animation, display state, and activity feedback.

    Character metadata is obtained from ``face_definitions``. Prepared sprites
    are stored in that character dictionary as backend-native images. Face
    composition concatenates the ordered vertical slices without blending.

    ``show_face`` gates animations, whereas ``face_running`` gates display
    updates and is cleared during shutdown. ``last_face_image`` stores the
    unscaled base image; ``face_update_counter`` signals that presentation state
    has changed. Reading and feedback state can be published by other framework
    components, but display-thread ownership remains the caller's responsibility.

    Args:
        character: Key in the configured ``characters`` mapping.
        full_screen: Whether to use the monitor-sized fullscreen display.
            Otherwise, a half-monitor-sized window is created.
        activity: Optional activity name whose assets live below ``ASSETS_DIR``.

    Attributes:
        IMAGE_OPTION: Backend used to prepare sprite images.
        screen_size: Display width and height in pixels.
        character: Character definition, including prepared part images.
        lock: Lock used around selected OpenCV window operations.
        last_face_image: Most recently submitted base image, without overlays.
        preloaded_image: Decoded activity image awaiting or used for display.
        rendering_sequence: Whether an animation is currently being generated.
        ui_logger: Optional callable receiving changed reading UI state.

    Raises:
        KeyError: If the character or required idle sprite is not configured.
        OSError: If required assets cannot be read or generated.
        Exception: If the selected graphics backend cannot create its display.

    Example:
        face = Face(full_screen=False)
        face.run_sequence("blink")
        face.stop_face()
    """

    # --- Initialization and asset preparation ---

    def __init__(
        self,
        character: str = "fuzzy",
        full_screen: bool = True,
        activity: str | None = None,
    ) -> None:
        """Initialize assets, graphics resources, and the idle display.

        Args:
            character: Configured character name.
            full_screen: Select fullscreen or a half-sized window.
            activity: Optional initial activity asset directory.

        Returns:
            None.

        Raises:
            KeyError: If required character definitions are missing.
            OSError: If required filesystem operations fail.
            Exception: If backend initialization fails.
        """
        print("Initiliazing face ...")
        self.IMAGE_OPTION = IMAGE_OPTION
        # Guider-We: the default face is the eyes-only "guider" face (no nose or
        # lips). GIGI_FACE=fuzzy (or another character) restores another face.
        face_override = os.environ.get("GIGI_FACE", "").strip()
        if not face_override:
            # Guider-We M / F (saved choice) -> "guider_m" / "guider_f".
            try:
                from gigi.guide.persona import saved_face

                face_override = saved_face()
            except Exception:
                face_override = "guider"
        if character == "fuzzy" and face_override in characters:
            character = face_override
        self.character = characters[character]
        self.show_face = True
        self.face_running = True
        self.lock = threading.Lock()
        self.rendering_sequence = False
        self.face_update_counter = 0
        self.last_rendered_counter = 0
        self.preloaded_image = None
        self.guidance = None
        self.guidance_images = {}
        self.set_activity(activity_name=activity)

        # Graphics initialization must occur in the application's display thread.
        if IMAGE_OPTION == "pygame":
            pygame.init()
            self.infoObject = pygame.display.Info()
            if full_screen:
                self.screen_size = (
                    self.infoObject.current_w,
                    self.infoObject.current_h,
                )
                flags = pygame.NOFRAME | pygame.DOUBLEBUF | pygame.HWSURFACE
                self.screen = pygame.display.set_mode(self.screen_size, flags)
            else:
                self.screen_size = (
                    self.infoObject.current_w // 2,
                    self.infoObject.current_h // 2,
                )
                self.screen = pygame.display.set_mode(self.screen_size)
        elif IMAGE_OPTION == "cv":
            if get_monitors:
                try:
                    screen = get_monitors()[0]
                    screen_width, screen_height = screen.width, screen.height
                except Exception:
                    screen_width, screen_height = 800, 480
            else:
                screen_width, screen_height = 800, 480

            self.win_name = "face_window"
            if full_screen:
                cv2.namedWindow(
                    self.win_name, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL
                )
                self.screen_size = (screen_width, screen_height)

                if IS_ROBOT:
                    # Map the X11 window before asking the window manager to
                    # focus it or change decorations/fullscreen state.
                    frame = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.imshow(self.win_name, frame)
                    cv2.waitKey(1)
                    time.sleep(0.12)

                    # Direct HighGUI fullscreen switching can blank HDMI on
                    # Orange Pi. Preserve the window-manager-based workaround.
                    # cv2.setWindowProperty(
                    #     self.win_name,
                    #     cv2.WND_PROP_FULLSCREEN,
                    #     cv2.WINDOW_FULLSCREEN,
                    # )
                    win = self.win_name

                    subprocess.Popen(["wmctrl", "-a", self.win_name])
                    subprocess.Popen(
                        ["wmctrl", "-r", self.win_name, "-b", "add,fullscreen"]
                    )
                    # MOTIF hints disable window decorations. These commands
                    # intentionally run asynchronously in the X11 session.
                    subprocess.Popen([
                        "xprop", "-name", self.win_name,
                        "-f", "_MOTIF_WM_HINTS", "32c",
                        "-set", "_MOTIF_WM_HINTS", "0x2, 0x0, 0x0, 0x0, 0x0",
                    ])
                    subprocess.Popen(["unclutter", "-grab", "-idle", "0"])
                else:
                    cv2.setWindowProperty(
                        self.win_name,
                        cv2.WND_PROP_FULLSCREEN,
                        cv2.WINDOW_FULLSCREEN,
                    )
            else:
                cv2.namedWindow(
                    self.win_name, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL
                )
                self.screen_size = (
                    int(screen_width / 2),
                    int(screen_height / 2),
                )
                cv2.resizeWindow(
                    self.win_name, self.screen_size[0], self.screen_size[1]
                )

        self.initialize_character(save=True)

        # Reading UI state is separate from the base expression image.
        self.reading_fluency_active = False
        self.reading_passage_words = []
        self.reading_current_word_idx = 0
        self.reading_word_states = []
        self.reading_last_wrong_heard = None
        self.last_face_image = None
        self.reading_status = "idle"
        self.ui_logger = None

        self._feedback_state = None
        self.overlay_text = None
        self.feedback_icons = {}
        try:
            ear_path = base_assets_path + "face/listening_ear.png"
            if os.path.exists(ear_path):
                img = Image.open(ear_path)
                if self.IMAGE_OPTION == "cv":
                    img_cv = np.array(img.convert("RGBA"))
                    self.feedback_icons["listening"] = cv2.cvtColor(
                        img_cv, cv2.COLOR_RGBA2BGRA
                    )
                elif self.IMAGE_OPTION == "pygame":
                    self.feedback_icons["listening"] = (
                        pygame.image.load(ear_path).convert_alpha()
                    )
            print(
                f"[Face] Loaded visual feedback icons: "
                f"{list(self.feedback_icons.keys())}"
            )
        except Exception as e:
            # Optional feedback artwork must not prevent face startup.
            print(f"[Face] Error loading visual feedback icons: {e}")

        # Guider-We binocular eyes on every face (set GIGI_BINOCULAR_EYES=0 to
        # keep the original sprite eyes).
        self.binocular_eyes = None
        if os.environ.get("GIGI_BINOCULAR_EYES", "1").strip().lower() not in ("0", "false", "no", "off"):
            try:
                from gigi.expression.binocular_eyes import BinocularEyes

                BinocularEyes().attach(self)
            except Exception as e:
                print(f"[Face] Binocular eyes not available: {e}")

        # Render immediately rather than leaving a black startup window.
        idle_face = {part: ("idle", "1") for part in global_parts}
        face_image = self.set_face(idle_face)
        self.display_face(face_image)

    def set_activity(self, activity_name: str | None) -> None:
        """Select an activity asset directory and load its guidance artwork.

        Guidance images are indexed by filename stem. Existing cached entries
        are retained; a newly loaded image replaces an entry with the same name.
        Loading guidance does not itself draw it on the face.

        Args:
            activity_name: Activity directory name, or ``None`` for shared face
                assets.

        Returns:
            None.

        Raises:
            OSError: If directory creation or image loading fails.
            TypeError: If a non-string, non-``None`` activity name is supplied.
        """
        self.activity = activity_name
        if self.activity:
            self.activity_face_path = base_assets_path + self.activity + "/face/"
        else:
            self.activity_face_path = base_assets_path + "face/"
        if not os.path.exists(self.activity_face_path):
            os.makedirs(self.activity_face_path)

        guidance_path = self.activity_face_path + "guidance/"
        if os.path.exists(guidance_path):
            for file in os.listdir(guidance_path):
                if file.endswith((".png", ".jpg", ".jpeg")):
                    guidance_name = file.split(".")[0]
                    img = Image.open(guidance_path + file)
                    if IMAGE_OPTION == "cv":
                        img_array = np.array(img.convert("RGB"))
                        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                    elif IMAGE_OPTION == "pygame":
                        img_array = pygame.image.fromstring(
                            img.tobytes(), img.size, img.mode
                        )
                    self.guidance_images[guidance_name] = img_array

    def initialize_character(self, save: bool = False) -> dict[str, t.Any]:
        """Prepare backend-native sprites for every configured expression.

        Each source frame is cropped across its full width using the part's
        normalized vertical interval. Flooring both bounds preserves the
        configured pixel boundaries. With ``save=True``, crops are regenerated
        and written to the character cache; otherwise, cached crops are loaded.

        Args:
            save: Whether to regenerate and save slices from source artwork.

        Returns:
            The character definition, updated with nested ``images`` entries
            indexed by part, expression name, and string frame identifier.

        Raises:
            KeyError: If required character metadata is missing.
            OSError: If source/cache images or directories are inaccessible.

        Example:
            character = face.initialize_character(save=False)
            eyes = character["images"]["Eyes"]["idle"]["1"]
        """
        self.characterfolder_path = (
            image_folder_path + self.character["name"] + "/"
        )
        if save:
            if not os.path.exists(self.characterfolder_path):
                os.mkdir(self.characterfolder_path)
            for part in global_parts:
                if not os.path.exists(self.characterfolder_path + part):
                    os.mkdir(self.characterfolder_path + part)

        image_name = image_folder_path + self.character["base_image_name"]
        self.character["images"] = {}

        for part, part_sequence in self.character["part_sequence"].items():
            part_slice = self.character["part_slices"][part]
            self.character["images"][part] = {}
            for part_data in part_sequence:
                self.character["images"][part][part_data[0]] = {}
                for i in part_data[1]:
                    file_name = (
                        self.characterfolder_path + part + "/" + part_data[0]
                    )
                    file_name = f"{file_name}_slice_{i}.png"

                    if save:
                        image = Image.open(f"{image_name}{i:03}.png")
                        width, height = image.size
                        sliced_image = image.crop((
                            0,
                            math.floor(height * part_slice[0]),
                            width,
                            math.floor(height * part_slice[1]),
                        ))
                        sliced_image.save(f"{file_name}")
                    else:
                        sliced_image = Image.open(f"{file_name}")

                    if self.IMAGE_OPTION == "pygame":
                        pg_img = pygame.image.fromstring(
                            sliced_image.tobytes(),
                            sliced_image.size,
                            sliced_image.mode,
                        ).convert()
                        self.character["images"][part][part_data[0]][str(i)] = (
                            pg_img
                        )
                    elif self.IMAGE_OPTION == "cv":
                        cv_img = np.array(sliced_image.convert("RGB"))
                        cv_img = cv2.cvtColor(cv_img, cv2.COLOR_RGB2BGR)
                        self.character["images"][part][part_data[0]][str(i)] = (
                            cv_img
                        )
                    else:
                        self.character["images"][part][part_data[0]][str(i)] = (
                            sliced_image
                        )
        return self.character

    # --- Display lifecycle and feedback state ---

    @property
    def feedback_state(self) -> str | None:
        """Return the selected optional feedback icon name.

        Returns:
            An icon key such as ``"listening"``, or ``None`` when unset.
        """
        return self._feedback_state

    @feedback_state.setter
    def feedback_state(self, val: str | None) -> None:
        """Publish a feedback icon selection and request a future redraw.

        Args:
            val: Icon key or ``None``. Unknown keys simply draw no icon.

        Returns:
            None.
        """
        self._feedback_state = val
        # This is a redraw signal, not a synchronization primitive. The
        # application's display loop observes it and presents the current state.
        self.face_update_counter = getattr(self, "face_update_counter", 0) + 1

    def stop_face(self) -> None:
        """Stop animations and release backend display resources.

        OpenCV shutdown destroys all HighGUI windows, not just this instance's
        window. Cleanup errors are logged rather than propagated. This method
        does not join animation threads or terminate external X11 utilities.

        Returns:
            None.
        """
        self.show_face = False
        self.face_running = False
        if IMAGE_OPTION == "pygame":
            try:
                pygame.quit()
            except Exception as e:
                print(f"[Face] Warning: Error during pygame quit: {e}")
        elif IMAGE_OPTION == "cv":
            try:
                with self.lock:
                    cv2.destroyAllWindows()
            except Exception as e:
                print(
                    f"[Face] Warning: Error during cv2 destroyAllWindows: {e}"
                )

    # --- Face composition and presentation ---

    def set_face(
        self,
        parts_selected: t.Mapping[str, t.Sequence[str]],
    ) -> t.Any:
        """Composite selected sprites into one unscaled face image.

        Missing parts use their ``("idle", "1")`` sprite. Parts are stacked in
        ``global_parts`` order, normally Eyes, Nose, then Mouth. Native NumPy
        arrays or Pygame surfaces avoid repeated Pillow conversion; Pillow
        images are supported as a fallback.

        Args:
            parts_selected: Mapping from part name to an expression/frame pair.
                Frame identifiers must match the cached string keys.

        Returns:
            A BGR NumPy array for OpenCV or a surface for Pygame. An unsupported
            backend falls through and returns ``None``.

        Raises:
            KeyError: If a selected part, expression, or frame is unavailable.
            ValueError: If NumPy slices have incompatible dimensions.
            TypeError: If the sprites are not supported image objects.

        Example:
            image = face.set_face({"Eyes": ("idle", "1")})
            face.display_face(image)
        """
        character = self.character
        images = {}
        for part in global_parts:
            images[part] = None
        for part, sequence in parts_selected.items():
            images[part] = character["images"][part][sequence[0]][sequence[1]]
        for part in global_parts:
            if images[part] is None:
                images[part] = character["images"][part]["idle"]["1"]

        if self.IMAGE_OPTION == "cv":
            if isinstance(images["Eyes"], np.ndarray):
                return np.concatenate(
                    [images[part] for part in global_parts], axis=0
                )

            cv_images = []
            for part in global_parts:
                cv_img = np.array(images[part].convert("RGB"))
                cv_images.append(cv2.cvtColor(cv_img, cv2.COLOR_RGB2BGR))
            return np.concatenate(cv_images, axis=0)

        elif self.IMAGE_OPTION == "pygame":
            if not isinstance(images["Eyes"], Image.Image):
                width = images["Eyes"].get_width()
                total_height = sum(
                    images[part].get_height() for part in global_parts
                )
                stacked_surface = pygame.Surface((width, total_height))
                y_offset = 0
                for part in global_parts:
                    stacked_surface.blit(images[part], (0, y_offset))
                    y_offset += images[part].get_height()
                return stacked_surface

            max_width = max(img.width for img in images.values())
            total_height = sum(img.height for img in images.values())
            stacked_image = Image.new(
                "RGB", (max_width, total_height), color="white"
            )
            y_offset = 0
            for part in global_parts:
                stacked_image.paste(images[part], (0, y_offset))
                y_offset += images[part].height
            return pygame.image.fromstring(
                stacked_image.tobytes(),
                stacked_image.size,
                stacked_image.mode,
            )

    def display_face(self, image_: t.Any) -> None:
        """Publish a base image and render it with the current overlays.

        The image is stretched to the screen size. Drawing order is feedback
        icon, reading overlay, text card, then optional camera feed. The cached
        base image is not decorated, so subsequent redraws start cleanly.

        OpenCV worker-thread calls cache the image and signal a redraw, then
        return without accessing HighGUI. Main-thread calls present immediately.
        Pygame calls render immediately and should be made on its display thread.
        Backend drawing failures are logged and do not propagate.

        Args:
            image_: Backend-native base image: BGR array or Pygame surface.

        Returns:
            None.
        """
        import cv2

        if not getattr(self, "face_running", True):
            return
        self.last_face_image = image_
        self.face_update_counter += 1

        if IMAGE_OPTION == "pygame":
            try:
                W, H = self.screen_size
                image_resized = pygame.transform.scale(image_, self.screen_size)

                # Guider-We binocular eyes (gigi.expression.binocular_eyes), if attached.
                eyes = getattr(self, "binocular_eyes", None)
                if eyes is not None and getattr(eyes, "enabled", False):
                    try:
                        eyes.draw_pygame(image_resized)
                    except Exception as e:
                        print(f"[Face] Warning: binocular eyes not drawn: {e}")

                if self.feedback_state in self.feedback_icons:
                    icon = self.feedback_icons[self.feedback_state]
                    scale_h = int(H * 0.15)
                    scale_w = int(
                        icon.get_width() * scale_h / icon.get_height()
                    )
                    icon_resized = pygame.transform.smoothscale(
                        icon, (scale_w, scale_h)
                    )
                    image_resized.blit(icon_resized, (W - scale_w - 10, 10))

                # Bottom-left guidance icons intentionally remain disabled.
                if getattr(self, "reading_fluency_active", False):
                    self.draw_reading_fluency_overlay_pygame(image_resized)

                if getattr(self, "overlay_text", None):
                    text = str(self.overlay_text)
                    font = pygame.font.SysFont("Arial", 42, bold=True)
                    lines = text.split("\n")
                    surfaces = [
                        font.render(line, True, (255, 255, 255))
                        for line in lines
                    ]
                    max_w = max(surf.get_width() for surf in surfaces)
                    total_h = (
                        sum(surf.get_height() for surf in surfaces)
                        + (len(surfaces) - 1) * 8
                    )
                    pad_x = 20
                    pad_y = 15
                    card_w = max_w + 2 * pad_x
                    card_h = total_h + 2 * pad_y
                    margin = 15
                    x0 = (W - card_w) // 2
                    y0 = (
                        (H * 2 // 3) - card_h - margin
                        if getattr(self, "reading_fluency_active", False)
                        else H - card_h - margin
                    )

                    card_surf = pygame.Surface(
                        (card_w, card_h), pygame.SRCALPHA
                    )
                    card_surf.fill((20, 30, 70, 204))
                    pygame.draw.rect(
                        card_surf,
                        (100, 200, 255),
                        (0, 0, card_w, card_h),
                        2,
                        border_radius=5,
                    )
                    current_y = pad_y
                    for surf in surfaces:
                        line_x = pad_x + (max_w - surf.get_width()) // 2
                        card_surf.blit(surf, (line_x, current_y))
                        current_y += surf.get_height() + 8
                    image_resized.blit(card_surf, (x0, y0))

                # Both local and framework-wide flags must permit camera UI.
                show_feed = (
                    getattr(self, "show_camera_feed", False)
                    and getattr(
                        getattr(self, "gigi", None), "show_camera_feed", True
                    )
                )
                if show_feed and getattr(self, "vision", None) is not None:
                    if self.vision.running:
                        cam_frame = self.vision.get_latest_frame()
                        if cam_frame is not None:
                            import cv2

                            rgb_frame = cv2.cvtColor(
                                cam_frame, cv2.COLOR_BGR2RGB
                            )
                            cam_h, cam_w = rgb_frame.shape[:2]
                            scale_w = int(W * 0.25)
                            scale_h = int(cam_h * scale_w / cam_w)
                            rgb_resized = cv2.resize(
                                rgb_frame, (scale_w, scale_h)
                            )
                            pg_cam = pygame.image.fromstring(
                                rgb_resized.tobytes(),
                                (scale_w, scale_h),
                                "RGB",
                            )
                            image_resized.blit(
                                pg_cam, (W - scale_w, H - scale_h)
                            )

                if getattr(self, "face_running", True):
                    self.screen.blit(image_resized, (0, 0))
                    pygame.display.flip()
                    self._notify_screen_rendered(render_engine="pygame")
            except Exception as e:
                print(
                    f"[Face] Warning: Error during pygame display update: {e}"
                )

        elif IMAGE_OPTION == "cv":
            import threading

            if threading.current_thread() is not threading.main_thread():
                self.face_update_counter += 1
                return
            try:
                W, H = self.screen_size
                image_resized = cv2.resize(
                    image_, self.screen_size, interpolation=cv2.INTER_LINEAR
                )

                # Guider-We binocular eyes (gigi.expression.binocular_eyes), if attached.
                eyes = getattr(self, "binocular_eyes", None)
                if eyes is not None and getattr(eyes, "enabled", False):
                    try:
                        eyes.draw_cv(image_resized)
                    except Exception as e:
                        print(f"[Face] Warning: binocular eyes not drawn: {e}")

                if self.feedback_state in self.feedback_icons:
                    icon = self.feedback_icons[self.feedback_state]
                    scale_h = int(H * 0.15)
                    scale_w = int(icon.shape[1] * scale_h / icon.shape[0])
                    icon_resized = cv2.resize(icon, (scale_w, scale_h))
                    icon_rgb = icon_resized[:, :, :3]
                    # Convert straight alpha to [0, 1], then blend each BGR
                    # channel into the top-right region of the scaled face.
                    icon_alpha = icon_resized[:, :, 3] / 255.0
                    margin = 10
                    roi_y0 = margin
                    roi_y1 = margin + scale_h
                    roi_x0 = W - scale_w - margin
                    roi_x1 = W - margin
                    roi = image_resized[roi_y0:roi_y1, roi_x0:roi_x1]
                    for c in range(3):
                        roi[:, :, c] = (
                            icon_alpha * icon_rgb[:, :, c]
                            + (1 - icon_alpha) * roi[:, :, c]
                        ).astype(np.uint8)
                    image_resized[roi_y0:roi_y1, roi_x0:roi_x1] = roi

                # Bottom-left guidance icons intentionally remain disabled.
                if getattr(self, "reading_fluency_active", False):
                    self.draw_reading_fluency_overlay_cv(image_resized)

                if getattr(self, "overlay_text", None):
                    text = str(self.overlay_text)
                    font = cv2.FONT_HERSHEY_DUPLEX
                    font_scale = 1.2
                    thickness = 2
                    lines = text.split("\n")
                    line_sizes = [
                        cv2.getTextSize(line, font, font_scale, thickness)
                        for line in lines
                    ]
                    max_w = max(size[0][0] for size in line_sizes)
                    total_h = (
                        sum(size[0][1] for size in line_sizes)
                        + (len(lines) - 1) * 12
                    )
                    pad_x = 20
                    pad_y = 15
                    card_w = max_w + 2 * pad_x
                    card_h = total_h + 2 * pad_y
                    margin = 15
                    x0 = (W - card_w) // 2
                    y0 = (
                        (H * 2 // 3) - card_h - margin
                        if getattr(self, "reading_fluency_active", False)
                        else H - card_h - margin
                    )
                    x1 = x0 + card_w
                    y1 = y0 + card_h

                    # Clip the card before extracting its NumPy region.
                    x0 = max(0, min(W - 1, x0))
                    y0 = max(0, min(H - 1, y0))
                    x1 = max(0, min(W - 1, x1))
                    y1 = max(0, min(H - 1, y1))
                    card_w = x1 - x0
                    card_h = y1 - y0

                    if card_w > 0 and card_h > 0:
                        roi = image_resized[y0:y1, x0:x1]
                        card_bg = np.zeros_like(roi)
                        card_bg[:] = (70, 30, 20)
                        alpha = 0.8
                        roi_blended = cv2.addWeighted(
                            roi, 1 - alpha, card_bg, alpha, 0
                        )
                        cv2.rectangle(
                            roi_blended,
                            (0, 0),
                            (card_w, card_h),
                            (255, 200, 100),
                            2,
                            lineType=cv2.LINE_AA,
                        )
                        current_y = pad_y
                        for line, ((w, h), baseline) in zip(lines, line_sizes):
                            current_y += h
                            line_x = pad_x + (max_w - w) // 2
                            if current_y <= card_h - 5:
                                cv2.putText(
                                    roi_blended,
                                    line,
                                    (line_x, current_y),
                                    font,
                                    font_scale,
                                    (255, 255, 255),
                                    thickness,
                                    cv2.LINE_AA,
                                )
                            current_y += 12
                        image_resized[y0:y1, x0:x1] = roi_blended

                show_feed = (
                    getattr(self, "show_camera_feed", False)
                    and getattr(
                        getattr(self, "gigi", None), "show_camera_feed", True
                    )
                )
                if show_feed and getattr(self, "vision", None) is not None:
                    if self.vision.running:
                        cam_frame = self.vision.get_latest_frame()
                        if cam_frame is not None:
                            import cv2

                            cam_h, cam_w = cam_frame.shape[:2]
                            scale_w = int(W * 0.25)
                            scale_h = int(cam_h * scale_w / cam_w)
                            cam_resized = cv2.resize(
                                cam_frame, (scale_w, scale_h)
                            )
                            image_resized[
                                H - scale_h:H, W - scale_w:W
                            ] = cam_resized

                if getattr(self, "face_running", True):
                    with self.lock:
                        cv2.imshow(self.win_name, image_resized)
                        # HighGUI needs event pumping even for a still image.
                        cv2.waitKey(1)
                    self._notify_screen_rendered(render_engine="cv")
            except Exception as e:
                print(f"[Face] Warning: Error during cv2 display update: {e}")

    def _notify_screen_rendered(self, render_engine: str) -> None:
        """Notify an optional logger after a changed reading UI is presented.

        Repeated frames with identical tracked reading state are suppressed.
        The callback receives keyword arguments, including backend and frame
        counter. Logger failures are ignored so they cannot interrupt rendering.

        Args:
            render_engine: Name of the backend that presented the frame.

        Returns:
            None.
        """
        if not callable(self.ui_logger):
            return
        current_state = (
            self.reading_fluency_active,
            self.reading_current_word_idx,
            tuple(self.reading_word_states) if self.reading_word_states else (),
            self.reading_status,
            str(self.reading_last_wrong_heard),
        )
        if current_state != getattr(self, "_last_notified_ui_state", None):
            self._last_notified_ui_state = current_state
            try:
                self.ui_logger(
                    active=self.reading_fluency_active,
                    passage_words=self.reading_passage_words,
                    current_word_idx=self.reading_current_word_idx,
                    word_states=self.reading_word_states,
                    last_wrong_heard=self.reading_last_wrong_heard,
                    reading_status=self.reading_status,
                    render_engine=render_engine,
                    frame_number=self.face_update_counter,
                )
            except Exception:
                pass

    # --- Animation sequencing and frame pacing ---

    def get_sequence_length(
        self,
        sequence: t.Mapping[str, t.Sequence[t.Any]],
    ) -> int:
        """Return the largest frame count among a sequence's face parts.

        Args:
            sequence: Mapping of part names to expression/frame-list pairs.

        Returns:
            Maximum frame-list length, or zero for an empty mapping.

        Raises:
            IndexError: If a part entry lacks its frame list.
            TypeError: If a frame list has no length.
        """
        max_length = 0
        for part, part_data in sequence.items():
            max_length = max(max_length, len(part_data[1]))
        return max_length

    def generate_face(
        self,
        parts_selected: t.Mapping[str, t.Sequence[t.Any]],
        stop_event: threading.Event | None = None,
        stop_condition: t.Container[str] | None = None,
        delay: float = 0.5,
        start_time: float | None = None,
    ) -> None:
        """Generate and publish frames from a multi-part expression sequence.

        Shorter part sequences revert to idle once exhausted. Without a start
        time, each iteration advances one frame and subtracts rendering time
        from its wait. With a start time, elapsed wall-clock time selects the
        frame, allowing late rendering to skip frames rather than drift.

        On OpenCV's main thread, waiting also pumps window events. On worker
        threads, waiting uses ``sleep`` and presentation is deferred. Stop
        events are checked after each frame/wait; waits are not interruptible.

        Args:
            parts_selected: Part-to-expression/frame-list mapping.
            stop_event: Optional cooperative stop/completion event.
            stop_condition: Container whose ``"face"`` member requests setting
                ``stop_event`` when generation finishes.
            delay: Finite, positive frame interval in seconds.
            start_time: Optional wall-clock timestamp from ``time.time()``.

        Returns:
            None.

        Raises:
            ValueError: If delay is nonpositive/nonfinite or start time is
                nonfinite.
            TypeError: If timing values or sequence entries have invalid types.
            KeyError: If a referenced sprite is unavailable.

        Example:
            face.generate_face(basic_sequences["blink"], delay=0.1)
        """
        if not math.isfinite(delay) or delay <= 0:
            raise ValueError("delay must be finite and greater than zero")

        # Binocular eyes follow the activity's eye animations (blink / look_*).
        eyes = getattr(self, "binocular_eyes", None)
        eye_seq = parts_selected.get("Eyes") if hasattr(parts_selected, "get") else None
        if eyes is not None and eye_seq:
            try:
                eyes.play_sequence(str(eye_seq[0]))
            except Exception:
                pass
        if start_time is not None and not math.isfinite(start_time):
            raise ValueError("start_time must be finite")

        if getattr(self, "show_face", True):
            self.rendering_sequence = True
            try:
                max_length = self.get_sequence_length(parts_selected)
                i = 0
                while i < max_length:
                    if not getattr(self, "show_face", True):
                        break

                    if start_time is not None:
                        elapsed = time.time() - start_time
                        # A future start time selects the first frame rather
                        # than using negative Python indices into sprite lists.
                        i = max(0, int(elapsed / delay))
                        if i >= max_length:
                            break

                    frame_start_time = time.time()
                    face = {}
                    for part, part_data in parts_selected.items():
                        if i < len(part_data[1]):
                            face[part] = (part_data[0], part_data[1][i])
                    face_image = self.set_face(face)
                    self.display_face(face_image)

                    if start_time is not None:
                        next_frame_time = start_time + (i + 1) * delay
                        left_delay = next_frame_time - time.time()
                    else:
                        current_time = time.time() - frame_start_time
                        left_delay = delay - current_time

                    if left_delay > 0:
                        if IMAGE_OPTION == "pygame":
                            time.sleep(left_delay)
                        elif IMAGE_OPTION == "cv":
                            try:
                                if getattr(self, "show_face", True):
                                    import threading

                                    if (
                                        threading.current_thread()
                                        is not threading.main_thread()
                                    ):
                                        time.sleep(left_delay)
                                    else:
                                        with self.lock:
                                            # waitKey(0) blocks indefinitely;
                                            # sub-millisecond waits must stay
                                            # positive after conversion.
                                            cv2.waitKey(
                                                max(1, int(left_delay * 1000))
                                            )
                            except Exception as e:
                                print(
                                    "[Face] Warning: Error during "
                                    f"generate_face waitKey: {e}"
                                )

                    if start_time is None:
                        i += 1
                    if stop_event:
                        if stop_event.is_set():
                            break
            finally:
                self.rendering_sequence = False

        if stop_condition is not None and stop_event is not None:
            if "face" in stop_condition:
                stop_event.set()

    def generate_repetition(
        self,
        sequence: t.Mapping[str, t.Sequence[t.Any]],
        duration: float,
        delay: float = 0.1,
    ) -> None:
        """Repeat a sequence for the whole cycles fitting a requested duration.

        Partial trailing cycles are omitted. Empty sequences and nonpositive
        durations produce no frames.

        Args:
            sequence: Part-to-expression/frame-list mapping.
            duration: Finite requested duration in seconds.
            delay: Finite, positive per-frame interval in seconds.

        Returns:
            None.

        Raises:
            ValueError: If delay is nonpositive/nonfinite or duration nonfinite.
            TypeError: If timing values or sequence entries have invalid types.
            KeyError: If a referenced sprite is unavailable.
        """
        if not math.isfinite(delay) or delay <= 0:
            raise ValueError("delay must be finite and greater than zero")
        if not math.isfinite(duration):
            raise ValueError("duration must be finite")
        sequence_duration = self.get_sequence_length(sequence) * delay
        if sequence_duration == 0 or duration <= 0:
            return
        repetition = int(duration / sequence_duration)
        for i in range(repetition):
            self.generate_face(parts_selected=sequence, delay=delay)

    def sequence_thread(
        self,
        face_sequence_name: str = "blink",
        face_sequence: t.Mapping[str, t.Sequence[t.Any]] | None = None,
    ) -> threading.Thread:
        """Create, but do not start, a sequence worker with 0.1-second frames.

        Args:
            face_sequence_name: Name in ``basic_sequences`` when no explicit
                sequence is supplied.
            face_sequence: Optional explicit sequence overriding the name.

        Returns:
            An unstarted, non-daemon thread targeting ``generate_face``.

        Raises:
            KeyError: If the requested named sequence does not exist.

        Example:
            worker = face.sequence_thread("blink")
            worker.start()
            worker.join()
        """
        if face_sequence is None:
            face_sequence = basic_sequences[face_sequence_name]
        stop_event = threading.Event()
        t = threading.Thread(
            target=self.generate_face,
            args=(face_sequence, stop_event, None, 0.1),
        )
        return t

    def run_sequence_thread(
        self,
        face_sequence_name: str = "blink",
        face_sequence: t.Mapping[str, t.Sequence[t.Any]] | None = None,
    ) -> None:
        """Start a sequence worker and block until it finishes.

        For OpenCV, a worker only publishes images. A separate main-thread
        display loop is needed to show them while this method waits.

        Args:
            face_sequence_name: Named fallback sequence.
            face_sequence: Optional explicit sequence.

        Returns:
            None.

        Raises:
            KeyError: If the named fallback sequence does not exist.
            RuntimeError: If the worker thread cannot be started.
        """
        face_thread = self.sequence_thread(face_sequence_name, face_sequence)
        face_thread.start()
        face_thread.join()

    def run_sequence(
        self,
        face_sequence_name: str = "blink",
        face_sequence: t.Mapping[str, t.Sequence[t.Any]] | None = None,
    ) -> None:
        """Run a sequence synchronously with a 0.1-second frame interval.

        Args:
            face_sequence_name: Named fallback sequence in ``basic_sequences``.
            face_sequence: Optional explicit sequence overriding the name.

        Returns:
            None.

        Raises:
            KeyError: If the sequence or one of its sprites is unavailable.
        """
        if face_sequence is None:
            face_sequence = basic_sequences[face_sequence_name]
        self.generate_face(parts_selected=face_sequence, delay=0.1)

    def combine_sequences(
        self,
        sequences: t.Sequence[
            t.Sequence[t.Any]
        ] | None = None,
    ) -> tuple[dict[str, tuple[str, list[t.Any]]], float]:
        """Combine sequences by repeating frames onto the smallest delay.

        Inputs are ``(delay, part_sequence_mapping)`` pairs. Each frame is
        repeated ``int(delay / min_delay)`` times. This is discrete sample
        holding, not interpolation: non-integral ratios are truncated, so
        exact duration preservation requires integer-multiple delays.

        If several inputs specify the same part, the first wins. Inputs and
        their frame lists are not modified. The legacy misspelling
        ``combine_seuqences`` remains an alias (BUG-261007-16).

        Args:
            sequences: Optional collection of delay/sequence pairs. Delays
                must be finite and positive.

        Returns:
            Combined part mapping and its frame interval. Empty or ``None``
            input returns an empty mapping and a zero interval; that sentinel
            represents no animation and should not be used to pace frames.

        Raises:
            ValueError: If any delay is nonpositive or nonfinite.
            TypeError: If delays or sequence entries have invalid types.
            IndexError: If an entry lacks the required fields.

        Example:
            combined, delay = face.combine_sequences([
                (0.1, basic_sequences["talk"]),
                (0.5, basic_sequences["look_left"]),
            ])
            face.generate_face(combined, delay=delay)
        """
        def densify_sequence(
            seq: t.Sequence[t.Any],
            delay: float,
            min_delay: float,
        ) -> list[t.Any]:
            """Repeat each frame to approximate a finer time resolution.

            Args:
                seq: Original frame identifiers.
                delay: Validated source frame interval.
                min_delay: Validated positive target frame interval.

            Returns:
                A new list with each item repeated by the truncated ratio.
            """
            repeat_factor = int(delay / min_delay)
            return [item for item in seq for _ in range(repeat_factor)]

        if sequences is None or len(sequences) == 0:
            return {}, 0.0
        for seq in sequences:
            if not math.isfinite(seq[0]) or seq[0] <= 0:
                raise ValueError(
                    "sequence delays must be finite and greater than zero"
                )

        min_delay = min([seq[0] for seq in sequences])
        combined_sequence = {}
        for seq in sequences:
            seq_delay = seq[0]
            for part, s in seq[1].items():
                if part not in combined_sequence:
                    combined_sequence[part] = (
                        s[0],
                        densify_sequence(
                            seq=s[1], delay=seq_delay, min_delay=min_delay
                        ),
                    )
        return combined_sequence, min_delay

    # BUG-261007-16: Keep the historic public spelling as the same callable,
    # including its signature and documented behavior.
    combine_seuqences = combine_sequences

    # --- Reading-fluency state and overlays ---

    def update_reading_fluency(
        self,
        active: bool,
        passage_words: t.Sequence[str] | None = None,
        current_word_idx: int | None = None,
        word_states: t.Sequence[str] | None = None,
        last_wrong_heard: t.Mapping[str, t.Any] | None = None,
    ) -> None:
        """Publish reading progress and request a redraw of the cached image.

        Supplied passage and state sequences are stored by reference. A new
        passage without explicit states resets all states to ``"unread"``.
        ``None`` preserves the current passage, index, or states, but clears
        wrong-heard feedback.

        Args:
            active: Whether to draw the reading overlay.
            passage_words: Words to render; ``"\\n"`` forces a line break.
            current_word_idx: Current word index, or ``None`` to retain it.
            word_states: Per-word ``"unread"``, ``"correct"``, or ``"wrong"``.
            last_wrong_heard: Optional ``heard``/``expected`` feedback mapping.

        Returns:
            None.
        """
        self.reading_fluency_active = active
        if passage_words is not None:
            self.reading_passage_words = passage_words
        if current_word_idx is not None:
            self.reading_current_word_idx = current_word_idx
        if word_states is not None:
            self.reading_word_states = word_states
        elif passage_words is not None:
            self.reading_word_states = ["unread"] * len(passage_words)
        self.reading_last_wrong_heard = last_wrong_heard

        if getattr(self, "last_face_image", None) is not None:
            self.display_face(self.last_face_image)

    def set_reading_status(self, status: str) -> None:
        """Set the reading status label and request a cached-image redraw.

        Args:
            status: ``"listening"`` or ``"transcribing"`` for their dedicated
                indicators; other values render the idle indicator.

        Returns:
            None.
        """
        self.reading_status = status
        if getattr(self, "last_face_image", None) is not None:
            self.display_face(self.last_face_image)

    def draw_reading_fluency_overlay_cv(self, canvas: t.Any) -> None:
        """Draw the OpenCV reading card in place on a screen-sized BGR image.

        The bottom third receives a translucent background, status indicator,
        wrapped words, and optional recognition feedback. The current word is
        highlighted; correct words are green and underlined, and wrong words
        are red. Text wraps horizontally but does not scroll vertically.

        Args:
            canvas: Mutable BGR NumPy image matching ``screen_size``.

        Returns:
            None; the canvas is modified in place.

        Raises:
            TypeError: If words or feedback do not have the expected types.
            Exception: If OpenCV cannot draw or blend the supplied canvas.
        """
        W, H = self.screen_size
        overlay_h = H // 3
        y0 = H - overlay_h

        # OpenCV colors are BGR. Blend only the card region, preserving the
        # underlying expression outside the bottom third.
        roi = canvas[y0:H, 0:W]
        overlay_bg = np.zeros_like(roi)
        overlay_bg[:] = (31, 11, 15)
        alpha = 0.8
        roi_blended = cv2.addWeighted(
            roi, 1 - alpha, overlay_bg, alpha, 0
        )
        canvas[y0:H, 0:W] = roi_blended
        cv2.line(
            canvas, (0, y0), (W, y0), (255, 200, 100),
            2, lineType=cv2.LINE_AA,
        )

        status = getattr(self, "reading_status", "idle")
        if status == "listening":
            color_dot = (50, 220, 50)
            status_text = "Listening"
            # Toggle brightness at half-second boundaries. Animation of this
            # indicator depends on the application's redraw frequency.
            if int(time.time() * 2) % 2 == 0:
                color_dot = (20, 150, 20)
        elif status == "transcribing":
            color_dot = (0, 165, 255)
            status_text = "Transcribing..."
        else:
            color_dot = (120, 120, 120)
            status_text = "Idle"

        dot_x = W - 180
        dot_y = y0 + 22
        cv2.circle(
            canvas, (dot_x, dot_y), 6, color_dot, -1, lineType=cv2.LINE_AA
        )
        font_status = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(
            canvas, status_text, (dot_x + 15, dot_y + 5),
            font_status, 0.5, (200, 200, 200), 1, cv2.LINE_AA,
        )

        font_word = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.0
        thickness = 2
        margin_x = 45
        cursor_x = margin_x
        cursor_y = y0 + 50
        line_spacing = 45
        space_size, _ = cv2.getTextSize(
            " ", font_word, font_scale, thickness
        )
        space_w = space_size[0]

        for idx, word in enumerate(self.reading_passage_words):
            if word == "\n":
                cursor_x = margin_x
                cursor_y += line_spacing
                continue
            state = (
                self.reading_word_states[idx]
                if idx < len(self.reading_word_states)
                else "unread"
            )
            word_size, _ = cv2.getTextSize(
                word, font_word, font_scale, thickness
            )
            word_w, word_h = word_size

            if cursor_x + word_w > W - margin_x:
                cursor_x = margin_x
                cursor_y += line_spacing

            if (
                self.reading_current_word_idx is not None
                and 0 <= self.reading_current_word_idx
                < len(self.reading_passage_words)
                and idx == self.reading_current_word_idx
            ):
                pad = 6
                cv2.rectangle(
                    canvas,
                    (cursor_x - pad, cursor_y - word_h - pad),
                    (cursor_x + word_w + pad, cursor_y + pad),
                    (0, 215, 255),
                    thickness=cv2.FILLED,
                )
                cv2.putText(
                    canvas, word, (cursor_x, cursor_y), font_word,
                    font_scale, (15, 11, 31), thickness, cv2.LINE_AA,
                )
            else:
                if state == "correct":
                    color = (50, 220, 50)
                    cv2.putText(
                        canvas, word, (cursor_x, cursor_y), font_word,
                        font_scale, color, thickness, cv2.LINE_AA,
                    )
                    cv2.line(
                        canvas,
                        (cursor_x, cursor_y + 8),
                        (cursor_x + word_w, cursor_y + 8),
                        color, 2, cv2.LINE_AA,
                    )
                elif state == "wrong":
                    color = (80, 80, 255)
                    cv2.putText(
                        canvas, word, (cursor_x, cursor_y), font_word,
                        font_scale, color, thickness, cv2.LINE_AA,
                    )
                else:
                    color = (220, 220, 220)
                    cv2.putText(
                        canvas, word, (cursor_x, cursor_y), font_word,
                        font_scale, color, thickness, cv2.LINE_AA,
                    )
            cursor_x += word_w + space_w

        if self.reading_last_wrong_heard:
            heard_text = self.reading_last_wrong_heard.get("heard", "")
            expected_text = self.reading_last_wrong_heard.get("expected", "")
            box_y0 = H - 85
            box_x0 = 40
            box_x1 = W - 40
            box_y1 = H - 15

            card_roi = canvas[box_y0:box_y1, box_x0:box_x1]
            card_bg = np.zeros_like(card_roi)
            card_bg[:] = (20, 15, 45)
            canvas[box_y0:box_y1, box_x0:box_x1] = cv2.addWeighted(
                card_roi, 0.4, card_bg, 0.6, 0
            )
            cv2.rectangle(
                canvas, (box_x0, box_y0), (box_x1, box_y1),
                (100, 100, 255), 1, lineType=cv2.LINE_AA,
            )
            font_feedback = cv2.FONT_HERSHEY_SIMPLEX
            feedback_str = (
                f"Gigi heard: '{heard_text}'   |   "
                f"Try saying: '{expected_text}'"
            )
            cv2.putText(
                canvas, feedback_str, (box_x0 + 20, box_y0 + 45),
                font_feedback, 0.7, (120, 150, 255), 2, cv2.LINE_AA,
            )

    def draw_reading_fluency_overlay_pygame(self, canvas: t.Any) -> None:
        """Draw the Pygame reading card in place on a screen-sized surface.

        This mirrors the OpenCV overlay using RGB colors, alpha surfaces, and
        Pygame font metrics. Words wrap at the right margin without scrolling.
        The current word uses bold text and a gold background.

        Args:
            canvas: Mutable Pygame surface matching ``screen_size``.

        Returns:
            None; the surface is modified in place.

        Raises:
            TypeError: If words or feedback do not have the expected types.
            Exception: If Pygame drawing or font operations fail.
        """
        W, H = self.screen_size
        overlay_h = H // 3
        y0 = H - overlay_h

        overlay_surf = pygame.Surface((W, overlay_h), pygame.SRCALPHA)
        overlay_surf.fill((15, 11, 31, 204))
        pygame.draw.line(
            overlay_surf, (100, 200, 255), (0, 0), (W, 0), 2
        )
        canvas.blit(overlay_surf, (0, y0))

        status = getattr(self, "reading_status", "idle")
        if status == "listening":
            color_dot = (50, 220, 50)
            status_text = "Listening"
            if int(time.time() * 2) % 2 == 0:
                color_dot = (20, 150, 20)
        elif status == "transcribing":
            color_dot = (255, 165, 0)
            status_text = "Transcribing..."
        else:
            color_dot = (120, 120, 120)
            status_text = "Idle"

        dot_x = W - 180
        dot_y = y0 + 22
        pygame.draw.circle(canvas, color_dot, (dot_x, dot_y), 6)
        font_status = pygame.font.SysFont("Arial", 16, bold=True)
        status_surf = font_status.render(
            status_text, True, (200, 200, 200)
        )
        canvas.blit(status_surf, (dot_x + 15, dot_y - 8))

        font_word = pygame.font.SysFont("Arial", 32, bold=False)
        font_word_bold = pygame.font.SysFont("Arial", 32, bold=True)
        margin_x = 45
        cursor_x = margin_x
        cursor_y = y0 + 30
        line_spacing = 45
        space_w, _ = font_word.size(" ")

        for idx, word in enumerate(self.reading_passage_words):
            if word == "\n":
                cursor_x = margin_x
                cursor_y += line_spacing
                continue
            state = (
                self.reading_word_states[idx]
                if idx < len(self.reading_word_states)
                else "unread"
            )
            current_font = (
                font_word_bold
                if idx == self.reading_current_word_idx
                else font_word
            )
            word_w, word_h = current_font.size(word)

            if cursor_x + word_w > W - margin_x:
                cursor_x = margin_x
                cursor_y += line_spacing

            if (
                self.reading_current_word_idx is not None
                and 0 <= self.reading_current_word_idx
                < len(self.reading_passage_words)
                and idx == self.reading_current_word_idx
            ):
                pad = 4
                rect = pygame.Rect(
                    cursor_x - pad, cursor_y - pad,
                    word_w + 2 * pad, word_h + 2 * pad,
                )
                pygame.draw.rect(
                    canvas, (255, 215, 0), rect, border_radius=4
                )
                word_surf = current_font.render(
                    word, True, (15, 11, 31)
                )
                canvas.blit(word_surf, (cursor_x, cursor_y))
            else:
                if state == "correct":
                    color = (50, 220, 50)
                    word_surf = current_font.render(word, True, color)
                    canvas.blit(word_surf, (cursor_x, cursor_y))
                    pygame.draw.line(
                        canvas, color,
                        (cursor_x, cursor_y + word_h + 2),
                        (cursor_x + word_w, cursor_y + word_h + 2),
                        2,
                    )
                elif state == "wrong":
                    color = (255, 80, 80)
                    word_surf = current_font.render(word, True, color)
                    canvas.blit(word_surf, (cursor_x, cursor_y))
                else:
                    color = (200, 200, 200)
                    word_surf = current_font.render(word, True, color)
                    canvas.blit(word_surf, (cursor_x, cursor_y))
            cursor_x += word_w + space_w

        if self.reading_last_wrong_heard:
            heard_text = self.reading_last_wrong_heard.get("heard", "")
            expected_text = self.reading_last_wrong_heard.get("expected", "")
            box_y = H - 85
            box_h = 60
            box_w = W - 80
            card_surf = pygame.Surface(
                (box_w, box_h), pygame.SRCALPHA
            )
            card_surf.fill((45, 15, 20, 180))
            pygame.draw.rect(
                card_surf, (255, 100, 100),
                (0, 0, box_w, box_h), 1, border_radius=6,
            )
            canvas.blit(card_surf, (40, box_y))
            font_feedback = pygame.font.SysFont("Arial", 20, bold=True)
            feedback_str = (
                f"Gigi heard: '{heard_text}'   |   "
                f"Try saying: '{expected_text}'"
            )
            feedback_surf = font_feedback.render(
                feedback_str, True, (120, 150, 255)
            )
            canvas.blit(feedback_surf, (60, box_y + 18))

    # --- Activity text, images, video, and guidance ---

    def display_text(self, text: str | None = None) -> None:
        """Display centered multiline text on a white base image.

        A nonempty string disables face animation and submits a text image
        through the normal display pipeline, so enabled overlays still apply.
        Empty input re-enables animation without immediately redrawing.

        Args:
            text: Newline-separated text, or ``None``/empty text to resume
                subsequent face animation.

        Returns:
            None.

        Raises:
            TypeError: If nonempty input is not a string.
            Exception: If backend text-image creation fails.

        Example:
            face.display_text("Hello!\\nLet's read together.")
            face.display_text()
        """
        if text:
            if IMAGE_OPTION == "pygame":
                font = pygame.font.Font(None, 36)
                image_width, image_height = self.screen_size
                background = pygame.Surface((image_width, image_height))
                background.fill((255, 255, 255))
                lines = text.split("\n")
                surfaces = [
                    font.render(line, True, (0, 0, 0))
                    for line in lines
                ]
                total_height = (
                    sum(surf.get_height() for surf in surfaces)
                    + (len(surfaces) - 1) * 8
                )
                current_y = (image_height - total_height) // 2
                for surf in surfaces:
                    text_x = (image_width - surf.get_width()) // 2
                    background.blit(surf, (text_x, current_y))
                    current_y += surf.get_height() + 8
                self.show_face = False
                self.display_face(background)
            elif IMAGE_OPTION == "cv":
                image_width, image_height = self.screen_size
                background = (
                    np.ones(
                        (image_height, image_width, 3), dtype=np.uint8
                    ) * 255
                )
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 1.5
                font_thickness = 2
                lines = text.split("\n")
                line_sizes = [
                    cv2.getTextSize(
                        line, font, font_scale, font_thickness
                    )
                    for line in lines
                ]
                total_height = (
                    sum(size[0][1] for size in line_sizes)
                    + (len(lines) - 1) * 15
                )
                current_y = (image_height - total_height) // 2
                for line, ((w, h), baseline) in zip(lines, line_sizes):
                    text_x = (image_width - w) // 2
                    current_y += h
                    cv2.putText(
                        background, line, (text_x, current_y), font,
                        font_scale, (0, 0, 0), font_thickness, cv2.LINE_AA,
                    )
                    current_y += 15
                self.show_face = False
                self.display_face(background)
        else:
            self.show_face = True

    def _resolve_image_path(self, filename: str) -> str | None:
        """Resolve an image using explicit, activity, then shared paths.

        Fallbacks use the final slash-separated filename component. This is
        asset lookup, not a security boundary or path-sandboxing operation.

        Args:
            filename: Explicit path or asset filename.

        Returns:
            First existing path in lookup order, or ``None``.

        Raises:
            TypeError: If filename is not a supported string path.
        """
        if not os.path.exists(filename):
            filename = self.activity_face_path + filename.split("/")[-1]
        if not os.path.exists(filename):
            filename = image_folder_path + filename.split("/")[-1]
        return filename if os.path.exists(filename) else None

    def preload_image(self, filename: str) -> None:
        """Decode an activity image without presenting it.

        The previous preload is cleared first. OpenCV images are converted to
        BGR, with transparent pixels composited over white. Pygame retains the
        Pillow image mode when creating its surface. Decode failures are logged,
        leaving ``preloaded_image`` unset.

        This method may be used by a worker to prepare a later main-thread
        presentation; concurrent preloads are not serialized.

        Args:
            filename: Explicit path or activity/shared asset filename.

        Returns:
            None.

        Raises:
            TypeError: If path resolution receives an unsupported filename.
        """
        self.preloaded_image = None
        path = self._resolve_image_path(filename)
        if not path:
            print(f"Image not found: {filename}")
            return
        try:
            pil_image = Image.open(path)
            if IMAGE_OPTION == "cv":
                if (
                    pil_image.mode in ("RGBA", "LA")
                    or (
                        pil_image.mode == "P"
                        and pil_image.info.get("transparency") is not None
                    )
                ):
                    rgba = pil_image.convert("RGBA")
                    alpha = rgba.split()[-1]
                    background = Image.new(
                        "RGB", rgba.size, (255, 255, 255)
                    )
                    background.paste(rgba, mask=alpha)
                    image = np.array(background)
                else:
                    image = np.array(pil_image.convert("RGB"))
                self.preloaded_image = cv2.cvtColor(
                    image, cv2.COLOR_RGB2BGR
                )
            elif IMAGE_OPTION == "pygame":
                mode, size, data = (
                    pil_image.mode, pil_image.size, pil_image.tobytes()
                )
                self.preloaded_image = pygame.image.fromstring(
                    data, size, mode
                )
            print(f"Image preloaded: {path}")
        except Exception as e:
            print(f"Image preload error: {e}")

    def display_image_file(self, filename: str | None = None) -> None:
        """Load and display an activity image, or restore the idle face.

        Successful image loading disables animation. Missing or undecodable
        images leave the current display unchanged. Empty input clears the
        preload, re-enables animation, and immediately submits the idle face.

        Args:
            filename: Explicit path or asset name; ``None`` restores idle.

        Returns:
            None.

        Raises:
            TypeError: If filename has an unsupported type.
            KeyError: If restoring idle references missing sprites.
        """
        if filename:
            self.preload_image(filename)
            if self.preloaded_image is not None:
                self.show_face = False
                self.display_face(self.preloaded_image)
        else:
            self.preloaded_image = None
            self.show_face = True
            idle_face = {part: ("idle", "1") for part in global_parts}
            face_image = self.set_face(idle_face)
            self.display_face(face_image)

    def display_video_file(self, filename: str | None = None) -> None:
        """Play an activity video fullscreen through mpv on robot hardware.

        Lookup follows explicit, activity, then shared paths. Playback is
        blocking and uses mpv's own window/audio output, rather than compositing
        frames into the face display. Non-robot calls or empty filenames only
        re-enable face animation.

        Robot installations require ``python-mpv`` and native libmpv, commonly
        installed with ``apt install mpv libmpv-dev`` and
        ``pip install python-mpv``.

        Args:
            filename: Explicit video path or activity/shared asset filename.

        Returns:
            None.

        Raises:
            RuntimeError: If a video exists but optional mpv support is missing.
            Exception: If mpv initialization or playback fails.
        """
        if filename and IS_ROBOT:
            if not os.path.exists(filename):
                filename = self.activity_face_path + filename.split("/")[-1]
            if not os.path.exists(filename):
                filename = image_folder_path + filename.split("/")[-1]
            if os.path.exists(filename):
                if MPV is None:
                    raise RuntimeError(
                        "Video playback requires python-mpv and native libmpv"
                    )
                player = MPV(fullscreen=True)
                player.play(filename)
                player.wait_for_playback()
        else:
            self.show_face = True

    def add_guidance(self, guidance: str | None = None) -> None:
        """Prepare guidance artwork and publish its enabled state.

        Valid artwork is decoded into the selected backend, stored as
        ``guidance_image``, and disables face animation. OpenCV transparency is
        composited over white. Empty or nonexistent paths disable guidance but
        do not automatically restore animation or clear the cached artwork.

        This method only prepares state: bottom-left guidance icon rendering
        is intentionally disabled in ``display_face``. Framework consumers may
        present the prepared guidance image separately.

        Args:
            guidance: Existing image path, or ``None`` to disable guidance.

        Returns:
            None.

        Raises:
            OSError: If an existing image cannot be decoded.
            Exception: If backend image conversion fails.
        """
        if guidance and os.path.exists(guidance):
            guidance_img = Image.open(guidance)
            pil_image = Image.open(guidance)

            if IMAGE_OPTION == "cv":
                if (
                    pil_image.mode in ("RGBA", "LA")
                    or (
                        pil_image.mode == "P"
                        and pil_image.info.get("transparency") is not None
                    )
                ):
                    rgba = pil_image.convert("RGBA")
                    alpha = rgba.split()[-1]
                    background = Image.new(
                        "RGB", rgba.size, (255, 255, 255)
                    )
                    background.paste(rgba, mask=alpha)
                    guidance_array = np.array(background)
                else:
                    guidance_array = np.array(pil_image.convert("RGB"))
                guidance_array = cv2.cvtColor(
                    guidance_array, cv2.COLOR_RGB2BGR
                )
            elif IMAGE_OPTION == "pygame":
                guidance_array = pygame.image.fromstring(
                    pil_image.tobytes(), pil_image.size, pil_image.mode
                )

            self.show_face = False
            self.guidance_image = guidance_array
            self.guidance_enabled = True
        else:
            self.guidance_enabled = False


# --- Manual display demonstration ---

if __name__ == "__main__":
    # Requires a graphical session and the configured character/demo assets.
    face = Face()
    face.initialize_character()
    # Additional examples:
    # face.generate_face(parts_selected=basic_sequences["look_right"])
    # face.generate_face(parts_selected=basic_sequences["smile"])
    # face.run_sequence()
    # combined, delay = face.combine_seuqences([
    #     (0.1, basic_sequences["talk"]),
    #     (0.5, basic_sequences["look_left"]),
    # ])
    face.set_activity(activity_name="Demo")
    face.display_image_file(filename="../Assets/Demo/face/cobot.jpg")
    face.display_text(text="Hello, I am Gigi!")
    if IMAGE_OPTION == "cv":
        cv2.waitKey(2000)
    elif IMAGE_OPTION == "pygame":
        pygame.time.wait(2000)
