"""Coordinate Gigi's expression, perception, motion, and conversational services.

``Character`` is the central robot orchestration hub, also exported as
``GigiRobot``. It connects Face, Speech, Viseme, Hearing, Vision, Movement,
Conversation, speaker identification, and InteractionLogger without replacing
their subsystem-specific APIs. Capability flags from ``gigi.core.config`` select
which services are constructed; disabled services are represented by ``None``.
Movement and speaker-model initialization failures are reported so the remaining
services can still be used.

Architecture:
    * Face renders character expressions, images, video, and visual feedback.
    * Speech produces/loads audio; Viseme produces synchronized mouth animation.
    * Hearing supplies transcription threads and accumulated microphone audio.
    * Vision supplies camera frames, face identities, and centered image offsets.
    * Movement reads normalized joint angles and commands torso/neck motors.
    * Conversation evaluates fluid-listening completion and generates replies.
    * SpeakerID matches recent audio against a persistent speaker database.
    * InteractionLogger records conversation, visual state, and activity variables.

Coordination is intentionally explicit. Public operations generally block until
their requested speech, movement, or listening work finishes. Audio playback,
image preloading, hearing, and speaker recognition may run in separate threads.
OpenCV event processing is kept in caller-side rendering loops where possible;
GUI-facing public methods should therefore be called from the main thread.

Gaze uses normalized motor coordinates rather than physical degrees. The camera
is torso-mounted, so horizontal image offsets are relative to the current torso
orientation. Optional calibration maps offsets into relative motor angles using
a radial-basis interpolator. Adding the current torso angle gives a room-relative
target, which is clipped to the operational torso range. Coordinated gaze shifts
use minimum-jerk torso/head trajectories; continuous tracking uses damped updates.

Dependencies include NumPy, SciPy, the Gigi subsystem modules, and their configured
hardware/software backends. OpenCV and pygame are used by the selected face
renderer. Speaker recognition uses either an RKNN accelerator or a CPU
Resemblyzer encoder; preprocessing still depends on Resemblyzer. Persistent
speaker data, gaze calibration, character assets, and egocentric locations are
resolved through configuration.

Example:
    >>> robot = GigiRobot(activity="story time", languages=["en"])
    >>> robot.run_character(audio_data={"file": None, "text": "Hello!"})
    >>> robot.listen_fluid(timeout=30)
    >>> robot.stop_character()

Examples require the configured subsystem dependencies and, when enabled,
compatible camera, microphone, audio output, display, and motor hardware.
"""

from gigi.core.config import (
    IS_ROBOT,
    HAS_FACE,
    HAS_SPEECH,
    HAS_HEARING,
    HAS_VISEME,
    HAS_VISION,
    HAS_MOVEMENT,
    HAS_CONVERSATION,
    USE_NPU_SPEAKER,
    PROJECT_ROOT,
    ASSETS_DIR,
    RESOURCES_DIR,
    CHARACTER_FOLDER,
    base_assets_path,
    FOLLOW_TORSO_OFFSET,
    FOLLOW_NECK_OFFSET,
    FOLLOW_EYES_OFFSET,
    OFFSET_TORSO_RATIO,
    OFFSET_NECK_RATIO,
    TORSO_FOLLOW_DURATION,
    NECK_FOLLOW_DURATION,
)
from gigi.expression.face_definitions import (
    CHARACTERS,
    BASIC_SEQUENCES,
    basic_sequences,
    global_parts,
)
from gigi.expression.face_display import Face
from gigi.expression.speech import Speech
from gigi.expression.visemes import Viseme
from gigi.expression.movement import Movement
from gigi.perception.hearing import Hearing
from gigi.perception.vision import Vision
from gigi.perception.speaker_id import VoiceEncoderRKNN, get_speaker_encoder
from gigi.core.conversation import Conversation
from gigi.core.logger import InteractionLogger
from gigi.hardware.calibration import load_lookat_calibration

import threading
import numpy as np
from scipy.interpolate import Rbf
from os.path import exists
import os
import tempfile
import json
import time
import random
from typing import Any, Callable


# --- Central coordination hub and initialization ---


class Character:
    """Own and coordinate the enabled services for one robot character.

    Subsystems retain responsibility for their own device access and low-level
    behavior. This class wires their references together, synchronizes expression
    and audio, supervises listening/tracking loops, and maintains remembered
    person locations.

    Args:
        character_name: Character asset identifier passed to Face.
        child: Whether Speech should use its child-voice configuration.
        gender: Voice gender selection passed to Speech.
        full_screen: Request fullscreen display when running on robot hardware.
        wakeup: Initialize the idle face and home enabled movement hardware.
        activity: Optional activity label, normalized by ``set_activity``.
        languages: Speech language identifiers. A fresh ``["en"]`` list is used
            when omitted; supplied sequences are copied.

    Attributes:
        face: Face service, or None when disabled.
        speech: Speech service, or None when disabled.
        viseme: Viseme service, or None when disabled.
        hearing: Hearing service, or None when disabled.
        vision: Vision service, or None when disabled.
        movement: Movement service, or None when disabled or initialization fails.
        conversation: Conversation service, or None when disabled.
        conv: Compatibility alias for ``conversation``.
        logger: InteractionLogger associated with this character.
        current_speaker: Most recently recognized speaker during listening.
        speaker_gaze_target: Speaker name pending caller-side gaze redirection.
        egocentric_db: Remembered person angles and observation timestamps.
        lookat_calibration: Optional offset-to-motor-angle calibration.
        show_camera_feed: Character-level permission to overlay camera frames.

    Raises:
        Exception: Unhandled subsystem construction or activity setup failures.
            Movement, calibration, location-file, and speaker initialization
            errors are reported locally instead of propagated.

    Example:
        >>> robot = Character(character_name="fuzzy", wakeup=True)
        >>> robot.set_activity("reading practice")
    """

    def __init__(
        self,
        character_name: str = "fuzzy",
        child: bool = False,
        gender: str | None = None,
        full_screen: bool = True,
        wakeup: bool = False,
        activity: str | None = None,
        languages: list[str] | None = None,
    ) -> None:
        """Construct services and establish their cross-subsystem references.

        Args:
            character_name: Face asset identifier.
            child: Select the child speech configuration.
            gender: Speech voice gender selection; None = the saved Guider-We
                persona (M = "male", F = "female").
            full_screen: Request fullscreen rendering on robot hardware.
            wakeup: Display idle expression and home movement during startup.
            activity: Initial activity label, or None.
            languages: Language identifiers copied into instance-owned storage.

        Returns:
            None.

        Raises:
            Exception: Errors from initialization steps not guarded locally.
        """
        self.languages = list(languages) if languages is not None else ['en']
        print("Initializing character ...")
        if HAS_FACE:
            self.face = Face(character=character_name, full_screen=IS_ROBOT and full_screen)
            if wakeup:
                self.face.generate_face(parts_selected=basic_sequences["idle"])
        else:
            self.face = None
        if gender is None:
            try:
                from gigi.guide.persona import saved_gender

                gender = saved_gender()
            except Exception:
                gender = 'female'
        if HAS_SPEECH:
            self.speech = Speech(child=child, gender=gender, languages=self.languages)
        else:
            self.speech = None
        if HAS_VISEME:
            self.viseme = Viseme(face=self.face, speech=self.speech)
            self.viseme.character = self
        else:
            self.viseme = None

        if HAS_HEARING:
            self.hearing = Hearing()
            self.hearing.face = self.face
        else:
            self.hearing = None
        if HAS_VISION:
            self.vision = Vision()
            self.vision.face = self.face
            self.vision.gigi = self
            if self.face:
                self.face.vision = self.vision
                self.face.gigi = self
        else:
            self.vision = None

        if HAS_MOVEMENT:
            try:
                # Guider-We: motors stay still at start unless the activity asks
                # for a wake-up (no homing of every servo on each start).
                self.movement = Movement(auto_home=False)
                if wakeup:
                    self.movement.home_position()
            except Exception as e:
                import traceback
                print(f"[Movement init failed]: {e}")
                traceback.print_exc()
                self.movement = None
        else:
            self.movement = None

        if HAS_CONVERSATION:
            self.conversation = Conversation()
            self.conversation.character = self
            self.conv = self.conversation
        else:
            self.conversation = None
            self.conv = None

        self.current_speaker: str | None = None
        self.activity_log: list[dict[str, Any]] = []
        self.logger = InteractionLogger(self)
        self.show_camera_feed = True

        self.lookat_calibration: dict[Any, Any] | None = None
        self._rbf_cache: dict[Any, Any] = {}
        if self.face and self.movement and self.vision:
            try:
                cal = load_lookat_calibration()
                if cal:
                    self.lookat_calibration = cal
            except Exception as e:
                print(f"[Robot] Warning: Could not load lookat calibration: {e}")
                self.lookat_calibration = None

        self.set_activity(activity_name=activity)

        self.egocentric_db: dict[str, dict[str, Any]] = {}
        if exists(CHARACTER_FOLDER + "egocentric_locations.json"):
            try:
                with open(CHARACTER_FOLDER + "egocentric_locations.json", "r") as f:
                    self.egocentric_db = json.load(f)
                print(f"Loaded {len(self.egocentric_db)} egocentric location entries.")
            except Exception as e:
                print(f"Error loading egocentric locations: {e}")

        # Speaker components are optional and initialized only with hearing.
        # Recognition itself runs later, in a listening-session worker.
        self.speaker_gaze_target: str | None = None
        self.voice_encoder: Any = None
        self.speaker_db: Any = None

        self.use_npu_speaker = USE_NPU_SPEAKER

        if HAS_HEARING:
            try:
                try:
                    from gigi.perception.speaker_id import SpeakerDatabase
                except ImportError:
                    SpeakerDatabase = None
                db_path = str(RESOURCES_DIR / "speaker_db.pkl")
                if SpeakerDatabase:
                    self.speaker_db = SpeakerDatabase(db_path=db_path)

                # An unavailable accelerator must not prevent CPU recognition.
                if self.use_npu_speaker:
                    try:
                        self.voice_encoder = VoiceEncoderRKNN()
                        print("[OK] NPU-accelerated Speaker Recognition VoiceEncoder initialized.")
                    except Exception as npu_err:
                        print(f"Warning: Failed to load NPU speaker encoder ({npu_err}). Falling back to CPU.")
                        self.use_npu_speaker = False

                if not self.use_npu_speaker:
                    from resemblyzer import VoiceEncoder
                    print("Loading CPU speaker recognition model in Character...")
                    self.voice_encoder = VoiceEncoder()
                    print("[OK] CPU Speaker recognition components initialized.")

            except Exception as e:
                print(f"Warning: Could not load speaker recognition: {e}")

        time.sleep(1)  # Allow subsystem startup work to settle before use.
        print("Done initializing character!")

    def set_activity(self, activity_name: str | None = None) -> None:
        """Set the activity label used by expression and speech resources.

        Spaces and hyphens become underscores so activity names match asset
        naming conventions. Falsy input clears the activity.

        Args:
            activity_name: Human-readable activity name, or None.

        Returns:
            None.

        Raises:
            AttributeError: A truthy activity name does not support ``replace``.
            Exception: An enabled subsystem rejects its activity configuration.
        """
        if activity_name:
            self.activity_name = activity_name.replace(" ", "_").replace("-", "_")
        else:
            self.activity_name = None
        print("DEBUG: ", self.activity_name)
        if self.face:
            self.face.set_activity(activity_name=self.activity_name)
        if self.speech:
            self.speech.set_activity(activity_name=self.activity_name)

    # --- Coordinated expression, audio, and visual presentation ---

    def run_character(
        self,
        face_data: dict[str, Any] | None = None,
        audio_data: dict[str, Any] | None = None,
        viseme_data: dict[str, Any] | None = None,
        movement_data: dict[str, Any] | None = None,
        caption_data: dict[str, Any] | None = None,
        image_data: dict[str, Any] | None = None,
        video_data: dict[str, Any] | None = None,
        restore_face: bool = True,
    ) -> None:
        """Run an expression/presentation request and wait for its worker threads.

        Spoken text is logged and checked for remembered person names before
        presentation. Images are preloaded concurrently with synchronous audio
        preparation. Viseme requests take precedence over plain audio requests;
        video presentation takes precedence over a newly preloaded image.

        When speech and visemes are available, audio is prepared before playback.
        A shared timestamp aligns animation with playback, adjusted by Viseme's
        ``sync_offset``. While a still image is displayed, speech completes
        without mouth animation. Face restoration is controlled separately.

        Args:
            face_data: Optional ``parts`` or named ``sequence`` plus optional
                ``guidance`` for the face.
            audio_data: Speech payload containing ``file`` and ``text``.
            viseme_data: Speech/viseme payload containing ``file`` and ``text``.
                Subsystems determine whether either value may be None.
            movement_data: Motor payload passed unchanged to
                ``Movement.movement_thread``.
            caption_data: Reserved compatibility parameter; not consumed here.
            image_data: Image payload with ``filename`` and optional ``duration``
                in seconds, defaulting to 1.5 without speech.
            video_data: Video payload containing ``filename``.
            restore_face: Whether to restore/render the character face after the
                image/video presentation stage.

        Returns:
            None.

        Raises:
            KeyError: A supplied payload lacks a required key or sequence name.
            Exception: A subsystem operation or thread setup fails. Exceptions
                raised inside worker threads follow those threads' own handling.

        Example:
            >>> robot.run_character(
            ...     viseme_data={"file": None, "text": "Welcome!"},
            ...     face_data={"sequence": "idle"},
            ... )
        """
        # Name matching uses word boundaries to avoid matching substrings such
        # as a short person's name embedded in an unrelated longer word.
        text_to_check = None
        if viseme_data and viseme_data.get('text'):
            text_to_check = viseme_data['text']
        elif audio_data and audio_data.get('text'):
            text_to_check = audio_data['text']

        if text_to_check:
            if not hasattr(self, 'activity_log'):
                self.activity_log = []
            if not self.activity_log or self.activity_log[-1].get('text') != text_to_check:
                self.activity_log.append({
                    "speaker": "Gigi",
                    "text": text_to_check,
                    "timestamp": time.time()
                })
                if hasattr(self, 'logger'):
                    self.logger.log_conversation("Gigi", text_to_check)

            import re
            matched_name = None
            for name in self.egocentric_db.keys():
                if re.search(r'\b' + re.escape(name) + r'\b', text_to_check, re.IGNORECASE):
                    matched_name = name
                    break
            if matched_name:
                print(f"[Gaze Redirection] Matched '{matched_name}' in spoken text: '{text_to_check}'. Redirecting gaze.")
                self.lookat_person(matched_name)

        speech_thread = None
        movement_thread = None
        viseme_sequence = None

        # Loading can overlap TTS, but GUI display stays on the calling thread.
        preload_thread = None
        if self.face and image_data:
            preload_thread = threading.Thread(
                target=self.face.preload_image,
                args=(image_data['filename'],),
                daemon=True
            )
            preload_thread.start()

        # Pre-generate audio so the playback thread's timestamp reflects playback
        # startup rather than an unpredictable TTS/loading delay.
        start_time_container = None
        stop_event = None
        if viseme_data and self.speech and self.viseme:
            audio_file = self.speech.update_audio_objects(
                file=viseme_data['file'], text=viseme_data['text']
            )
            viseme_sequence = self.viseme.generate_viseme_sequence(
                file=viseme_data['file'], text=viseme_data['text']
            )
            start_time_container = [None]
            stop_event = threading.Event()
            speech_thread = self.speech.play_audio_thread(
                file=audio_file,
                stop_event=stop_event,
                start_time_container=start_time_container,
                stop_condition="audio"
            )
        elif viseme_data and self.speech:
            speech_thread = self.speech.audio_thread(
                file=viseme_data['file'], text=viseme_data['text']
            )
        elif audio_data and self.speech:
            speech_thread = self.speech.audio_thread(
                file=audio_data['file'], text=audio_data['text']
            )

        if movement_data and self.movement:
            movement_thread = self.movement.movement_thread(motor_data=movement_data)
            movement_thread.start()

        if preload_thread:
            preload_thread.join()
        if self.face and video_data:
            self.face.display_video_file(filename=video_data['filename'])
        elif self.face and image_data and self.face.preloaded_image is not None:
            self.face.show_face = False
            self.face.display_face(self.face.preloaded_image)
            if speech_thread:
                speech_thread.start()
                self._join_with_cv_loop(speech_thread)
                speech_thread = None
                viseme_sequence = None
                face_data = None
            else:
                self._cv_wait(image_data.get('duration', 1.5))
        elif self.face and not self.face.show_face:
            # Keep an already displayed image onscreen throughout speech.
            if speech_thread:
                speech_thread.start()
                self._join_with_cv_loop(speech_thread)
                speech_thread = None
                viseme_sequence = None
                face_data = None

        if self.face and restore_face:
            self.face.display_image_file(filename=None)
            face_parts = []
            if face_data:
                if 'parts' in face_data:
                    face_parts.append([0.5, face_data['parts']])
                elif 'sequence' in face_data:
                    face_parts.append([0.5, basic_sequences[face_data['sequence']]])
                if 'guidance' in face_data:
                    self.face.guidance = face_data['guidance']
            if viseme_sequence is not None:
                face_parts.append([self.speech.sample_rate, viseme_sequence])
            if len(face_parts) > 0:
                face_sequence, min_delay = self.face.combine_sequences(sequences=face_parts)
                if speech_thread:
                    speech_thread.start()
                    if start_time_container is not None:
                        # A bounded wait prevents an absent playback timestamp
                        # from blocking animation startup indefinitely.
                        wait_start = time.time()
                        while (
                            start_time_container[0] is None
                            and speech_thread.is_alive()
                            and (time.time() - wait_start < 3.0)
                        ):
                            time.sleep(0.001)

                start_time = start_time_container[0] if start_time_container is not None else None
                sync_offset = (
                    getattr(self.viseme, 'sync_offset', 0.0)
                    if getattr(self, 'viseme', None) is not None else 0.0
                )

                self.face.generate_face(
                    parts_selected=face_sequence,
                    stop_event=stop_event,
                    stop_condition=None,
                    delay=min_delay,
                    start_time=(start_time - sync_offset) if start_time is not None else None
                )
            elif speech_thread:
                speech_thread.start()
        elif speech_thread:
            speech_thread.start()

        if speech_thread:
            self._join_with_cv_loop(speech_thread)
        if movement_thread:
            movement_thread.join()

    # --- Caller-side rendering and lifecycle helpers ---

    def _cv_wait(self, seconds: float) -> None:
        """Wait while servicing an active OpenCV character display.

        Rendering and event polling occur only for the OpenCV backend while
        ``show_face`` is true. A closed/inactive display or a GUI error falls
        back to sleeping for the remaining interval.

        Args:
            seconds: Wait duration in seconds; must be valid for ``time.sleep``.

        Returns:
            None.

        Raises:
            ImportError: OpenCV is unavailable when its renderer is active.
            ValueError: An invalid sleep duration reaches ``time.sleep``.
        """
        if self.face and self.face.IMAGE_OPTION == "cv" and getattr(self.face, 'show_face', True):
            import cv2
            end = time.time() + seconds
            while time.time() < end:
                if not getattr(self.face, 'show_face', True):
                    time.sleep(max(0.0, end - time.time()))
                    break
                try:
                    self._main_thread_render()
                    with self.face.lock:
                        cv2.waitKey(1)
                    time.sleep(0.03)
                except Exception as e:
                    print(f"[Character] Warning: Error during _cv_wait waitKey: {e}")
                    time.sleep(max(0.0, end - time.time()))
                    break
        else:
            time.sleep(seconds)

    def _join_with_cv_loop(self, thread: threading.Thread) -> None:
        """Wait for a started thread without starving an active OpenCV display.

        Call from the GUI/main thread. Display updates and ``waitKey`` run while
        the worker is alive. If the face is inactive or GUI servicing fails, a
        normal blocking join completes the wait.

        Args:
            thread: Already-started worker thread to join.

        Returns:
            None.

        Raises:
            RuntimeError: Joining the current thread or an unstarted thread.
            ImportError: OpenCV is unavailable when its renderer is active.
        """
        if self.face and self.face.IMAGE_OPTION == "cv" and getattr(self.face, 'show_face', True):
            import cv2
            while thread.is_alive():
                if not getattr(self.face, 'show_face', True):
                    thread.join()
                    return
                try:
                    self._main_thread_render()
                    with self.face.lock:
                        cv2.waitKey(1)
                    time.sleep(0.03)
                except Exception as e:
                    print(f"[Character] Warning: Error during _join_with_cv_loop waitKey: {e}")
                    thread.join()
                    return
        thread.join()

    def _main_thread_render(self) -> None:
        """Present the latest face image when dirty or showing a live camera feed.

        Face update counters avoid redundant static redraws. A permitted camera
        overlay forces redraws so fresh video can appear even when the underlying
        expression has not changed. This helper does not poll GUI events.

        Returns:
            None.

        Raises:
            Exception: The face backend fails to display the available image.
        """
        if self.face and self.face.IMAGE_OPTION == "cv":
            show_feed = (
                getattr(self.face, 'show_camera_feed', False)
                and getattr(self, 'show_camera_feed', True)
            )
            if show_feed or (
                getattr(self.face, 'face_update_counter', 0)
                > getattr(self.face, 'last_rendered_counter', 0)
            ):
                last_img = getattr(self.face, 'last_face_image', None)
                if last_img is not None:
                    self.face.display_face(last_img)
                    self.face.last_rendered_counter = self.face.face_update_counter

    def stop_character(self) -> None:
        """Stop the vision/face services and assign buffered logs to a session.

        If logging never resolved a user, buffered events are attached to a
        ``"Friend"`` session for the current activity. This is not a general
        cancellation mechanism for independently running listening or motion
        operations; callers must arrange their cancellation separately.

        Returns:
            None.

        Raises:
            Exception: Vision, face shutdown, or logger session setup fails.
        """
        if getattr(self, 'movement', None) is not None:
            try:
                self.movement.release()
            except Exception as e:
                print(f"[Character] Warning: Error releasing movement: {e}")
        if self.vision:
            if self.vision.stop_event:
                self.vision.stop_vision()
        if self.face:
            self.face.stop_face()
        if hasattr(self, 'logger') and not self.logger.is_initialized:
            if (
                self.logger.conversation_buffer
                or self.logger.visuals_buffer
                or self.logger.variables_buffer
            ):
                self.logger.initialize_session("Friend", self.activity_name)

    # --- Gaze coordinate mapping ---

    def lookat_coordinate(self, offset: float = 0.0, verbose: bool = True) -> float:
        """Map a horizontal camera offset to a clipped room-relative gaze angle.

        Calibration keys are normalized neck positions measured at torso zero;
        values contain image offsets ``[x, y]``. A one-dimensional SciPy RBF with
        ``smooth=0.05`` maps horizontal offset to relative motor angle. Without
        calibration, ``relative_angle = 2 * offset`` approximates the mapping.

        Because the camera is mounted on the torso, the absolute target is
        ``current_torso + relative_angle``, not the current head angle plus the
        offset. The result is clipped to ``[-0.9, 0.9]``. Calibration samples and
        inputs are expected to be finite and compatible with SciPy interpolation.

        Args:
            offset: Centered horizontal image coordinate, ordinarily near
                ``[-0.5, 0.5]``.
            verbose: Print mapping diagnostics when true.

        Returns:
            Clipped normalized room-relative target angle.

        Raises:
            ValueError: Calibration values cannot be converted/interpolated.
            TypeError: Offset or calibration data has an incompatible type.
            Exception: Motor-state reading or SciPy interpolation fails.

        Example:
            >>> angle = robot.lookat_coordinate(offset=0.1, verbose=False)
            >>> robot.lookat_behavior(target_coor=angle)
        """
        T_c = self.movement.calc_normalized_angle(motor="torso") if self.movement else 0.0

        if verbose:
            print(f"\n[LookAt Path] Input Face Offset (centered x-coord): {offset:.4f}")
            print(f"[LookAt Path] Current Torso Angle: {T_c:.4f}")

        if self.lookat_calibration:
            vision_coor = np.array([
                float(i[0]) for i in list(self.lookat_calibration.values())
            ])
            motor_coor = np.array([
                float(i) for i in list(self.lookat_calibration.keys())
            ])

            # Smoothing regularizes the empirical mapping rather than requiring
            # exact passage through every noisy calibration sample.
            if not hasattr(self, '_rbf_cache'):
                self._rbf_cache = {}
            cache_key = ("torso", len(vision_coor))
            signature = (tuple(vision_coor), tuple(motor_coor))
            cached = self._rbf_cache.get(cache_key)
            if cached is None or cached[0] != signature:
                rbf_interpolator = Rbf(vision_coor, motor_coor, smooth=0.05)
                self._rbf_cache[cache_key] = (signature, rbf_interpolator)
            else:
                rbf_interpolator = cached[1]
            relative_angle = float(rbf_interpolator(offset))
            if verbose:
                print(f"[LookAt Path] Calibrated relative angle (mapped): {relative_angle:.4f}")

            target_gaze_angle = T_c + relative_angle
        else:
            relative_angle = offset * 2.0
            if verbose:
                print(f"[LookAt Path] Uncalibrated relative angle (fallback): {relative_angle:.4f}")
            target_gaze_angle = T_c + relative_angle

        target_gaze_angle = np.clip(target_gaze_angle, -0.9, 0.9)
        if verbose:
            print(f"[LookAt Path] Target Torso Angle: {target_gaze_angle:.4f}")
        return target_gaze_angle

    # --- Listening sessions and speaker identification ---

    def listen_backchannel(
        self, timeout: float = 15, show_camera_feed: bool = True
    ) -> None:
        """Listen with blinking, gaze feedback, and background speaker matching.

        Requires Hearing and Face; otherwise this method does nothing. The audio
        buffer and speaker state are reset, vision is started if necessary, and
        a timer signals the shared hearing stop event. The caller-side loop
        services expressions, optional face tracking, and GUI events.

        Recognition publishes a speaker name for caller-side gaze redirection,
        avoiding motion/rendering inside the recognition worker. On exit, vision
        started here is stopped, recognition is signaled and briefly joined, and
        hearing is joined. The latest transcript is recorded and logged.

        Args:
            timeout: Seconds before signaling the hearing stop event.
            show_camera_feed: Request camera display/overlay during listening.

        Returns:
            None. Transcripts remain available on ``self.hearing.texts``.

        Raises:
            Exception: Hearing/vision setup, gaze operations, teardown, or
                transcription logging fails.
        """
        if self.hearing and self.face:
            self.speaker_gaze_target = None
            self.current_speaker = None
            self.hearing.clear_audio_buffer()
            stop_event = threading.Event()

            was_vision_running = self.vision.running if self.vision else False
            if self.vision and not self.vision.running:
                self.vision.run_vision(show_window=show_camera_feed)
            if self.face and show_camera_feed:
                self.face.show_camera_feed = True

            recognition_stop = threading.Event()
            rec_thread = threading.Thread(
                target=self._speaker_recognition_worker,
                args=(recognition_stop,),
                daemon=True
            )
            rec_thread.start()

            timer = threading.Timer(timeout, stop_event.set)
            hearing_thread = None
            try:
                timer.start()
                hearing_thread = self.hearing.hearing_thread(stop_event=stop_event)
                hearing_thread.start()
                next_blink_time = time.time() + random.uniform(3.0, 6.0)
                next_eye_move_time = time.time() + random.uniform(2.0, 5.0)
                while not stop_event.is_set():
                    if self.speaker_gaze_target is not None:
                        target_name = self.speaker_gaze_target
                        self.speaker_gaze_target = None
                        self.lookat_person(target_name)

                    if (
                        self.vision and self.vision.running
                        and not getattr(self, 'disable_face_tracking', False)
                    ):
                        last_data = self.vision.get_last_data()
                        if last_data:
                            face_info = next(iter(last_data.values()))
                            offset_x = face_info.get('offset', [0.0, 0.0])[0]
                            T_c = (
                                self.movement.calc_normalized_angle(motor="torso")
                                if self.movement else 0.0
                            )
                            N_c = (
                                self.movement.calc_normalized_angle(motor="neck")
                                if self.movement else 0.0
                            )
                            T_target = self.lookat_coordinate(offset=offset_x, verbose=False)
                            relative_angle = T_target - T_c
                            # Move the torso partway toward the camera target;
                            # the neck accounts for the residual after that move.
                            delta_T = relative_angle * 0.15
                            T_next = np.clip(T_c + delta_T, -0.9, 0.9)
                            N_target = relative_angle - (T_next - T_c)
                            delta_N = (N_target - N_c) * 0.35
                            N_next = np.clip(N_c + delta_N, -0.9, 0.9)
                            if self.movement:
                                self.movement.move_motors({"torso": T_next, "neck": N_next})

                    if getattr(self, 'disable_face_tracking', False):
                        if time.time() >= next_eye_move_time:
                            eye_dir = random.choice([
                                "look_left", "look_right", "look_up", "look_down", "idle"
                            ])
                            if eye_dir in basic_sequences:
                                self.face.generate_face(
                                    parts_selected=basic_sequences[eye_dir],
                                    stop_event=stop_event,
                                    delay=0.1
                                )
                            next_eye_move_time = time.time() + random.uniform(2.0, 5.0)

                    if time.time() >= next_blink_time:
                        self.face.generate_face(
                            parts_selected=basic_sequences["blink"],
                            stop_event=stop_event,
                            delay=0.08
                        )
                        next_blink_time = time.time() + random.uniform(3.0, 6.0)
                    else:
                        if self.face.IMAGE_OPTION == "cv" and getattr(self.face, 'show_face', True):
                            import cv2
                            try:
                                self._main_thread_render()
                                with self.face.lock:
                                    cv2.waitKey(1)
                                time.sleep(0.02)
                            except Exception as e:
                                time.sleep(0.02)
                        else:
                            # Non-OpenCV backends may need explicit redraws for
                            # camera overlays or hearing-feedback indicators.
                            if (
                                getattr(self.face, 'show_camera_feed', False)
                                or getattr(self.face, 'feedback_state', None) is not None
                            ) and getattr(self.face, 'last_face_image', None) is not None:
                                self.face.display_face(self.face.last_face_image)
                            time.sleep(0.05)
            finally:
                timer.cancel()
                stop_event.set()
                if self.vision and not was_vision_running:
                    self.vision.stop_vision()
                if self.face:
                    self.face.show_camera_feed = False
                recognition_stop.set()
                rec_thread.join(timeout=1.0)
                if hearing_thread is not None and hearing_thread.ident is not None:
                    hearing_thread.join()

                if self.current_speaker and self.hearing.texts:
                    final_text = self.hearing.texts[-1]
                    if self.speaker_db:
                        self.speaker_db.add_transcription_record(self.current_speaker, final_text)

                if self.hearing.texts:
                    final_text = self.hearing.texts[-1]
                    if not hasattr(self, 'activity_log'):
                        self.activity_log = []
                    self.activity_log.append({
                        "speaker": self.current_speaker or "Unknown",
                        "text": final_text,
                        "timestamp": time.time()
                    })
                    if hasattr(self, 'logger'):
                        self.logger.log_conversation(self.current_speaker or "User", final_text)

    def listen_fluid(
        self,
        timeout: float = 30,
        n_transcripts: int = 2,
        check_callback: Callable[[str], bool] | None = None,
        run_speaker_recognition: bool = True,
        show_camera_feed: bool = True,
        silence_duration: float = 5.0,
    ) -> None:
        """Listen until Hearing's fluid-completion logic or the timeout stops it.

        Session states are setup, active listening/feedback, and teardown:

        1. Reset audio and speaker state; start vision only if not already running.
        2. Start optional recognition and a timeout timer. Pass a completion
           predicate, transcript count, and silence duration to Hearing.
        3. While the shared stop event is unset, process pending speaker gaze,
           track faces when enabled, animate blinks, and service the display.
        4. Stop session-owned vision and recognition, join hearing, and record
           the latest transcript with its recognized or fallback speaker label.

        Hearing owns transcription accumulation, silence detection, and callback
        invocation. With no supplied callback, Conversation's
        ``check_fluid_done`` is used if available; otherwise a predicate that
        always returns false leaves completion to Hearing's other stop rules.

        Args:
            timeout: Seconds before the shared stop event is signaled.
            n_transcripts: Transcript-count setting passed unchanged to Hearing.
            check_callback: Predicate accepting transcript text and returning
                whether the answer is complete.
            run_speaker_recognition: Enable the background speaker worker.
            show_camera_feed: Request camera display/overlay during listening.
            silence_duration: Silence threshold in seconds passed to Hearing.

        Returns:
            None. Inspect ``self.hearing.texts`` for available transcriptions.
            Does nothing unless Hearing and Face are enabled.

        Raises:
            Exception: Subsystem setup, gaze, completion evaluation, teardown, or
                logging fails according to the owning subsystem's behavior.

        Example:
            >>> robot.listen_fluid(
            ...     timeout=20,
            ...     check_callback=lambda text: "finished" in text.lower(),
            ...     run_speaker_recognition=False,
            ... )
        """
        if self.hearing and self.face:
            self.speaker_gaze_target = None
            self.current_speaker = None
            self.hearing.clear_audio_buffer()
            stop_event = threading.Event()

            was_vision_running = self.vision.running if self.vision else False
            if self.vision and not self.vision.running:
                self.vision.run_vision(show_window=show_camera_feed)
            if self.face and show_camera_feed:
                self.face.show_camera_feed = True

            rec_thread = None
            if run_speaker_recognition:
                recognition_stop = threading.Event()
                rec_thread = threading.Thread(
                    target=self._speaker_recognition_worker,
                    args=(recognition_stop,),
                    daemon=True
                )
                rec_thread.start()

            timer = threading.Timer(timeout, stop_event.set)
            hearing_thread = None
            try:
                timer.start()

                cb = check_callback
                if cb is None:
                    if self.conversation:
                        def default_check_callback(text: str) -> bool:
                            """Delegate completion evaluation to Conversation.

                            Args:
                                text: Transcript supplied by Hearing.

                            Returns:
                                Conversation's fluid-answer completion decision.

                            Raises:
                                Exception: Conversation evaluation fails.
                            """
                            return self.conversation.check_fluid_done(text)
                        cb = default_check_callback
                    else:
                        def dummy_callback(text: str) -> bool:
                            """Leave semantic completion disabled without Conversation.

                            Args:
                                text: Transcript supplied by Hearing; unused.

                            Returns:
                                False.
                            """
                            return False
                        cb = dummy_callback

                hearing_thread = self.hearing.hearing_fluid_thread(
                    stop_event=stop_event,
                    check_callback=cb,
                    n_transcripts=n_transcripts,
                    silence_duration=silence_duration
                )
                hearing_thread.start()

                next_blink_time = time.time() + random.uniform(3.0, 6.0)
                next_eye_move_time = time.time() + random.uniform(2.0, 5.0)
                while not stop_event.is_set():
                    if self.speaker_gaze_target is not None:
                        target_name = self.speaker_gaze_target
                        self.speaker_gaze_target = None
                        self.lookat_person(target_name)

                    if (
                        self.vision and self.vision.running
                        and not getattr(self, 'disable_face_tracking', False)
                    ):
                        last_data = self.vision.get_last_data()
                        if last_data:
                            face_info = next(iter(last_data.values()))
                            offset_x = face_info.get('offset', [0.0, 0.0])[0]
                            T_c = (
                                self.movement.calc_normalized_angle(motor="torso")
                                if self.movement else 0.0
                            )
                            N_c = (
                                self.movement.calc_normalized_angle(motor="neck")
                                if self.movement else 0.0
                            )
                            T_target = self.lookat_coordinate(offset=offset_x, verbose=False)
                            relative_angle = T_target - T_c
                            # The neck responds faster than the camera-carrying
                            # torso, then follows the torso's progressive alignment.
                            delta_T = relative_angle * 0.15
                            T_next = np.clip(T_c + delta_T, -0.9, 0.9)
                            N_target = relative_angle - (T_next - T_c)
                            delta_N = (N_target - N_c) * 0.35
                            N_next = np.clip(N_c + delta_N, -0.9, 0.9)
                            if self.movement:
                                self.movement.move_motors({"torso": T_next, "neck": N_next})

                    if getattr(self, 'disable_face_tracking', False):
                        if time.time() >= next_eye_move_time:
                            eye_dir = random.choice([
                                "look_left", "look_right", "look_up", "look_down", "idle"
                            ])
                            if eye_dir in basic_sequences:
                                self.face.generate_face(
                                    parts_selected=basic_sequences[eye_dir],
                                    stop_event=stop_event,
                                    delay=0.1
                                )
                            next_eye_move_time = time.time() + random.uniform(2.0, 5.0)

                    if time.time() >= next_blink_time:
                        self.face.generate_face(
                            parts_selected=basic_sequences["blink"],
                            stop_event=stop_event,
                            delay=0.08
                        )
                        next_blink_time = time.time() + random.uniform(3.0, 6.0)
                    else:
                        if self.face.IMAGE_OPTION == "cv" and getattr(self.face, 'show_face', True):
                            import cv2
                            try:
                                self._main_thread_render()
                                with self.face.lock:
                                    cv2.waitKey(1)
                                time.sleep(0.02)
                            except Exception as e:
                                time.sleep(0.02)
                        else:
                            if (
                                getattr(self.face, 'show_camera_feed', False)
                                or getattr(self.face, 'feedback_state', None) is not None
                            ) and getattr(self.face, 'last_face_image', None) is not None:
                                self.face.display_face(self.face.last_face_image)
                            time.sleep(0.05)
            finally:
                timer.cancel()
                stop_event.set()
                if self.vision and not was_vision_running:
                    self.vision.stop_vision()
                if self.face:
                    self.face.show_camera_feed = False
                if rec_thread is not None:
                    recognition_stop.set()
                    rec_thread.join(timeout=1.0)
                if hearing_thread is not None and hearing_thread.ident is not None:
                    hearing_thread.join()

                if self.current_speaker and self.hearing.texts:
                    final_text = self.hearing.texts[-1]
                    if self.speaker_db:
                        self.speaker_db.add_transcription_record(self.current_speaker, final_text)

                if self.hearing.texts:
                    final_text = self.hearing.texts[-1]
                    if not hasattr(self, 'activity_log'):
                        self.activity_log = []
                    self.activity_log.append({
                        "speaker": self.current_speaker or "Unknown",
                        "text": final_text,
                        "timestamp": time.time()
                    })
                    if hasattr(self, 'logger'):
                        self.logger.log_conversation(self.current_speaker or "User", final_text)

    def _speaker_recognition_worker(self, stop_event: threading.Event) -> None:
        """Periodically match recent microphone audio against the speaker database.

        At one-second intervals, process only buffers whose sample count changed.
        Require at least 16,000 samples and embed at most the last 48,000 samples
        (three seconds at the expected 16 kHz input rate). This bounds embedding
        input size, though retrieving the full buffer remains Hearing's concern.

        Matches at threshold 0.75 update ``current_speaker``. A changed recognized
        name is published through ``speaker_gaze_target`` for the caller to act
        on; this worker does not directly command motors or render the face.
        Unmatched audio leaves the last recognized speaker unchanged.

        Args:
            stop_event: Signal requesting termination after the current wait or
                recognition operation.

        Returns:
            None. Returns immediately without an encoder or speaker database.

        Raises:
            ImportError: Resemblyzer preprocessing is unavailable. Per-iteration
                preprocessing/embedding/matching failures are printed and retried.
            Exception: Audio retrieval fails outside the recognition try block.
        """
        if not self.voice_encoder or not self.speaker_db:
            return
        if getattr(self, "disable_speaker_recognition", False):
            return                       # Guide Mode: not needed, saves CPU

        import numpy as np
        from resemblyzer import preprocess_wav

        print("[Speaker Recognition] Thread started.")
        last_recognized_name = None
        last_processed_len = 0

        while not stop_event.is_set():
            time.sleep(1.0)

            if stop_event.is_set() or not self.hearing:
                break

            raw_audio = self.hearing.get_full_audio()
            if raw_audio is None or len(raw_audio) < 16000:
                continue

            if len(raw_audio) == last_processed_len:
                continue
            last_processed_len = len(raw_audio)

            try:
                raw_audio_slice = raw_audio[-48000:] if len(raw_audio) > 48000 else raw_audio

                wav = preprocess_wav(raw_audio_slice)
                embedding = self.voice_encoder.embed_utterance(wav)

                name, similarity = self.speaker_db.identify_speaker(embedding, threshold=0.75)
                if name:
                    self.current_speaker = name
                    if name != last_recognized_name:
                        print(f"[Speaker Recognition] Identified '{name}' (similarity: {similarity:.3f})")
                        last_recognized_name = name
                        self.speaker_gaze_target = name
            except Exception as e:
                print(f"[Speaker Recognition] Error: {e}")
        print("[Speaker Recognition] Thread stopped.")

    # --- Idle expression and coordinated gaze motion ---

    def idle(self, duration: float = -1.0) -> None:
        """Repeatedly blink for a positive duration or indefinitely otherwise.

        Args:
            duration: Seconds to idle. Zero and negative values mean no automatic
                end, preserving the existing sentinel behavior.

        Returns:
            None. Does nothing if Face is disabled.

        Raises:
            Exception: Face sequence generation or timer startup fails.
        """
        if self.face:
            stop_event = threading.Event()
            end_time = time.time() + duration if duration > 0 else float('inf')
            timer = None
            try:
                if duration > 0:
                    timer = threading.Timer(duration, stop_event.set)
                    timer.start()
                while not stop_event.is_set() and time.time() < end_time:
                    self.face.generate_face(
                        parts_selected=basic_sequences["blink"], stop_event=stop_event
                    )
            finally:
                if timer is not None:
                    timer.cancel()

    # Historical lookfor_backchannel implementation remains inactive.
    # def lookfor_backchannel(self, what=None):
    #     if self.vision and self.face:
    #         stop_event = threading.Event()
    #         vision_thread = self.vision.vision_thread(stop_event=stop_event, what=what)
    #         vision_thread.start()
    #         while not stop_event.is_set():
    #             self.face.generate_face(parts_selected=basic_sequences["blink"], stop_event=stop_event)
    #         vision_thread.join()

    def lookat_behavior(self, target_coor: float = 0.0) -> None:
        """Execute a coordinated eye/head/torso shift toward an absolute target.

        The final torso angle is the target clipped to ``[-0.9, 0.9]`` and the
        final neck angle is zero, aligning the torso-mounted camera with the
        target. Absolute head orientation is ``H = T + N``.

        Over 36 samples at 30 Hz, the torso follows the minimum-jerk profile
        ``S(u) = 10u**3 - 15u**4 + 6u**5``. The head follows the same profile at
        ``min(1, 1.5*u)``, leading the torso. Neck commands are the difference
        between interpolated head and torso orientation. Screen eyes represent
        residual head-to-target error with a 0.12 deadband.

        This is a normalized-coordinate heuristic, not a full physical dynamics
        model. It is inspired by eye/head coordination (Guitton, 1992), coordinated
        orienting behavior (Land, 2004), and minimum-jerk motion (Flash and Hogan,
        1985). Each frame optionally includes a quarter-width camera overlay.

        Args:
            target_coor: Finite room-relative target in normalized motor space.

        Returns:
            None. Does nothing unless both Face and Movement are enabled.

        Raises:
            Exception: Motor access, face rendering, camera conversion, or final
                idle sequence fails. Camera overlays require valid image sizes.

        Example:
            >>> robot.lookat_behavior(target_coor=0.4)
        """
        if not self.face or not self.movement:
            return

        T_c = self.movement.calc_normalized_angle(motor="torso")
        N_c = self.movement.calc_normalized_angle(motor="neck")
        H_c = T_c + N_c

        theta_target = target_coor

        # A centered neck at completion makes camera direction and gaze agree.
        T_final = np.clip(theta_target, -0.9, 0.9)
        N_final = 0.0
        H_target = T_final + N_final

        print(f"\n[LookAt Behavior] Start Motion Trajectory:")
        print(f"  Target coordinate: {theta_target:.4f}")
        print(f"  Current -> Torso: {T_c:.4f}, Neck: {N_c:.4f}, Head: {H_c:.4f}")
        print(f"  Target  -> Torso: {T_final:.4f}, Neck: {N_final:.4f}, Head: {H_target:.4f}")

        fps = 30
        duration = 1.2
        num_steps = int(duration * fps)
        dt = 1.0 / fps
        eye_threshold = 0.12

        for i in range(num_steps):
            u = i / (num_steps - 1)

            # The quintic has zero velocity and acceleration at both endpoints.
            S_u = 10 * (u**3) - 15 * (u**4) + 6 * (u**5)

            # Advance head orientation faster to emulate lower neck inertia.
            u_head = min(1.0, u * 1.5)
            S_head = 10 * (u_head**3) - 15 * (u_head**4) + 6 * (u_head**5)

            T_t = T_c + (T_final - T_c) * S_u
            H_t = H_c + (H_target - H_c) * S_head
            N_t = H_t - T_t

            if i % 10 == 0 or i == num_steps - 1:
                print(f"  Step {i:02d}/{num_steps}: Torso={T_t:.4f}, Neck={N_t:.4f}, Head={H_t:.4f}")

            self.movement.move_motors({"torso": T_t, "neck": N_t})

            # Screen-eye compensation represents the remaining gaze error.
            gaze_error = H_target - H_t
            if gaze_error > eye_threshold:
                eye_seq = basic_sequences.get("look_left", basic_sequences["idle"])
            elif gaze_error < -eye_threshold:
                eye_seq = basic_sequences.get("look_right", basic_sequences["idle"])
            else:
                eye_seq = basic_sequences["idle"]

            # Render one state from each selected part sequence rather than
            # starting a full animation for every trajectory sample.
            face_state = {}
            for part in global_parts:
                if part in eye_seq:
                    part_data = eye_seq[part]
                    face_state[part] = (part_data[0], part_data[1][0])
                else:
                    face_state[part] = ("idle", "1")

            face_image = self.face.set_face(face_state)
            if self.vision and getattr(self, 'show_camera_feed', True):
                cam_frame = self.vision.get_latest_frame()
                if cam_frame is not None:
                    import cv2
                    if self.face.IMAGE_OPTION == "cv":
                        h, w = face_image.shape[:2]
                        cam_h, cam_w = cam_frame.shape[:2]
                        scale_w = int(w * 0.25)
                        scale_h = int(cam_h * scale_w / cam_w)
                        cam_resized = cv2.resize(cam_frame, (scale_w, scale_h))
                        face_image[h - scale_h:h, w - scale_w:w] = cam_resized
                    elif self.face.IMAGE_OPTION == "pygame":
                        import pygame
                        rgb_frame = cv2.cvtColor(cam_frame, cv2.COLOR_BGR2RGB)
                        cam_h, cam_w = rgb_frame.shape[:2]
                        scale_w = int(face_image.get_width() * 0.25)
                        scale_h = int(cam_h * scale_w / cam_w)
                        rgb_resized = cv2.resize(rgb_frame, (scale_w, scale_h))
                        pg_cam = pygame.image.fromstring(
                            rgb_resized.tobytes(), (scale_w, scale_h), "RGB"
                        )
                        face_image.blit(
                            pg_cam,
                            (face_image.get_width() - scale_w, face_image.get_height() - scale_h)
                        )
            self.face.display_face(face_image)
            time.sleep(dt)

        # Enforce exact final positions despite interpolation rounding.
        self.movement.move_motors({"torso": T_final, "neck": N_final})
        self.face.run_sequence(face_sequence_name="idle")
        print(f"[LookAt Behavior] Motion finished. final Torso={T_final:.4f}, Neck={N_final:.4f}\n")

    def lookat_something(
        self,
        what: str = "face",
        timeout: float = -1,
        show_camera_feed: bool = True,
    ) -> bool:
        """Search for a visual target and orient toward it when calibrated.

        With calibration, each attempt asks Vision to look for one second. A
        detection updates remembered locations, maps the first target's offset,
        and executes coordinated gaze motion. A miss with nonnegative timeout
        chooses a left/center/right scan position and recursively retries using
        the remaining budget.

        Without calibration, this method only reports whether Vision detected
        the target; it does not execute a gaze shift. Timing is approximate:
        detection and motion may exceed the remaining budget before the next
        recursive check.

        Args:
            what: Vision target category, used as a key in ``vision.found``.
            timeout: Search budget in seconds. In the calibrated path, a negative
                value returns false after the first unsuccessful attempt. In the
                uncalibrated path, it is passed unchanged to Vision.
            show_camera_feed: Camera display preference passed to Vision.

        Returns:
            True when a target is detected; False on an unsuccessful search or
            when Vision is disabled.

        Raises:
            KeyError: Vision results lack the requested category or offset.
            Exception: Detection, location updates, interpolation, or motion fails.
        """
        if self.vision:
            if not getattr(self.vision, "running", True) and hasattr(
                self.vision, "run_vision"
            ):
                self.vision.run_vision(show_window=False)
            if self.lookat_calibration:
                remaining_timeout = float(timeout)
                if math.isnan(remaining_timeout):
                    return False
                while True:
                    step_start = time.time()
                    step_timeout = (
                        1.0
                        if remaining_timeout < 0
                        else min(1.0, max(0.0, remaining_timeout))
                    )
                    self.vision.look_and_stop(
                        what=what,
                        timeout=step_timeout,
                        show_camera_feed=show_camera_feed,
                    )
                    print("DEBUG: ", what, self.vision.found)
                    if len(self.vision.found[what]) > 0:
                        self.update_egocentric_locations()
                        offset_data = next(iter(self.vision.found[what].values()))["offset"]
                        offset_x, offset_y = offset_data[0], offset_data[1]
                        print(f"\n[LookAt Something] Detected target '{what}':")
                        print(f"  Raw screen offset: X={offset_x:.4f}, Y={offset_y:.4f} (centered coords)")
                        head_coor = self.lookat_coordinate(offset=offset_x)
                        self.lookat_behavior(target_coor=head_coor)
                        print("Found something!")
                        return True
                    if remaining_timeout <= 0:
                        print("Timed out")
                        return False
                    head_coor = random.choice([1, 0, -1]) * FOLLOW_TORSO_OFFSET * 1.01
                    print(f"[LookAt Something] Target '{what}' not seen. Scanning at: {head_coor:.4f}")
                    self.lookat_behavior(target_coor=head_coor)
                    remaining_timeout -= (time.time() - step_start)
                    if remaining_timeout <= 0:
                        print("Timed out")
                        return False
                    print("Looking again ...")
            else:
                self.vision.look_and_stop(
                    what=what, timeout=timeout, show_camera_feed=show_camera_feed
                )
                return len(self.vision.found[what]) > 0
        return False

    def follow_face(
        self, timeout: float = -1, stop_event: threading.Event | None = None
    ) -> None:
        """Continuously track faces using damped torso/neck motion and screen eyes.

        At a nominal 20 Hz, recognized faces are preferred to ``Unknown`` or
        ``Recognizing...`` detections. Horizontal offset maps to an absolute
        torso target; subtracting current torso orientation gives the relative
        angle. Head error is that angle minus the current neck orientation.

        Screen eyes respond outside a 0.12 head-error deadband. The torso advances
        by 10% of relative angle outside a 0.05 deadband. The neck advances by 25%
        of its residual error outside a 0.08 deadband, accounting for the torso's
        proposed move. Both commanded joint positions are clipped to ±0.9.
        Historical cooldown variables are retained, but the active controller
        uses continuous damping rather than cooldown-gated motion.

        When detections disappear, eyes return to idle. After five seconds, the
        torso sweeps between ±0.9 at 0.1 normalized units/second with neck centered.
        Cancellation, positive timeout, or face-window closure ends tracking.
        Vision started here is stopped during teardown.

        Args:
            timeout: Positive duration in seconds; zero/negative means no timeout.
            stop_event: Optional externally controlled cancellation event.

        Returns:
            None. Prints a message and returns if Vision is disabled.

        Raises:
            Exception: Vision startup, tracking data access, gaze calculations,
                rendering, location logging, or motor commands fail. Final idle
                expression errors are reported locally.

        Example:
            >>> cancel = threading.Event()
            >>> worker = threading.Thread(
            ...     target=robot.follow_face, kwargs={"stop_event": cancel}
            ... )
            >>> worker.start()
            >>> cancel.set()
            >>> worker.join()

        Note:
            The loop does not poll OpenCV GUI events. When run in a worker,
            arrange caller-side GUI servicing through the rendering helpers.
        """
        if not self.vision:
            print("Vision not enabled, cannot follow face.")
            return

        print("Starting noise-minimizing face tracking...")
        was_running = self.vision.running
        if not was_running:
            self.vision.run_vision()

        dt = 0.05
        # Retained historical controller state; active updates below use damping.
        last_torso_move_time = 0.0
        last_neck_move_time = 0.0
        torso_cooldown = 2.5
        neck_cooldown = 1.0

        lost_face_start = None
        home_returned = False
        search_dir = 1.0
        start_time = time.time()
        frame_count = 0

        try:
            while True:
                if stop_event and stop_event.is_set():
                    print("Face tracking stopped via stop event.")
                    break
                if timeout > 0 and (time.time() - start_time) > timeout:
                    print("Face tracking timed out.")
                    break
                if self.face and not getattr(self.face, 'show_face', True):
                    print("Face tracking stopped because face window was closed.")
                    break

                last_data = self.vision.get_last_data()
                if len(last_data) > 0:
                    self.update_egocentric_locations()
                    lost_face_start = None
                    home_returned = False
                    frame_count += 1

                    # Prefer identified people to reduce background distraction.
                    face_info = None
                    for f_info in last_data.values():
                        if f_info.get('name', 'Unknown') not in ['Unknown', 'Recognizing...']:
                            face_info = f_info
                            break
                    if face_info is None:
                        face_info = next(iter(last_data.values()))

                    offset_x = face_info.get('offset', [0.0, 0.0])[0]
                    offset_y = face_info.get('offset', [0.0, 0.0])[1]

                    T_c = (
                        self.movement.calc_normalized_angle(motor="torso")
                        if self.movement else 0.0
                    )
                    N_c = (
                        self.movement.calc_normalized_angle(motor="neck")
                        if self.movement else 0.0
                    )

                    T_target = self.lookat_coordinate(offset=offset_x, verbose=False)
                    relative_angle = T_target - T_c
                    error_head = relative_angle - N_c

                    # Eye changes are silent and avoid interfering with a face
                    # sequence that is already being rendered.
                    if self.face and not getattr(self.face, 'rendering_sequence', False):
                        if error_head > 0.12:
                            eye_seq = basic_sequences.get("look_left", basic_sequences["idle"])
                        elif error_head < -0.12:
                            eye_seq = basic_sequences.get("look_right", basic_sequences["idle"])
                        else:
                            eye_seq = basic_sequences["idle"]

                        face_state = {}
                        for part in global_parts:
                            if part in eye_seq:
                                part_data = eye_seq[part]
                                face_state[part] = (part_data[0], part_data[1][0])
                            else:
                                face_state[part] = ("idle", "1")

                        face_image = self.face.set_face(face_state)
                        if self.vision:
                            cam_frame = self.vision.get_latest_frame()
                            if cam_frame is not None:
                                import cv2
                                if self.face.IMAGE_OPTION == "cv":
                                    h, w = face_image.shape[:2]
                                    cam_h, cam_w = cam_frame.shape[:2]
                                    scale_w = int(w * 0.25)
                                    scale_h = int(cam_h * scale_w / cam_w)
                                    cam_resized = cv2.resize(cam_frame, (scale_w, scale_h))
                                    face_image[h - scale_h:h, w - scale_w:w] = cam_resized
                                elif self.face.IMAGE_OPTION == "pygame":
                                    import pygame
                                    rgb_frame = cv2.cvtColor(cam_frame, cv2.COLOR_BGR2RGB)
                                    cam_h, cam_w = rgb_frame.shape[:2]
                                    scale_w = int(face_image.get_width() * 0.25)
                                    scale_h = int(cam_h * scale_w / cam_w)
                                    rgb_resized = cv2.resize(rgb_frame, (scale_w, scale_h))
                                    pg_cam = pygame.image.fromstring(
                                        rgb_resized.tobytes(), (scale_w, scale_h), "RGB"
                                    )
                                    face_image.blit(
                                        pg_cam,
                                        (
                                            face_image.get_width() - scale_w,
                                            face_image.get_height() - scale_h
                                        )
                                    )
                        self.face.display_face(face_image)

                    T_new = T_c
                    if abs(relative_angle) > 0.05:
                        delta_T = relative_angle * 0.10
                        T_new = np.clip(T_c + delta_T, -0.9, 0.9)

                    # Subtract the proposed torso advance so the neck does not
                    # redundantly compensate for motion the torso will supply.
                    N_target = relative_angle - (T_new - T_c)
                    N_new = N_c
                    if abs(N_target - N_c) > 0.08:
                        delta_N = (N_target - N_c) * 0.25
                        N_new = np.clip(N_c + delta_N, -0.9, 0.9)

                    if (T_new != T_c or N_new != N_c) and self.movement:
                        self.movement.move_motors({"torso": T_new, "neck": N_new})

                else:
                    if self.face and not getattr(self.face, 'rendering_sequence', False):
                        face_state = {part: ("idle", "1") for part in global_parts}
                        face_image = self.face.set_face(face_state)
                        self.face.display_face(face_image)

                    if lost_face_start is None:
                        lost_face_start = time.time()
                    elif time.time() - lost_face_start > 5.0:
                        if self.movement:
                            T_c = self.movement.calc_normalized_angle(motor="torso")
                            search_speed = 0.1
                            T_new = T_c + search_dir * search_speed * dt
                            if T_new >= 0.9:
                                T_new = 0.9
                                search_dir = -1.0
                            elif T_new <= -0.9:
                                T_new = -0.9
                                search_dir = 1.0

                            self.movement.move_motors({"torso": T_new, "neck": 0.0})
                            if frame_count % 10 == 0:
                                # Reserved position for optional search diagnostics.
                                pass

                # Do not poll OpenCV GUI events from a tracking worker.
                time.sleep(dt)

        finally:
            if not was_running:
                self.vision.stop_vision()
            if self.face and getattr(self.face, 'show_face', True):
                try:
                    self.face.run_sequence(face_sequence_name="idle")
                except Exception as e:
                    print(f"[Character] Warning: Error during follow_face teardown idle sequence: {e}")

    # --- Remembered locations and interaction logging ---

    def update_egocentric_locations(self) -> None:
        """Update recognized people's room-relative angles and persist changes.

        For each detection, log visual emotion/gesture state. A recognized name
        initializes the logging session and stores a mapped gaze angle with its
        observation timestamp. Unknown or still-recognizing faces are not stored.

        Disk-write decisions compare current angles with the last write snapshot:
        a new name, an angle change greater than 0.03, or more than two seconds
        since the previous write triggers persistence. Significant changes may
        therefore cause writes sooner than two seconds; this is not a strict
        minimum write interval. Persistence errors are printed locally.

        Returns:
            None. Does nothing if Vision is disabled.

        Raises:
            Exception: Tracking-data access, visual/session logging, coordinate
                mapping, or comparison of malformed database entries fails.
        """
        if not self.vision:
            return
        last_data = self.vision.get_last_data()
        updated = False
        for face_id, face_info in last_data.items():
            name = face_info.get('name', 'Unknown')

            if hasattr(self, 'logger'):
                self.logger.log_visuals(
                    emotion=face_info.get('emotion'), gesture=face_info.get('gesture')
                )

            if name not in ['Unknown', 'Recognizing...']:
                self.log_user_name(name)

                offset = face_info.get('offset', [0.0, 0.0])
                offset_x = offset[0]
                target_gaze_angle = self.lookat_coordinate(offset=offset_x, verbose=False)
                if target_gaze_angle is not None:
                    target_gaze_angle = float(target_gaze_angle)
                    if not np.isfinite(target_gaze_angle):
                        continue
                    if name not in self.egocentric_db:
                        self.egocentric_db[name] = {
                            "angle": target_gaze_angle,
                            "timestamp": time.time()
                        }
                        updated = True
                    else:
                        entry = self.egocentric_db[name]
                        angle_diff = abs(target_gaze_angle - entry["angle"])
                        if angle_diff > 0.05:
                            entry["angle"] = target_gaze_angle
                            updated = True
                        entry["timestamp"] = time.time()

        if updated:
            current_time = time.time()
            should_save = False

            if not hasattr(self, '_last_written_db'):
                self._last_written_db = {}
                self._last_egocentric_write_time = 0.0

            for name, entry in self.egocentric_db.items():
                if name not in self._last_written_db:
                    should_save = True
                    break
                prev_entry = self._last_written_db[name]
                if abs(entry["angle"] - prev_entry["angle"]) > 0.03:
                    should_save = True
                    break

            if current_time - self._last_egocentric_write_time > 2.0:
                should_save = True

            if should_save:
                temp_path = None
                try:
                    snapshot = {k: v.copy() for k, v in self.egocentric_db.items()}
                    db_path = CHARACTER_FOLDER + "egocentric_locations.json"
                    with tempfile.NamedTemporaryFile(
                        mode="w",
                        dir=os.path.dirname(os.path.abspath(db_path)),
                        prefix=".egocentric_locations.",
                        suffix=".tmp",
                        delete=False
                    ) as f:
                        temp_path = f.name
                        json.dump(snapshot, f, indent=4)
                    os.replace(temp_path, db_path)
                    temp_path = None
                    self._last_written_db = snapshot
                    self._last_egocentric_write_time = current_time
                except Exception as e:
                    print(f"Error saving egocentric locations: {e}")
                finally:
                    if temp_path is not None:
                        try:
                            os.unlink(temp_path)
                        except OSError:
                            pass

    def log_user_name(self, name: str) -> None:
        """Ask the logger to initialize a session for a resolved user identity.

        Args:
            name: Recognized or otherwise resolved user name.

        Returns:
            None. Does nothing if no logger attribute exists.

        Raises:
            Exception: Logger session initialization fails.
        """
        if hasattr(self, 'logger'):
            self.logger.initialize_session(name, self.activity_name)

    def log_variable(self, name: str, value: Any) -> None:
        """Record one activity-specific variable through InteractionLogger.

        Args:
            name: Variable identifier.
            value: Value accepted by the logger's serialization/storage contract.

        Returns:
            None. Does nothing if no logger attribute exists.

        Raises:
            Exception: Logger validation or persistence fails.
        """
        if hasattr(self, 'logger'):
            self.logger.log_variable(name, value)

    def log_interaction_variables(self, dict_vars: dict[str, Any]) -> None:
        """Record a group of activity-specific interaction variables.

        Args:
            dict_vars: Variable names and values passed unchanged to the logger.

        Returns:
            None. Does nothing if no logger attribute exists.

        Raises:
            Exception: Logger validation or persistence fails.
        """
        if hasattr(self, 'logger'):
            self.logger.log_interaction_variables(dict_vars)

    def lookat_person(self, name: str) -> bool:
        """Orient toward a person's live detection or remembered room location.

        Resolution order is an exact-name detection in running Vision, a stored
        egocentric angle, then any currently detected face. The live exact-name
        path updates the remembered angle and refreshes other visible locations.

        Args:
            name: Person identity to match in Vision or the location database.

        Returns:
            True when a target source is selected and gaze behavior is invoked;
            False when neither a remembered person nor a fallback face exists.
            True does not guarantee physical motion: ``lookat_behavior`` is a
            no-op without Face and Movement.

        Raises:
            KeyError: A remembered entry lacks its ``angle`` field.
            Exception: Detection access, coordinate mapping, motion, or location
                refresh fails.
        """
        if self.vision and self.vision.running:
            last_data = self.vision.get_last_data()
            face_info = None
            for f_info in last_data.values():
                if f_info.get('name', 'Unknown') == name:
                    face_info = f_info
                    break

            if face_info is not None:
                offset_x = face_info.get('offset', [0.0, 0.0])[0]
                target_angle = self.lookat_coordinate(offset=offset_x, verbose=False)
                print(f"Looking at '{name}' using active camera detection (offset={offset_x:.3f}, target_angle={target_angle:.3f})")
                self.lookat_behavior(target_coor=target_angle)

                self.egocentric_db[name] = {
                    "angle": float(target_angle),
                    "timestamp": time.time()
                }
                self.update_egocentric_locations()
                return True

        if name in self.egocentric_db:
            target_angle = self.egocentric_db[name]["angle"]
            print(f"Looking at '{name}' at last known egocentric location: {target_angle:.3f}")
            self.lookat_behavior(target_coor=target_angle)
            return True

        if self.vision and self.vision.running:
            last_data = self.vision.get_last_data()
            if len(last_data) > 0:
                face_info = next(iter(last_data.values()))
                offset_x = face_info.get('offset', [0.0, 0.0])[0]
                target_angle = self.lookat_coordinate(offset=offset_x, verbose=False)
                print(f"Looking at fallback face (offset={offset_x:.3f}, target_angle={target_angle:.3f})")
                self.lookat_behavior(target_coor=target_angle)
                return True

        print(f"Person '{name}' not found and no active fallback face seen.")
        return False

    # --- Legacy conversational convenience API ---

    def conversational_turn(self, file: str) -> None:
        """Play a viseme-enabled audio file, then listen for a response.

        Args:
            file: Audio resource accepted by ``Viseme.run_viseme``.

        Returns:
            None. Does nothing if Viseme is disabled.

        Raises:
            Exception: Viseme playback or backchannel listening fails.
        """
        if self.viseme:
            self.viseme.run_viseme(file=file)
            self.listen_backchannel()

    def ask_for_something(
        self, what: str | None = None, file: str | None = None
    ) -> None:
        """Play a request and delegate to the legacy visual backchannel hook.

        ``lookfor_backchannel`` is not active in this module. Existing users of
        this legacy convenience method must provide that hook, for example in a
        subclass; this method is retained for compatibility.

        Args:
            what: Target category passed to the legacy backchannel hook.
            file: Audio resource passed to ``Viseme.run_viseme``.

        Returns:
            None. Does nothing if Viseme is disabled.

        Raises:
            AttributeError: Viseme is enabled but ``lookfor_backchannel`` has not
                been supplied.
            Exception: Playback or the supplied backchannel hook fails.
        """
        if self.viseme:
            self.viseme.run_viseme(file=file)
            self.lookfor_backchannel(what=what)

    def full_conversation(self) -> None:
        """Run the legacy two-turn spoken conversation demonstration.

        Starts with a fixed question, plays each agent utterance through Viseme,
        listens through backchannel mode, and asks Conversation for the next
        response. The generated response after the second listen is not played
        by this two-iteration demonstration.

        Returns:
            None. Does nothing unless Viseme and Conversation are enabled.

        Raises:
            AttributeError: Hearing is unavailable when reading its transcripts.
            IndexError: Hearing has no transcript after listening.
            Exception: Playback, listening, or response generation fails.
        """
        if self.viseme and self.conversation:
            agent_text = "What do you want to talk about"
            system_prompt = "Your name is Gigi, a social robot teaching assistant. You are going to interact with children in a friendly and engaging manner. You are perky, curious and generally happy. Reply with ONE short conversational sentence. Do NOT use lists, bullet points, or numbers. Do NOT give multiple ideas or explanations. Speak naturally as if talking out loud. Stop immediately after the first sentence."
            for i in range(2):
                print("Agent: ", agent_text)
                self.viseme.run_viseme(text=agent_text)
                self.listen_backchannel()
                user_text = self.hearing.texts[-1]
                print("User: ", user_text)
                agent_text = self.conversation.get_response(
                    system_prompt=system_prompt, user_prompt=user_text
                )


# --- Interactive smoke demonstration ---


if __name__ == "__main__":
    fuzzy = Character()

    print("\n--- Testing Fluid Listening ---")
    test_question = "Can you tell me a little bit about your favorite animal and why you like it?"
    print(f"Robot: {test_question}")
    # Seed the evaluator's context with the question being answered.
    if fuzzy.conversation:
        fuzzy.conversation.conversation_history.append({
            "role": "assistant", "content": test_question
        })

    print("Start speaking! Keep talking until the AI decides you have answered the question.")
    fuzzy.listen_fluid(timeout=30, n_transcripts=2)

    if fuzzy.hearing and fuzzy.hearing.texts:
        print(f"\nFinal transcribed text: {fuzzy.hearing.texts[-1]}")
    print("--- End Fluid Listening Test ---\n")

    # fuzzy.conversational_turn(file="Assets/audio/demo_01_greetings.wav")
    # fuzzy.lookfor_backchannel()
    # fuzzy.full_conversation()
    # fuzzy.listen_backchannel()
    # fuzzy.movement.home_position()
    # fuzzy.lookat_something(timeout=10)
    # fuzzy.lookat_something(timeout=10)
    # fuzzy.lookat_something(timeout=10)


# Public compatibility alias: both names reference exactly the same class.
GigiRobot = Character
