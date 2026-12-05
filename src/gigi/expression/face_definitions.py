"""
Define character sprites, face regions, and animation sequences for Gigi.

This module supplies declarative configuration to the robot's expression
subsystem. Renderers and animation controllers use these definitions to locate
face assets, extract individual facial regions, and select sprite frames. The
module does not load images, schedule animations, or communicate with hardware;
those responsibilities belong to its consumers.

Assets are expected beneath ``gigi.core.config.ASSETS_DIR / "face"``. Importing
this module requires the project's configuration module, but does not validate
asset availability or require a display or robot connection.

Each character template contains:

* ``name``: The character identifier.
* ``base_image_name``: The sprite filename prefix, including any existing
  punctuation and zero-padding prefix. Consumers determine how frame identifiers
  and file extensions are appended.
* ``part_slices``: Normalized vertical image boundaries for each facial region.
  Coordinates increase from the top (0.0) to the bottom (1.0). Eyes occupy
  [0.0, 0.41], Nose [0.41, 0.65], and Mouth [0.65, 1.0]. Consumers convert these
  boundaries to pixel coordinates and determine rounding and endpoint handling.
* ``part_sequence``: Per-part lists of ``(animation_name, frame_indices)``
  tuples. Frame indices are one-based sprite identifiers, not zero-based list
  offsets. Their order defines the frame traversal; timing and repetition are
  controlled elsewhere.

The ``gigi`` and ``tutti`` templates provide idle, blink, and talk animations.
The ``fuzzy`` template additionally provides smile and directional gaze
animations, and supplies the legacy ``BASIC_SEQUENCES`` lookup. That lookup
stores frame identifiers as strings and intentionally retains its historical
last-definition-wins behavior for repeated animation names.

The uppercase definitions are the canonical configuration objects. Lowercase
aliases remain available for existing callers and reference the same mutable
objects; consumers should avoid modifying shared definitions unintentionally.

Examples:
    Retrieve normalized eye boundaries and fuzzy's blink sequence::

        eye_bounds = CHARACTERS["fuzzy"]["part_slices"]["Eyes"]
        blink_name, blink_frames = BASIC_SEQUENCES["blink"]["Eyes"]

    Resolve the directory containing face assets::

        sprite_directory = FACE_IMAGE_DIR
"""

from pathlib import Path
from typing import Dict, List, Tuple, Any

from gigi.core.config import ASSETS_DIR


# --- Asset Location and Shared Face Regions ---

FACE_IMAGE_DIR: Path = ASSETS_DIR / "face"
"""Path to the face sprite directory beneath the configured asset root.

The directory is not created or checked at import time. Image loading and
missing-file handling are the responsibility of the consuming renderer.
"""

GLOBAL_PARTS: List[str] = ["Eyes", "Nose", "Mouth"]
"""Shared facial region names, ordered from the top of the image downward.

Names are case-sensitive and match the keys in each character's ``part_slices``
and ``part_sequence`` mappings.
"""


# --- Character Templates ---

CHARACTERS: Dict[str, Dict[str, Any]] = {
    "gigi": {
        "name": "gigi",
        "base_image_name": "robot face.00",
        # Normalized vertical boundaries; conversion to pixels is consumer-owned.
        "part_slices": {"Eyes": [0, 0.41], "Nose": [0.41, 0.65], "Mouth": [0.65, 1]},
        "part_sequence": {
            "Eyes": [("idle", [1]), ("blink", list(range(1, 8)))],
            "Mouth": [("idle", [1]), ("talk", list(range(1, 5)))],
            "Nose": [("idle", [1])],
        },
    },
    "fuzzy": {
        "name": "fuzzy",
        "base_image_name": "fuzzy face.",
        "part_slices": {"Eyes": [0, 0.41], "Nose": [0.41, 0.65], "Mouth": [0.65, 1]},
        "part_sequence": {
            "Eyes": [
                ("idle", [1]),
                ("blink", list(range(1, 8))),
                ("look_right", [10, 11]),
                ("look_left", [12, 13]),
                ("look_down", [15]),
                ("look_up", [14]),
            ],
            "Mouth": [("idle", [1]), ("talk", list(range(1, 5))), ("smile", [8, 9])],
            "Nose": [("idle", [1])],
        },
    },
    # Guider-We: binocular eyes only (no nose, no lips). Frames are generated
    # by tools/make_binocular_face.py with the same frame meanings as "fuzzy";
    # the eyes use the top 85 % so they sit near the middle of the screen.
    "guider": {
        "name": "guider",
        "base_image_name": "guider face.",
        "part_slices": {"Eyes": [0, 0.85], "Nose": [0.85, 0.92], "Mouth": [0.92, 1]},
        "part_sequence": {
            "Eyes": [
                ("idle", [1]),
                ("blink", list(range(1, 8))),
                ("look_right", [10, 11]),
                ("look_left", [12, 13]),
                ("look_down", [15]),
                ("look_up", [14]),
            ],
            "Mouth": [("idle", [1]), ("talk", list(range(1, 5))), ("smile", [8, 9])],
            "Nose": [("idle", [1])],
        },
    },
    "tutti": {
        "name": "tutti",
        "base_image_name": "tutti face.00",
        "part_slices": {"Eyes": [0, 0.41], "Nose": [0.41, 0.65], "Mouth": [0.65, 1]},
        "part_sequence": {
            "Eyes": [("idle", [1]), ("blink", list(range(1, 8)))],
            "Mouth": [("idle", [1]), ("talk", list(range(1, 5)))],
            "Nose": [("idle", [1])],
        },
    },
}

# Guider-We F / Guider-We M: the eyes-only face with two eye styles (drawn by
# gigi.expression.binocular_eyes). Both use the "guider face." frames.
for _key, _style in (("guider_f", "female"), ("guider_m", "male")):
    CHARACTERS[_key] = {
        **CHARACTERS["guider"],
        "name": _key,
        "part_sequence": {k: list(v) for k, v in CHARACTERS["guider"]["part_sequence"].items()},
        "eye_style": _style,
    }
"""Character identifiers mapped to renderer-facing sprite templates.

All characters use frame 1 for idle, frames 1 through 7 for blinking, and
frames 1 through 4 for talking. Fuzzy additionally uses frames 8 and 9 for
smiling, 10 and 11 for looking right, 12 and 13 for looking left, 15 for looking
down, and 14 for looking up.

The heterogeneous template values retain their existing dictionary, list, and
tuple representations for compatibility with expression subsystem callers.
Sprite filename prefixes are preserved verbatim for each character's assets.
"""


# --- Legacy Animation Lookup ---

BASIC_SEQUENCES: Dict[str, Dict[str, Tuple[str, List[str]]]] = {}
"""Animation names mapped to a single-part sequence from the fuzzy template.

Each value has the form ``{part: (animation_name, string_frame_identifiers)}``.
This differs from ``CHARACTERS``, whose frame identifiers are integers.

Repeated names replace earlier entries rather than combining facial parts.
Consequently, ``"idle"`` resolves to ``{"Nose": ("idle", ["1"])}``, because Nose
is processed after Eyes and Mouth. This historical behavior is retained for
backward compatibility.
"""

# Dictionary insertion order determines which repeated animation name survives.
# Assign a fresh single-part mapping for each sequence, preserving legacy lookup
# semantics, and convert numeric sprite identifiers to the expected strings.
for part, part_seq in CHARACTERS["fuzzy"]["part_sequence"].items():
    for seq in part_seq:
        BASIC_SEQUENCES[seq[0]] = {part: (seq[0], [str(i) for i in seq[1]])}


# --- Backward-Compatibility Aliases ---

characters: Dict[str, Dict[str, Any]] = CHARACTERS
"""Legacy alias for ``CHARACTERS``; references the same dictionary."""

global_parts: List[str] = GLOBAL_PARTS
"""Legacy alias for ``GLOBAL_PARTS``; references the same ordered list."""

basic_sequences: Dict[str, Dict[str, Tuple[str, List[str]]]] = BASIC_SEQUENCES
"""Legacy alias for ``BASIC_SEQUENCES``; references the same lookup dictionary."""

image_folder_path: str = str(FACE_IMAGE_DIR) + "/"
"""Legacy string asset directory with an appended forward slash.

The historical string representation is preserved for callers that concatenate
sprite filenames directly. New path-oriented consumers can use
``FACE_IMAGE_DIR`` instead.
"""
