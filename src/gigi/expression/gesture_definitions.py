"""
Predefined gesture keyframes for Gigi's motor-expression subsystem.

This module provides a declarative registry of named motor-motion sequences.
The robot framework consumes these sequences to schedule motion; this module
does not communicate with hardware, interpolate trajectories, or enforce motor
calibration limits. It depends only on Python's standard-library typing module
and can be imported without connected robot hardware.

Each gesture is a list of keyframe dictionaries with the following fields:

    time (float):
        Target time in seconds relative to the start of the gesture, not a
        delay relative to the previous keyframe. A time of 0.0 requests a pose
        at the start of the gesture.
    motors (Dict[str, float]):
        Joint targets in normalized coordinates ranging from -1.0 to 1.0.
        Supported joint names in this registry are ``neck``, ``torso``,
        ``left_shoulder``, ``right_shoulder``, ``left_elbow``, and
        ``right_elbow``. A value of 0.0 denotes the joint's calibrated neutral
        coordinate; it does not necessarily represent zero physical degrees.
        The downstream motor-control layer maps normalized coordinates to
        hardware positions and applies calibration limits.

Keyframes may specify only the joints involved in that part of the motion.
Omitted joints have no target specified by that keyframe; their handling is
the responsibility of the consuming motion executor. Scheduling, interpolation,
and physical motion safety likewise belong to that executor and motor layer.

The registry intentionally uses ordinary mutable dictionaries and lists to
preserve compatibility with existing framework consumers. ``wave_left`` and
``wave_hello`` share the same sequence object (the hello wave uses the left
arm; the right arm is used for Guide Mode's tap). ``wave_left`` is constructed
once at import time by renaming right-side joints to left-side joints and
negating their targets. This sign reversal accounts for the opposite coordinate
orientation used by the paired arm joints. It is an independent sequence, not
a dynamically synchronized view of ``wave_right``.

Attributes:
    BASIC_GESTURES (Dict[str, List[Dict[str, Any]]]):
        Registry containing ``home``, ``wave_hello``, ``wave_right``,
        ``wave_left``, ``open_arms``, ``open_close_arms``,
        ``look_from_side_to_side``, ``arms_down``, ``arms_up``,
        ``arms_up_and_down``, ``clap``, ``arms_circle``, ``scare``,
        ``look_left``, ``look_right``, ``alive_look_around``,
        ``alive_gently_look_left``, ``alive_gently_look_right``, and
        ``alive_shift``.
    basic_sequences (Dict[str, List[Dict[str, Any]]]):
        Backwards-compatible alias referencing the same registry object.

Examples:
    Retrieve the first target in a gesture without executing any motion:

    >>> BASIC_GESTURES["wave_hello"][0]["time"]
    0.4
    >>> BASIC_GESTURES["wave_left"][0]["motors"]["left_shoulder"]
    -0.8

    Existing consumers may continue using the legacy registry name:

    >>> basic_sequences is BASIC_GESTURES
    True
"""

from typing import Dict, List, Any


# --- Gesture registry and neutral pose ---

BASIC_GESTURES: Dict[str, List[Dict[str, Any]]] = {}
"""Named gesture sequences expressed as timed, normalized motor targets.

Keys are gesture names; values are ordered lists of keyframes. Each keyframe
contains a ``time`` in seconds and a ``motors`` dictionary mapping joint names
to normalized target values. The heterogeneous keyframe fields retain the
existing ``Dict[str, Any]`` interface for compatibility.

The registry is mutable and performs no runtime validation or clamping.
Consumers are responsible for safe execution and motor-limit enforcement.
"""

# Request a neutral target for every joint defined by this registry.
BASIC_GESTURES["home"] = [
    {
        "time": 1.0,
        "motors": {
            "neck": 0.0,
            "right_shoulder": 0.0,
            "left_shoulder": 0.0,
            "right_elbow": 0.0,
            "left_elbow": 0.0,
            "torso": 0.0,
        },
    }
]


# --- Greeting gestures and mirrored arm motion ---

BASIC_GESTURES["wave_right"] = [
    {"time": 0.4, "motors": {"right_shoulder": 0.8, "right_elbow": 0.0}},
    {"time": 0.65, "motors": {"right_elbow": -0.8}},
    {"time": 0.9, "motors": {"right_elbow": 0.8}},
    {"time": 1.15, "motors": {"right_elbow": -0.8}},
    {"time": 1.4, "motors": {"right_elbow": 0.8}},
    {"time": 1.8, "motors": {"right_shoulder": -0.8, "right_elbow": 0.0}},
]

# Mirror each keyframe without changing its timestamp:
#     left_joint_target(t) = -right_joint_target(t)
# New keyframe and motor dictionaries keep the left sequence independent.
BASIC_GESTURES["wave_left"] = []
for step in BASIC_GESTURES["wave_right"]:
    mirrored_step: Dict[str, Any] = {"time": step["time"], "motors": {}}
    for k, v in step["motors"].items():
        mirrored_step["motors"][k.replace("right", "left")] = -v
    BASIC_GESTURES["wave_left"].append(mirrored_step)

# The hello wave uses the LEFT arm, keeping the right arm free for Guide Mode's
# tap feedback. Same object: changes through either name affect both.
BASIC_GESTURES["wave_hello"] = BASIC_GESTURES["wave_left"]


# --- Arm-opening and posture gestures ---

BASIC_GESTURES["open_arms"] = [
    {
        "time": 1.0,
        "motors": {
            "right_shoulder": 0.3,
            "left_shoulder": -0.3,
            "right_elbow": 0.0,
            "left_elbow": 0.0,
        },
    },
    {"time": 1.5, "motors": {"right_elbow": 0.3, "left_elbow": -0.3}},
    {"time": 2.0, "motors": {"neck": 0.8}},
    {"time": 2.5, "motors": {"neck": -0.8}},
    {
        "time": 3.0,
        "motors": {
            "neck": 0.0,
            "right_shoulder": -0.3,
            "left_shoulder": 0.3,
            "right_elbow": 0.0,
            "left_elbow": 0.0,
        },
    },
]

BASIC_GESTURES["open_close_arms"] = [
    {
        "time": 1.0,
        "motors": {
            "right_shoulder": 0.3,
            "left_shoulder": -0.3,
            "right_elbow": 0.0,
            "left_elbow": 0.0,
        },
    },
    {"time": 1.5, "motors": {"right_elbow": 0.3, "left_elbow": -0.3}},
    {
        "time": 2.5,
        "motors": {
            "right_shoulder": 0.0,
            "left_shoulder": 0.0,
            "right_elbow": 0.0,
            "left_elbow": 0.0,
        },
    },
]

BASIC_GESTURES["look_from_side_to_side"] = [
    {"time": 1.0, "motors": {"neck": -0.8}},
    {"time": 2.0, "motors": {"neck": 0.8}},
    {"time": 3.0, "motors": {"neck": 0.0}},
]

BASIC_GESTURES["arms_down"] = [
    {
        "time": 1.0,
        "motors": {
            "right_elbow": 0.8,
            "left_elbow": -0.8,
            "right_shoulder": -0.8,
            "left_shoulder": 0.8,
        },
    }
]

BASIC_GESTURES["arms_up"] = [
    {
        "time": 1.0,
        "motors": {
            "right_elbow": 0.0,
            "left_elbow": 0.0,
            "right_shoulder": 0.3,
            "left_shoulder": -0.3,
        },
    }
]

# These shoulder signs are intentional stored targets, not generated mirrors.
BASIC_GESTURES["arms_up_and_down"] = [
    {
        "time": 1.0,
        "motors": {
            "right_elbow": 0.0,
            "left_elbow": 0.0,
            "right_shoulder": 0.3,
            "left_shoulder": 0.3,
        },
    },
    {"time": 3.0, "motors": {"right_shoulder": -0.3, "left_shoulder": -0.3}},
    {"time": 4.0, "motors": {"right_shoulder": 0.0, "left_shoulder": 0.0}},
]


# --- Repeated and coordinated arm motions ---

BASIC_GESTURES["clap"] = [
    {
        "time": 1.0,
        "motors": {
            "right_elbow": 0.8,
            "left_elbow": -0.8,
            "right_shoulder": 0.0,
            "left_shoulder": 0.0,
        },
    },
    {"time": 1.2, "motors": {"right_elbow": -0.8, "left_elbow": 0.8}},
    {"time": 1.4, "motors": {"right_elbow": 0.8, "left_elbow": -0.8}},
    {"time": 1.6, "motors": {"right_elbow": -0.8, "left_elbow": 0.8}},
    {"time": 1.8, "motors": {"right_elbow": 0.8, "left_elbow": -0.8}},
    {"time": 2.0, "motors": {"right_shoulder": -0.8, "left_shoulder": 0.8}},
]

# Alternating shoulder and elbow targets define the circular-motion sequence;
# any interpolation between these keyframes is provided by the executor.
BASIC_GESTURES["arms_circle"] = [
    {
        "time": 0.2,
        "motors": {
            "right_elbow": 0.0,
            "left_elbow": 0.0,
            "right_shoulder": 0.8,
            "left_shoulder": -0.8,
        },
    },
    {
        "time": 0.4,
        "motors": {
            "right_elbow": 0.8,
            "left_elbow": -0.8,
            "right_shoulder": 0.0,
            "left_shoulder": 0.0,
        },
    },
    {
        "time": 0.6,
        "motors": {
            "right_elbow": 0.0,
            "left_elbow": 0.0,
            "right_shoulder": -0.8,
            "left_shoulder": 0.8,
        },
    },
    {
        "time": 0.8,
        "motors": {
            "right_elbow": -0.8,
            "left_elbow": 0.8,
            "right_shoulder": 0.0,
            "left_shoulder": 0.0,
        },
    },
    {
        "time": 1.0,
        "motors": {
            "right_elbow": 0.0,
            "left_elbow": 0.0,
            "right_shoulder": 0.8,
            "left_shoulder": -0.8,
        },
    },
]


# --- Expressive pose and directional looks ---

# The initial pose is requested at gesture start; all joints return to their
# neutral coordinates at the final keyframe.
BASIC_GESTURES["scare"] = [
    {
        "time": 0.0,
        "motors": {
            "right_elbow": 0.0,
            "left_elbow": 0.0,
            "right_shoulder": 0.8,
            "left_shoulder": -0.8,
            "torso": 0.2,
        },
    },
    {
        "time": 3.0,
        "motors": {
            "neck": 0.0,
            "right_shoulder": 0.0,
            "left_shoulder": 0.0,
            "right_elbow": 0.0,
            "left_elbow": 0.0,
            "torso": 0.0,
        },
    },
]

BASIC_GESTURES["look_left"] = [{"time": 1.0, "motors": {"neck": 0.8}}]
BASIC_GESTURES["look_right"] = [{"time": 1.0, "motors": {"neck": -0.8}}]


# --- Gentle idle-motion gestures ---

# Small neck and torso excursions provide subtle motion, ending at neutral.
BASIC_GESTURES["alive_look_around"] = [
    {"time": 1.0, "motors": {"neck": -0.2, "torso": 0.1}},
    {"time": 2.5, "motors": {"neck": 0.2, "torso": -0.1}},
    {"time": 4.0, "motors": {"neck": 0.0, "torso": 0.0}},
]

BASIC_GESTURES["alive_gently_look_left"] = [
    {"time": 1.5, "motors": {"neck": 0.25, "torso": 0.15}},
    {"time": 3.0, "motors": {"neck": 0.0, "torso": 0.0}},
]

BASIC_GESTURES["alive_gently_look_right"] = [
    {"time": 1.5, "motors": {"neck": -0.25, "torso": -0.15}},
    {"time": 3.0, "motors": {"neck": 0.0, "torso": 0.0}},
]

BASIC_GESTURES["alive_shift"] = [
    {"time": 1.0, "motors": {"neck": 0.1, "torso": -0.08}},
    {"time": 2.0, "motors": {"neck": -0.1, "torso": 0.08}},
    {"time": 3.0, "motors": {"neck": 0.0, "torso": 0.0}},
]


# --- Backwards-compatible public alias ---

basic_sequences: Dict[str, List[Dict[str, Any]]] = BASIC_GESTURES
"""Legacy name for the gesture registry.

This is the same object as ``BASIC_GESTURES``, not a copy. Mutations through
either name are visible through the other, preserving existing call sites.
"""
