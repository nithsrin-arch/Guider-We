"""Conversation between Gigi and the person during guide mode.

The person talks naturally; :func:`parse_intent` maps an utterance to one of a
small set of intents that the session state machine understands:

=============  ===============================================================
intent         examples
=============  ===============================================================
``navigate``   "take me to the door", "where is the kitchen", "find a chair"
``stop``       "stop", "pause", "hold on"
``resume``     "continue", "keep going", "let's go"
``describe``   "what do you see", "what's around me", "where am I"
``help``       "help", "emergency", "I fell", "call someone"
``yes``/``no`` answers in the decision phase ("yes", "cross", "wait", "no")
``repeat``     "say that again", "repeat"
``greet``      "hi Gigi", "hello"
``thanks``     "thank you"
``quit``       "goodbye", "end guide", "we're done"
``chat``       anything else (optionally answered by the LLM)
=============  ===============================================================

Keyword rules are used first so the guide works fully offline; when
``use_llm`` is enabled, ``chat`` utterances are answered by the configured
Ollama/OpenAI client with a short, safety-first system prompt.
"""

from __future__ import annotations

import logging
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

from gigi.guide.detector import Detection

logger = logging.getLogger("gigi.guide.dialogue")

# Name the robot uses for itself in guide mode.
ROBOT_NAME = "Guider-We"


@dataclass
class Intent:
    name: str
    target: str = ""
    text: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "target": self.target, "text": self.text}


_NAV_PATTERNS = [
    r"(?:take|bring|lead|guide|walk|get) me (?:to|towards|toward) (?:the |a |an |my )?(?P<t>.+)",
    r"(?:i (?:want|need|would like) to (?:go|get) to) (?:the |a |an |my )?(?P<t>.+)",
    r"(?:where(?:'s| is| are)) (?:the |a |an |my )?(?P<t>.+)",
    r"(?:find|locate|look for|search for|show me) (?:the |a |an |my )?(?P<t>.+)",
    r"(?:go|navigate|head) (?:to|towards|toward) (?:the |a |an |my )?(?P<t>.+)",
]

_WORDS = {
    "help": ["help", "emergency", "i fell", "i'm hurt", "i am hurt", "call someone", "sos", "danger"],
    "stop": ["stop", "halt", "pause", "hold on", "freeze", "wait a moment"],
    "quit": ["goodbye", "good bye", "bye", "end guide", "exit guide", "stop guiding", "we're done",
             "we are done", "that's all", "finish"],
    "describe": ["what do you see", "what can you see", "what's around", "what is around",
                 "describe", "where am i", "where are we", "look around", "what's in front",
                 "what is in front"],
    "resume": ["continue", "keep going", "let's go", "lets go", "resume", "go on", "carry on"],
    "repeat": ["repeat", "say that again", "say again", "what did you say", "pardon"],
    "thanks": ["thank you", "thanks", "thank u"],
    "greet": ["hello", "hi gigi", "hey gigi", "hi guider", "hey guider", "hi", "hey", "good morning", "good afternoon"],
}

_YES = ["yes", "yeah", "yep", "sure", "ok", "okay", "continue", "cross", "go ahead", "let's go",
        "go", "proceed", "use the stairs", "correct"]
_NO = ["no", "nope", "not", "wait", "don't", "do not", "not now", "not yet", "stay", "another way",
       "stop", "hold"]


def _clean(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s']", " ", text)
    return " ".join(text.split())


def _has(text: str, phrases: Sequence[str]) -> bool:
    return any(re.search(rf"(?:^|\b){re.escape(p)}(?:\b|$)", text) for p in phrases)


YES_NO_PROMPT = "Please say yes, or no."
TURN_PROMPT = "Okay. Do you want to turn right, or turn left? Please say turn right, or turn left."
_LEFT = ["left", "lift", "loft"]      # how speech recognition sometimes writes "left"
_RIGHT = ["right", "write", "rite", "wright"]


def parse_turn(text: str) -> str | None:
    """'turn left' / 'go right' / 'left' -> "left" / "right"; else None."""
    t = _clean(text)
    if not t:
        return None
    if _has(t, ["right now", "all right", "alright", "that's right", "you're right"]) and not _has(t, ["turn", "go"]):
        return None
    left, right = _has(t, _LEFT), _has(t, _RIGHT)
    if left and not right:
        return "left"
    if right and not left:
        return "right"
    if left and right:                              # both said: the last one counts
        words = t.split()
        for w in reversed(words):
            if w in _LEFT:
                return "left"
            if w in _RIGHT:
                return "right"
    return None


def parse_decision(text: str) -> str | None:
    """Return ``"yes"``, ``"no"`` or ``None`` for a decision-phase answer."""
    t = _clean(text)
    if not t:
        return None
    yes, no = _has(t, _YES), _has(t, _NO)
    if yes and not no:
        return "yes"
    if no and not yes:
        return "no"
    if yes and no:  # "no, let's go" -> trust the first word
        first = t.split()[0]
        return "no" if first in _NO else "yes"
    return None


# How speech recognition often writes the destinations (fixed before parsing).
MISHEARD: dict[str, str] = {
    "dor": "door", "dore": "door", "doer": "door", "dour": "door", "doar": "door", "dooor": "door",
    "the or": "door", "da door": "the door", "tha door": "the door", "to door": "to the door",
    "chare": "chair", "cher": "chair", "chairs": "chair", "share": "chair", "cheer": "chair",
    "exits": "exit", "exist": "exit", "egzit": "exit", "eggs it": "exit", "x it": "exit",
    "takement": "take me", "takeme": "take me", "take meet": "take me", "tick me": "take me",
    "tech me": "take me", "check me": "take me", "taking me": "take me", "takes me": "take me",
    "bring meet": "bring me", "gimme": "give me",
}


def fix_mishearing(text: str) -> str:
    """Correct common recognition slips: "takement to the dor" -> "take me to the door"."""
    t = _clean(text)
    for wrong in sorted(MISHEARD, key=len, reverse=True):
        t = re.sub(rf"\b{re.escape(wrong)}\b", MISHEARD[wrong], t)
    return " ".join(t.split())


def parse_intent(text: str) -> Intent:
    t = fix_mishearing(text)
    if not t:
        return Intent("none", text=text)
    t = re.sub(r"^(?:hey |hi |ok |okay )?(?:gigi|guider we|guide we|guider)[, ]*", "", t).strip() or t
    if _has(t, _WORDS["describe"]):
        return Intent("describe", text=text)
    # Navigation before "help": "can you help me find the door" is a request,
    # not an emergency.
    for pattern in _NAV_PATTERNS:
        m = re.search(pattern, t)
        if m:
            target = re.sub(r"\b(please|now|for me|gigi|guider we|guider)\b", "", m.group("t")).strip()
            if target:
                return Intent("navigate", target=" ".join(target.split()), text=text)
    # A bare destination ("door", "the exit") means "take me there".
    from gigi.guide.navigator import SYNONYMS

    bare = re.sub(r"^(?:the|a|an|my)\s+", "", t)
    if bare in SYNONYMS:
        return Intent("navigate", target=bare, text=text)
    if _has(t, _WORDS["help"]):
        return Intent("help", text=text)
    for name in ("quit", "stop", "resume", "repeat", "thanks", "greet"):
        if _has(t, _WORDS[name]):
            return Intent(name, text=text)
    # Misheard requests ("takement to the door", "tick me to door"): a known
    # place in the sentence is taken as "take me there".
    place = find_place(t)
    if place and not _has(t, ["don't", "do not", "not to", "away from"]):
        return Intent("navigate", target=place, text=text)
    return Intent("chat", text=text)


def find_place(text: str) -> str | None:
    """The longest known destination named anywhere in ``text`` (or None)."""
    import difflib

    from gigi.guide.navigator import SYNONYMS

    t = fix_mishearing(text)
    for name in sorted(SYNONYMS, key=len, reverse=True):
        if name in ("sign",):
            continue
        if re.search(rf"\b{re.escape(name)}s?\b", t):
            if name in ("door", "doorway"):
                from gigi.guide.doors import kind_name, parse_door_kind

                wanted = parse_door_kind(t)          # "the glass door" -> "glass door"
                if wanted:
                    return kind_name(wanted)
            return name
    # Near misses of one-word places ("doore", "chiar"): close spelling counts.
    singles = [n for n in SYNONYMS if " " not in n and len(n) >= 4 and n != "sign"]
    for word in t.split():
        if len(word) >= 3:
            close = difflib.get_close_matches(word, singles, n=1, cutoff=0.8)
            if close:
                return close[0]
    return None


def _side(offset: float, mirror: bool = False) -> str:
    if mirror:
        offset = -offset
    if offset < -0.35:
        return "on your left"
    if offset > 0.35:
        return "on your right"
    return "in front of you"


def describe_scene(detections: Sequence[Detection], mirror: bool = False, limit: int = 4) -> str:
    """Speakable summary of what the camera sees, closest things first."""
    if not detections:
        return "I don't see anything I recognise right now. Try turning slowly."
    ordered = sorted(detections, key=lambda d: d.area_ratio, reverse=True)
    phrases: list[str] = []
    seen: Counter[tuple[str, str]] = Counter()
    for d in ordered:
        label = f"location marker {d.extra.get('id')}" if d.source == "aruco" else d.label
        side = _side(d.center_offset, mirror)
        seen[(label, side)] += 1
    for (label, side), n in list(seen.items())[:limit]:
        noun = f"{n} {label}s" if n > 1 else (f"an {label}" if label[0] in "aeiou" else f"a {label}")
        phrases.append(f"{noun} {side}")
    if len(phrases) == 1:
        return f"I can see {phrases[0]}."
    return "I can see " + ", ".join(phrases[:-1]) + f", and {phrases[-1]}."


GUIDE_SYSTEM_PROMPT = (
    f"You are {ROBOT_NAME}, a friendly robot guide helping a person walk safely to a place. "
    "Answer in one or two short spoken sentences. Never invent directions: the camera "
    "system gives directions. If the person seems in danger, tell them to stop and "
    "ask for help from someone nearby."
)


class GuideDialogue:
    """Generates the robot's lines and (optionally) LLM small talk."""

    def __init__(self, use_llm: bool = False) -> None:
        self.use_llm = use_llm
        self._llm: Any = None
        self.last_said = ""

    def _client(self) -> Any:
        if self._llm is None:
            try:
                if os.environ.get("OPENAI_API_KEY"):
                    from gigi.interaction.llm.client import OpenAILLMClient

                    self._llm = OpenAILLMClient()
                else:
                    from gigi.interaction.llm.client import OllamaLLMClient

                    self._llm = OllamaLLMClient()
            except Exception as exc:
                logger.warning("LLM unavailable: %s", exc)
                self.use_llm = False
        return self._llm

    # Canned lines -----------------------------------------------------------
    @staticmethod
    def greeting() -> str:
        return "Where should I take you? For example, say: the door, a chair, or the exit."

    @staticmethod
    def ask_destination() -> str:
        return "Where would you like to go? For example, say: take me to the door."

    @staticmethod
    def unknown_target(target: str) -> str:
        return (f"Sorry, I don't know how to find {target} yet. "
                "You can ask for a door, a chair, the stairs, the exit, or a place marker.")

    @staticmethod
    def start_guiding(target: str) -> str:
        return f"Okay, let's go to the {target}. Hold me so my camera looks ahead, and turn slowly."

    @staticmethod
    def arrived(target: str) -> str:
        return f"We made it! You are at the {target}. Great job!"

    @staticmethod
    def help_message() -> str:
        return ("Stopping now. I am alerting for help. Please stay where you are, "
                "and ask someone nearby to help you.")

    @staticmethod
    def decision_timeout() -> str:
        return "I didn't hear an answer, so let's wait here to be safe. Say continue when you are ready."

    def chat(self, text: str) -> str:
        if self.use_llm:
            client = self._client()
            if client is not None:
                try:
                    reply = client.get_completion(GUIDE_SYSTEM_PROMPT, text)
                    if reply:
                        return reply.strip().split("\n")[0][:300]
                except Exception as exc:
                    logger.warning("LLM chat failed: %s", exc)
        return ("I'm here to guide you. You can say: take me to the door, what do you see, "
                "stop, or help.")
