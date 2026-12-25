"""Standardised descriptions "colour type motion" (HCMIU-CVIP and MVR: ``t = a_c + a_t + a_m``).

Used on both sides, so the car encoder meets the same sentences in training and in production:
* training: :func:`standardise` rewrites the free English captions of CityFlow-NL;
* production: :func:`standard_texts` builds the sentence from the attributes parsed out of the Vietnamese question.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

# cluster name → words used by the annotators
COLOUR_WORDS: dict[str, tuple[str, ...]] = {
    "white": ("white", "whitish", "cream", "ivory", "pearl"),
    "black": ("black", "blackish"),
    "gray": ("gray", "grey", "greyish", "grayish", "charcoal"),
    "silver": ("silver", "silvery"),
    "red": ("red", "reddish", "maroon", "burgundy", "crimson"),
    "blue": ("blue", "bluish", "navy", "teal"),
    "green": ("green", "greenish"),
    "yellow": ("yellow", "yellowish", "gold", "golden"),
    "orange": ("orange",),
    "brown": ("brown", "brownish", "beige", "bay", "tan"),
    "purple": ("purple", "violet"),
}
TYPE_WORDS: dict[str, tuple[str, ...]] = {
    "pickup truck": ("pickup truck", "pick-up truck", "pickup-truck", "pickup", "pick-up", "pick up"),
    "bus": ("bus", "coach"),
    "truck": ("cargo truck", "box truck", "tow truck", "trailer", "semi", "lorry", "truck"),
    "van": ("minivan", "mini van", "mini-van", "mpv", "van"),
    "suv": ("suv", "crossover", "jeep", "sport utility vehicle", "cuv"),
    "wagon": ("station wagon", "wagon"),
    "hatchback": ("hatchback", "hatch back"),
    "coupe": ("mini cooper", "coupe", "coup"),
    "sedan": ("sedan", "saloon"),
    "motorcycle": ("motorcycle", "motorbike", "scooter"),
    "car": ("car", "vehicle", "automobile"),
}
MOTION_WORDS: dict[str, tuple[str, ...]] = {
    "left": ("turn left", "turns left", "turning left", "turned left", "left turn", "make a left", "makes a left", "making a left", "go left", "goes left"),
    "right": ("turn right", "turns right", "turning right", "turned right", "right turn", "make a right", "makes a right", "making a right", "go right", "goes right"),
    "stop": ("stop", "stops", "stopped", "stopping", "waits", "waiting", "parked", "halts"),
    "straight": ("straight", "forward", "drives through", "goes through", "runs down", "drives down", "goes down", "keeps going", "ahead"),
}
MOTION_TEXT = {"straight": "go straight", "left": "turn left", "right": "turn right", "stop": "stop"}


def _pattern(words: Sequence[str]) -> re.Pattern[str]:
    return re.compile(r"(?<![a-z])(?:" + "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) + r")(?![a-z])")


_COLOURS = {name: _pattern(words) for name, words in COLOUR_WORDS.items()}
_TYPES = {name: _pattern(words) for name, words in TYPE_WORDS.items()}
_MOTIONS = {name: _pattern(words) for name, words in MOTION_WORDS.items()}


def _first(patterns: dict[str, re.Pattern[str]], text: str) -> str | None:
    """The cluster whose word comes first: the described vehicle precedes "behind a red truck"."""
    found = [(m.start(), -len(m.group(0)), name) for name, p in patterns.items() if (m := p.search(text))]
    return min(found)[2] if found else None


def attributes(caption: str) -> tuple[str | None, str | None, str | None]:
    """(colour, type, motion) of an English caption. A turn wins over "stop" and "straight" ("stops, then turns left")."""
    text = caption.lower()
    motion = next((m for m in ("left", "right", "stop", "straight") if _MOTIONS[m].search(text)), None)
    return _first(_COLOURS, text), _first(_TYPES, text), motion


def compose(colour: str | None, kind: str | None, motion: str | None) -> str:
    return " ".join(part for part in (colour, kind or "vehicle", MOTION_TEXT.get(motion or "")) if part)


def standardise(caption: str) -> str:
    return compose(*attributes(caption))


# TrafficLens object types → nouns of the clusters above ("bicycle" and "person" only reach CLIP)
NOUNS = {"car": "car", "truck": "truck", "bus": "bus", "motorcycle": "motorcycle", "bicycle": "bicycle", "person": "person", "other": "van"}


def standard_texts(types: Sequence[str], colours: Sequence[str], turn: str | None = None, limit: int = 6) -> list[str]:
    """Alternatives of one description: "xe máy xanh" → "blue motorcycle", "green motorcycle"."""
    nouns = list(dict.fromkeys(NOUNS.get(t, "vehicle") for t in types)) or ["vehicle"]
    return [compose(c, noun, turn) for noun in nouns for c in (list(colours) or [None])][:limit]
