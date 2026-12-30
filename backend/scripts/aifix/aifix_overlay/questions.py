"""What "người" means in a question. The original parser turns every "người / people" into the object type "person", so
"xe hai bánh chở hai người" searched pedestrians only and "xe máy chở hai người" mixed pedestrians into the motorbikes.
Three rules, applied around RuleBasedParser._vehicles / ._colors (normalised words, no diacritics):

1. people after a vehicle describe it ("xe buýt chở nhiều người", "bus with many people"): no "person" type;
   not after "và / hoặc / and …" or a comma: "xe máy và người" still means both;
2. people who ride ("người đi xe", "người mặc áo đỏ đi xe máy", "people on motorbikes") are the vehicle: the type that
   is named, otherwise motorcycle or bicycle. The same two types for "xe hai bánh";
3. a colour that belongs to a helmet, hat or bag is not the colour of the object; neither is the colour of the clothes
   when the object is a vehicle. It stays in the question that CLIP receives.

Everything else is left to the original parser: "người đứng cạnh xe buýt", "người chờ xe buýt", "người đi bộ" …
"""

from __future__ import annotations

import re
from typing import Any

from trafficlens.nlq import parser as nlq

VEHICLES = ["car", "truck", "bus", "motorcycle", "bicycle"]
TWO_WHEELERS = ["motorcycle", "bicycle"]


def _any(words: Any) -> str:
    return "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))


def _word(pattern: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![0-9a-z])(?:{pattern})(?![0-9a-z])")


_TWO = r"xe (?:hai|2) banh|two[- ]wheelers?"
_OTHER_XE = r"lan|day|keo|cuu|chua|ba|lu|cau|rac|van|jeep|jeepney|lam"  # "xe lăn", "xe cứu thương" … have no type of their own
_PLACE = {"bai", "ben", "nha", "lan", "luong"}  # "bãi xe", "bến xe", "làn xe" … are not vehicles
_COORDINATOR = _word(r"va|voi|cung|hoac|hay|lan|and|or")
_NOT_RIDING = r"va|voi|hoac|hay|and|or|dung|cho|doi|canh|gan|ben|truoc|qua|len|xuong|near|next|beside|behind|waiting|standing"


def _build_patterns() -> None:
    """From the parser's current phrase list (others.py may have added "jeepney", "xe van" … at start-up)."""
    global _PEOPLE, _NAMED, _VEHICLE, _RIDER
    _PEOPLE = _any(p for p, t in nlq.VEHICLE_PHRASES.items() if t == "person")
    _NAMED = _any(p for p, t in nlq.VEHICLE_PHRASES.items() if t != "person")
    _VEHICLE = rf"{_TWO}|{_NAMED}|xe|phuong tien|vehicles?"
    _RIDER = _word(
        rf"(?P<people>{_PEOPLE}) (?:(?!(?:{_NOT_RIDING}) )[0-9a-z]+ ){{0,6}}?"
        r"(?:di|chay|lai|cuoi|dieu khien|ngoi tren|ngoi sau|tren|bang|on|riding|driving) (?:chiec |con |cai |mot |a |an |the |their )?"
        rf"(?P<vehicle>{_VEHICLE})(?! (?:{_OTHER_XE})(?![0-9a-z]))"
    )


_build_patterns()
_HEADWEAR = r"mu bao hiem|non bao hiem|mu|non|ba lo|balo|tui xach|tui"
_CLOTHES = r"ao khoac|ao mua|ao|quan"
_HEADWEAR_EN = r"helmet|hat|cap|backpack|bag"
_CLOTHES_EN = r"shirt|jacket|raincoat|coat|clothes"
_COLOUR = _any([*nlq.COLOR_PHRASES, *nlq.AMBIGUOUS_COLORS])


def _worn_colours(vehicles_only: bool) -> re.Pattern[str]:
    vi, en = (f"{_HEADWEAR}|{_CLOTHES}", f"{_HEADWEAR_EN}|{_CLOTHES_EN}") if vehicles_only else (_HEADWEAR, _HEADWEAR_EN)
    return _word(rf"(?:{vi}) (?:mau )?(?P<after>{_COLOUR})|(?P<before>{_COLOUR}) (?:{en})")


_WORN_BY_PEOPLE, _WORN_BY_RIDERS = _worn_colours(False), _worn_colours(True)


def _describes_a_vehicle(toks: Any, person: re.Match[str]) -> bool:
    """Rule 1: a vehicle comes first, with nothing that starts another object in between."""
    heads = []
    for m in _word(_VEHICLE).finditer(toks.joined, 0, person.start()):
        first = toks.span(m.start(), m.end())[0]
        if toks.free(m.start(), m.end()) and not (first and toks.normalised[first - 1] in _PLACE):
            heads.append(m)
    if not heads:
        return False
    between = toks.span(heads[-1].start(), person.start())
    if any(toks.original[i].endswith((",", ";", ".")) for i in between):
        return False
    return not _COORDINATOR.search(toks.joined, heads[-1].end(), person.start())


def vehicle_types() -> list[str]:
    """The five vehicle types, plus "other" when others.py added it."""
    extra = [t for t in dict.fromkeys(nlq.VEHICLE_PHRASES.values()) if t not in VEHICLES and t != "person"]
    return [*VEHICLES, *extra]


def find_vehicles(toks: Any, original: Any) -> list[str]:
    types: list[str] = []
    for m in list(_RIDER.finditer(toks.joined)):
        if toks.free(m.start("people"), m.end("people")):
            toks.consume(m.start("people"), m.end("people"))
            if m.group("vehicle") in ("xe", "phuong tien", "vehicle", "vehicles"):
                types += TWO_WHEELERS
    for m in list(toks.finditer(_word(_PEOPLE))):
        if _describes_a_vehicle(toks, m):
            toks.consume(m.start(), m.end())
            types.append("vehicle")
    for m in list(toks.finditer(_word(_TWO))):
        toks.consume(m.start(), m.end())
        types += TWO_WHEELERS
    types += original(toks)
    if "vehicle" in types:  # "xe chở nhiều người": any vehicle, unless the question names one
        types = [t for t in types if t != "vehicle"] or vehicle_types()
    toks.vehicles_only = bool(types) and "person" not in types
    return list(dict.fromkeys(types))


def find_colours(toks: Any, original: Any) -> list[str]:
    pattern = _WORN_BY_RIDERS if getattr(toks, "vehicles_only", False) else _WORN_BY_PEOPLE
    hidden = []
    for m in pattern.finditer(toks.joined):
        group = "after" if m.group("after") else "before"
        hidden += [i for i in toks.span(m.start(group), m.end(group)) if not toks.used[i]]
    for i in hidden:  # invisible to the colour filter …
        toks.used[i] = True
    colours = original(toks)
    for i in hidden:  # … but still part of the description
        toks.used[i] = False
    return colours


def install_people_words() -> None:
    _build_patterns()
    vehicles, colours = nlq.RuleBasedParser._vehicles, nlq.RuleBasedParser._colors
    nlq.RuleBasedParser._vehicles = staticmethod(lambda toks: find_vehicles(toks, vehicles))
    nlq.RuleBasedParser._colors = staticmethod(lambda toks: find_colours(toks, colours))
