"""Lỗi 3, API side: the object type "other" ("Phương tiện khác") that the AI worker gives to a truck track CLIP does
not see as a truck (patches.other_vehicle): jeepneys, vans, three-wheelers. Start-up additions, in memory only:

- the Vietnamese label, so result titles read "Phương tiện khác màu đỏ · đang chuyển động";
- the words that ask for it (normalised, no diacritics). "van" alone is left out: without diacritics it is also "văn"
  (street names) and "vẫn"; "xe van" counts only when "van" was typed without diacritics, so "xe vẫn đứng yên" is
  not a van;
- the type list of the LLM parser's JSON schema.
"""

from __future__ import annotations

from typing import Any

from trafficlens.domain import vocabulary
from trafficlens.nlq import parser as nlq

OTHER = "other"
LABEL_VI = "Phương tiện khác"
PHRASES = (
    "phuong tien khac", "loai xe khac", "xe loai khac", "jeepney", "jeepneys", "xe jeepney", "xe van",
    "xe lam", "xe ba gac", "ba gac", "other vehicle", "other vehicles", "unknown vehicle", "unknown vehicles",
)


def _plain(token: str) -> str:
    return token.strip(".,;:!?\"'()").lower()


def mask_vans(toks: Any, original: Any) -> list[str]:
    """"xe vẫn / xe văn": the word after "xe" had diacritics, so it is not "van"; hidden from the phrase match only."""
    hidden = [
        i for i in range(1, len(toks.normalised))
        if toks.normalised[i - 1] == "xe" and toks.normalised[i] == "van" and _plain(toks.original[i]) != "van"
        and not toks.used[i]
    ]
    for i in hidden:
        toks.used[i] = True
    try:
        return original(toks)
    finally:
        for i in hidden:
            toks.used[i] = False


def install_other_vehicle_words() -> None:
    vocabulary.VEHICLE_LABELS_VI.setdefault(OTHER, LABEL_VI)
    for phrase in PHRASES:
        nlq.VEHICLE_PHRASES.setdefault(phrase, OTHER)
    try:
        from trafficlens.nlq import llm

        enum = llm.SCHEMA["properties"]["filters"]["properties"]["vehicle_type"]["items"]["enum"]
        if OTHER not in enum:
            enum.append(OTHER)
    except (ImportError, KeyError):  # LLM parser not installed / another schema: the rules parser is enough
        pass
    vehicles = nlq.RuleBasedParser._vehicles
    nlq.RuleBasedParser._vehicles = staticmethod(lambda toks: mask_vans(toks, vehicles))
