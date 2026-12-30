"""Words for trucks that the rule parser does not know, and two it misreads.

* New phrases → type "truck": xe đầu kéo, xe bồn, xe cẩu, xe trộn bê tông, xe thùng, rơ moóc, bán tải …
* A kind of truck is more specific than the class "truck", and the parser drops it once the class is known
  ("xe container đỏ" → truck + red). The kind is put back into ``semantic_text`` so that CLIP ranks by it.
* "xe bên trái đường" is not a dump truck: without diacritics "bên" equals "ben". The word as typed decides.
"""

from __future__ import annotations

import functools
import re
import unicodedata

from trafficlens.nlq import parser as nlq

# "ban tai" (pickup) is a truck here because YOLO's COCO classes have no pickup and mostly call it one.
NEW_PHRASES = (
    "xe dau keo", "dau keo", "xe bon", "xe cau", "xe tron be tong", "xe be tong", "xe thung", "xe tai thung",
    "xe ro mooc", "ro mooc", "somi ro mooc", "xe cuon", "xe ban tai", "ban tai", "pickup truck", "pickup",
    "dump truck", "tanker truck", "tanker", "tow truck", "semi truck", "trailer", "lorries",
)
# Kinds with a look of their own; plain "xe tải" / "truck" says nothing beyond the class.
KINDS = (*NEW_PHRASES, "xe container", "container", "xe ben")
BEN_AS_SIDE = re.compile(r"(?<!\w)xe\s+bên(?!\w)", re.IGNORECASE)


def kind_in(text: str) -> str | None:
    """The truck kind named in the question, as typed (longest phrase first)."""
    tokens = nlq._Tokens.build(text)
    for phrase in sorted(KINDS, key=len, reverse=True):
        for match in tokens.phrase(phrase):
            return " ".join(tokens.original[i] for i in tokens.span(match.start(), match.end())).strip(" ?.!,")
    return None


def install_truck_words() -> None:
    if getattr(nlq.RuleBasedParser.parse, "_nlsearch", False):
        return
    nlq.VEHICLE_PHRASES.update({phrase: "truck" for phrase in NEW_PHRASES})
    original = nlq.RuleBasedParser.parse

    @functools.wraps(original)
    def parse(self, text, now):
        # "xe phía trái đường": same meaning, and nothing in it looks like a vehicle type.
        text = BEN_AS_SIDE.sub("xe phía", unicodedata.normalize("NFC", text))
        parsed = original(self, text, now)
        if parsed.relation is None and "truck" in parsed.filters.vehicle_type and (kind := kind_in(text)):
            rest = parsed.semantic_text or ""
            parsed.semantic_text = f"{kind} {rest}".strip()
        return parsed

    parse._nlsearch = True
    nlq.RuleBasedParser.parse = parse
