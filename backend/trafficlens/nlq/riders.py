"""Consume rider spans before the generic person/colour and motion rules."""
from __future__ import annotations

import re

from ..schemas.state import RiderFilter

NUMBERS = {w: i for i, w in enumerate("mot hai ba bon nam sau".split(), 1)}
NUMBERS.update({str(i): i for i in range(1, 7)})
NUMBER = "|".join(NUMBERS)
CONTEXT = re.compile(r"\b(?:xe (?:may|gan may|dap|mo to|hai banh|2 banh|loai khac|ba gac)|phuong tien khac|loai xe khac|moto|motorcycle|motorbike|scooter|bicycle|nguoi lai|tai xe|nguoi dieu khien|nguoi ngoi sau)\b")
COUNT = re.compile(rf"\b(?:(?:dang )?cho |co )?({NUMBER}|khong xac dinh) nguoi\b")
ROLE = (rf"(?P<driver>nguoi (?:lai|dieu khien)|tai xe|lai xe)|"
        rf"(?P<passenger>(?:nguoi )?ngoi (?:o )?(?:phia )?sau|nguoi sau|hanh khach)|"
        rf"nguoi (?:thu |so )?(?P<index>{NUMBER})|"
        r"(?P<any>nguoi)(?= (?:mac|ao|doi|mu|non|khong|chua ro))")


def parse_riders(tokens, palette):
    if not CONTEXT.search(tokens.joined):
        return None, []
    count = None
    for match in tokens.finditer(COUNT):
        count = NUMBERS.get(match[1], "unknown")
        tokens.consume(*match.span())
    colors = "|".join(sorted(palette, key=len, reverse=True))
    garment = rf"(?P<shirt>(?:mac )?ao(?: khoac| mua)?) (?:mau )?(?P<shirt_color>{colors})"
    helmet = (rf"(?P<negative>khong (?:co |doi )?)?(?:co )?(?:doi )?(?P<head>mu|non)"
              rf"(?: bao hiem)?(?: (?:mau )?(?P<helmet_color>{colors}))?")
    unclear = r"(?P<unclear>chua ro (?:co )?doi (?:mu|non)(?: bao hiem)?(?: hay khong)?)"
    pattern = re.compile(rf"\b(?:{ROLE}|{garment}|{unclear}|{helmet})\b")
    rules = []
    current = None
    for m in tokens.finditer(pattern):
        if m["shirt"] or m["head"] or m["unclear"]:
            if current is None:
                current = RiderFilter()
                rules.append(current)
            if m["shirt"]:
                current.shirt_color = palette[m["shirt_color"]]
            elif m["unclear"]:
                current.helmet_status = "unknown"
            else:
                current.helmet_status = "no_helmet" if m["negative"] else "helmet"
                if m["helmet_color"] and not m["negative"]:
                    current.helmet_color = palette[m["helmet_color"]]
        else:
            if m["driver"]:
                current = RiderFilter(role="driver")
            elif m["passenger"]:
                current = RiderFilter(role="passenger")
            elif m["index"]:
                current = RiderFilter(rider_index=NUMBERS[m["index"]])
            else:
                current = RiderFilter()
            rules.append(current)
        tokens.consume(*m.span())
    if len(rules) > 6:
        from ..core.errors import DomainError
        raise DomainError("Mỗi xe hỗ trợ tối đa 6 người.")
    return count, rules
