"""Rule-based natural-language query parser (Vietnamese with/without diacritics, English).

Produces the intermediate representation of thesis section 2.5.3 (``ParsedQuery``): intent detection
(search / count / trace) and slot filling (vehicle type, colour, plate, cameras, time range, direction),
plus ``semantic_text`` — the open description that cannot be mapped to attributes and is matched with
CLIP vectors. Spans are consumed in a fixed order so that, e.g., "Xanh" inside the place name
"Hàng Xanh" is never read as a colour, and "đến" in "7 giờ đến 8 giờ" is never read as black.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

from ..core.util import norm
from ..schemas.state import ParsedQuery, QueryFilters

TRACE_CUES = (
    "di dau", "roi di", "di tiep", "truy vet", "hanh trinh", "lo trinh", "duong di", "di qua nhung",
    "where did", "where does", "where is it going", "trace", "route", "trajectory", "track the",
)
COUNT_CUES = ("bao nhieu", "so luong", "dem so", "dem xe", "thong ke", "how many", "count", "number of")

VEHICLE_PHRASES: dict[str, str] = {
    "xe tai": "truck", "xe ben": "truck", "xe container": "truck", "container": "truck",
    "truck": "truck", "trucks": "truck", "lorry": "truck",
    "xe buyt": "bus", "xe bus": "bus", "xe khach": "bus", "bus": "bus", "buses": "bus",
    "o to": "car", "oto": "car", "xe hoi": "car", "xe con": "car", "xe 4 banh": "car", "taxi": "car",
    "car": "car", "cars": "car", "sedan": "car", "suv": "car",
    "xe may": "motorcycle", "xe gan may": "motorcycle", "xe mo to": "motorcycle", "moto": "motorcycle",
    "motorbike": "motorcycle", "motorbikes": "motorcycle", "motorcycle": "motorcycle", "scooter": "motorcycle",
    "xe dap": "bicycle", "bicycle": "bicycle", "bike": "bicycle",
}
COLOR_PHRASES: dict[str, list[str]] = {
    "xanh duong": ["blue"], "xanh nuoc bien": ["blue"], "xanh da troi": ["blue"], "xanh lam": ["blue"],
    "xanh la cay": ["green"], "xanh la": ["green"], "xanh luc": ["green"], "xanh reu": ["green"],
    "xanh": ["blue", "green"],
    "trang": ["white"], "vang": ["yellow"], "nau": ["brown"], "xam": ["gray", "silver"],
    "white": ["white"], "black": ["black"], "red": ["red"], "blue": ["blue"], "green": ["green"],
    "yellow": ["yellow"], "grey": ["gray"], "gray": ["gray"], "silver": ["silver"], "orange": ["orange"],
    "brown": ["brown"],
}
# Words that are also common non-colour words: only accepted after "màu" or right after a vehicle word.
AMBIGUOUS_COLORS: dict[str, list[str]] = {"den": ["black"], "do": ["red"], "bac": ["silver"], "cam": ["orange"]}
DIRECTIONS: dict[str, str] = {
    "trai sang phai": "ltr", "left to right": "ltr", "phai sang trai": "rtl", "right to left": "rtl",
    "di len": "up", "huong len": "up", "upward": "up", "di xuong": "down", "huong xuong": "down", "downward": "down",
}
STOPWORDS = {
    "tim", "kiem", "tra", "cuu", "cho", "toi", "minh", "xem", "hien", "thi", "cac", "nhung", "nao", "co",
    "mau", "qua", "di", "tai", "o", "trong", "khoang", "luc", "vao", "video", "canh", "doan", "hay", "giup",
    "chiec", "cai", "xe", "phuong", "tien", "la", "va", "voi", "cua", "duoc", "khong", "nhe", "a", "the",
    "an", "find", "show", "me", "all", "of", "at", "in", "on", "with", "vehicle", "vehicles", "please",
    "that", "which", "is", "are", "was", "were", "nay", "do", "kia", "roi", "ve", "tu", "den", "giua",
    "near", "around", "from", "to", "bien", "so", "bks", "plate", "number", "duong", "nga", "gio", "sang",
    "chieu", "hom", "ngay",
}
PLATE_RE = re.compile(
    r"(?<![0-9a-z])(\d{2}[a-z]{1,2}\d?)[\s\-.]*(\d{3}[\s.]?\d{1,2}|\d{4,5})(?![0-9a-z])", re.IGNORECASE
)
PARTIAL_PLATE_RE = re.compile(r"(?:bien so|bien|plate|bks)\s+([0-9a-z*.\-]{3,10})", re.IGNORECASE)
CAMERA_RE = re.compile(r"\bcam(?:era)?[\s\-_]?(\d{1,3})\b")
CLOCK = r"(\d{1,2})(?:\s*(?:gio|h|g|:)\s*(\d{1,2})?(?:\s*phut)?)?"
RANGE_RE = re.compile(
    rf"(?:\b(?:tu|from|between)\s+)?{CLOCK}\s*(am|pm|sang|chieu|toi)?\s*(?:den|toi|-|–|to|and)\s*{CLOCK}\s*(?:(am|pm|sang|chieu|toi)(?!\s+(?:nay|qua|hom)))?"
)
AT_RE = re.compile(rf"\b(?:luc|at|khoang|around)\s+{CLOCK}\s*(?:(am|pm|sang|chieu|toi)(?!\s+(?:nay|qua|hom)))?")
AGO_RE = re.compile(r"(\d{1,3})\s*(phut|gio|tieng|minutes?|mins?|hours?|h)\s*(truoc|ago|qua)")
LAST_RE = re.compile(r"(?:trong|last|past)\s+(\d{1,3})\s*(phut|gio|tieng|minutes?|mins?|hours?)\s*(?:qua|vua qua)?")
DATE_RE = re.compile(r"\b(?:ngay\s+)?(\d{1,2})[/\-](\d{1,2})(?:[/\-](\d{4}))?\b")
DAY_PART_RE = re.compile(r"(?:\bbuoi\s+)?\b(sang|trua|chieu|toi|dem)\s+(hom nay|hom qua|hom kia|nay|qua)\b")
BUOI_RE = re.compile(r"\bbuoi\s+(sang|trua|chieu|toi|dem)\b")
EN_PART_RE = re.compile(r"\b(this|yesterday)\s+(morning|afternoon|evening|night)\b|\btonight\b")
PARTS_OF_DAY: dict[str, tuple[int, int]] = {
    "sang": (5, 12), "trua": (11, 14), "chieu": (12, 18), "toi": (18, 24), "dem": (19, 24),
    "morning": (5, 12), "afternoon": (12, 18), "evening": (18, 24), "night": (19, 24),
}


@dataclass
class _Tokens:
    original: list[str]
    normalised: list[str]
    joined: str = ""
    starts: list[int] = field(default_factory=list)
    used: list[bool] = field(default_factory=list)

    @classmethod
    def build(cls, text: str) -> "_Tokens":
        original = re.findall(r"\S+", text)
        normalised = [re.sub(r"[^0-9a-z:/\-.*]", "", norm(tok)) or "_" for tok in original]
        tokens = cls(original, normalised)
        pos = 0
        for tok in normalised:
            tokens.starts.append(pos)
            pos += len(tok) + 1
        tokens.joined = " ".join(normalised)
        tokens.used = [False] * len(original)
        return tokens

    def span(self, start: int, end: int) -> list[int]:
        return [i for i, s in enumerate(self.starts) if s < end and s + len(self.normalised[i]) > start]

    def free(self, start: int, end: int) -> bool:
        return not any(self.used[i] for i in self.span(start, end))

    def consume(self, start: int, end: int) -> None:
        for i in self.span(start, end):
            self.used[i] = True

    def finditer(self, pattern: re.Pattern[str]):
        for match in pattern.finditer(self.joined):
            if self.free(match.start(), match.end()):
                yield match

    def phrase(self, phrase: str) -> list[re.Match[str]]:
        return list(self.finditer(re.compile(rf"(?<![0-9a-z]){re.escape(phrase)}(?![0-9a-z])")))


class RuleBasedParser:
    def __init__(self, aliases: dict[str, str], camera_ids: list[str]) -> None:
        self.aliases = dict(sorted(aliases.items(), key=lambda kv: -len(kv[0])))
        self.camera_ids = camera_ids

    def parse(self, text: str, now: datetime) -> ParsedQuery:
        toks = _Tokens.build(text)
        notes: list[str] = []
        intent = "search"
        for name, cues in (("trace", TRACE_CUES), ("count", COUNT_CUES)):
            for cue in cues:
                for match in toks.phrase(cue):
                    toks.consume(match.start(), match.end())
                    if intent == "search":
                        intent = name

        cameras = self._cameras(toks, notes)
        plate = self._plate(toks)
        direction = self._direction(toks)
        time_range = self._time(toks, now, notes)
        vehicles = self._vehicles(toks)
        colors = self._colors(toks)
        semantic = self._residual(toks)

        filters = QueryFilters(
            vehicle_type=vehicles,
            color=colors,
            plate=plate,
            cameras=cameras,
            time_range=[time_range[0].isoformat(), time_range[1].isoformat()] if time_range else None,
            direction=direction,
        )
        return ParsedQuery(intent=intent, filters=filters, semantic_text=semantic, parser="rules", notes=notes)

    # ------------------------------------------------------------------ slots
    def _cameras(self, toks: _Tokens, notes: list[str]) -> list[str]:
        found: list[str] = []
        for match in toks.finditer(CAMERA_RE):
            cid = f"CAM-{int(match.group(1)):02d}"
            toks.consume(match.start(), match.end())
            if cid in self.camera_ids:
                found.append(cid)
            else:
                notes.append(f"Không có camera {cid}.")
        for alias, cid in self.aliases.items():
            for match in toks.phrase(alias):
                toks.consume(match.start(), match.end())
                found.append(cid)
        return list(dict.fromkeys(found))

    def _plate(self, toks: _Tokens) -> str | None:
        for match in toks.finditer(PLATE_RE):
            toks.consume(match.start(), match.end())
            return normalise_plate(match.group(1) + match.group(2))
        for match in toks.finditer(PARTIAL_PLATE_RE):
            value = normalise_plate(match.group(1).replace("*", "%")).replace("%", "*")
            if sum(ch.isdigit() for ch in value) >= 2:
                toks.consume(match.start(), match.end())
                return value
        return None

    def _time(self, toks: _Tokens, now: datetime, notes: list[str]) -> tuple[datetime, datetime] | None:
        tz = now.tzinfo
        day, part = self._day_part(toks, now)
        for match in toks.finditer(LAST_RE):
            toks.consume(match.start(), match.end())
            return now - _amount(match.group(1), match.group(2)), now
        for match in toks.finditer(AGO_RE):
            toks.consume(match.start(), match.end())
            delta = _amount(match.group(1), match.group(2))
            if match.group(3) == "qua":
                return now - delta, now
            return now - delta * 1.5, now - delta * 0.5
        for match in toks.finditer(RANGE_RE):
            text = match.group(0)
            if not re.search(r"\d\s*(gio|h|g|:)|\b(tu|from|between)\b|am|pm", text):
                continue
            h1, m1, p1, h2, m2, p2 = match.groups()
            start_h = _hour(int(h1), p1 or p2, part)
            end_h = _hour(int(h2), p2 or p1, part)
            if start_h > 23 or end_h > 24 or int(m1 or 0) > 59 or int(m2 or 0) > 59:
                continue
            toks.consume(match.start(), match.end())
            base = day or now.date()
            start = datetime.combine(base, time(start_h, int(m1 or 0)), tz)
            end = datetime.combine(base, time(23, 59, 59) if end_h >= 24 else time(end_h, int(m2 or 0)), tz)
            if end < start:
                notes.append("Giờ kết thúc trước giờ bắt đầu; đã đảo lại.")
                start, end = end, start
            return start, end
        for match in toks.finditer(AT_RE):
            h, m, p = match.groups()
            hour = _hour(int(h), p, part)
            if hour > 23 or int(m or 0) > 59:
                continue
            toks.consume(match.start(), match.end())
            center = datetime.combine(day or now.date(), time(hour, int(m or 0)), tz)
            return center - timedelta(minutes=30), center + timedelta(minutes=30)
        if part:
            base = day or now.date()
            end = time(23, 59, 59) if part[1] >= 24 else time(part[1])
            return datetime.combine(base, time(part[0]), tz), datetime.combine(base, end, tz)
        if day:
            return datetime.combine(day, time(0), tz), datetime.combine(day, time(23, 59, 59), tz)
        return None

    @staticmethod
    def _day_part(toks: _Tokens, now: datetime) -> tuple[date | None, tuple[int, int] | None]:
        """Day and part of day. A bare "tối"/"sáng" is ambiguous ("cho tôi", "trái sang phải"), so a
        part of day is only accepted with "buổi", with a day word, or in English."""
        day: date | None = None
        part: tuple[int, int] | None = None
        offsets = {"nay": 0, "hom nay": 0, "qua": 1, "hom qua": 1, "hom kia": 2}
        for match in toks.finditer(DAY_PART_RE):
            part = PARTS_OF_DAY[match.group(1)]
            day = now.date() - timedelta(days=offsets[match.group(2)])
            toks.consume(match.start(), match.end())
            break
        if part is None:
            for match in toks.finditer(BUOI_RE):
                part = PARTS_OF_DAY[match.group(1)]
                toks.consume(match.start(), match.end())
                break
        if part is None:
            for match in toks.finditer(EN_PART_RE):
                if match.group(0) == "tonight":
                    part = PARTS_OF_DAY["evening"]
                else:
                    part = PARTS_OF_DAY[match.group(2)]
                    if match.group(1) == "yesterday":
                        day = now.date() - timedelta(days=1)
                toks.consume(match.start(), match.end())
                break
        if day is None:
            for phrase, delta in (("hom kia", 2), ("hom qua", 1), ("yesterday", 1), ("hom nay", 0), ("today", 0)):
                matches = toks.phrase(phrase)
                if matches:
                    toks.consume(matches[0].start(), matches[0].end())
                    day = now.date() - timedelta(days=delta)
                    break
        if day is None:
            for match in toks.finditer(DATE_RE):
                d, mth, year = match.groups()
                try:
                    day = date(int(year or now.year), int(mth), int(d))
                except ValueError:
                    continue
                toks.consume(match.start(), match.end())
                break
        return day, part

    @staticmethod
    def _vehicles(toks: _Tokens) -> list[str]:
        found: list[str] = []
        for phrase, vtype in sorted(VEHICLE_PHRASES.items(), key=lambda kv: -len(kv[0])):
            for match in toks.phrase(phrase):
                toks.consume(match.start(), match.end())
                found.append(vtype)
        return list(dict.fromkeys(found))

    @staticmethod
    def _colors(toks: _Tokens) -> list[str]:
        found: list[str] = []
        vehicle_words = "|".join(re.escape(p) for p in sorted(VEHICLE_PHRASES, key=len, reverse=True))
        for word, colors in AMBIGUOUS_COLORS.items():
            pattern = re.compile(rf"(?:\bmau|(?:{vehicle_words}))\s+({word})(?![0-9a-z])")
            for match in pattern.finditer(toks.joined):
                if toks.free(match.start(1), match.end(1)):
                    toks.consume(match.start(1), match.end(1))
                    found.extend(colors)
        for phrase, colors in sorted(COLOR_PHRASES.items(), key=lambda kv: -len(kv[0])):
            for match in toks.phrase(phrase):
                toks.consume(match.start(), match.end())
                found.extend(colors)
        return list(dict.fromkeys(found))

    @staticmethod
    def _direction(toks: _Tokens) -> str | None:
        for phrase, direction in DIRECTIONS.items():
            for match in toks.phrase(phrase):
                toks.consume(match.start(), match.end())
                return direction
        return None

    @staticmethod
    def _residual(toks: _Tokens) -> str | None:
        words = [
            toks.original[i]
            for i, used in enumerate(toks.used)
            if not used
            and toks.normalised[i] not in STOPWORDS
            and len(toks.normalised[i].strip("_?.!,")) > 1
        ]
        text = " ".join(words).strip(" ?.!,")
        return text or None


def normalise_plate(value: str) -> str:
    return re.sub(r"[\s\-.]", "", value).upper()


def _amount(number: str, unit: str) -> timedelta:
    n = int(number)
    return timedelta(minutes=n) if unit.startswith(("phut", "min")) else timedelta(hours=n)


def _hour(hour: int, marker: str | None, part: tuple[int, int] | None) -> int:
    if marker in ("pm", "chieu", "toi") and hour < 12:
        return hour + 12
    if marker in ("am", "sang") and hour == 12:
        return 0
    if marker is None and part and part[0] >= 12 and hour < 12:
        return hour + 12
    return hour


def plate_distance(a: str, b: str) -> int:
    """Levenshtein distance, used for approximate plate matching ("tìm gần đúng")."""
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]
