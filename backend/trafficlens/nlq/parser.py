"""Rule-based natural-language query parser (Vietnamese with/without diacritics, English).

Produces the intermediate representation of thesis section 2.5.3 (``ParsedQuery``): intent detection
(search / count / trace) and slot filling (object type, colour, plate, cameras, time range, direction,
motion state and activity: "xe buýt dừng trạm", "người đứng chờ xe buýt", "xe máy đang chuyển động"),
plus ``semantic_text`` — the open description that cannot be mapped to attributes and is matched with
CLIP vectors. Spans are consumed in a fixed order so that, e.g., "Xanh" inside the place name
"Hàng Xanh" is never read as a colour, and "đến" in "7 giờ đến 8 giờ" is never read as black.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

from ..core.util import norm
from ..schemas.state import ParsedQuery, QueryFilters, RelationQuery

# "xe đỏ bên cạnh xe trắng" -> spatial relation next_to between two filtered objects.
RELATION_CUES: tuple[tuple[str, str], ...] = (
    ("di ben canh", "next_to"),
    ("ben canh", "next_to"),
    ("ke ben", "next_to"),
    ("next to", "next_to"),
    ("beside", "next_to"),
    ("alongside", "next_to"),
    ("di cung", "next_to"),
    ("di sat", "next_to"),
    ("sat ben", "next_to"),
)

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
    "nguoi di xe may": "motorcycle", "nguoi di xe dap": "bicycle",
    "nguoi": "person", "khach bo hanh": "person", "bo hanh": "person", "hanh khach": "person",
    "pedestrian": "person", "pedestrians": "person", "person": "person", "people": "person",
}
# Motion / activity cues: (phrase, motion, activity, implied object type). Matched longest first and
# before the object types, so "chờ xe buýt" never adds "bus" to "người đứng chờ xe buýt".
# "at_bus_stop" is resolved after the object types: a person at the bus stop is waiting for a bus.
_WAIT = ("stopped", "waiting_bus", "person")
_BUS_AT_STOP = ("stopped", None, "bus")
_AT_STOP = ("stopped", "at_bus_stop", None)
MOTION_PHRASES: dict[str, tuple[str, str | None, str | None]] = {
    "dung cho xe buyt": _WAIT, "dung doi xe buyt": _WAIT, "dung cho xe bus": _WAIT, "dung doi xe bus": _WAIT,
    "cho xe buyt": _WAIT, "doi xe buyt": _WAIT, "cho xe bus": _WAIT, "doi xe bus": _WAIT, "cho bus": _WAIT,
    "waiting for the bus": _WAIT, "waiting for a bus": _WAIT, "waiting for bus": _WAIT,
    "dung don tra khach": _BUS_AT_STOP, "don tra khach": _BUS_AT_STOP, "dung don khach": _BUS_AT_STOP,
    "don khach": _BUS_AT_STOP, "tra khach": _BUS_AT_STOP, "picking up passengers": _BUS_AT_STOP,
    "o tram xe buyt": _AT_STOP, "tai tram xe buyt": _AT_STOP, "tram xe buyt": _AT_STOP, "tram xe bus": _AT_STOP,
    "tram bus": _AT_STOP, "at the bus stop": _AT_STOP, "bus stop": _AT_STOP,
    "dung o tram": ("stopped", None, None), "dung tai tram": ("stopped", None, None),
    "do o tram": ("stopped", None, None), "dung tram": ("stopped", None, None), "do tram": ("stopped", None, None),
    "vao tram": ("stopped", None, None), "o tram": ("stopped", None, None), "tai tram": ("stopped", None, None),
    "dang dung": ("stopped", None, None), "dung lai": ("stopped", None, None), "dung yen": ("stopped", None, None),
    "dung im": ("stopped", None, None), "dung den do": ("stopped", None, None), "dung do": ("stopped", None, None),
    "do lai": ("stopped", None, None), "dang do": ("stopped", None, None), "dung cho": ("stopped", None, None),
    "dung doi": ("stopped", None, None), "dang cho": ("stopped", None, None), "dang doi": ("stopped", None, None),
    "khong di chuyen": ("stopped", None, None), "khong chuyen dong": ("stopped", None, None),
    "stopped": ("stopped", None, None), "stopping": ("stopped", None, None), "stationary": ("stopped", None, None),
    "parked": ("stopped", None, None), "idle": ("stopped", None, None), "waiting": ("stopped", None, None),
    "standing": ("stopped", None, "person"),
    "dang chuyen dong": ("moving", None, None), "chuyen dong": ("moving", None, None),
    "dang di chuyen": ("moving", None, None), "di chuyen": ("moving", None, None),
    "dang chay": ("moving", None, None), "dang luu thong": ("moving", None, None), "luu thong": ("moving", None, None),
    "dang di": ("moving", None, None),
    "nguoi di bo": ("moving", None, "person"), "dang di bo": ("moving", None, "person"), "di bo": ("moving", None, "person"),
    "nguoi dap xe": ("moving", None, "bicycle"), "dang dap xe": ("moving", None, "bicycle"),
    "dap xe": ("moving", None, "bicycle"),
    "moving": ("moving", None, None), "in motion": ("moving", None, None), "driving": ("moving", None, None),
    "riding": ("moving", None, None), "walking": ("moving", None, "person"), "cycling": ("moving", None, "bicycle"),
}
# Single words that are motion cues only right after an object or colour word: without diacritics
# "dung" is dừng / đứng (stopped) but also đúng (correct), "chay" is chạy (moving) but also cháy.
AMBIGUOUS_MOTION: dict[str, str] = {"dung": "stopped", "chay": "moving"}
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
    "chieu", "hom", "ngay", "dang", "lai", "boi",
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
RIDER_CLOTHES_RE = re.compile(
    r"(?<![0-9a-z])(?:nguoi\s+)?(?:lai\s+)?(?:dang\s+)?(?:mang|mac|dien|khoac)\s+"
    r"(?:ao(?:\s+khoac)?|quan|mu|non)\s+(?:mau\s+)?"
    r"(?:do|xanh(?:\s+(?:duong|la(?:\s+cay)?|reu|lam|nuoc\s+bien|da\s+troi))?|"
    r"trang|vang|den|tim|hong|cam|nau|xam|bac)(?![0-9a-z])"
)
VEHICLE_CONTEXT_RE = re.compile(
    r"(?<![0-9a-z])(?:xe\s+may|xe\s+dap|xe\s+gan\s+may|xe\s+hoi|o\s+to|oto|xe\s+tai|xe\s+buyt|xe\s+bus|"
    r"motorbike|motorbikes|motorcycle|bicycle|car|cars)(?![0-9a-z])"
)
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

    @staticmethod
    def _has_filters(filters: QueryFilters) -> bool:
        return bool(
            filters.vehicle_type or filters.color or filters.plate or filters.cameras
            or filters.time_range or filters.direction or filters.motion or filters.activity
        )

    def _parse_relation(self, text: str, now: datetime) -> ParsedQuery | None:
        """Split around a spatial relation cue and parse both sides as two object descriptions."""
        toks = _Tokens.build(text)
        normalised = toks.normalised
        cues = sorted(
            ((cue.split(), kind) for cue, kind in RELATION_CUES),
            key=lambda item: -len(item[0]),
        )
        for cue_tokens, kind in cues:
            if len(cue_tokens) == 0:
                continue
            for i in range(0, len(normalised) - len(cue_tokens) + 1):
                if normalised[i:i + len(cue_tokens)] != cue_tokens:
                    continue
                left = " ".join(toks.original[:i]).strip()
                right = " ".join(toks.original[i + len(cue_tokens):]).strip()
                if not left or not right:
                    continue
                anchor = self.parse(left, now)
                target = self.parse(right, now)
                if not self._has_filters(anchor.filters) or not self._has_filters(target.filters):
                    continue
                notes = list(dict.fromkeys([
                    *anchor.notes,
                    *target.notes,
                    "Đã lọc theo quan hệ không gian: bên cạnh.",
                ]))
                return ParsedQuery(
                    intent=anchor.intent,
                    filters=anchor.filters,
                    semantic_text=anchor.semantic_text,
                    limit=anchor.limit,
                    parser="rules",
                    notes=notes,
                    relation=RelationQuery(type=kind, anchor=anchor.filters, target=target.filters),
                )
        return None

    def parse(self, text: str, now: datetime) -> ParsedQuery:
        relation = self._parse_relation(text, now)
        if relation is not None:
            return relation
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
        motion, activity, implied = self._motion(toks)
        rider_semantic = self._rider_description(toks)
        vehicles = list(dict.fromkeys(implied + self._vehicles(toks)))
        if activity == "at_bus_stop":  # a person at the bus stop is waiting; a bus there is just stopped
            activity = "waiting_bus" if "person" in vehicles and "bus" not in vehicles else None
        colors = self._colors(toks)
        semantic = rider_semantic or self._residual(toks)

        filters = QueryFilters(
            vehicle_type=vehicles,
            color=colors,
            plate=plate,
            cameras=cameras,
            time_range=[time_range[0].isoformat(), time_range[1].isoformat()] if time_range else None,
            direction=direction,
            motion=motion,
            activity=activity,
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
    def _motion(toks: _Tokens) -> tuple[str | None, str | None, list[str]]:
        """Motion state, activity and implied object types. "Stopped" wins over "moving" when both
        appear ("người đi bộ đứng chờ xe buýt" is about people standing)."""
        motions: list[str] = []
        activity: str | None = None
        implied: list[str] = []
        for phrase, (motion, act, obj) in sorted(MOTION_PHRASES.items(), key=lambda kv: -len(kv[0])):
            for match in toks.phrase(phrase):
                toks.consume(match.start(), match.end())
                motions.append(motion)
                activity = activity or act
                if obj:
                    implied.append(obj)
        anchors = "|".join(
            re.escape(p) for p in sorted([*VEHICLE_PHRASES, *COLOR_PHRASES, *AMBIGUOUS_COLORS, "xe"], key=len, reverse=True)
        )
        for word, motion in AMBIGUOUS_MOTION.items():
            pattern = re.compile(rf"(?<![0-9a-z])(?:{anchors})\s+({word})(?![0-9a-z])")
            for match in pattern.finditer(toks.joined):
                if toks.free(match.start(1), match.end(1)):
                    toks.consume(match.start(1), match.end(1))
                    motions.append(motion)
        motion = "stopped" if "stopped" in motions else ("moving" if motions else None)
        return motion, activity, list(dict.fromkeys(implied))

    @staticmethod
    def _rider_description(toks: _Tokens) -> str | None:
        """Keep "người mang/mặc áo đỏ" as a rider description, not a second object type.

        The current index stores vehicle colour, not rider clothing colour, so "áo đỏ" must not
        become the vehicle colour filter; it is preserved as semantic_text describing the rider.
        Only triggered when a vehicle is also mentioned ("người mặc áo đỏ" alone stays a person).
        """
        if not VEHICLE_CONTEXT_RE.search(toks.joined):
            return None
        match = RIDER_CLOTHES_RE.search(toks.joined)
        if match is None or not toks.free(match.start(), match.end()):
            return None
        indices = toks.span(match.start(), match.end())
        if not indices:
            return None
        description = " ".join(toks.original[i] for i in range(min(indices), max(indices) + 1))
        toks.consume(match.start(), match.end())
        # "xe máy do người ... lái": "do" means "by", not the colour đỏ. It is the token right
        # before the rider phrase and must not be read as a vehicle-colour cue later.
        before = min(indices) - 1
        if before >= 0 and toks.normalised[before] == "do":
            toks.used[before] = True
        return description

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
