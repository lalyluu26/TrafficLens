"""Subject – relation – anchor of a question (Luồng 3): "xe máy đỏ cạnh ô tô xanh".

The sentence is cut at the relation word; each half goes through the parser that is already installed (the original one
plus the aifix word rules), so colours, plates, motion and the meaning of "người" behave as in every other question.
Cameras, time and intent belong to the whole sentence and are taken out first: "10 phút trước" is a time, not a place.

Accepted forms, S = what is searched, A = its neighbour:
  S cạnh A               "xe máy đỏ cạnh ô tô xanh", "a red motorbike behind a bus"
  phía sau A có S        "phía sau xe tải có xe máy đỏ"
  S có A bên cạnh        "ô tô xanh có xe máy đỏ phía sau" (the car is in front of the motorbike)
  S và A cạnh nhau       "xe máy đỏ và ô tô xanh đi cạnh nhau"
Anything else is left to the original search.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

from pydantic import PrivateAttr

from trafficlens.core.util import norm
from trafficlens.nlq import parser as nlq
from trafficlens.schemas.state import ParsedQuery, QueryFilters

from .motion import LEFT, RIGHT, STRAIGHT
from .pairing import BEHIND, BESIDE, FRONT, NEAR

CUES: dict[str, tuple[str, ...]] = {
    BESIDE: ("bên cạnh", "ngay cạnh", "sát cạnh", "kế bên", "kề bên", "sát bên", "cạnh", "sát", "bên trái", "bên phải", "bên",
             "next to", "beside", "alongside"),
    NEAR: ("ở gần", "ngay gần", "gần", "near", "close to"),
    FRONT: ("ngay phía trước", "phía trước", "đằng trước", "ngay trước", "trước", "in front of", "ahead of"),
    BEHIND: ("ngay phía sau", "phía sau", "đằng sau", "đi theo sau", "chạy theo sau", "bám theo sau", "theo sau", "bám theo",
             "đi theo", "chạy theo", "đuổi theo", "ngay sau", "sau", "behind", "following"),
}
INVERSE = {FRONT: BEHIND, BEHIND: FRONT}
TURN_WORDS: dict[str, tuple[str, ...]] = {
    LEFT: ("rẽ trái", "rẽ sang trái", "quẹo trái", "quẹo sang trái", "turning left", "turns left", "turn left"),
    RIGHT: ("rẽ phải", "rẽ sang phải", "quẹo phải", "quẹo sang phải", "turning right", "turns right", "turn right"),
    STRAIGHT: ("đi thẳng", "chạy thẳng", "going straight", "goes straight", "go straight"),
}
TURN_LABELS_VI = {LEFT: "rẽ trái", RIGHT: "rẽ phải", STRAIGHT: "đi thẳng"}
_CUE_OF = {phrase: relation for relation, phrases in CUES.items() for phrase in phrases}
_TURN_OF = {phrase: turn for turn, phrases in TURN_WORDS.items() for phrase in phrases}

# Normalised words allowed between the relation and its object: "cạnh một chiếc màu đỏ …", "sau đuôi xe tải".
_DETERMINERS = ("mot", "chiec", "con", "cai", "nhung", "cac", "vai", "hai", "the", "a", "an", "some")
_SIDES = ("dau", "duoi", "hong", "mui")  # đầu, đuôi, hông, mũi (of the vehicle)
_ADJECTIVES = ("mau", "big", "small", "large", "old", "new", "parked", "moving")
# At the end of a half: "ô tô xanh ở [Hàng Xanh]". "tai" is left out: without diacritics it is also the "tải" of "xe tải".
_LEFTOVERS = ("ở", "o", "tại", "lúc", "luc", "đã", "da", "vào", "vao", "nằm", "khoảng", "khoang", "at", "in", "near", "around")
_GENERIC = ("xe hai banh", "xe 2 banh", "xe", "phuong tien", "vehicle", "vehicles", "two wheeler", "two wheelers")
_PLACES = ("bãi", "bến", "nhà", "làn", "luồng", "trạm", "điểm", "biển", "đầu", "đuôi")  # "bến xe" is not a vehicle
_TIMES = ("hôm", "ngày", "tuần", "tháng", "năm", "lần", "phút", "giờ", "tiếng", "giây")  # "hôm trước", "giờ sau"
_PARTS = ("ngồi", "bánh", "ghế", "cốp", "kính", "cửa")  # "người ngồi sau xe máy" rides it, "bánh sau xe tải" is a wheel
# The original parser reads "ô tô đỗ" as red ("đỏ" without diacritics) and "xe đỏ" as no colour at all.
_REWRITES = (
    (re.compile(r"(?<!\w)(?:đang )?(?:đỗ|đậu)(?!\w)"), "đang dừng"),
    (re.compile(r"(?<!\w)(xe|phương tiện) (đỏ|đen|bạc|cam)(?!\w)"), r"\1 màu \2"),
)


@dataclass(frozen=True)
class ObjectSlots:
    """One side of the relation."""

    types: tuple[str, ...]  # empty: any vehicle
    colours: tuple[str, ...]
    text: str  # the words about this object as typed; CLIP receives them
    plate: str | None = None
    direction: str | None = None
    motion: str | None = None
    activity: str | None = None
    turn: str | None = None
    open_description: bool = False  # has words that no attribute covers ("xe cứu thương")


@dataclass(frozen=True)
class Relation:
    relation: str
    subject: ObjectSlots
    anchor: ObjectSlots


class DualParsedQuery(ParsedQuery):
    """The original ParsedQuery (what the UI shows) plus what only this overlay reads; private attributes are not stored."""

    _relation: Relation | None = PrivateAttr(default=None)
    _turn: str | None = PrivateAttr(default=None)
    _answer: object | None = PrivateAttr(default=None)  # filled by search.py with the pairs that were found
    _route: list[str] | None = PrivateAttr(default=None)  # cameras in the order of the question (journey.py) …
    _journeys: tuple | None = PrivateAttr(default=None)  # … and the vehicles that followed it


# ------------------------------------------------------------------------------------------------------------- words
def _typed(token: str) -> str:
    return unicodedata.normalize("NFC", token).lower().strip(".,;:!?\"'()…“”")


def _is_word(token: str, words: Iterable[str]) -> bool:
    """The typed token is one of these words, with its diacritics or without any: "canh" and "cạnh", but not "cảnh"."""
    typed = _typed(token)
    return any(typed == w or typed == norm(w) for w in words)


@dataclass(frozen=True)
class _Found:
    phrase: str
    start: int  # tokens [start, end)
    end: int


def _find(toks, phrases: Iterable[str]) -> list[_Found]:
    """Every phrase on free tokens, the longest one at each place. A phrase is typed with all its diacritics or with
    none: "xe ben cạnh ô tô" holds "cạnh", not "bên cạnh"."""
    typed = [_typed(t) for t in toks.original]
    known = sorted(((p.split(), norm(p).split(), p) for p in phrases), key=lambda item: -len(item[0]))
    out, i = [], 0
    while i < len(typed):
        for words, plain, phrase in known:
            j = i + len(words)
            if (typed[i:j] == words or (typed[i:j] == plain and phrase != "bên")) and not any(toks.used[i:j]):
                out.append(_Found(phrase, i, j))
                i = j
                break
        else:
            i += 1
    return out


def _any(words: Iterable[str]) -> str:
    return "|".join(re.escape(w) for w in sorted(set(words), key=len, reverse=True))


class _Objects:
    """Object phrases of a sentence ("một chiếc ô tô"). The word list is read per question: aifix adds to it at start-up."""

    def __init__(self, toks) -> None:
        self.toks = toks
        before = _any([*_DETERMINERS, *_SIDES, *_ADJECTIVES, *nlq.COLOR_PHRASES, *nlq.AMBIGUOUS_COLORS])
        self.pattern = re.compile(rf"(?<![0-9a-z])(?:(?:{before}) )*(?:{_any([*nlq.VEHICLE_PHRASES, *_GENERIC])})(?![0-9a-z])"
                                  r"(?! (?:stop|stops|station|lane|park)(?![0-9a-z]))")

    def at(self, i: int, end: int | None = None) -> int | None:
        """End token of the object phrase that starts at token i, inside tokens [i, end)."""
        if i >= len(self.toks.starts):
            return None
        match = self.pattern.match(self.toks.joined, self.toks.starts[i])
        if match is None or not self.toks.free(match.start(), match.end()):
            return None
        last = self.toks.span(match.start(), match.end())[-1] + 1
        return last if end is None or last <= end else None

    def first(self, start: int, end: int) -> int | None:
        """Start token of the first object phrase in tokens [start, end); "bến xe" and "trạm xe buýt" are places."""
        for i in range(start, end):
            if self.at(i, end) and not (i and _is_word(self.toks.original[i - 1], _PLACES)):
                return i
        return None


# ------------------------------------------------------------------------------------------------------------- the cut
@dataclass(frozen=True)
class _Cut:
    relation: str
    subject: tuple[int, int]  # token ranges
    anchor: tuple[int, int]
    cue: _Found


def _cues(toks) -> list[_Found]:
    out = []
    for cue in _find(toks, _CUE_OF):
        previous = toks.original[cue.start - 1] if cue.start else ""
        if cue.phrase in ("trước", "sau") and _is_word(previous, _PARTS + _TIMES):
            continue
        if cue.phrase == "sát" and _is_word(previous, ("cảnh",)):  # "xe cảnh sát"
            continue
        out.append(cue)
    return out


def _cut(toks, objects: _Objects) -> _Cut | None:
    cues, n = _cues(toks), len(toks.original)

    def joiner(words: tuple[str, ...], start: int, end: int) -> _Found | None:
        """The last of these words with an object right behind it: "ô tô xanh có | xe máy đỏ"."""
        return next((w for w in reversed(_find(toks, words)) if start <= w.start and w.end < end and objects.at(w.end, end)), None)

    for k, cue in enumerate(cues):
        relation = _CUE_OF[cue.phrase]
        limit = next((c.start for c in cues[k + 1 :] if objects.at(c.end)), n)
        following = objects.at(cue.end)
        if following:
            if objects.first(0, cue.start) is not None:
                return _Cut(relation, (0, cue.start), (cue.end, limit), cue)
            link = joiner(("có", "là"), following, limit)
            if link:  # phía sau A có S
                return _Cut(relation, (link.end, limit), (cue.end, link.start), cue)
            continue
        mutual = relation in (BESIDE, NEAR) and cue.end < n and toks.normalised[cue.end] == "nhau"
        link = joiner(("và", "với", "cùng", "and") if mutual else ("có", "với", "with"), 0, cue.start)
        if link and objects.first(0, link.start) is not None:  # S và A cạnh nhau, S có A phía sau
            return _Cut(INVERSE.get(relation, relation), (0, link.start), (link.end, cue.start), cue)
    return None


# ---------------------------------------------------------------------------------------------------------- the halves
def take_turn(text: str) -> tuple[str | None, str]:
    """("left", the text without "rẽ trái"); (None, text) when the text mentions no turn."""
    toks = nlq._Tokens.build(text)
    found = _find(toks, _TURN_OF)
    if not found:
        return None, text
    gone = {i for f in found for i in range(f.start, f.end)}
    return _TURN_OF[found[0].phrase], " ".join(w for i, w in enumerate(toks.original) if i not in gone)


def _slots(rules, toks, objects: _Objects, span: tuple[int, int], now: datetime) -> ObjectSlots:
    start = objects.first(*span)
    kept = [i for i in range(span[0] if start is None else start, span[1]) if not toks.used[i]]  # without "tìm cho tôi"
    while kept and toks.normalised[kept[0]] in (*_DETERMINERS, *_SIDES):
        kept.pop(0)
    while kept and _typed(toks.original[kept[-1]]) in _LEFTOVERS:
        kept.pop()
    text = unicodedata.normalize("NFC", " ".join(toks.original[i] for i in kept))
    turn, plain = take_turn(text)
    for pattern, replacement in _REWRITES:
        plain = pattern.sub(replacement, plain)
    parsed = rules.parse(plain, now)
    f = parsed.filters
    return ObjectSlots(tuple(f.vehicle_type), tuple(f.color), text.strip(" ,.;?!"), f.plate, f.direction, f.motion, f.activity,
                       turn, bool(parsed.semantic_text))


def parse_relation(rules, text: str, now: datetime) -> DualParsedQuery | None:
    """``rules``: a RuleBasedParser that knows the cameras. None: the question is not about two objects."""
    toks, notes = nlq._Tokens.build(text), []
    intent = "search"
    for name, cues in (("trace", nlq.TRACE_CUES), ("count", nlq.COUNT_CUES)):
        for cue in cues:
            for match in toks.phrase(cue):
                # "đếm xe" must not swallow the "xe" of "đếm xe máy"
                toks.consume(match.start(), match.end() - (3 if cue.endswith(" xe") else 0))
                intent = name if intent == "search" else intent
    cameras = rules._cameras(toks, notes)
    before = list(toks.used)
    rules._plate(toks)  # only so that its digits are not read as a time; the plate belongs to one of the halves
    plate = [i for i, used in enumerate(toks.used) if used and not before[i]]
    time_range = rules._time(toks, now, notes)
    for i in plate:
        toks.used[i] = False
    objects = _Objects(toks)
    cut = _cut(toks, objects)
    if cut is None:
        return None
    subject, anchor = (_slots(rules, toks, objects, span, now) for span in (cut.subject, cut.anchor))
    notes.append(f"Quan hệ: “{subject.text}” — {cut.relation} — “{anchor.text}”.")
    if cut.cue.phrase in ("bên trái", "bên phải"):
        notes.append(f"“{cut.cue.phrase}” được hiểu là “{BESIDE}”: chưa phân biệt bên trái và bên phải.")
    rest = max(cut.subject[1], cut.anchor[1], cut.cue.end)
    if objects.first(rest, len(toks.original)) is not None:
        notes.append(f"Mỗi câu hỏi chỉ dùng một quan hệ; đã bỏ qua “{' '.join(toks.original[rest:])}”.")
    filters = QueryFilters(
        vehicle_type=list(subject.types), color=list(subject.colours), plate=subject.plate, cameras=cameras,
        time_range=[time_range[0].isoformat(), time_range[1].isoformat()] if time_range else None,
        direction=subject.direction, motion=subject.motion, activity=subject.activity,
    )
    parsed = DualParsedQuery(intent=intent, filters=filters, semantic_text=None, parser="rules", notes=notes)
    parsed._relation = Relation(cut.relation, subject, anchor)
    parsed._turn = subject.turn
    return parsed
