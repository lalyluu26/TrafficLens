"""Vietnamese descriptions of vehicles with their English meaning, and which training pictures each one fits.

    python -X utf8 backend/scripts/nlsearch/training/phrases.py      # writes prompts.npz (text vectors)

The questions of the final test (TEST_*) never occur in the training sentences, in no spelling; ``training()`` drops them."""

from __future__ import annotations

import random
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# English noun: (Vietnamese names, training types of MIO-TCD / UA-DETRAC / Khoa that are certainly this kind)
TRUCKS = ("articulated_truck", "single_unit_truck", "others", "truck")
KINDS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "car": (("ô tô", "xe ô tô", "xe hơi", "xe con", "ô tô con"), ("car",)),
    "sedan": (("xe sedan", "xe bốn chỗ", "xe 4 chỗ"), ()),
    "SUV": (("xe SUV", "xe gầm cao", "xe bảy chỗ"), ()),
    "taxi": (("xe taxi", "taxi"), ()),
    "van": (("xe van", "xe tải van", "xe suzuki van"), ("work_van", "van")),
    "minibus": (("xe mười sáu chỗ", "xe 16 chỗ", "xe khách nhỏ"), ()),
    "pickup truck": (("xe bán tải", "bán tải"), ("pickup_truck",)),
    "bus": (("xe buýt", "xe bus", "xe khách"), ("bus",)),
    "coach bus": (("xe khách giường nằm", "xe khách lớn"), ()),
    "truck": (("xe tải", "xe tải lớn", "xe chở hàng"), TRUCKS),
    "box truck": (("xe tải thùng kín", "xe thùng kín", "xe tải thùng"), ()),
    "truck covered with a tarpaulin": (("xe tải phủ bạt", "xe tải mui bạt", "xe tải thùng mui bạt", "xe tải trùm bạt"), ()),
    "flatbed truck": (("xe tải thùng lửng", "xe tải thùng hở", "xe tải sàn phẳng"), ()),
    "dump truck": (("xe ben", "xe tải ben", "xe chở đất"), ()),
    "tanker truck": (("xe bồn", "xe chở xăng dầu", "xe tải bồn"), ()),
    "container truck": (("xe container", "xe công te nơ", "xe tải chở container", "xe kéo container"), ("articulated_truck",)),
    "semi-trailer truck": (("xe kéo rơ moóc", "xe tải kéo rơ moóc", "xe đầu kéo có rơ moóc"), ("articulated_truck",)),
    "semi-truck tractor without a trailer": (("xe đầu kéo", "đầu kéo không rơ moóc", "xe đầu kéo không có thùng"), ()),
    "crane truck": (("xe cẩu", "xe tải gắn cẩu"), ()),
    "concrete mixer truck": (("xe trộn bê tông", "xe bê tông"), ()),
    "garbage truck": (("xe rác", "xe chở rác"), ()),
    "fire truck": (("xe cứu hỏa", "xe chữa cháy"), ()),
    "ambulance": (("xe cứu thương", "xe cấp cứu"), ()),
    "motorcycle": (("xe máy", "xe mô tô", "xe gắn máy"), ("motorcycle",)),
    "scooter": (("xe tay ga",), ()),
    "bicycle": (("xe đạp",), ()),
    "three-wheeled cargo vehicle": (("xe ba gác", "xe ba bánh"), ()),
}
COLOURS = {"black": "đen", "white": "trắng", "gray": "xám", "silver": "bạc", "red": "đỏ", "blue": "xanh dương", "green": "xanh lá",
           "yellow": "vàng", "brown": "nâu", "orange": "cam"}
SENTENCES = ("{}", "một chiếc {}", "tìm {}", "{} trên đường", "ảnh chụp {}", "cho tôi xem {}", "{} đang chạy", "có {} nào không")
DETAILS = {"chở hàng": "carrying cargo", "chở đầy hàng": "fully loaded", "không chở gì": "with an empty bed", "có chữ trên thùng": "with writing on the side",
           "nhìn từ phía sau": "seen from behind", "nhìn từ phía trước": "seen from the front"}
# Not about vehicle kinds: these must keep their meaning.
OTHERS = {"người mặc áo đỏ": "a person wearing a red shirt", "người mặc áo xanh": "a person wearing a blue shirt", "người đội mũ bảo hiểm": "a person wearing a helmet",
          "người đi bộ": "a pedestrian", "hai người đi xe máy": "two people riding a motorcycle", "người đeo ba lô": "a person with a backpack",
          "người mặc áo mưa": "a person in a raincoat", "người cầm ô": "a person holding an umbrella", "xe chở hàng cồng kềnh": "a vehicle with an oversized load",
          "đường ngập nước": "a flooded street", "trời mưa": "a rainy day", "ban đêm": "a street at night", "đông xe": "heavy traffic", "đường vắng": "an empty road",
          "người bán hàng rong": "a street vendor", "xe máy chở trẻ em": "a motorcycle carrying a child"}
ENGLISH = ("a photo of a {}.", "a CCTV image of a {}.", "a {} on the road.")  # as in ../README.md, "Xếp hạng theo mô tả"

TEST_COLOUR = {(kind, colour): f"{vi} màu {COLOURS[colour]}" for kind, vi in
               {"car": "ô tô", "bus": "xe buýt", "motorcycle": "xe máy", "truck": "xe tải"}.items() for colour in COLOURS}
TEST_STYLE = (("container", "xe container"), ("container", "xe tải chở container"), ("box", "xe tải thùng kín"), ("canvas", "xe tải phủ bạt"),
              ("canvas", "xe tải thùng mui bạt"), ("tractor", "xe đầu kéo"), ("open", "xe tải thùng lửng"))
TEST = {*TEST_COLOUR.values(), *(q for _, q in TEST_STYLE)}


def key(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold()).strip()


def training(seed: int = 363) -> list[tuple[str, str, str]]:
    """(Vietnamese, English phrase, kind or "")"""
    rng, rows, tests = random.Random(seed), [], {key(t) for t in TEST}
    for kind, (names, _) in KINDS.items():
        for name in names:
            rows += [(s.format(name), kind, kind) for s in SENTENCES]
            rows += [(f"{name} {vi}", f"{kind} {en}", kind) for vi, en in DETAILS.items()]
            for en, vi in COLOURS.items():
                rows += [(s.format(f"{name} {word}{vi}"), f"{en} {kind}", kind) for word in ("màu ", "") for s in rng.sample(SENTENCES, 2)]
    rows += [(vi, en, "") for vi, en in OTHERS.items()]
    return [r for r in dict.fromkeys(rows) if key(r[0]) not in tests]


def main() -> None:
    from embed import DATA
    from models import English, Questions
    from train_types import APP

    from nlsearch_overlay.vehicle_type import PROMPTS, article

    rows = training()
    phrases = sorted({en for _, en, _ in rows})
    english = English()
    nouns = [(t, n) for t in APP for n in PROMPTS[t]]
    types = english([f"a photo of {article(n)} {n}" for _, n in nouns])
    plain = {en for en in OTHERS.values()}
    teacher = np.mean([english([p if p in plain else t.format(p) for p in phrases]) for t in ENGLISH], axis=0)
    del english
    ask = Questions()
    np.savez(DATA / "prompts.npz", types=types, type_groups=[" ".join(str(i) for i, (k, _) in enumerate(nouns) if k == t) for t in APP],
             vi=ask([r[0] for r in rows]), en=teacher, en_of=np.array([phrases.index(r[1]) for r in rows]), kind=[r[2] for r in rows], text=[r[0] for r in rows],
             test=ask(sorted(TEST)), test_text=sorted(TEST))
    print(len(rows), "sentences,", len(phrases), "English phrases,", len(TEST), "test questions")


if __name__ == "__main__":
    import sys

    sys.path[:0] = [str(HERE.parent), str(HERE.parents[2])]
    main()
