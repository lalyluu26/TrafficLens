"""What the trained question matrix (trained/text.npz) changes in use, beyond the average scores of train_text.py.

    python -X utf8 backend/scripts/nlsearch/training/check_text.py

1. The search drops pictures below TL_SEMANTIC_MIN_SCORE (0.18): how many right and wrong ones stay, before and after?
2. Sentences that are not about vehicle kinds and never occur in the training: do they keep their meaning? Each has to
   find its own English translation among all of them."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[2])]
import phrases  # noqa: E402
from embed import DATA  # noqa: E402
from testsets import OFF, annotator_a, truck3cam  # noqa: E402

from nlsearch_overlay.trained import question_map  # noqa: E402

MIN_SCORE = 0.18
UNSEEN = {"người phụ nữ mặc váy trắng": "a woman in a white dress", "người đàn ông mặc áo sơ mi xanh": "a man in a blue shirt", "người mặc đồ đen": "a person dressed in black",
          "người đội nón lá": "a person wearing a conical hat", "người giao hàng": "a delivery man", "người đeo khẩu trang": "a person wearing a face mask",
          "người dắt chó": "a person walking a dog", "trẻ em qua đường": "children crossing the street", "người ngồi trên vỉa hè": "a person sitting on the sidewalk",
          "cảnh sát giao thông": "a traffic police officer", "cây bên đường": "trees by the road", "biển báo giao thông": "a traffic sign", "đèn giao thông": "a traffic light",
          "người chở thùng hàng phía sau": "a rider with a delivery box on the back", "xe chở cây cảnh": "a vehicle carrying plants", "xe chở bình nước": "a vehicle carrying water bottles",
          "xe có mui trần": "a convertible", "người che ô đi bộ": "a person walking with an umbrella", "nhóm học sinh": "a group of students", "xe bị hỏng bên đường": "a broken-down vehicle by the road"}


def main() -> None:
    from models import English, Questions

    move = question_map(True)
    moved = lambda q: np.array([move(x) for x in q])  # noqa: E731
    with np.load(DATA / "prompts.npz") as z:
        test = dict(zip(z["test_text"].tolist(), z["test"], strict=True))
    vehicles, colours = annotator_a()
    va = np.array([v[0] / np.linalg.norm(v[0]) for _, v in vehicles.values()])
    of = [(kind, colours[i]) for i, (kind, _) in vehicles.items()]
    style = {str(v): k for k, vs in json.loads((OFF / "truck_styles.json").read_text(encoding="utf-8")).items() if k != "labelled_by" for v in vs}
    trucks = [(style[k.split("/")[1]], v.mean(0)) for k, (_, v) in sorted(truck3cam().items()) if k[:2] in ("c1", "c3") and k.split("/")[1] in style]
    vt = np.array([v / np.linalg.norm(v) for _, v in trucks])
    cases = {"loại và màu": (va, [(q, np.array([o == pair for o in of])) for pair, q in phrases.TEST_COLOUR.items()]),
             "kiểu thùng": (vt, [(q, np.array([k == kind for k, _ in trucks])) for kind, q in phrases.TEST_STYLE])}
    for title, (v, queries) in cases.items():
        for label, change in (("trước", lambda q: q), ("sau", moved)):
            right = wrong = kept_right = kept_wrong = 0
            for q, r in queries:
                kept = change(test[q][None])[0] @ v.T >= MIN_SCORE
                right, wrong, kept_right, kept_wrong = right + r.sum(), wrong + (~r).sum(), kept_right + (kept & r).sum(), kept_wrong + (kept & ~r).sum()
            print(f"{title}, {label}: giữ {kept_right}/{right} ảnh đúng, {kept_wrong}/{wrong} ảnh sai (ngưỡng {MIN_SCORE})", flush=True)
    seen = {phrases.key(r[0]) for r in phrases.training()}
    assert not [q for q in UNSEEN if phrases.key(q) in seen]
    q = Questions()(list(UNSEEN))
    e = English()([f"a photo of {t}." for t in UNSEEN.values()])
    for label, x in (("trước", q), ("sau", moved(q))):
        s = x @ e.T
        print(f"câu không nói về loại xe, {label}: đúng nghĩa {(s.argmax(1) == np.arange(len(s))).sum()}/{len(s)}, độ giống bản dịch {np.diag(s).mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
