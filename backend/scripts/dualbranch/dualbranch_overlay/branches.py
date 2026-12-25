"""Which branch an object belongs to, and the "motorbike + rider" crop of the motorbike branch."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

Box = tuple[float, float, float, float]
Detection = tuple[str, float, Box]  # (class, confidence, x1 y1 x2 y2), as in trafficlens.ai.engine

CAR, MOTO = "car", "moto"
BRANCHES = (CAR, MOTO)
# YOLO (COCO) has no "suv" or "van": an SUV is a "car", a van a "truck" or "other" (aifix, lỗi 3). Bicycles and people
# belong to no branch and are only searched in the general CLIP index.
BRANCH_OF = {"car": CAR, "truck": CAR, "bus": CAR, "other": CAR, "motorcycle": MOTO}

# MoRe, section 3.1: a motorbike and a person are one "true motorcycle" when both scores and their IoU are ≥ 0.3; the
# merged box is enlarged by 10 % on each side.
RIDER_SCORE = 0.3
RIDER_IOU = 0.3
RIDER_ENLARGE = 0.10


def branch_of(vehicle_type: str | None) -> str | None:
    return BRANCH_OF.get(vehicle_type or "")


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def union(a: Sequence[float], b: Sequence[float]) -> Box:
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def rider_boxes(detections: Sequence[Detection], min_score: float = RIDER_SCORE, min_iou: float = RIDER_IOU) -> dict[int, Box]:
    """Index of each ridden motorbike → box around the motorbike and its rider(s), not enlarged yet.

    A person rides the motorbike they overlap most, so two motorbikes side by side do not share a rider; a motorbike may
    carry several people."""
    bikes = [i for i, d in enumerate(detections) if d[0] == "motorcycle" and d[1] >= min_score]
    out: dict[int, Box] = {}
    for cls, score, box in detections:
        if cls != "person" or score < min_score or not bikes:
            continue
        best = max(bikes, key=lambda i: iou(box, detections[i][2]))
        if iou(box, detections[best][2]) >= min_iou:
            out[best] = union(out.get(best, detections[best][2]), box)
    return out


def cut(frame: np.ndarray, box: Box, enlarge: float = 0.0) -> np.ndarray:
    """The pixels of a box; ../training cuts its crops with the same function."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    dx, dy = enlarge * (x2 - x1), enlarge * (y2 - y1)
    return frame[max(0, int(y1 - dy)) : min(h, int(y2 + dy) + 1), max(0, int(x1 - dx)) : min(w, int(x2 + dx) + 1)]
