"""Conservative association of adjacent fragments when a turning object changes tracker ID."""
from __future__ import annotations

import math
from collections.abc import Sequence

import cv2
import numpy as np


def appearance_histogram(image: np.ndarray, box: Sequence[float]) -> np.ndarray | None:
    x1, y1, x2, y2 = map(float, box)
    dx, dy = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
    crop = image[max(0, int(y1 + dy)):int(y2 - dy) + 1,
                 max(0, int(x1 + dx)):int(x2 - dx) + 1]
    if not crop.size:
        return None
    hist = cv2.calcHist([cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)], [0, 1, 2], None,
                        [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    return hist / max(1.0, float(hist.sum()))


def continuation_geometry(before: Sequence[float], after: Sequence[float], gap: float,
                          timeout: float = 3.0) -> float | None:
    """Return proximity in [0, 1], allowing a turn rather than requiring a straight-line prediction."""
    if not 0 < gap <= timeout:
        return None
    aw, ah = before[2] - before[0], before[3] - before[1]
    bw, bh = after[2] - after[0], after[3] - after[1]
    if min(aw, ah, bw, bh) <= 0 or not 0.25 <= (bw * bh) / (aw * ah) <= 4:
        return None
    distance = math.hypot((after[0] + after[2] - before[0] - before[2]) / 2,
                          (after[1] + after[3] - before[1] - before[3]) / 2)
    reach = max(math.hypot(aw, ah), math.hypot(bw, bh)) * min(3.0, 1.0 + gap)
    if distance > reach:
        return None
    return 1.0 - distance / reach


def continuation_score(before: np.ndarray | None, after: np.ndarray | None,
                       proximity: float | None) -> float | None:
    if proximity is None or before is None or after is None:
        return None
    similarity = float(np.sqrt(before * after).sum())
    if similarity < 0.95:
        return None
    return 0.85 * similarity + 0.15 * proximity


def unambiguous_match(candidates: list[tuple[float, int]]) -> int | None:
    """Leave the track broken when two nearby objects are equally plausible."""
    if not candidates:
        return None
    ranked = sorted(candidates, reverse=True)
    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.03:
        return None
    return ranked[0][1]
