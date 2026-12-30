"""A second detector for the four-wheeled vehicles that the two-class detector misses.

It only says where vehicles are. Whether one is a car, a truck or a bus is decided later (vehicle_type.py)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from trafficlens.ai.engine import overlap_of

Box = tuple[float, float, float, float]
Detection = tuple[str, float, Box]
FOUR_WHEELS = ("car", "truck", "bus")
PART_OF = 0.8  # a second box with this share of its area inside a base box is a part of that vehicle (its cab)


def iou(a: Box, b: Box) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def merge(base: Sequence[Detection], second: Sequence[Detection], same_iou: float) -> list[Detection]:
    """All of ``base`` plus the four-wheeled vehicles only ``second`` found.

    YOLO may return one vehicle twice, as a car and as a truck; the more confident box stays. Where both detectors
    see a vehicle the base box stays: it covers whole trucks, while COCO weights tend to split cab and body."""
    known = [d[2] for d in base if d[0] in FOUR_WHEELS]
    added: list[Detection] = []
    for det in sorted((d for d in second if d[0] in FOUR_WHEELS), key=lambda d: -d[1]):
        box = det[2]
        if any(iou(box, k) >= same_iou or overlap_of(box, k) >= PART_OF for k in known):
            continue
        if all(iou(box, a[2]) < same_iou for a in added):
            added.append(det)
    return [*base, *added]


class TwoDetectors:
    """Same interface as ``trafficlens.ai.models.YoloDetector``; other attributes come from the base detector."""

    def __init__(self, base: Any, second: Any, same_iou: float) -> None:
        self.base = base
        self.second = second
        self.same_iou = same_iou
        names = getattr(second, "names", None)
        if names:  # do not spend time on people, bicycles and motorbikes that merge() would drop
            second.class_ids = [i for i, name in names.items() if name in FOUR_WHEELS]

    def detect(self, image) -> list[Detection]:
        return merge(self.base.detect(image), self.second.detect(image), self.same_iou)

    def __getattr__(self, name: str) -> Any:
        if name == "base":  # not set yet (unpickling, copy)
            raise AttributeError(name)
        return getattr(self.base, name)
