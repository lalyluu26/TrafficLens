"""Controlled vocabulary shared by the AI service, the query parser and the result titles."""

from __future__ import annotations

# COCO classes kept by the detector → canonical vehicle type.
COCO_VEHICLES: dict[str, str] = {
    "car": "car",
    "truck": "truck",
    "bus": "bus",
    "motorcycle": "motorcycle",
    "bicycle": "bicycle",
}

VEHICLE_LABELS_VI: dict[str, str] = {
    "car": "Ô tô",
    "truck": "Xe tải",
    "bus": "Xe buýt",
    "motorcycle": "Xe máy",
    "bicycle": "Xe đạp",
}

COLORS: tuple[str, ...] = (
    "white",
    "black",
    "gray",
    "silver",
    "red",
    "blue",
    "green",
    "yellow",
    "orange",
    "brown",
)

COLOR_LABELS_VI: dict[str, str] = {
    "white": "trắng",
    "black": "đen",
    "gray": "xám",
    "silver": "bạc",
    "red": "đỏ",
    "blue": "xanh dương",
    "green": "xanh lá",
    "yellow": "vàng",
    "orange": "cam",
    "brown": "nâu",
}

# Prompts for CLIP zero-shot colour classification on the vehicle crop.
COLOR_PROMPTS: dict[str, str] = {c: f"a photo of a {c} vehicle" for c in COLORS}


def result_title(vehicle_type: str | None, color: str | None, plate: str | None) -> str:
    label = VEHICLE_LABELS_VI.get(vehicle_type or "", "Phương tiện")
    if color:
        label = f"{label} màu {COLOR_LABELS_VI.get(color, color)}"
    if plate:
        label = f"{label} · {plate}"
    return label
