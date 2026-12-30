"""Controlled vocabulary shared by the AI service, the query parser and the result titles."""

from __future__ import annotations

import re
import unicodedata

# COCO classes kept by the detector → canonical object type ("vehicle_type" also holds "person").
COCO_VEHICLES: dict[str, str] = {
    "car": "car",
    "truck": "truck",
    "bus": "bus",
    "motorcycle": "motorcycle",
    "bicycle": "bicycle",
    "person": "person",
}

# Class names used by the fine-tuned detector from ``another project/master/yolo_weight.pt``
# (2 classes: xe_may / o_to) and common Vietnamese/English aliases. The detector output is mapped
# to TrafficLens' canonical vocabulary so the rest of the pipeline/UI works unchanged.
VEHICLE_NAME_ALIASES: dict[str, str] = {
    **COCO_VEHICLES,
    "motorbike": "motorcycle",
    "motor": "motorcycle",
    "xe_may": "motorcycle",
    "xemay": "motorcycle",
    "xe_máy": "motorcycle",
    "xe_gắn_máy": "motorcycle",
    "o_to": "car",
    "oto": "car",
    "ô_tô": "car",
    "automobile": "car",
    "xe_hoi": "car",
    "xe_hơi": "car",
    "xe_buyt": "bus",
    "xe_búyt": "bus",
    "coach": "bus",
    "xe_tai": "truck",
    "xe_tải": "truck",
    "xe_dap": "bicycle",
    "xe_đạp": "bicycle",
    "bike": "bicycle",
    "nguoi": "person",
    "người": "person",
    "pedestrian": "person",
}


def _normalise_class_name(name: str) -> str:
    text = unicodedata.normalize("NFD", str(name).strip().lower())
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"[\s\-]+", "_", text)
    return text.strip("_")


def canonical_vehicle_name(name: str) -> str | None:
    """Map a detector class name (COCO, Vietnamese or alias) to TrafficLens' object type."""
    normalised = _normalise_class_name(name)
    if normalised in VEHICLE_NAME_ALIASES:
        return VEHICLE_NAME_ALIASES[normalised]
    compact = normalised.replace("_", "")
    aliases = {k.replace("_", ""): v for k, v in VEHICLE_NAME_ALIASES.items()}
    return aliases.get(compact)

VEHICLE_LABELS_VI: dict[str, str] = {
    "car": "Ô tô",
    "truck": "Xe tải",
    "bus": "Xe buýt",
    "motorcycle": "Xe máy",
    "bicycle": "Xe đạp",
    "person": "Người",
}

# Motion state of a whole track (pipeline/aggregation.py: ``motion_of``).
#   moving  — never stationary long enough to count as a stop;
#   stopped — stationary most of the time it was visible (parked car, bus at the stop, person waiting);
#   stop_go — stopped at least once, then moved (bus that arrives, stops, leaves; car at a red light).
MOTIONS: tuple[str, ...] = ("moving", "stopped", "stop_go")
MOTION_LABELS_VI: dict[str, str] = {
    "moving": "đang chuyển động",
    "stopped": "đang dừng",
    "stop_go": "dừng rồi đi tiếp",
}
PERSON_MOTION_LABELS_VI: dict[str, str] = {
    "moving": "đang đi",
    "stopped": "đang đứng",
    "stop_go": "đứng rồi đi tiếp",
}
# What a question can ask for → stored motions that satisfy it (a stop-and-go track did both).
MOTION_QUERY: dict[str, tuple[str, ...]] = {
    "moving": ("moving", "stop_go"),
    "stopped": ("stopped", "stop_go"),
}

# Activities derived from the object type and its motion (and, for waiting_bus, from a bus that
# stopped in the same video at the same time: see TrackSink in pipeline/processor.py).
ACTIVITIES: tuple[str, ...] = ("bus_stop", "walking", "standing", "waiting_bus")
ACTIVITY_LABELS_VI: dict[str, str] = {
    "bus_stop": "Xe buýt dừng đón/trả khách",
    "walking": "Người đi bộ",
    "standing": "Người đứng",
    "waiting_bus": "Người đứng chờ xe buýt",
}
# Above this speed (object sizes per second) a "person" is not walking: usually a rider whose
# motorbike was not detected.
MAX_WALKING_SPEED = 4.0


def activity_of(object_type: str, motion: str | None, speed: float = 0.0, still_share: float = 1.0) -> str | None:
    """Activity implied by type + motion alone ("waiting_bus" needs the bus context and is set later).

    A person who stood and also walked (``stop_go``) is labelled by what they did most of the time
    (``still_share`` = share of the visible time spent standing still)."""
    if motion is None:
        return None
    if object_type == "bus" and motion in MOTION_QUERY["stopped"]:
        return "bus_stop"
    if object_type == "person":
        if motion == "stopped" or (motion == "stop_go" and still_share >= 0.5):
            return "standing"
        return "walking" if speed <= MAX_WALKING_SPEED else None
    return None


# A question only about people is answered with their activity, not the raw motion state: a person
# who waited, then walked to the bus is "standing" in the results, never a match for "người đi bộ".
PERSON_MOTION_ACTIVITIES: dict[str, tuple[str, ...]] = {
    "moving": ("walking",),
    "stopped": ("standing", "waiting_bus"),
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

# Prompts for CLIP zero-shot colour classification on the vehicle crop (clothes for a person).
COLOR_PROMPTS: dict[str, str] = {c: f"a photo of a {c} vehicle" for c in COLORS}
PERSON_COLOR_PROMPTS: dict[str, str] = {c: f"a photo of a person wearing {c} clothes" for c in COLORS}

# Tight reference crops can be missed by YOLO. Include non-object alternatives so a
# zero-shot fallback can reject an empty scene instead of always choosing a vehicle.
IMAGE_TYPE_PROMPTS: dict[str, str] = {
    "car": "a photo of a car",
    "truck": "a photo of a truck",
    "bus": "a photo of a bus",
    "motorcycle": "a photo of a motorcycle",
    "bicycle": "a photo of a bicycle",
    "person": "a photo of a person",
    "background": "a photo of an empty road",
    "unknown": "a photo of an unrecognizable object",
}


def result_title(
    vehicle_type: str | None,
    color: str | None,
    plate: str | None,
    motion: str | None = None,
    activity: str | None = None,
) -> str:
    """Vietnamese result title, e.g. "Xe buýt màu vàng · dừng đón/trả khách", "Người đứng chờ xe buýt"."""
    person = vehicle_type == "person"
    if person and activity in ACTIVITY_LABELS_VI:
        label = ACTIVITY_LABELS_VI[activity]
    else:
        label = VEHICLE_LABELS_VI.get(vehicle_type or "", "Phương tiện")
    if color:
        name = COLOR_LABELS_VI.get(color, color)
        label = f"{label} mặc đồ {name}" if person else f"{label} màu {name}"
    if activity == "bus_stop":
        label = f"{label} · dừng đón/trả khách"
    elif motion and not (person and activity in ACTIVITY_LABELS_VI):
        label = f"{label} · {(PERSON_MOTION_LABELS_VI if person else MOTION_LABELS_VI).get(motion, motion)}"
    if plate:
        label = f"{label} · {plate}"
    return label
