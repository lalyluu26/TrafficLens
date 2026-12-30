"""Car, truck or bus on a stack with CLIP vectors and a detector that knows these classes (npm run dev:offline).

vehicle_type.py lets CLIP decide alone, because the default stack has no other source. Here YOLOv8n is usually right
about cars, and CLIP alone renamed many of them (39 of 274 car tracks of the main videos, 4 of them rightly). So
CLIP only overrules YOLO when two independent sets of prompts name the same type and the first one is sure of it:

1. PROMPTS of vehicle_type.py: the mean score of the track's pictures must reach ``min_score``;
2. OTHER_PROMPTS of aifix, which later turns a truck that looks like a van or a jeepney into "other". Asking it first
   also keeps a car from becoming "other" by way of "truck".

In every other case YOLO's answer stays and aifix works as before. The vectors are the ones the engine already puts in
``det["crop"]["embedding"]``: no model runs in addition."""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Any

import numpy as np
from aifix_overlay import patches  # mounted by docker-compose.aifix.yml

from .detector import FOUR_WHEELS, iou
from .vehicle_type import TYPES, TypePrompts

STATE = "sure_types"  # in the engine's run state, which the worker pickles: plain lists of floats only


class SureTypes:
    def __init__(self, engine: Any, min_score: float) -> None:
        if engine.color_embedder is not engine.image_embedder:
            raise TypeError("sure_types reads the track vectors as CLIP vectors (TL_EMBEDDING_BACKEND=clip)")
        self.prompts = TypePrompts(engine.image_embedder)
        self.second = patches.prompt_matrix(engine.text_embedder.embed_texts, patches.OTHER_PROMPTS)
        self.second_names = tuple(patches.OTHER_PROMPTS)
        self.min_score = min_score

    def evidence(self, vector: Sequence[float]) -> np.ndarray:
        """One picture: 1, a score per type, the similarity to each prompt of the second set. Evidence adds up."""
        v = np.asarray(vector, dtype=float)[None]
        return np.concatenate([[1.0], self.prompts.scores(v)[0], (v @ self.second.T)[0]])

    def answer(self, evidence: Sequence[float]) -> tuple[str, float] | None:
        """(type, score), or None when CLIP is not sure."""
        e = np.asarray(evidence, dtype=float)
        scores = e[1 : 1 + len(TYPES)] / e[0]
        best = int(np.argmax(scores))
        agreed = self.second_names[int(np.argmax(e[1 + len(TYPES) :]))] == TYPES[best]
        return (TYPES[best], round(float(scores[best]), 4)) if agreed and scores[best] >= self.min_score else None


def one_box_each(detections: list, same_iou: float) -> list:
    """YOLO removes double boxes per class only, so a truck often comes back as a truck and as a bus. Of four-wheeled
    boxes that cover the same area the most confident stays; all else, order included, is unchanged."""
    dropped: set[int] = set()
    kept: list = []
    four = [i for i, d in enumerate(detections) if d[0] in FOUR_WHEELS]
    for i in sorted(four, key=lambda i: -detections[i][1]):
        if any(iou(detections[i][2], box) >= same_iou for box in kept):
            dropped.add(i)
        else:
            kept.append(detections[i][2])
    return [d for i, d in enumerate(detections) if i not in dropped] if dropped else detections


def install(engine: Any, min_score: float) -> Any:
    """Outermost, after every other overlay has wrapped the engine."""
    types = SureTypes(engine, min_score)
    detect, describe_image = engine.detect, engine.describe_image

    @functools.wraps(detect)
    def with_types(frames):
        out = detect(frames)
        with engine._lock:
            for frame in out:
                state = engine._runs.get(frame["runId"])
                if state is None:  # released meanwhile
                    continue
                tracks = state.__dict__.setdefault(STATE, {})
                for det in frame["detections"]:
                    vector = (det.get("crop") or {}).get("embedding")
                    if vector and det["cls"] in FOUR_WHEELS:
                        found = types.evidence(vector)
                        tracks[det["trackNo"]] = (found + tracks.get(det["trackNo"], 0.0)).tolist()
            for frame in out:  # after the sums: every frame of the chunk gets the best answer so far
                tracks = getattr(engine._runs.get(frame["runId"]), STATE, {})
                for det in frame["detections"]:
                    if det["cls"] in FOUR_WHEELS and det["trackNo"] in tracks:
                        sure = types.answer(tracks[det["trackNo"]])
                        if sure:
                            det["cls"] = sure[0]
        return out

    @functools.wraps(describe_image)
    def described(image_b64):
        """An uploaded picture is typed like a track, or a truck would be looked up among the cars."""
        result = describe_image(image_b64)
        sure = types.answer(types.evidence(result["vector"])) if result["vehicleType"] in FOUR_WHEELS else None
        return result | {"vehicleType": sure[0], "vehicleConf": sure[1]} if sure else result

    engine.detect, engine.describe_image = with_types, described  # instance attributes, as aifix and dualbranch do
    return engine


def install_one_box(engine: Any, same_iou: float) -> Any:
    detect = engine.detector.detect

    @functools.wraps(detect)
    def without_doubles(image):
        return one_box_each(detect(image), same_iou)

    engine.detector.detect = without_doubles
    return engine
