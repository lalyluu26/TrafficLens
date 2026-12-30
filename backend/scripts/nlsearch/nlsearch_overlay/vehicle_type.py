"""Car, truck or bus, decided by CLIP for the whole track.

From an overhead camera YOLOv8n calls a truck's cab a car and its box a bus, so the detectors only say where a
four-wheeled vehicle is. The engine already computes a CLIP vector of up to TL_MAX_SHOT_EMBEDDINGS good pictures per
track, for the colour; the same vectors are compared with the prompts below and the scores of a track are added up.
No additional model runs. The sums live in the engine's run state, which the worker saves with the tracker."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from trafficlens.ai.engine import InferenceEngine

from .detector import FOUR_WHEELS

PROMPTS: dict[str, tuple[str, ...]] = {
    "car": ("car", "SUV", "sedan", "taxi"),
    "truck": ("truck", "box truck", "container truck", "dump truck", "semi-trailer truck", "pickup truck"),
    "bus": ("bus", "coach", "city bus", "minibus"),
}
TYPES = tuple(PROMPTS)


def article(noun: str) -> str:
    return "an" if noun == "SUV" else "a"


class TypePrompts:
    def __init__(self, clip: Any) -> None:
        nouns = [(kind, noun) for kind, group in PROMPTS.items() for noun in group]
        self.vectors = np.asarray(clip.embed_prompts([f"a photo of {article(n)} {n}" for _, n in nouns]))
        self.groups = [[i for i, (kind, _) in enumerate(nouns) if kind == t] for t in TYPES]

    def scores(self, vectors: np.ndarray) -> np.ndarray:
        """(pictures, 3): probability of each type, summed over its prompts; 100 is CLIP's own temperature."""
        logits = np.asarray(vectors) @ self.vectors.T * 100.0
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        return np.stack([p[:, group].sum(axis=1) for group in self.groups], axis=1)


class _Reuse:
    """Answers the engine's first request (the crops as they are) from memory; the rest goes to CLIP."""

    def __init__(self, clip: Any, crops: list[np.ndarray], vectors: np.ndarray) -> None:
        self.clip, self.crops, self.vectors = clip, crops, vectors

    def embed_images(self, images: list[np.ndarray]) -> np.ndarray:
        if len(images) == len(self.crops) and all(a is b for a, b in zip(images, self.crops)):
            return self.vectors.copy()  # the engine overwrites rows of the result
        return self.clip.embed_images(images)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.clip, name)


class TypedEngine(InferenceEngine):
    """An InferenceEngine whose four-wheeled tracks get their type from CLIP; see :func:`install`."""

    type_prompts: TypePrompts
    _query: threading.local

    def _describe(self, pending) -> None:
        four = [i for i, (det, _) in enumerate(pending) if det["cls"] in FOUR_WHEELS]
        if not four:
            return super()._describe(pending)
        clip, crops = self._color_embedder, [crop for _, crop in pending]
        vectors = clip.embed_images(crops)
        self._color_embedder = _Reuse(clip, crops, vectors)
        try:
            super()._describe(pending)
        finally:
            self._color_embedder = clip
        for i, row in zip(four, self.type_prompts.scores(vectors[four]), strict=True):
            pending[i][0]["_types"] = [float(v) for v in row]

    def detect(self, frames):
        out = super().detect(frames)
        with self._lock:
            for frame in out:
                sums = self._type_sums(frame["runId"])
                for det in frame["detections"]:
                    found = det.pop("_types", None)
                    if found is not None:
                        before = sums.get(det["trackNo"], [0.0] * len(TYPES))
                        sums[det["trackNo"]] = [a + b for a, b in zip(before, found, strict=True)]
            for frame in out:  # after the sums: every frame of the chunk gets the best answer so far
                sums = self._type_sums(frame["runId"])
                for det in frame["detections"]:
                    if det["cls"] in FOUR_WHEELS and det["trackNo"] in sums:
                        det["cls"] = TYPES[int(np.argmax(sums[det["trackNo"]]))]
        return out

    def _type_sums(self, run_id: str) -> dict[int, list[float]]:
        return self._state(run_id).__dict__.setdefault("type_sums", {})

    def _describe_query(self, det, crop, image, box, union=None) -> None:
        super()._describe_query(det, crop, image, box, union)
        self._query.types = det.pop("_types", None)

    def describe_image(self, image_b64):
        """An uploaded picture gets its type the same way; otherwise a truck would be looked up among the cars."""
        self._query.types = None
        result = super().describe_image(image_b64)
        if self._query.types is not None:
            best = int(np.argmax(self._query.types))
            result["vehicleType"], result["vehicleConf"] = TYPES[best], self._query.types[best]
        return result


def install(engine: InferenceEngine) -> None:
    if type(engine) is not InferenceEngine or engine._color_embedder is None:
        raise TypeError("vehicle types need the original engine with a separate CLIP model (TL_EMBEDDING_BACKEND=reid)")
    engine.type_prompts = TypePrompts(engine._color_embedder)
    engine._query = threading.local()
    engine.__class__ = TypedEngine
