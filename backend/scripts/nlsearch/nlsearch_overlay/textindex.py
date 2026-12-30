"""A second Qdrant collection with CLIP vectors, so that text can be compared with tracks in Re-ID mode.

Both classes wrap the original VectorIndex and pass every other call through. The CLIP collection is optional for
the pipeline: a failure there is logged and the track is still indexed as before."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np

from trafficlens.core.performance import measure

logger = logging.getLogger(__name__)


class TextSideIndex:
    """API and AI worker: deleting or resetting a run also clears its CLIP vectors."""

    def __init__(self, inner: Any, text: Any) -> None:
        self.inner = inner
        self.text = text

    def delete_run(self, run_id: str) -> None:
        self.inner.delete_run(run_id)
        try:
            self.text.delete_run(run_id)
        except Exception as exc:  # noqa: BLE001 - leftovers are harmless: search only asks for existing track ids
            logger.warning("Text index: delete_run(%s) failed: %s", run_id, exc)

    def __getattr__(self, name: str) -> Any:
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)


class TextIndexWriter(TextSideIndex):
    """AI worker: TrackSink stores the best picture of a track right before ``upsert``; it is embedded here."""

    def __init__(self, inner: Any, text: Any, store: Any, embed: Callable[[np.ndarray], list[float]]) -> None:
        super().__init__(inner, text)
        self.store = store
        self.embed = embed

    def upsert(self, track_id: str, vector: list[float], payload: dict[str, Any]) -> None:
        self.inner.upsert(track_id, vector, payload)
        try:
            import cv2

            key = f"thumbnails/{payload['run_id']}/{track_id}.jpg"
            image = cv2.imdecode(np.frombuffer(self.store.read_bytes(key), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"cannot decode {key}")
            with measure("image_embedding", "text_index", implementation="CLIP", input_count=1, unit="tracks"):
                clip = self.embed(image)
            self.text.upsert(track_id, clip, {k: payload.get(k) for k in ("run_id", "camera_id", "vehicle_type")})
        except Exception as exc:  # noqa: BLE001
            logger.warning("Text index: %s skipped: %s", track_id, exc)
