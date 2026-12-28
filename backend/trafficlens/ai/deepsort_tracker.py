"""DeepSORT tracker adapter (code adapted from ``another project/master/deep_sort``).

The original DeepSORT wrapper in ``another project/master`` computes embeddings internally via
``torchreid``.  TrafficLens already owns the Re-ID embedder (so the same fine-tuned OSNet /
MobileNetV2 vectors are used for tracking, indexing and cross-camera linking), therefore this
adapter feeds pre-computed embeddings into the copied DeepSORT Kalman/matching cascade.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .deep_sort import nn_matching
from .deep_sort.detection import Detection
from .deep_sort.tracker import Tracker

DetectionTuple = tuple[str, float, tuple[float, float, float, float]]


class DeepSortTracker:
    """Per-run DeepSORT tracker with the interface used by :mod:`trafficlens.ai.engine`."""

    needs_embeddings = True

    def __init__(
        self,
        *,
        camera_id: str = "cam",
        max_age: int = 12,
        n_init: int = 3,
        max_iou_distance: float = 0.7,
        max_cosine_distance: float = 0.2,
    ) -> None:
        self.camera_id = camera_id
        self.metric = nn_matching.NearestNeighborDistanceMetric("cosine", max_cosine_distance, None)
        self.metric4deltrack = nn_matching.NearestNeighborDistanceMetric("cosine", max_cosine_distance, None)
        self.tracker = Tracker(
            self.metric,
            self.metric4deltrack,
            camera_id=camera_id,
            max_iou_distance=max_iou_distance,
            max_age=max_age,
            n_init=n_init,
        )

    def update_detections(
        self,
        detections: Sequence[DetectionTuple],
        timestamp: float,
        embeddings: np.ndarray | None = None,
    ) -> list[tuple[int, str, float, tuple[float, float, float, float], np.ndarray | None]]:
        """Run one DeepSORT step on ``(cls, conf, xyxy)`` detections.

        Returns only tracks that were updated on this frame (so stale Kalman predictions are not
        emitted as new observations), with a numeric id derived from DeepSORT's ``cam_<n>`` id.
        """
        raw: list[Detection] = []
        if detections:
            if embeddings is None or len(embeddings) != len(detections):
                raise ValueError("DeepSORT requires one pre-computed embedding per detection")
            for (cls, conf, box), embedding in zip(detections, embeddings, strict=True):
                x1, y1, x2, y2 = box
                width, height = max(0.0, x2 - x1), max(0.0, y2 - y1)
                if width <= 0 or height <= 0:
                    continue
                raw.append(Detection([x1, y1, width, height], conf, embedding, class_name=cls))
        # If degenerate boxes were skipped, keep embeddings aligned by rebuilding only valid items.
        if len(raw) != len(detections) and detections:
            if embeddings is None:
                raise ValueError("DeepSORT requires pre-computed embeddings")
            raw = []
            for (cls, conf, box), embedding in zip(detections, embeddings, strict=True):
                x1, y1, x2, y2 = box
                width, height = max(0.0, x2 - x1), max(0.0, y2 - y1)
                if width > 0 and height > 0:
                    raw.append(Detection([x1, y1, width, height], conf, embedding, class_name=cls))

        self.tracker.predict()
        self.tracker.update(raw, camera_id=self.camera_id, time_recorded=timestamp)

        out: list[tuple[int, str, float, tuple[float, float, float, float], np.ndarray | None]] = []
        for track in self.tracker.tracks:
            if not track.is_confirmed() or track.time_since_update != 0:
                continue
            try:
                track_no = int(str(track.track_id).rsplit("_", 1)[-1])
            except ValueError:
                track_no = abs(hash(str(track.track_id))) % (2**31)
            box = track.to_ltrb(orig=True)
            if box is None:
                box = track.to_ltrb()
            feature = track.get_feature() if track.features else None
            out.append((
                track_no,
                str(track.det_class or "car"),
                float(track.det_conf if track.det_conf is not None else 0.0),
                tuple(float(v) for v in box),  # type: ignore[arg-type]
                feature,
            ))
        return out

    def all_features(self) -> dict[str, dict[str, Any]]:
        """Feature bank of archived/active cam tracks, useful for diagnostics or paper parity."""
        return dict(self.tracker.metric4deltrack.samples)
