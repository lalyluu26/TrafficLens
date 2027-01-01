"""Luồng 2 inside the original worker: detections keep their rider, crops go to the encoder of their branch, tracks keep
all their boxes, and the finished track is written to car_vecs / moto_vecs and dual_track_boxes.

Everything the worker pickles into PostgreSQL between two chunks (the track states) only receives plain dictionaries,
arrays and NumPy vectors: a checkpoint written with this overlay can be continued without it, and the other way round.
"""

from __future__ import annotations

import functools
import logging
import threading
from array import array
from typing import Any

import numpy as np

from .branches import MOTO, Box, branch_of, iou, rider_boxes
from .config import DualSettings
from .encoders import BranchEncoders, View
from .camera import CameraMotion, of_track, to_first_frame
from .motion import turn_angle, turn_of
from trafficlens.repositories.riders import summary
from .store import CLIP, Shot, TrackBoxesRow, TrackCameraRow, pack_boxes

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------------------- engine: riders and crops
class Ridden(tuple):
    """A motorbike detection (class, confidence, box) that remembers the box around itself and its rider."""

    union: Box


# The engine detects, tracks and crops one frame at a time under its lock, and describes the crops at the end of detect().
_RIDDEN: list[Ridden] = []  # of the frame being tracked
_IMAGE: list[np.ndarray] = []  # the frame being tracked
_POSITIONS: list[list[float]] = []  # of the camera, one per frame of the current detect() call
_DETECT = threading.RLock()  # guards _POSITIONS: the engine takes its own lock only inside detect()
_VIEWS: dict[int, View] = {}  # id(crop) → its origin; the engine's ``pending`` list keeps the crops alive meanwhile


def install_engine_hooks(settings: DualSettings) -> None:
    """The engine looks these three functions up in its module on every call. To be called before the engine is built:
    the rider fix of aifix imports ``without_riders`` at that moment."""
    from trafficlens.ai import engine

    without_riders, update_tracker, crop_box = engine.without_riders, engine.update_tracker, engine.crop_box
    decode = engine.decode

    @functools.wraps(decode)
    def remember_image(*args, **kwargs):
        image = decode(*args, **kwargs)
        _IMAGE[:] = [image]
        return image

    @functools.wraps(without_riders)
    def keep_unions(detections, *args, **kwargs):
        # Called twice per frame when aifix is active; the second time the riders are gone and the marks stay.
        unions = rider_boxes(detections, settings.rider_score, settings.rider_iou)
        marked = list(detections)
        for i, box in unions.items():
            marked[i] = Ridden(detections[i])
            marked[i].union = box
        return without_riders(marked, *args, **kwargs)

    @functools.wraps(update_tracker)
    def remember_ridden(tracker, detections, timestamp):
        _RIDDEN[:] = [d for d in detections if isinstance(d, Ridden)]
        if _IMAGE:
            camera = tracker.__dict__.setdefault("dual_camera", CameraMotion())
            _POSITIONS.append(camera.step(_IMAGE.pop(), [d[2] for d in detections]))
        return update_tracker(tracker, detections, timestamp)

    @functools.wraps(crop_box)
    def remember_origin(image, box, pad=0.06):
        crop = crop_box(image, box, pad)
        if pad:  # pad=0 only measures sharpness
            _VIEWS[id(crop)] = View(image, tuple(box), next((d.union for d in _RIDDEN if iou(d[2], box) >= 0.9), None))
        return crop

    engine.without_riders, engine.update_tracker, engine.crop_box = keep_unions, remember_ridden, remember_origin
    engine.decode = remember_image


def install_encoders(engine: Any, encoders: BranchEncoders) -> Any:
    describe = engine._describe

    def describe_query(det, crop, image, box, union=None):
        # A query has no tracker update. Its origin must be explicit, never inherited
        # from _RIDDEN (which belongs to the last video frame).
        describe([(det, crop)])
        encoders.describe([(det, View(image, tuple(box), union))])

    image_query = engine.describe_image

    @functools.wraps(image_query)
    def query_without_pipeline_state(image_b64, target=None):
        with _DETECT:
            previous = list(_RIDDEN), list(_IMAGE), dict(_VIEWS)
            try:
                _RIDDEN.clear()
                return image_query(image_b64, target) if target else image_query(image_b64)
            finally:
                _RIDDEN[:], _IMAGE[:] = previous[0], previous[1]
                _VIEWS.clear()
                _VIEWS.update(previous[2])

    def _describe(pending):
        try:
            describe(pending)
            encoders.describe([(det, _VIEWS[id(crop)]) for det, crop in pending if "crop" in det])
        finally:
            _VIEWS.clear()

    detect = engine.detect

    @functools.wraps(detect)
    def with_camera(frames):
        with _DETECT:
            _POSITIONS.clear()
            results = detect(frames)
            if len(_POSITIONS) == len(results):
                for result, position in zip(results, _POSITIONS, strict=True):
                    for det in result["detections"]:
                        det["camera"] = position
            return results

    engine._describe, engine.detect = _describe, with_camera  # instance attributes, shadow the methods
    engine._describe_query, engine.describe_image = describe_query, query_without_pipeline_state
    return engine


# --------------------------------------------------------------------------------------------------- aggregator: tracks
def _remember(state: Any, frame: Any, det: dict[str, Any]) -> None:
    trail = state.__dict__.setdefault("dual", {"t": array("i"), "box": array("f"), "w": max(frame.width, 1), "h": max(frame.height, 1), "shots": []})
    trail["t"].append(frame.offset_ms)
    trail["box"].extend(float(v) for v in det["bbox"])
    trail.setdefault("camera", array("d")).extend(det.get("camera") or ())
    dual = det.get("dual")
    if dual:
        vectors = {name: np.asarray(v, dtype=np.float32) for name, v in dual["vectors"].items()}
        trail["shots"].append({"cls": det["cls"], "t": frame.offset_ms, "quality": float(det.get("quality", 0.0)),
                               "rider": dual["rider"], "encoder": dual["encoder"], "tau": dual["tau"], "vectors": vectors})


def shows_front(boxes: np.ndarray) -> bool:
    """The object drives towards the camera: it moves down the image and grows."""
    size = np.sqrt((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    dx, dy = (boxes[-1, :2] + boxes[-1, 2:] - boxes[0, :2] - boxes[0, 2:]) / 2
    return bool(dy > max(float(np.median(size)), 0.5 * abs(dx)) and size[-1] > 1.1 * size[0])


def _finish(final: Any, trail: dict[str, Any], settings: DualSettings) -> None:
    t = np.asarray(trail["t"], dtype=np.int64)
    boxes = np.asarray(trail["box"], dtype=float).reshape(-1, 4)
    size = float(np.median(np.sqrt((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))))
    positions = np.asarray(trail.get("camera", ()), dtype=float)
    # Another length: a run that was half done when this measurement was installed.
    positions = of_track(t, positions, trail["w"], trail["h"]) if len(positions) == 5 * len(t) else None
    fixed = boxes  # as a camera that stands still would see them
    if positions is not None:
        fixed = np.concatenate([to_first_frame(boxes[:, :2], positions), to_first_frame(boxes[:, 2:], positions)], axis=1)
    whole = positions is None or positions[-1, 0] == 0  # else the movement is unknown at some moment
    angle = turn_angle(t / 1000, (fixed[:, :2] + fixed[:, 2:]) / 2, size) if whole else None
    branch = branch_of(final.vehicle_type)
    final.dual = {
        "boxes": pack_boxes(t, boxes, trail["w"], trail["h"]), "w": trail["w"], "h": trail["h"], "angle": angle,
        "camera": None if positions is None else positions.astype("<f4").tobytes(),
        "turn": turn_of(angle, final.motion, (-settings.turn_angle, settings.turn_angle)),
        # A track may have a few crops of another class (YOLO hesitates): only those of its final branch count.
        "shots": [s for s in trail["shots"] if branch and branch_of(s["cls"]) == branch],
    }
    if settings.rear_plate_only and branch == MOTO and final.plate and whole and shows_front(fixed):
        logger.info("dualbranch: plate %s of %s dropped, the motorbike is seen from the front", final.plate, final.track_id)
        final.plate, final.plate_conf = None, 0.0


def install_pipeline_hooks(settings: DualSettings) -> None:
    """After the aifix overlay: the aggregator class it installed is extended in place, so pickled aggregators still find
    their class under the same name."""
    from trafficlens.pipeline import aggregation, processor

    observe = processor.BatchProcessor._observe

    @functools.wraps(observe)
    def _observe(self, frame, detections):
        observe(self, frame, detections)
        tracks = self.aggregator._tracks.get(frame.run_id, {})
        for det in detections:
            _remember(tracks[int(det["trackNo"])], frame, det)

    aggregator = aggregation.TrackAggregator
    build = aggregator._build

    @functools.wraps(build)
    def _build(self, st):
        final = build(self, st)
        trail = st.__dict__.get("dual")
        if final is not None and trail:
            _finish(final, trail, settings)
        return final

    write_one = processor.TrackSink._write_one

    @functools.wraps(write_one)
    def _write_one(self, t):
        index = getattr(self.vectors, "dual", None)
        dual = getattr(t, "dual", None)
        if index is None:
            return write_one(self, t)
        shots = [Shot(s["t"], s["quality"], s["rider"], s["vectors"], s["encoder"], s["tau"]) for s in (dual or {}).get("shots", [])]
        index.pending = {t.track_id: shots}  # for the linker, which runs inside the original method
        try:
            write_one(self, t)
        finally:
            index.pending = {}
        # An error below reaches the worker, which writes the whole track again: every write replaces the previous one.
        branch = branch_of(t.vehicle_type)
        if branch:
            whole = [Shot(t.best_offset_ms, t.quality, False, {CLIP: np.asarray(t.embedding, dtype=np.float32)})]
            index.upsert(branch, t.track_id, shots or whole, {
                **summary(getattr(t, "attributes", None)),
                "run_id": t.run_id, "camera_id": t.camera_id, "vehicle_type": t.vehicle_type, "color": t.color,
                "first_ts": t.first_time.timestamp(), "last_ts": t.last_time.timestamp(),
            })
        if dual:
            with self.db.session() as session:
                session.merge(TrackBoxesRow(track_id=t.track_id, frame_w=dual["w"], frame_h=dual["h"], turn=dual["turn"],
                                            turn_angle=dual["angle"], boxes=dual["boxes"]))
                if dual.get("camera"):
                    session.merge(TrackCameraRow(track_id=t.track_id, positions=dual["camera"]))
        return None

    processor.BatchProcessor._observe, aggregator._build, processor.TrackSink._write_one = _observe, _build, _write_one
