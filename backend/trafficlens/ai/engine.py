"""Inference engine: detection → per-run ByteTrack → selective appearance embedding, colour and OCR.

Only "good" crops are embedded (first sighting, or a crop at least 15 % better than the best so far,
at most ``max_embeddings`` per track): CLIP is the expensive part on CPU, detection runs on every
sampled frame. People are detected too (pedestrians, people waiting at a bus stop); a "person" box that
sits on a motorbike/bicycle or inside a car/bus is a rider or a passenger and is dropped before tracking.
"""

from __future__ import annotations

import base64
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from ..domain.vocabulary import COLOR_PROMPTS, IMAGE_TYPE_PROMPTS, PERSON_COLOR_PROMPTS
from ..core.performance import context, identity, measure, timed
from .models import Detector, ImageEmbedder, PlateReader, TextEmbedder
from .appearance import foreground_colour
from .riders import RiderEncoder, collect, hsv_color, hsv_details

logger = logging.getLogger(__name__)

CLASS_IDS = {"person": 0, "bicycle": 1, "car": 2, "motorcycle": 3, "bus": 5, "truck": 7}
ID_CLASSES = {v: k for k, v in CLASS_IDS.items()}
TWO_WHEELERS = ("motorcycle", "bicycle")

Detection = tuple[str, float, tuple[float, float, float, float]]


def without_riders(detections: list[Detection], rider_overlap: float = 0.25, passenger_overlap: float = 0.6) -> list[Detection]:
    """Drop "person" boxes that belong to a vehicle: a rider overlaps the motorbike/bicycle box (part of
    the person's box covers it), a passenger is almost entirely inside a car/bus/truck box. Without this,
    every motorbike in Vietnamese traffic would also produce a fast "pedestrian"."""
    vehicles = [d for d in detections if d[0] != "person"]
    if not vehicles:
        return detections
    out: list[Detection] = []
    for det in detections:
        if det[0] == "person" and any(
            overlap_of(det[2], v[2]) >= (rider_overlap if v[0] in TWO_WHEELERS else passenger_overlap) for v in vehicles
        ):
            continue
        out.append(det)
    return out


def overlap_of(inner, outer) -> float:
    """Share of ``inner``'s area covered by ``outer``."""
    x1, y1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    x2, y2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    area = max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1])
    return (max(0.0, x2 - x1) * max(0.0, y2 - y1)) / area if area > 0 else 0.0


class TrackerFactory:
    """ByteTrack (two-stage association of high/low confidence detections), Roboflow ``trackers``."""

    def __init__(self, fps: int, lost_seconds: float) -> None:
        self.fps = fps
        self.lost_seconds = lost_seconds

    def create(self):
        from trackers import ByteTrackTracker

        return ByteTrackTracker(
            lost_track_buffer=int(self.lost_seconds * 30),  # expressed in 30-FPS frames
            frame_rate=float(max(self.fps, 1)),
            track_activation_threshold=0.3,
            minimum_consecutive_frames=1,
            high_conf_det_threshold=0.5,
        )


@timed("tracking", "update")
def update_tracker(tracker, detections: list[Detection], timestamp: float):
    import supervision as sv

    if detections:
        xyxy = np.array([d[2] for d in detections], dtype=np.float32)
        conf = np.array([d[1] for d in detections], dtype=np.float32)
        cls = np.array([CLASS_IDS[d[0]] for d in detections], dtype=int)
    else:
        xyxy, conf, cls = np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32), np.empty(0, dtype=int)
    tracked = tracker.update(sv.Detections(xyxy=xyxy, confidence=conf, class_id=cls), timestamp=timestamp)
    return [
        (int(tid), ID_CLASSES.get(int(c), "car"), float(p), tuple(float(v) for v in box))
        for box, p, c, tid in zip(tracked.xyxy, tracked.confidence, tracked.class_id, tracked.tracker_id, strict=True)
        if int(tid) >= 0  # -1: not (yet) confirmed as a track
    ]


@dataclass
class _RunState:
    tracker: Any
    best_quality: dict[int, float] = field(default_factory=dict)
    embeddings: dict[int, int] = field(default_factory=dict)
    last_used: float = field(default_factory=time.time)


class InferenceEngine:
    def __init__(
        self,
        detector: Detector,
        image_embedder: ImageEmbedder,
        text_embedder: TextEmbedder,
        tracker_factory: TrackerFactory,
        plate_reader: PlateReader | None = None,
        max_embeddings: int = 6,
        improvement: float = 1.15,
        idle_seconds: float = 900,
        foreground_color: bool = True,
        color_min_conf: float = 0.4,
        rider_attributes: bool = True,
        trained_colors: bool = False,
        color_device: str = "cpu",
    ) -> None:
        self.detector = detector
        self.image_embedder = image_embedder
        self.text_embedder = text_embedder
        self.tracker_factory = tracker_factory
        self.plate_reader = plate_reader
        self.max_embeddings = max_embeddings
        self.improvement = improvement
        self.idle_seconds = idle_seconds
        self.foreground_color = foreground_color
        self.color_min_conf = color_min_conf
        self.rider_attributes = rider_attributes
        self.rider_encoder = RiderEncoder(image_embedder)
        self.track_colors = None
        self.color_error = None
        if trained_colors:
            try:
                from .track_colors.runtime import TrackColors
                self.track_colors = TrackColors(color_device, rider_attributes)
                logger.info("Loaded track colours %s", self.track_colors.version)
            except Exception as exc:
                self.color_error = type(exc).__name__
                logger.exception("Cannot load trained colours, using existing colour pipeline")
        self.color_trials = False
        self._frame_people: list[tuple] = []
        self._runs: dict[str, _RunState] = {}
        self._lock = threading.Lock()
        self._color_names = list(COLOR_PROMPTS)
        self._color_vectors = image_embedder.embed_prompts([COLOR_PROMPTS[c] for c in self._color_names])
        self._person_color_vectors = image_embedder.embed_prompts([PERSON_COLOR_PROMPTS[c] for c in self._color_names])
        self._image_type_vectors: np.ndarray | None = None  # lazy: overlays may replace the image embedder at startup

    # ------------------------------------------------------------------ public API
    @timed("ai", "batch", count_arg=1, identify_arg=1)
    def detect(self, frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
        frames = sorted(frames, key=lambda f: (f["runId"], int(f["frameNo"])))
        out: list[dict[str, Any]] = []
        with self._lock:  # trackers are stateful and must see frames in order
            self._evict()
            pending: list[tuple[dict[str, Any], np.ndarray]] = []
            rider_regions = []
            for frame in frames:
                image = decode(frame["jpegB64"])
                state = self._state(frame["runId"])
                with context(**identity(frame)):
                    with measure("detection", "detect", implementation=type(self.detector).__name__, input_count=1, unit="frames"):
                        self._frame_people = []
                        self._raw_detections = None
                        raw = self.detector.detect(image)
                        people = self._frame_people or [d[2] for d in raw if d[0] == "person"]
                        found = without_riders(raw)
                    tracked = update_tracker(state.tracker, found, int(frame["offsetMs"]) / 1000.0)
                h, w = image.shape[:2]
                detections = []
                for track_no, cls, conf, box in tracked:
                    det: dict[str, Any] = {
                        "trackNo": track_no,
                        "cls": cls,
                        "conf": round(conf, 4),
                        "bbox": [round(v, 1) for v in box],
                        "quality": round(quality(image, box, conf), 5),
                    }
                    if self._should_embed(state, track_no, det["quality"]):
                        crop = crop_box(image, box)
                        if crop.size:
                            if cls in TWO_WHEELERS and self._raw_detections is not None:
                                # CLIP can relabel a lone person to recover a missed bike.
                                # Such a box may only show clothes, never use it as paint.
                                det["_noBody"] = any(overlap_of(box, p) >= .94 for p in people) and not any(
                                    c == cls and overlap_of(box, b) >= .7 for c, _, b in self._raw_detections)
                            det["_colorPeople"] = self._crop_people(box, people) if cls in TWO_WHEELERS else []
                            pending.append((det, crop))
                    detections.append(det)
                source_image = None
                if self.rider_attributes:
                    if frame.get("sourceJpegB64"):
                        source_image = cv2.imdecode(np.frombuffer(base64.b64decode(frame["sourceJpegB64"], validate=True), np.uint8), cv2.IMREAD_COLOR)
                        if source_image is None:
                            raise ValueError("Không đọc được ảnh nguồn cho thuộc tính người.")
                    collect(image, self._raw_detections or raw, detections,
                            state.__dict__.setdefault("rider_budget", {}), rider_regions, source_image=source_image,
                            offset_ms=int(frame["offsetMs"]))
                if self.track_colors is not None:
                    candidates = [d for d in detections if d["cls"] != "motorcycle" or
                                  self._raw_detections is None or any(
                                      c == "motorcycle" and overlap_of(d["bbox"], b) >= .7
                                      for c, _, b in self._raw_detections)]
                    with measure("image_embedding", "trained_colors", input_count=len(candidates), unit="crops"):
                        self.track_colors.collect(image, candidates, state.__dict__.setdefault("color_frames", {}),
                                                  self.color_min_conf, source_image)
                out.append({"runId": frame["runId"], "frameNo": frame["frameNo"], "offsetMs": frame["offsetMs"],
                            "detections": detections, "width": w, "height": h})
            self._describe(pending)
            if rider_regions:
                with measure("image_embedding", "rider_attributes", input_count=len(rider_regions), unit="crops"):
                    self.rider_encoder.describe(rider_regions)
        return out

    @timed("text_embedding", "embed", count_arg=1, implementation=lambda engine: type(engine.text_embedder).__name__)
    def embed_text(self, texts: list[str]) -> list[list[float]]:
        return self.text_embedder.embed_texts(texts).astype(float).tolist()

    @timed("image_embedding", "embed_uploaded_image", implementation=lambda engine: type(engine.image_embedder).__name__)
    def embed_image(self, image_b64: str) -> list[float]:
        try:
            image = decode(image_b64)
        except cv2.error as exc:
            raise ValueError("Ảnh tải lên không đọc được") from exc
        with self._lock:
            return self.image_embedder.embed_images([image])[0].astype(float).tolist()

    @timed("ai", "describe_uploaded_image")
    def describe_image(self, image_b64: str, target: str | None = None) -> dict[str, Any]:
        """Describe the main object with the same crop/colour models used by indexed tracks.

        This does not create a tracker or modify any video trajectory. Ambiguous images are
        rejected instead of silently turning an object search into an unrestricted scene search.
        """
        with self._lock:
            try:
                image = decode(image_b64)
            except (ValueError, cv2.error) as exc:
                raise ValueError("Ảnh tải lên không hợp lệ hoặc không đọc được.") from exc
            self._frame_people = []
            raw = self.detector.detect(image)
            people = self._frame_people or [d[2] for d in raw if d[0] == "person"]
            found = without_riders(raw)
            if target:
                # Select the requested object before cropping and computing embeddings.
                found = [d for d in (raw if target == "person" else found) if d[0] == target]
            found = sorted(
                (det for det in found if det[1] >= (.25 if target else .5)),
                key=lambda det: max(0.0, det[2][2] - det[2][0]) * max(0.0, det[2][3] - det[2][1]),
                reverse=True,
            )
            if found:
                cls, confidence, box = found[0]
            elif target:
                # Explicitly selected tight crop, even if YOLO sees only a rider.
                cls, confidence = target, 0.
                h, w = image.shape[:2]
                box = (0, 0, w, h)
                if len([d for d in without_riders(raw) if d[1] >= .5]) > 1:
                    raise ValueError("Chưa tách được loại xe đã chọn. Hãy cắt sát một xe rồi tìm lại.")
            else:
                cls, confidence = self._image_type(image)
                if cls is None:
                    raise ValueError("Chưa nhận diện rõ đối tượng trong ảnh. Chọn ảnh cận cảnh một đối tượng.")
                h, w = image.shape[:2]
                box = (0, 0, w, h)
            area = (box[2] - box[0]) * (box[3] - box[1])
            if len(found) > 1:
                other = found[1][2]
                if (other[2] - other[0]) * (other[3] - other[1]) >= 0.6 * area:
                    raise ValueError("Ảnh có nhiều đối tượng nổi bật. Cắt ảnh chỉ còn đối tượng cần tìm.")
            crop = crop_box(image, box)
            if not crop.size:
                raise ValueError("Không đọc được vùng đối tượng trong ảnh. Chọn ảnh khác.")
            union = getattr(found[0], "union", None) if found else None
            det: dict[str, Any] = {"cls": cls, "_colorPeople": self._crop_people(box, people) if cls in TWO_WHEELERS else []}
            self._describe_query(det, crop, image, box, union)
            info = det["crop"]
            if self.track_colors is not None and found:
                self.track_colors.query(image, cls, box, info, self.color_min_conf)
            return {
                "vector": info["embedding"],
                "vehicleType": cls,
                "vehicleConf": confidence,
                "color": info["color"] if confidence and info["colorConf"] >= self.color_min_conf else None,
                "colorConf": info["colorConf"],
                "colorEvidence": info.get("colorEvidence"),
                "cropB64": info.get("jpegB64"),
                "plate": info.get("plate"),
                "plateConf": info.get("plateConf", 0.0),
                "dual": det.get("dual"),
            }

    def _describe_query(self, det, crop, image, box, union=None) -> None:
        """Overlay extension point; image queries must not create pipeline/tracker state."""
        self._describe([(det, crop)])

    @staticmethod
    def _crop_people(box, people) -> list[tuple]:
        x1, y1, x2, y2 = box
        left, top = max(0, int(x1 - (x2 - x1) * 0.06)), max(0, int(y1 - (y2 - y1) * 0.06))
        return [(p[0] - left, p[1] - top, p[2] - left, p[3] - top) for p in people if overlap_of(p, box) > 0.1]

    def _image_type(self, image: np.ndarray) -> tuple[str | None, float]:
        """Conservative zero-shot fallback for a reference cropped too tightly for detection."""
        if self._image_type_vectors is None:
            self._image_type_vectors = self.image_embedder.embed_prompts(list(IMAGE_TYPE_PROMPTS.values()))
        vector = self.image_embedder.embed_images([image])[0]
        logits = vector @ self._image_type_vectors.T * 100.0
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        best, runner_up = np.argsort(probs)[-2:][::-1]
        cls, confidence = list(IMAGE_TYPE_PROMPTS)[int(best)], float(probs[best])
        if cls not in CLASS_IDS or confidence < 0.5 or confidence - float(probs[runner_up]) < 0.2:
            return None, confidence
        return cls, confidence

    def release(self, run_id: str) -> None:
        with self._lock:
            self._runs.pop(run_id, None)

    # ------------------------------------------------------------------ internals
    def _state(self, run_id: str) -> _RunState:
        state = self._runs.get(run_id)
        if state is None:
            state = _RunState(tracker=self.tracker_factory.create())
            self._runs[run_id] = state
        state.last_used = time.time()
        return state

    def _evict(self) -> None:
        cutoff = time.time() - self.idle_seconds
        for run_id in [r for r, s in self._runs.items() if s.last_used < cutoff]:
            del self._runs[run_id]

    def _should_embed(self, state: _RunState, track_no: int, q: float) -> bool:
        best = state.best_quality.get(track_no)
        count = state.embeddings.get(track_no, 0)
        if best is not None and (count >= self.max_embeddings or q < best * self.improvement):
            return False
        state.best_quality[track_no] = q if best is None else max(best, q)
        state.embeddings[track_no] = count + 1
        return True

    def _describe(self, pending: list[tuple[dict[str, Any], np.ndarray]]) -> None:
        if not pending:
            return
        with measure("image_embedding", "embed", implementation=type(self.image_embedder).__name__, input_count=len(pending), unit="crops"):
            vectors = self.image_embedder.embed_images([crop for _, crop in pending])
        views = []
        for det, crop in pending:
            people = det.pop("_colorPeople", [])
            views.append(foreground_colour(crop, people, bike=det["cls"]=="motorcycle")
                         if self.foreground_color and det["cls"] != "person" else None)
        colour_vectors = vectors.copy()
        isolated = [i for i, view in enumerate(views) if view is not None and view.region == "foreground"]
        if isolated:
            with measure("image_embedding", "colour_foreground", input_count=len(isolated), unit="crops"):
                colour_vectors[isolated] = self.image_embedder.embed_images([views[i].image for i in isolated])
        person = np.array([det["cls"] == "person" for det, _ in pending])[:, None]
        sims = np.where(person, colour_vectors @ self._person_color_vectors.T, colour_vectors @ self._color_vectors.T) * 100.0
        probs = np.exp(sims - sims.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        for (det, crop), vector, p, view in zip(pending, vectors, probs, views, strict=True):
            best = int(np.argmax(p))
            no_body = det.pop("_noBody", False)
            low_quality = no_body or (view is not None and view.reason in ("too_small", "occluded"))
            accepted = not low_quality and float(p[best]) >= self.color_min_conf
            top = np.argsort(p)[-2:][::-1]
            info: dict[str, Any] = {
                "embedding": [round(float(v), 6) for v in vector],
                "color": self._color_names[best] if accepted else None,
                "colorConf": round(float(p[best]), 4),
                "jpegB64": thumbnail(crop),
                "colorEvidence": {
                    "region": view.region if view else "crop",
                    "coverage": round(view.coverage, 3) if view else 1.0,
                    "segmentationReason": view.reason if view else None,
                    "reason": "occluded" if no_body else view.reason if low_quality else (None if accepted else "low_confidence"),
                    "topColors": [{"color": self._color_names[int(i)], "score": round(float(p[i]), 4)} for i in top],
                },
            }
            if not info["color"] and not low_quality and view and view.region == "foreground":
                # Positive evidence for a hue outside the ten CLIP prompts.
                reading = hsv_details(view.image, view.mask)
                hue, share = reading["color"], reading["confidence"]
                if hue == "other" and share >= .6:
                    info.update(color=hue, colorConf=share)
                    info["colorEvidence"].update(reason=None, method="foreground_hsv")
            if det["cls"] in ("car", "motorcycle") and not no_body:
                info["colorEvidence"]["preview"] = {
                    "crop": thumbnail(crop, 112),
                    "foreground": thumbnail(view.image, 112) if view and view.region == "foreground" else None,
                }
            if self.color_trials and det["cls"] != "person":
                raw = vector @ self._color_vectors.T * 100.
                raw = np.exp(raw - raw.max())
                raw /= raw.sum()
                info["colorTrials"] = {
                    "grabcut_clip": [self._color_names[best] if accepted else None, float(p[best])],
                    "clip": [self._color_names[int(raw.argmax())] if raw.max() >= self.color_min_conf else None,
                             float(raw.max())],
                    "hsv": hsv_color(crop),
                }
            if self.plate_reader is not None and crop.shape[0] >= 64 and det["cls"] not in ("bicycle", "person"):
                try:
                    with measure("ocr", "read", implementation=type(self.plate_reader).__name__, input_count=1, unit="crops"):
                        reading = self.plate_reader.read(crop)
                except Exception:
                    logger.exception("OCR failed")
                    reading = None
                if reading:
                    info["plate"], info["plateConf"] = reading[0], round(reading[1], 4)
            det["crop"] = info


def decode(jpeg_b64: str) -> np.ndarray:
    data = np.frombuffer(base64.b64decode(jpeg_b64, validate=True), dtype=np.uint8)
    if not data.size:
        raise ValueError("Ảnh trống")
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Khung hình JPEG không hợp lệ")
    return image


def crop_box(image: np.ndarray, box, pad: float = 0.06) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    return image[max(0, int(y1 - py)) : min(h, int(y2 + py)), max(0, int(x1 - px)) : min(w, int(x2 + px))]


def quality(image: np.ndarray, box, conf: float) -> float:
    """Best-shot score: size × confidence × sharpness, penalised when cut by the frame border."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    area = max(0.0, (x2 - x1) * (y2 - y1)) / float(w * h)
    crop = crop_box(image, box, pad=0)
    sharp = 0.0
    if crop.size:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        sharp = min(float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 500.0, 1.0)
    border = 0.5 if x1 <= 2 or y1 <= 2 or x2 >= w - 2 or y2 >= h - 2 else 1.0
    return float(np.sqrt(area) * conf * (0.5 + 0.5 * sharp) * border)


def thumbnail(crop: np.ndarray, max_side: int = 320) -> str:
    h, w = crop.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        crop = cv2.resize(crop, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf.tobytes()).decode() if ok else ""
