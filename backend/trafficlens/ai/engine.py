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
from .appearance import foreground_colour
from .models import Detector, ImageEmbedder, PlateReader, TextEmbedder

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
    """Creates per-run trackers: DeepSORT (master pipeline) or ByteTrack (original TrafficLens)."""

    def __init__(
        self,
        fps: int,
        lost_seconds: float,
        *,
        backend: str = "bytetrack",
        max_age: int = 12,
        n_init: int = 3,
        max_iou_distance: float = 0.7,
        max_cosine_distance: float = 0.2,
    ) -> None:
        self.fps = fps
        self.lost_seconds = lost_seconds
        self.backend = backend
        self.max_age = max_age
        self.n_init = n_init
        self.max_iou_distance = max_iou_distance
        self.max_cosine_distance = max_cosine_distance

    def create(self):
        if self.backend == "deepsort":
            from .deepsort_tracker import DeepSortTracker

            return DeepSortTracker(
                camera_id="cam",
                max_age=self.max_age,
                n_init=self.n_init,
                max_iou_distance=self.max_iou_distance,
                max_cosine_distance=self.max_cosine_distance,
            )
        from trackers import ByteTrackTracker

        return ByteTrackTracker(
            lost_track_buffer=int(self.lost_seconds * 30),  # expressed in 30-FPS frames
            frame_rate=float(max(self.fps, 1)),
            track_activation_threshold=0.3,
            minimum_consecutive_frames=1,
            high_conf_det_threshold=0.5,
        )


@timed("tracking", "update")
def update_tracker(tracker, detections: list[Detection], timestamp: float, embeddings=None):
    if getattr(tracker, "needs_embeddings", False):
        return tracker.update_detections(detections, timestamp, embeddings)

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
    last_shot_ms: dict[int, int] = field(default_factory=dict)
    last_used: float = field(default_factory=time.time)


class InferenceEngine:
    def __init__(
        self,
        detector: Detector,
        image_embedder: ImageEmbedder,
        text_embedder: TextEmbedder,
        tracker_factory: TrackerFactory,
        plate_reader: PlateReader | None = None,
        max_embeddings: int = 8,
        improvement: float = 1.15,
        min_quality_ratio: float = 0.85,
        min_shot_gap_ms: int = 500,
        idle_seconds: float = 900,
        color_embedder: ImageEmbedder | None = None,
        foreground_color: bool = True,
        color_min_conf: float = 0.4,
    ) -> None:
        self.detector = detector
        # Appearance space used for track vectors / Qdrant / cross-camera linking.
        self.image_embedder = image_embedder
        self._color_embedder = color_embedder
        self.text_embedder = text_embedder
        self.tracker_factory = tracker_factory
        self.plate_reader = plate_reader
        self.max_embeddings = max_embeddings
        self.improvement = improvement
        self.min_quality_ratio = min_quality_ratio
        self.min_shot_gap_ms = min_shot_gap_ms
        self.idle_seconds = idle_seconds
        self.foreground_color = foreground_color
        self.color_min_conf = color_min_conf
        self._frame_people: list[tuple] = []
        self._runs: dict[str, _RunState] = {}
        self._lock = threading.Lock()
        self._color_names = list(COLOR_PROMPTS)
        self._color_vectors = self.color_embedder.embed_prompts([COLOR_PROMPTS[c] for c in self._color_names])
        self._person_color_vectors = self.color_embedder.embed_prompts([PERSON_COLOR_PROMPTS[c] for c in self._color_names])
        self._image_type_vectors: np.ndarray | None = None  # lazy: overlays may replace the image embedder at startup

    @property
    def color_embedder(self) -> ImageEmbedder:
        """CLIP space of the zero-shot labels (colour, type of a query image). Without a separate one it is the current
        ``image_embedder``, also after an overlay has replaced that."""
        return self._color_embedder or self.image_embedder

    # ------------------------------------------------------------------ public API
    @timed("ai", "batch", count_arg=1, identify_arg=1)
    def detect(self, frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
        frames = sorted(frames, key=lambda f: (f["runId"], int(f["frameNo"])))
        out: list[dict[str, Any]] = []
        with self._lock:  # trackers are stateful and must see frames in order
            self._evict()
            pending: list[tuple[dict[str, Any], np.ndarray]] = []
            for frame in frames:
                image = decode(frame["jpegB64"])
                state = self._state(frame["runId"])
                timestamp = int(frame["offsetMs"]) / 1000.0
                with context(**identity(frame)):
                    with measure("detection", "detect", implementation=type(self.detector).__name__, input_count=1, unit="frames"):
                        self._frame_people = []
                        raw = self.detector.detect(image)
                        people = self._frame_people or [d[2] for d in raw if d[0] == "person"]
                        found = without_riders(raw)
                    if getattr(state.tracker, "needs_embeddings", False):
                        # DeepSORT's matching cascade needs one appearance vector per detection.
                        embeddings = None
                        crops = [crop_box(image, det[2], pad=0.0) for det in found]
                        if crops:
                            with measure("image_embedding", "embed", implementation=type(self.image_embedder).__name__,
                                         input_count=len(crops), unit="crops"):
                                embeddings = self.image_embedder.embed_images(crops)
                        tracked = update_tracker(state.tracker, found, timestamp, embeddings)
                    else:  # three arguments: overlays wrap this call
                        tracked = update_tracker(state.tracker, found, timestamp)
                h, w = image.shape[:2]
                detections = []
                for item in tracked:
                    track_no, cls, conf, box = item[:4]
                    vector = item[4] if len(item) > 4 else None
                    det: dict[str, Any] = {
                        "trackNo": track_no,
                        "cls": cls,
                        "conf": round(conf, 4),
                        "bbox": [round(v, 1) for v in box],
                        "quality": round(quality(image, box, conf), 5),
                    }
                    if self._should_embed(state, track_no, det["quality"], int(frame["offsetMs"])):
                        crop = crop_box(image, box)
                        if crop.size:
                            det["_colorPeople"] = self._crop_people(box, people) if cls in TWO_WHEELERS else []
                            if vector is not None:
                                det["_vector"] = vector  # read by _describe; ``pending`` stays (det, crop) for the overlays
                            pending.append((det, crop))
                    detections.append(det)
                out.append({"runId": frame["runId"], "frameNo": frame["frameNo"], "offsetMs": frame["offsetMs"],
                            "detections": detections, "width": w, "height": h})
            self._describe(pending)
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
    def describe_image(self, image_b64: str) -> dict[str, Any]:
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
            found = sorted(
                (det for det in found if det[1] >= 0.5),
                key=lambda det: max(0.0, det[2][2] - det[2][0]) * max(0.0, det[2][3] - det[2][1]),
                reverse=True,
            )
            if found:
                cls, confidence, box = found[0]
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
            return {
                "vector": info["embedding"],
                "vehicleType": cls,
                "vehicleConf": confidence,
                "color": info["color"] if info["colorConf"] >= self.color_min_conf else None,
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
            self._image_type_vectors = self.color_embedder.embed_prompts(list(IMAGE_TYPE_PROMPTS.values()))
        vector = self.color_embedder.embed_images([image])[0]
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

    def _should_embed(self, state: _RunState, track_no: int, q: float, offset_ms: int = 0) -> bool:
        best = state.best_quality.get(track_no)
        count = state.embeddings.get(track_no, 0)
        if best is None:
            accept = True
        else:
            if count >= self.max_embeddings:
                return False
            last = state.last_shot_ms.get(track_no)
            strongly_better = q >= best * self.improvement
            # Also collect good-quality, temporally spread views so multi-shot Re-ID has several
            # angles/poses instead of only the first few quality jumps.
            good_view = (
                q >= best * self.min_quality_ratio
                and (last is None or offset_ms - last >= self.min_shot_gap_ms)
            )
            accept = strongly_better or good_view
            if not accept:
                return False
        state.best_quality[track_no] = q if best is None else max(best, q)
        state.embeddings[track_no] = count + 1
        state.last_shot_ms[track_no] = offset_ms
        return True

    def _describe(self, pending: list[tuple[dict[str, Any], np.ndarray]]) -> None:
        if not pending:
            return
        # Reuse DeepSORT's per-frame appearance vectors where available; embed only the rest.
        given = [det.pop("_vector", None) for det, _ in pending]
        missing = [i for i, vector in enumerate(given) if vector is None]
        if missing:
            with measure("image_embedding", "embed", implementation=type(self.image_embedder).__name__, input_count=len(missing), unit="crops"):
                embedded = self.image_embedder.embed_images([pending[i][1] for i in missing])
            for i, vector in zip(missing, embedded, strict=True):
                given[i] = vector
        vectors = np.stack(given).astype(np.float32)
        if self.color_embedder is self.image_embedder:
            colour_vectors = vectors.copy()
        else:
            with measure("image_embedding", "embed", implementation=type(self.color_embedder).__name__, input_count=len(pending), unit="crops"):
                colour_vectors = self.color_embedder.embed_images([crop for _, crop in pending])
        views = []
        for det, crop in pending:
            people = det.pop("_colorPeople", [])
            views.append(foreground_colour(crop, people) if self.foreground_color and det["cls"] != "person" else None)
        isolated = [i for i, view in enumerate(views) if view is not None and view.region == "foreground"]
        if isolated:
            with measure("image_embedding", "colour_foreground", input_count=len(isolated), unit="crops"):
                colour_vectors[isolated] = self.color_embedder.embed_images([views[i].image for i in isolated])
        person = np.array([det["cls"] == "person" for det, _ in pending])[:, None]
        sims = np.where(person, colour_vectors @ self._person_color_vectors.T, colour_vectors @ self._color_vectors.T) * 100.0
        probs = np.exp(sims - sims.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        for (det, crop), vector, p, view in zip(pending, vectors, probs, views, strict=True):
            best = int(np.argmax(p))
            low_quality = view is not None and view.reason in ("too_small", "occluded")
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
                    "reason": view.reason if low_quality else (None if accepted else "low_confidence"),
                    "topColors": [{"color": self._color_names[int(i)], "score": round(float(p[i]), 4)} for i in top],
                },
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
