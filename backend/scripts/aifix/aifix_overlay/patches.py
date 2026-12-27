"""The patches of the AI-fix overlay. Each one rebinds or wraps an original object at start-up; the original
modules are imported, never edited."""

from __future__ import annotations

import copy
import functools
import logging
from collections import Counter
from typing import Any

import numpy as np

from trafficlens.ai.continuity import continuation_geometry, continuation_score, unambiguous_match
from trafficlens.core.performance import measure
from trafficlens.domain.vocabulary import COLORS, PERSON_COLOR_PROMPTS
from trafficlens.pipeline import aggregation, linking

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------- lỗi 1: colour
CLASS_NOUNS = {"car": "car", "truck": "truck", "bus": "bus", "motorcycle": "motorcycle", "bicycle": "bicycle"}


def class_prompts() -> dict[str, list[str]]:
    """Per object class, one prompt per colour of COLORS (same order as the engine's colour names)."""
    out = {cls: [f"a photo of a {c} {noun}" for c in COLORS] for cls, noun in CLASS_NOUNS.items()}
    out["person"] = [PERSON_COLOR_PROMPTS[c] for c in COLORS]
    return out


def centre(crop: np.ndarray, margin: float) -> np.ndarray:
    """Trim ``margin`` of the width and height on each side (road, neighbours and shadows at the box border)."""
    h, w = crop.shape[:2]
    dy, dx = int(h * margin), int(w * margin)
    if margin <= 0 or h - 2 * dy < 8 or w - 2 * dx < 8:
        return crop
    return crop[dy : h - dy, dx : w - dx]


def classify(vectors: np.ndarray, matrix: np.ndarray, min_conf: float) -> list[tuple[str | None, float]]:
    sims = vectors @ matrix.T * 100.0  # CLIP logit scale, as InferenceEngine._describe
    probs = np.exp(sims - sims.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    out: list[tuple[str | None, float]] = []
    for p in probs:
        best = int(np.argmax(p))
        out.append((COLORS[best] if p[best] >= min_conf else None, round(float(p[best]), 4)))
    return out


def install_colour_fix(engine: Any, margin: float, min_conf: float, class_prompts: bool = False) -> Any:
    """Wrap ``engine._describe`` (instance attribute). The original description runs first; then a crop whose colour
    confidence is under ``min_conf`` gets no colour ("không rõ màu"). With ``margin`` > 0 or ``class_prompts`` the
    colour is classified again (centre of the crop, prompts of its class) before the threshold; measured on 147
    hand-labelled crops (backend/data/eval/color_label) both made the colour worse, so they are off by default."""
    original = engine._describe
    if margin <= 0 and not class_prompts:
        def _describe(pending):
            original(pending)
            for det, _ in pending:
                crop = det.get("crop")
                if crop and crop.get("color") and float(crop.get("colorConf") or 0.0) < min_conf:
                    crop["color"] = None

        engine._describe = _describe
        return engine

    embedder = engine.image_embedder
    prompts = class_prompts_of() if class_prompts else generic_prompts_of()
    matrices = {cls: np.asarray(embedder.embed_prompts(p), dtype=np.float32) for cls, p in prompts.items()}

    def _describe(pending):
        original(pending)
        items = [(det, crop) for det, crop in pending if "crop" in det and det["cls"] in matrices]
        if not items:
            return
        dim = next(iter(matrices.values())).shape[1]
        reuse = margin <= 0 and all(len(det["crop"].get("embedding") or []) == dim for det, _ in items)
        if reuse:
            vectors = np.asarray([det["crop"]["embedding"] for det, _ in items], dtype=np.float32)
        else:
            with measure("image_embedding", "colour", implementation=type(embedder).__name__, input_count=len(items), unit="crops"):
                vectors = np.asarray(embedder.embed_images([centre(crop, margin) for _, crop in items]), dtype=np.float32)
        for (det, _), vector in zip(items, vectors, strict=True):
            color, conf = classify(vector[None, :], matrices[det["cls"]], min_conf)[0]
            det["crop"]["color"], det["crop"]["colorConf"] = color, conf

    engine._describe = _describe
    return engine


def generic_prompts_of() -> dict[str, list[str]]:
    """The engine's own prompts ("a photo of a red vehicle", person prompts for people), per class."""
    from trafficlens.domain.vocabulary import COLOR_PROMPTS

    out = {cls: [COLOR_PROMPTS[c] for c in COLORS] for cls in CLASS_NOUNS}
    out["person"] = [PERSON_COLOR_PROMPTS[c] for c in COLORS]
    return out


def class_prompts_of() -> dict[str, list[str]]:
    return class_prompts()


# --------------------------------------------------------------------- lỗi 2: label and thumbnail of one object
_OriginalAggregator = aggregation.TrackAggregator


class ClassConsistentAggregator(_OriginalAggregator):
    """Keeps the best-shot observation, the best embeddings and the colour votes per class; when the track ends, the
    thumbnail, the appearance vector and the colour come from the class that won the vote (fallback: the original
    choice)."""

    def observe(self, run_id, camera_id, source_id, track_no, obs) -> None:
        super().observe(run_id, camera_id, source_id, track_no, obs)
        state = self._tracks[run_id][track_no]
        best: dict = state.__dict__.setdefault("aifix_best", {})
        cls = obs.vehicle_type
        if obs.thumbnail_b64 and (cls not in best or obs.quality >= best[cls].quality):
            best[cls] = obs
        colours: dict = state.__dict__.setdefault("aifix_colours", {})
        votes = colours.setdefault(cls, [Counter(), 0.0])  # this class's frames, even those without a colour
        if obs.color:
            votes[0][obs.color] += obs.color_conf
            votes[1] += obs.color_conf
        if obs.embedding:
            per: dict = state.__dict__.setdefault("aifix_embeddings", {})
            items = per.setdefault(cls, [])
            items.append((obs.quality, obs.embedding))
            items.sort(key=lambda item: -item[0])
            del items[self.max_embeddings :]

    def _build(self, st):
        if st.type_votes:
            winner = st.type_votes.most_common(1)[0][0]
            best = st.__dict__.get("aifix_best", {}).get(winner)
            if best is not None:
                st.best = best
            embeddings = st.__dict__.get("aifix_embeddings", {}).get(winner)
            if embeddings:
                st.embeddings = list(embeddings)
            colours = st.__dict__.get("aifix_colours", {}).get(winner)
            if colours is not None:  # colour voted on the winning class's frames only (no colour if none had one)
                st.color_votes, st.color_weight = Counter(colours[0]), colours[1]
        return other_vehicle(super()._build(st))


class OtherVehicleAggregator(_OriginalAggregator):
    """Only lỗi 3 (TL_AIFIX_CLASS_CONSISTENT=false): the original track, then the "other vehicle" check."""

    def _build(self, st):
        return other_vehicle(super()._build(st))


def _use_aggregator(cls) -> None:
    from trafficlens.pipeline import processor

    aggregation.TrackAggregator = cls  # worker.py imports it from the module at run start
    processor.TrackAggregator = cls  # processor.py bound the name at import


def install_class_consistent_aggregator() -> None:
    _use_aggregator(ClassConsistentAggregator)


# ------------------------------------------------------------- lỗi 3: a vehicle YOLO does not know is not a truck
# YOLO (COCO) has no jeepney, van or three-wheeler: it calls them "truck". When a track that won the vote as truck
# ends, its appearance vector (the mean CLIP vector of its best crops) is compared with these prompts; unless
# "truck" is the closest, the track becomes OTHER_TYPE ("Phương tiện khác"). Other types are never touched.
OTHER_TYPE = "other"
OTHER_PROMPTS: dict[str, tuple[str, ...]] = {
    "truck": ("a photo of a truck", "a photo of a lorry", "a photo of a cargo truck", "a photo of a pickup truck"),
    "jeepney": ("a photo of a jeepney", "a photo of a jeepney with a long roof"),
    "van": ("a photo of a van", "a photo of a minivan"),
    "bus": ("a photo of a bus", "a photo of a city bus"),
    "car": ("a photo of a car", "a photo of a sedan", "a photo of an SUV"),
}
# filled by install_other_vehicle (AI worker start-up); None = check off. Module state, never pickled with the
# aggregator, so a checkpoint restored in another worker uses that worker's prompts.
OTHER_VEHICLE: dict[str, Any] = {"matrix": None, "names": (), "min_conf": 0.0}


def prompt_matrix(embed_texts, prompts: dict[str, tuple[str, ...]]) -> np.ndarray:
    """One unit row per class: the mean of the class's unit prompt vectors."""
    rows = []
    for texts in prompts.values():
        v = np.asarray(embed_texts(list(texts)), dtype=float)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        m = v.mean(axis=0)
        rows.append(m / np.linalg.norm(m))
    return np.stack(rows)


def install_other_vehicle(engine: Any, min_conf: float = 0.0) -> Any:
    """``min_conf`` > 0: a truck whose type confidence (vehicle_conf) is below it also becomes OTHER_TYPE."""
    matrix = prompt_matrix(engine.text_embedder.embed_texts, OTHER_PROMPTS)
    OTHER_VEHICLE.update(matrix=matrix, names=tuple(OTHER_PROMPTS), min_conf=min_conf)
    return engine


def closest_prompt(vector) -> str | None:
    matrix = OTHER_VEHICLE["matrix"]
    v = np.asarray(vector, dtype=float)
    n = float(np.linalg.norm(v)) if v.size else 0.0
    if matrix is None or not n or v.shape[0] != matrix.shape[1]:
        return None
    return OTHER_VEHICLE["names"][int(np.argmax(matrix @ (v / n)))]


def other_vehicle(final):
    if final is None or OTHER_VEHICLE["matrix"] is None or final.vehicle_type != "truck":
        return final
    closest = closest_prompt(final.embedding)
    if closest is None:
        return final
    if closest != "truck" or final.vehicle_conf < OTHER_VEHICLE["min_conf"]:
        logger.info("aifix lỗi 3: %s truck → %s (closest prompt %s, vehicle_conf %.3f)", final.track_id, OTHER_TYPE,
                    closest, final.vehicle_conf)
        final.vehicle_type = OTHER_TYPE
    return final


def install_other_vehicle_aggregator() -> None:
    """Without the class-consistent aggregator; with it, ClassConsistentAggregator already runs the check."""
    _use_aggregator(OtherVehicleAggregator)


# ------------------------------------------------------------------- lỗi 6: no link between different classes
_original_link_score = linking.link_score


def strict_link_score(appearance, dt, edge, a, b, w) -> float:
    if a.vehicle_type and b.vehicle_type and a.vehicle_type != b.vehicle_type:
        same_plate = (
            a.plate and b.plate and min(a.plate_conf, b.plate_conf) >= w.plate_confidence
            and linking.plate_distance(a.plate, b.plate) == 0
        )
        if not same_plate:
            return 0.0
    return _original_link_score(appearance, dt, edge, a, b, w)


def install_strict_class_link() -> None:
    linking.link_score = strict_link_score  # CrossCameraLinker._best looks the name up in the module


# ------------------------------------------------------------------------------- lỗi 5: semantic stopwords
def install_stopwords(words: str) -> list[str]:
    from trafficlens.nlq import parser

    added = [w.strip().lower() for w in words.split(",") if w.strip()]
    parser.STOPWORDS.update(added)  # normalised (no diacritics) tokens, like the original set
    return added


# ------------------------------------------------- semantic questions: CLIP receives the question, not its leftovers
class FullQuestion:
    """Stands in for ``understanding`` and ``ctx.ai`` of the SearchService during ONE search: the parser still decides
    the filters and whether there is a semantic part, but the text embedded is the whole question. The parser removes
    the words it knows, so "xe bốn chỗ nhỏ gọn" reached CLIP as "bốn nhỏ gọn"."""

    def __init__(self, understanding: Any, ai: Any, question: str = "") -> None:
        self._understanding, self._ai, self.question = understanding, ai, question

    def parse(self, text: str, now: Any, cameras: dict[str, str]) -> Any:
        self.question = text
        return self._understanding.parse(text, now, cameras)

    def embed_text(self, texts: list[str]) -> list[list[float]]:
        return self._ai.embed_text([self.question.strip()] if self.question.strip() else texts)

    def __getattr__(self, name: str) -> Any:  # embed_image, health ... of the AI client
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._ai, name)


def install_full_question() -> None:
    """``prepare`` runs outside the state lock, in several threads: each call gets its own shallow copy of the service."""
    from trafficlens.services.search_service import SearchService

    prepare, text_candidates = SearchService.prepare, SearchService._text_candidates

    def asking(service: Any, question: str = "") -> Any:
        clone, clone_ctx = copy.copy(service), copy.copy(service.ctx)
        clone.understanding = clone_ctx.ai = FullQuestion(service.understanding, service.ctx.ai, question)
        clone.ctx = clone_ctx
        return clone

    @functools.wraps(prepare)
    def _prepare(self, image_b64=None):
        return prepare(asking(self), image_b64)

    @functools.wraps(text_candidates)
    def _text_candidates(self, session, q, parsed, searchable, prepared=None):  # embeds only if prepare() did not
        return text_candidates(asking(self, q.query), session, q, parsed, searchable, prepared)

    SearchService.prepare, SearchService._text_candidates = _prepare, _text_candidates


# ------------------------------------------------------- xe máy / người bị bỏ sót: tracking at 1–2 frames per second
class LowFpsTrackerFactory:
    """Wraps the engine's TrackerFactory: create() builds the original ByteTrackTracker, then replaces the
    association metric and thresholds that ByteTrackTracker.__init__ stored (trackers 2.7.x attributes).

    At 2 frames/s a motorbike or a pedestrian moves more than its own size between two frames: plain IoU is 0, the
    detection starts a new track every frame and every 1-frame track is dropped (TL_TRACK_MIN_FRAMES=2). Buffered IoU
    (C-BIoU, arXiv 2211.14317) enlarges the boxes before matching; lower thresholds let the 0.3–0.5 confidence
    detections (most small objects) take part in the first association and start tracks. ``split`` > 0 adds SplittingTracker."""

    def __init__(self, original, iou_buffer: float, high_conf: float, activation: float, split: float = 0.0) -> None:
        self.original = original
        self.iou_buffer, self.high_conf, self.activation = iou_buffer, high_conf, activation
        self.split = split
        self.fps = getattr(original, "fps", None)
        self.lost_seconds = getattr(original, "lost_seconds", None)

    def create(self):
        from trackers.utils.iou import BIoU

        tracker = self.original.create()
        for name in ("iou", "high_conf_det_threshold", "track_activation_threshold"):
            if not hasattr(tracker, name):
                raise RuntimeError(f"{type(tracker).__name__} has no {name}: trackers version changed")
        tracker.iou = BIoU(self.iou_buffer)
        tracker.high_conf_det_threshold = self.high_conf
        tracker.track_activation_threshold = self.activation
        return SplittingTracker(tracker, self.split, self.lost_seconds or 3.0) if self.split > 0 else tracker


def colour_histogram(image: np.ndarray, box) -> np.ndarray | None:
    """HSV histogram (8 x 4 x 4 bins, sums to 1) of the box without its 10 % border."""
    import cv2

    x1, y1, x2, y2 = (float(v) for v in box)
    dx, dy = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
    crop = image[max(0, int(y1 + dy)) : int(y2 - dy) + 1, max(0, int(x1 + dx)) : int(x2 - dx) + 1]
    if crop.size == 0:
        return None
    hist = cv2.calcHist([cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    return hist / max(1.0, float(hist.sum()))


def box_iou(a, b) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = float(w * h)
    return inter / float((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


CURRENT_FRAME: dict[str, np.ndarray | None] = {"image": None}  # the frame being detected and tracked (one engine per process, under its lock)


class SplittingTracker:
    """Ends a track when another object takes it over: at 2 frames/s the buffered IoU also matches the next vehicle that
    enters where the previous one left. A new observation gets a new track number when its box barely overlaps the last
    box of the track (IoU < 0.3) AND their colour histograms differ (Bhattacharyya coefficient < ``similarity``).

    The pixels come from CURRENT_FRAME; without a frame nothing is split. It is a module variable and not an attribute,
    because the worker pickles the tracker into PostgreSQL after every chunk and restores it before the next one
    (pipeline/worker.py). Public numbers are allocated here (0, 1, 2 …): the inner tracker keeps one for both objects."""

    SAME_PLACE_IOU = 0.3

    def __init__(self, tracker: Any, similarity: float, lost_seconds: float = 3.0) -> None:
        self.tracker, self.similarity = tracker, similarity
        self.lost_seconds = lost_seconds
        self._public: dict[int, int] = {}
        self._last: dict[int, tuple[Any, np.ndarray | None]] = {}
        self._seen: dict[int, tuple[float, int | None]] = {}
        self._next = 0

    def __getattr__(self, name: str) -> Any:  # iou, tracks, thresholds of the wrapped tracker
        if name.startswith("__") or "tracker" not in self.__dict__:  # pickle asks before the attributes are restored
            raise AttributeError(name)
        return getattr(self.tracker, name)

    def update(self, detections: Any, **kwargs: Any) -> Any:
        result = self.tracker.update(detections, **kwargs)
        if result.tracker_id is None or not len(result):
            return result
        # Older worker checkpoints have no timestamps yet; populate them as observations arrive.
        seen = self.__dict__.setdefault("_seen", {})
        timestamp = kwargs.get("timestamp")
        if timestamp is not None:
            timeout = self.__dict__.get("lost_seconds", 3.0)
            for previous, (last_time, _) in list(seen.items()):
                if timestamp - last_time > timeout:
                    seen.pop(previous)
        present = {int(inner) for inner in result.tracker_id if inner >= 0}
        image, ids = CURRENT_FRAME["image"], []
        for index, (box, inner) in enumerate(zip(result.xyxy, result.tracker_id, strict=True)):
            inner = int(inner)
            if inner < 0:
                ids.append(inner)
                continue
            hist = colour_histogram(image, box) if image is not None else None
            cls = int(result.class_id[index]) if result.class_id is not None else None
            last_box, last_hist = self._last.get(inner, (None, None))
            changed = (hist is not None and last_hist is not None and box_iou(last_box, box) < self.SAME_PLACE_IOU
                       and float(np.sqrt(hist * last_hist).sum()) < self.similarity)
            if inner not in self._public:
                candidates = []
                if timestamp is not None and cls is not None:
                    for previous, (last_time, last_cls) in seen.items():
                        if previous in present or last_cls != cls or previous not in self._last:
                            continue
                        previous_box, previous_hist = self._last[previous]
                        proximity = continuation_geometry(previous_box, box, timestamp - last_time,
                                                          self.__dict__.get("lost_seconds", 3.0))
                        score = continuation_score(previous_hist, hist, proximity)
                        if score is not None:
                            candidates.append((score, previous))
                previous = unambiguous_match(candidates)
                if previous is not None:
                    self._public[inner] = self._public.pop(previous)
                    self._last.pop(previous)
                    seen.pop(previous)
                else:
                    self._public[inner], self._next = self._next, self._next + 1
            elif changed:
                self._public[inner], self._next = self._next, self._next + 1
            self._last[inner] = (np.array(box, dtype=float), hist if hist is not None else last_hist)
            if timestamp is not None:
                seen[inner] = (float(timestamp), cls)
            ids.append(self._public[inner])
        result.tracker_id = np.array(ids, dtype=int)
        return result


def install_tracker_fix(engine: Any, iou_buffer: float, high_conf: float, activation: float, split: float = 0.0) -> Any:
    if split > 0:  # detect() and the tracker run one frame at a time under the engine's lock
        detect = engine.detector.detect

        @functools.wraps(detect)
        def detect_and_keep(image):
            CURRENT_FRAME["image"] = image
            return detect(image)

        engine.detector.detect = detect_and_keep  # instance attribute, shadows the method
    engine.tracker_factory = LowFpsTrackerFactory(engine.tracker_factory, iou_buffer, high_conf, activation, split)
    return engine


# ------------------------------------------- riders detected only as "person": "xe máy" / "xe đạp" find nothing
RIDER_PROMPTS = {
    "person": ("a photo of a pedestrian walking", "a photo of a person standing", "a photo of a person on foot"),
    "motorcycle": ("a photo of a person riding a motorcycle", "a photo of a motorcyclist with a helmet"),
    "bicycle": ("a photo of a person riding a bicycle", "a photo of a cyclist"),
}
RIDER_CONTEXT = 0.4  # share of the box added left, right and below: the person box often ends above the wheels


def rider_crop(image: np.ndarray, box) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    dx, dy = RIDER_CONTEXT * (x2 - x1), RIDER_CONTEXT * (y2 - y1)
    return image[max(0, int(y1 - dy / 4)) : min(h, int(y2 + dy) + 1), max(0, int(x1 - dx)) : min(w, int(x2 + dx) + 1)]


def install_rider_fix(engine: Any) -> Any:
    """YOLO often sees the rider and not the motorbike / bicycle, and the original keeps that box as a pedestrian. Each
    remaining "person" (after without_riders) is compared with RIDER_PROMPTS on a wider crop; a rider takes the class of
    the vehicle before tracking, so the votes, the thumbnail and the search see a motorbike / bicycle."""
    from trafficlens.ai.engine import without_riders

    classes = [c for c, prompts in RIDER_PROMPTS.items() for _ in prompts]
    matrix = engine.image_embedder.embed_prompts([p for prompts in RIDER_PROMPTS.values() for p in prompts])
    detect = engine.detector.detect

    @functools.wraps(detect)
    def detect_and_relabel(image):
        raw = detect(image)
        engine._frame_people = [d[2] for d in raw if d[0] == "person"]
        found = without_riders(raw)
        crops = {i: rider_crop(image, det[2]) for i, det in enumerate(found) if det[0] == "person"}
        crops = {i: crop for i, crop in crops.items() if crop.size}
        if not crops:
            return found
        with measure("image_embedding", "rider", implementation=type(engine.image_embedder).__name__, input_count=len(crops), unit="crops"):
            vectors = engine.image_embedder.embed_images(list(crops.values()))
        for i, best in zip(crops, np.argmax(vectors @ matrix.T, axis=1), strict=True):
            found[i] = (classes[int(best)], *found[i][1:])
        return found

    engine.detector.detect = detect_and_relabel  # instance attribute, shadows the method
    return engine


def install_detector_imgsz(engine: Any, imgsz: int) -> Any:
    """YOLO input size (ultralytics default 640): small objects of a portrait or 4K frame need 960–1280."""
    if imgsz:
        if imgsz < 32 or imgsz % 32:
            raise ValueError(f"TL_AIFIX_DETECTOR_IMGSZ must be a positive multiple of 32, got {imgsz}")
        model = engine.detector.model
        model.predict = functools.partial(model.predict, imgsz=imgsz)  # instance attribute, shadows the method
    return engine


# ------------------------------------------------------------- lỗi 13: "Tìm cảnh tương tự" returns other objects
def similar_filter(tracks: list, scores: dict[str, float], reference: Any, same_class: bool, min_score: float,
                   scene_seconds: float, scene_penalty: float) -> tuple[list, dict[str, float]]:
    """Same class as the reference frame; drop scores under ``min_score``; results of the reference's own run less
    than ``scene_seconds`` away are the same street scene: their score is multiplied by ``scene_penalty``."""
    out, kept = [], {}
    for t in tracks:
        score = scores.get(t.id, 0.0)
        if score < min_score:
            continue
        if reference is not None and same_class and t.vehicle_type != reference.vehicle_type:
            continue
        if (reference is not None and scene_seconds > 0 and t.run_id == reference.run_id
                and abs(t.best_offset_ms - reference.best_offset_ms) <= scene_seconds * 1000):
            score *= scene_penalty
        out.append(t)
        kept[t.id] = score
    return out, kept


def install_similar_search_fix(same_class: bool, min_score: float, scene_seconds: float, scene_penalty: float) -> None:
    from trafficlens.repositories.tracks import TrackRepository
    from trafficlens.services import search_service

    original = search_service.SearchService._similar_candidates

    @functools.wraps(original)
    def _similar_candidates(self, session, q, searchable, prepared=None):
        tracks, scores = original(self, session, q, searchable, prepared)
        reference = TrackRepository(session).get(q.reference_id) if q.reference_id else None  # uploaded image: none
        return similar_filter(tracks, scores, reference, same_class, min_score, scene_seconds, scene_penalty)

    search_service.SearchService._similar_candidates = _similar_candidates


# -------------------------------------------------- lỗi 6 (còn hở): ambiguous same-class links (trace and online)
def install_link_margin(margin: float) -> None:
    """CrossCameraLinker._best, same search as the original, plus a ratio-style test: the best candidate is kept only
    if no other admissible candidate (link score > 0: right class, inside the travel-time window) has an appearance
    score within ``margin`` of it. A confident plate match is exempt. link_score is looked up in the module, so the
    strict class rule stays in force."""
    if margin <= 0:
        return

    def _best(self, track, vector, cameras, threshold, backward, exclude):
        edges = (self.topology.predecessors(track.camera_id, cameras) if backward
                 else self.topology.successors(track.camera_id, cameras))
        admissible = []  # (signature, link score, appearance)
        for edge in edges:
            if backward:
                flt = linking.VectorFilter(camera_ids=[edge.source], last_ts_min=track.first_ts - edge.max_seconds,
                                           last_ts_max=track.first_ts - edge.min_seconds, exclude_track_ids=exclude)
            else:
                flt = linking.VectorFilter(camera_ids=[edge.target], first_ts_min=track.last_ts + edge.min_seconds,
                                           first_ts_max=track.last_ts + edge.max_seconds, exclude_track_ids=exclude)
            for hit in self.vectors.search(vector, flt, limit=8):
                cand = linking.TrackSignature.from_payload(hit.payload)
                dt = track.first_ts - cand.last_ts if backward else cand.first_ts - track.last_ts
                score = linking.link_score(hit.score, dt, edge, track, cand, self.weights)
                if score > 0:
                    admissible.append((cand, score, hit.score))
        passing = [a for a in admissible if a[1] >= threshold]
        if not passing:
            return None
        best = max(passing, key=lambda a: a[1])
        plate = (track.plate and best[0].plate and track.plate == best[0].plate
                 and min(track.plate_conf, best[0].plate_conf) >= self.weights.plate_confidence)
        rivals = [a for a in admissible if a[0].track_id != best[0].track_id and a[2] >= best[2] - margin]
        if rivals and not plate:
            logger.info("aifix: link %s → %s rejected, %d rival(s) within %.3f", track.track_id, best[0].track_id,
                        len(rivals), margin)
            return None
        return best[0], best[1]

    linking.CrossCameraLinker._best = _best
