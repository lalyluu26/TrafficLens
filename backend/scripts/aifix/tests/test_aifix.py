"""AI-fix overlay: every patch on the original objects, with the deterministic fakes of backend/tests."""

from __future__ import annotations

import base64
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest

BACKEND = Path(__file__).resolve().parents[3]
for _path in (BACKEND / "scripts" / "aifix", BACKEND / "tests", BACKEND):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from aifix_overlay import patches  # noqa: E402
from fakes import make_engine  # noqa: E402
from helpers import cmd  # noqa: E402

from trafficlens.domain.topology import Edge  # noqa: E402
from trafficlens.nlq import parser as parser_module  # noqa: E402
from trafficlens.pipeline import aggregation, linking, processor  # noqa: E402
from trafficlens.pipeline.aggregation import Observation  # noqa: E402
from trafficlens.pipeline.linking import LinkWeights, TrackSignature  # noqa: E402


def frame(no: int, rgb) -> dict:
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    x = 40 + 10 * no
    image[80:140, x : x + 70] = rgb[::-1]
    image[80:90, x : x + 70] = (255, 255, 255)  # a white roof strip at the border of the box
    ok, buf = cv2.imencode(".jpg", image)
    return {"runId": "r", "frameNo": no, "offsetMs": no * 500, "jpegB64": base64.b64encode(buf.tobytes()).decode()}


def colours(engine, rgb) -> list:
    out = engine.detect([frame(i, rgb) for i in range(3)])
    return [d["crop"]["color"] for f in out for d in f["detections"] if "crop" in d]


def test_centre_trims_each_side_and_keeps_small_crops():
    crop = np.zeros((100, 200, 3), dtype=np.uint8)
    assert patches.centre(crop, 0.15).shape == (70, 140, 3)
    assert patches.centre(crop[:9, :9], 0.15).shape == (9, 9, 3)  # < 8 px after trimming: kept whole


def test_class_prompts_name_the_class():
    p = patches.class_prompts()
    assert p["bus"][0] == "a photo of a white bus" and len(p["car"]) == 10 and "person" in p


def test_colour_fix_classifies_the_centre_and_drops_unsure_colours():
    engine = patches.install_colour_fix(make_engine(), margin=0.2, min_conf=0.0, class_prompts=True)
    assert set(colours(engine, (220, 20, 20))) == {"red"}
    unsure = patches.install_colour_fix(make_engine(), margin=0.2, min_conf=1.01, class_prompts=True)
    assert set(colours(unsure, (220, 20, 20))) == {None}


def test_default_colour_fix_only_drops_unsure_colours_of_the_original_engine():
    plain = colours(make_engine(), (220, 20, 20))
    assert patches.install_colour_fix(make_engine(), margin=0.0, min_conf=0.0) is not None
    assert colours(patches.install_colour_fix(make_engine(), margin=0.0, min_conf=0.0), (220, 20, 20)) == plain
    assert set(colours(patches.install_colour_fix(make_engine(), margin=0.0, min_conf=1.01), (220, 20, 20))) == {None}


def test_classify_returns_none_below_threshold():
    matrix = np.eye(10, 4, dtype=np.float32)
    v = np.array([[0.01, 0.0, 0.0, 0.0]], dtype=np.float32)  # almost uniform
    assert patches.classify(v, matrix, 0.5)[0][0] is None
    assert patches.classify(np.array([[1.0, 0, 0, 0]], dtype=np.float32), matrix, 0.5)[0][0] == "white"


def obs(t: int, cls: str, quality: float, emb) -> Observation:
    return Observation(offset_ms=t, event_time=datetime(2026, 12, 18, tzinfo=timezone.utc), vehicle_type=cls, conf=0.9,
                       bbox=(0, 0, 10, 10), frame_w=100, frame_h=100, quality=quality, embedding=emb,
                       color="white", color_conf=0.9, thumbnail_b64=f"{cls}-{t}")


def test_thumbnail_and_embedding_come_from_the_winning_class():
    agg = patches.ClassConsistentAggregator(timeout_seconds=3, min_frames=1)
    agg.observe("r", "CAM", "s", 1, obs(0, "car", 0.2, [1.0, 0.0]))
    agg.observe("r", "CAM", "s", 1, obs(500, "car", 0.3, [1.0, 0.0]))
    agg.observe("r", "CAM", "s", 1, obs(1000, "person", 0.9, [0.0, 1.0]))  # sharper, but a different object
    final = agg.flush("r")[0]
    assert final.vehicle_type == "car"
    assert final.thumbnail_b64 == "car-500" and final.best_offset_ms == 500
    assert final.embedding[1] == pytest.approx(0.0)
    original = aggregation.TrackAggregator(timeout_seconds=3, min_frames=1)
    for o in (obs(0, "car", 0.2, [1.0, 0.0]), obs(500, "car", 0.3, [1.0, 0.0]), obs(1000, "person", 0.9, [0.0, 1.0])):
        original.observe("r", "CAM", "s", 1, o)
    assert original.flush("r")[0].thumbnail_b64 == "person-1000"  # the bug of the report, without the overlay


def test_install_aggregator_rebinds_both_names(monkeypatch):
    monkeypatch.setattr(aggregation, "TrackAggregator", aggregation.TrackAggregator)
    monkeypatch.setattr(processor, "TrackAggregator", processor.TrackAggregator)
    patches.install_class_consistent_aggregator()
    assert aggregation.TrackAggregator is patches.ClassConsistentAggregator
    assert processor.TrackAggregator is patches.ClassConsistentAggregator


def sig(cls: str, plate=None, conf=0.0) -> TrackSignature:
    return TrackSignature("t" + cls, "CAM", cls, plate, conf, 0.0, 10.0)


def test_strict_link_rejects_other_classes_unless_the_plate_matches(monkeypatch):
    w = LinkWeights(0.6, 0.2, 0.2, 0.8)
    edge = Edge("A", "B", 5, 60)
    assert linking.link_score(0.95, 30, edge, sig("bus"), sig("car"), w) > 0.72  # bug: ×0.85 only
    assert patches.strict_link_score(0.95, 30, edge, sig("bus"), sig("car"), w) == 0.0
    same = patches.strict_link_score(0.5, 30, edge, sig("bus", "51A12345", 0.9), sig("car", "51A12345", 0.9), w)
    assert same >= 0.95
    assert patches.strict_link_score(0.95, 30, edge, sig("car"), sig("car"), w) == linking.link_score(0.95, 30, edge, sig("car"), sig("car"), w)
    monkeypatch.setattr(linking, "link_score", linking.link_score)
    patches.install_strict_class_link()
    assert linking.link_score is patches.strict_link_score


def test_stopword_con_is_dropped_from_the_semantic_text(monkeypatch):
    monkeypatch.setattr(parser_module, "STOPWORDS", set(parser_module.STOPWORDS))
    p = parser_module.RuleBasedParser({}, ["CAM-01"])
    now = datetime(2026, 12, 18)
    assert p.parse("con người", now).semantic_text == "con"  # the bug of the report
    assert patches.install_stopwords("con") == ["con"]
    parsed = p.parse("con người", now)
    assert parsed.semantic_text is None and parsed.filters.vehicle_type == ["person"]


# ------------------------------------------------------------------- lỗi 2 (còn hở): colour of the winning class
def coloured(t: int, cls: str, color: str, conf: float) -> Observation:
    o = obs(t, cls, 0.5, [1.0, 0.0])
    o.color, o.color_conf = color, conf
    return o


@pytest.fixture
def full_question(monkeypatch):
    from trafficlens.services.search_service import SearchService

    for name in ("prepare", "_text_candidates"):  # restored after the test
        monkeypatch.setattr(SearchService, name, getattr(SearchService, name))
    patches.install_full_question()


def test_clip_receives_the_whole_question_and_the_filters_stay(full_question, container, monkeypatch):
    sent = []
    original = container.ctx.ai.embed_text
    monkeypatch.setattr(container.ctx.ai, "embed_text", lambda texts: sent.append(texts) or original(texts))

    def ask(text):
        cmd(container, {"type": "search.update", "patch": {"query": text, "mode": "text"}})
        return container.search.prepare()

    ai, understanding = container.search.ctx.ai, container.search.understanding
    prepared = ask("xe bốn chỗ nhỏ gọn")
    assert sent == [["xe bốn chỗ nhỏ gọn"]] and prepared.parsed.semantic_text == "bốn nhỏ gọn" and prepared.vector
    prepared = ask("xe buýt có quảng cáo ở Giao lộ A")
    assert sent[1:] == [["xe buýt có quảng cáo ở Giao lộ A"]]
    assert prepared.parsed.filters.vehicle_type == ["bus"] and prepared.parsed.filters.cameras == ["CAM-01"]
    assert ask("xe buýt màu vàng").vector is None and len(sent) == 2  # attributes only: nothing to embed
    assert container.search.ctx.ai is ai and container.search.understanding is understanding  # the service is untouched


def test_whole_question_also_when_the_vector_was_not_prepared(full_question, container, monkeypatch):
    from trafficlens.services import search_service

    sent = []
    monkeypatch.setattr(container.ctx.ai, "embed_text", lambda texts: sent.append(texts) or [[0.0] * 511 + [1.0]])
    monkeypatch.setattr(search_service.TrackRepository, "query", lambda self, query: [Row("a", "car")])
    monkeypatch.setattr(search_service, "default_score", lambda track: 0.5)
    q = type("Q", (), {"query": "xe bốn chỗ nhỏ gọn", "camera": "all"})()
    parsed = container.search.understanding.parse(q.query, datetime.now(timezone.utc), {})
    container.search._text_candidates(None, q, parsed, ["r1"])
    assert sent == [["xe bốn chỗ nhỏ gọn"]]


def test_colour_is_voted_on_the_winning_class_only():
    frames = [coloured(0, "person", "white", 0.6), coloured(500, "person", "white", 0.6),
              coloured(1000, "car", "blue", 0.95)]  # the car's frame is the most confident colour
    original = aggregation.TrackAggregator(timeout_seconds=3, min_frames=1)
    fixed = patches.ClassConsistentAggregator(timeout_seconds=3, min_frames=1)
    for o in frames:
        original.observe("r", "CAM", "s", 1, o)
        fixed.observe("r", "CAM", "s", 1, o)
    assert original.flush("r")[0].color == "white"  # same winner here; now make the car's colour heavier
    a = aggregation.TrackAggregator(timeout_seconds=3, min_frames=1)
    b = patches.ClassConsistentAggregator(timeout_seconds=3, min_frames=1)
    for o in (coloured(0, "person", "white", 0.3), coloured(500, "person", "white", 0.3), coloured(1000, "car", "blue", 0.99)):
        o.conf = 0.9 if o.vehicle_type == "person" else 0.5  # person wins the class vote
        a.observe("r", "CAM", "s", 1, o)
        b.observe("r", "CAM", "s", 1, o)
    bug, fix = a.flush("r")[0], b.flush("r")[0]
    assert bug.vehicle_type == fix.vehicle_type == "person"
    assert bug.color == "white"  # core voting now also restricts samples to the winning class
    assert fix.color == "white" and fix.color_conf == pytest.approx(0.3)  # agreement retains model uncertainty


def test_winning_class_without_any_colour_gets_none():
    b = patches.ClassConsistentAggregator(timeout_seconds=3, min_frames=1)
    for o in (coloured(0, "person", None, 0.0), coloured(500, "person", None, 0.0), coloured(1000, "car", "blue", 0.99)):
        o.conf = 0.9 if o.vehicle_type == "person" else 0.5
        b.observe("r", "CAM", "s", 1, o)
    assert b.flush("r")[0].color is None


# --------------------------------------------------------- xe máy / người: tracking at a low sampling rate
def test_low_fps_tracker_keeps_a_fast_small_object_on_one_track():
    from trafficlens.ai.engine import TrackerFactory, update_tracker

    # a motorbike, 20 px wide, moving 30 px between two frames at 2 frames/s: IoU 0, confidence 0.4
    dets = [[("motorcycle", 0.4, (100.0 + 30 * k, 200.0, 120.0 + 30 * k, 240.0))] for k in range(4)]

    def ids(factory) -> list[int]:
        tracker = factory.create()
        return [tid for k, d in enumerate(dets) for tid, *_ in update_tracker(tracker, d, k * 0.5)]

    original = TrackerFactory(2, 3.0)
    assert ids(original) == []  # the bug: a 0.4-confidence detection never starts a track (high_conf 0.5)
    fixed = patches.LowFpsTrackerFactory(original, iou_buffer=0.5, high_conf=0.3, activation=0.25)
    got = ids(fixed)
    assert len(got) == 3 and len(set(got)) == 1  # confirmed on the 2nd frame, then the same ID: ≥ TL_TRACK_MIN_FRAMES
    engine = patches.install_tracker_fix(make_engine(), 0.5, 0.3, 0.25)
    assert isinstance(engine.tracker_factory, patches.LowFpsTrackerFactory)


class _Tracks:
    """Inner tracker that keeps one number (7) whatever it sees, like ByteTrack when a vehicle takes over a track."""

    iou = "metric"

    def update(self, detections, **kw):
        detections.tracker_id = np.full(len(detections), 7)
        return detections


def _split_ids(steps, similarity=0.8) -> list[int]:
    """The tracker is pickled and restored between two frames, as pipeline/worker.py does between two chunks."""
    import supervision as sv

    ids, tracker = [], patches.SplittingTracker(_Tracks(), similarity)
    for x, colour in steps:
        image = np.full((100, 400, 3), 90, np.uint8)
        image[20:80, x : x + 60] = colour or 0
        patches.CURRENT_FRAME["image"] = image if colour else None
        tracker = pickle.loads(pickle.dumps(tracker))
        out = tracker.update(sv.Detections(xyxy=np.array([[x, 20, x + 60, 80]], dtype=np.float32)), timestamp=0.0)
        ids += out.tracker_id.tolist()
    return ids


def test_split_gives_another_object_a_new_track_number():
    red, yellow = (0, 0, 220), (0, 220, 220)
    assert _split_ids([(10, red), (90, red), (180, red)]) == [0, 0, 0]  # same colour, moves by more than its size
    assert _split_ids([(10, red), (90, red), (180, yellow), (260, yellow)]) == [0, 0, 1, 1]  # taken over
    assert _split_ids([(10, red), (15, yellow)]) == [0, 0]  # same place: light or exposure changed, not the object
    assert _split_ids([(10, None), (180, None)]) == [0, 0]  # no frame available: never split


def test_split_tracker_is_transparent_and_reached_by_the_engine():
    from trafficlens.ai.engine import TrackerFactory

    assert patches.SplittingTracker(_Tracks(), 0.8).iou == "metric"
    assert not isinstance(patches.LowFpsTrackerFactory(TrackerFactory(2, 3.0), 0.5, 0.3, 0.25).create(), patches.SplittingTracker)
    engine = patches.install_tracker_fix(make_engine(), 0.5, 0.3, 0.25, 0.8)
    tracks = {d["trackNo"] for f in engine.detect([frame(i, (220, 0, 0)) for i in range(4)]) for d in f["detections"]}
    assert tracks == {0}  # the fake detector's single moving object
    assert patches.CURRENT_FRAME["image"].shape == (240, 320, 3)
    state = pickle.dumps(engine._runs["r"])  # checkpoint of the worker: no frame inside, and it continues the same track
    assert len(state) < 100_000
    engine._runs = {"r": pickle.loads(state)}
    assert {d["trackNo"] for f in engine.detect([frame(i, (220, 0, 0)) for i in range(4, 7)]) for d in f["detections"]} == {0}


def test_rider_fix_relabels_people_on_two_wheelers_before_tracking():
    order = [c for c, prompts in patches.RIDER_PROMPTS.items() for _ in prompts]
    asked = []

    class Embedder:
        def embed_prompts(self, prompts):
            return np.eye(len(prompts))

        def embed_images(self, crops):  # the marker colour painted below the box tells what the person rides
            asked.extend(crop.shape[:2] for crop in crops)
            picks = {0: "person", 100: "motorcycle", 200: "bicycle"}
            return np.stack([np.eye(len(order))[order.index(picks[int(crop[-1, crop.shape[1] // 2, 0])])] for crop in crops])

    image = np.zeros((200, 400, 3), np.uint8)
    image[:, 100:200], image[:, 200:300] = 100, 200
    boxes = {"walker": (20.0, 50.0, 50.0, 110.0), "rider": (130.0, 50.0, 160.0, 110.0), "cyclist": (230.0, 50.0, 260.0, 110.0)}
    dets = [("person", 0.5, b) for b in boxes.values()] + [("car", 0.9, (330.0, 50.0, 390.0, 110.0)), ("person", 0.6, (340.0, 55.0, 360.0, 90.0))]
    engine = type("E", (), {})()
    engine.detector = type("D", (), {"detect": lambda self, im: list(dets)})()
    engine.image_embedder = Embedder()
    found = patches.install_rider_fix(engine).detector.detect(image)
    assert [d[0] for d in found] == ["person", "motorcycle", "bicycle", "car"]  # the passenger of the car is dropped as before
    assert [d[2] for d in found[:3]] == list(boxes.values()) and len(asked) == 3
    assert asked[0] == (91, 55)  # 60 + 6 above + 24 below, 30 + 12 on each side

    dets[:] = [("car", 0.9, (330.0, 50.0, 390.0, 110.0))]
    asked.clear()
    assert engine.detector.detect(image) == dets and not asked  # no person: no CLIP pass


def test_detector_imgsz_is_bound_on_predict():
    calls = []

    class Model:
        def predict(self, image, **kw):
            calls.append(kw)

    class Engine:
        def __init__(self):
            self.detector = type("D", (), {})()
            self.detector.model = Model()

    engine = patches.install_detector_imgsz(Engine(), 960)
    engine.detector.model.predict("img", conf=0.3)
    assert calls == [{"imgsz": 960, "conf": 0.3}]
    with pytest.raises(ValueError):
        patches.install_detector_imgsz(Engine(), 1000)
    assert "predict" not in vars(patches.install_detector_imgsz(Engine(), 0).detector.model)  # 0: unchanged


# ----------------------------------------------------------------- lỗi 13: "Tìm cảnh tương tự"
class Row:
    def __init__(self, id, cls, run="r1", offset=0):
        self.id, self.vehicle_type, self.run_id, self.best_offset_ms = id, cls, run, offset


def test_similar_filter_keeps_the_class_and_demotes_the_same_scene():
    ref = Row("ref", "bus", "r1", 13_000)
    tracks = [Row("near_car", "car", "r1", 7_000), Row("near_bus", "bus", "r1", 8_000), Row("far_bus", "bus", "r2", 5_000),
              Row("weak_bus", "bus", "r2", 9_000)]
    scores = {"near_car": 0.91, "near_bus": 0.91, "far_bus": 0.86, "weak_bus": 0.5}
    out, kept = patches.similar_filter(tracks, scores, ref, True, 0.6, 10, 0.5)
    assert [t.id for t in out] == ["near_bus", "far_bus"]
    assert kept == {"near_bus": pytest.approx(0.455), "far_bus": 0.86}
    out, _ = patches.similar_filter(tracks, scores, None, True, 0.0, 10, 0.5)  # uploaded image: no reference
    assert len(out) == 4


def test_install_similar_search_fix_wraps_the_service(monkeypatch):
    from trafficlens.services import search_service

    monkeypatch.setattr(search_service.SearchService, "_similar_candidates",
                        lambda self, session, q, searchable, prepared=None: ([Row("a", "car"), Row("b", "bus")], {"a": 0.9, "b": 0.8}))

    class Repo:
        def __init__(self, session):
            pass

        def get(self, track_id):
            return Row("ref", "bus", "r9", 0)

    monkeypatch.setattr("trafficlens.repositories.tracks.TrackRepository", Repo)
    patches.install_similar_search_fix(True, 0.0, 10, 0.5)
    q = type("Q", (), {"reference_id": "ref"})()
    tracks, scores = search_service.SearchService._similar_candidates(object(), None, q, ["r9"])
    assert [t.id for t in tracks] == ["b"] and scores == {"b": 0.8}


# ------------------------------------------------------ lỗi 6 (còn hở): ambiguous same-class links
class Vectors:
    def __init__(self, hits):
        self.hits = hits

    def search(self, vector, flt, limit=8):
        return self.hits


def hit(track_id, score, cls="car", plate=None, plate_conf=0.0):
    from trafficlens.infra.vectors import VectorHit

    return VectorHit(track_id, score, {"track_id": track_id, "camera_id": "B", "vehicle_type": cls, "plate": plate,
                                       "plate_conf": plate_conf, "first_ts": 40.0, "last_ts": 50.0})


def linker(hits):
    from trafficlens.domain.topology import Topology

    topo = Topology.__new__(Topology)
    topo.successors = lambda cam, cams: [Edge("A", "B", 5, 60)]
    topo.predecessors = lambda cam, cams: []
    return linking.CrossCameraLinker(Vectors(hits), topo, LinkWeights(0.6, 0.2, 0.2, 0.8))


def test_link_margin_rejects_an_ambiguous_best_candidate(monkeypatch):
    monkeypatch.setattr(linking.CrossCameraLinker, "_best", linking.CrossCameraLinker._best)
    seed = TrackSignature("seed", "A", "car", None, 0.0, 0.0, 10.0)
    ambiguous = [hit("c1", 0.90), hit("c2", 0.89)]
    assert linker(ambiguous).best_successor(seed, [1.0], ["A", "B"], 0.72, [])[0].track_id == "c1"  # original
    patches.install_link_margin(0.02)
    assert linker(ambiguous).best_successor(seed, [1.0], ["A", "B"], 0.72, []) is None
    clear = [hit("c1", 0.95), hit("c2", 0.80)]
    assert linker(clear).best_successor(seed, [1.0], ["A", "B"], 0.72, [])[0].track_id == "c1"
    plated = TrackSignature("seed", "A", "car", "51A12345", 0.9, 0.0, 10.0)
    same_plate = [hit("c1", 0.90, plate="51A12345", plate_conf=0.9), hit("c2", 0.90)]
    assert linker(same_plate).best_successor(plated, [1.0], ["A", "B"], 0.72, [])[0].track_id == "c1"


def test_link_margin_zero_keeps_the_original_method(monkeypatch):
    monkeypatch.setattr(linking.CrossCameraLinker, "_best", linking.CrossCameraLinker._best)
    before = linking.CrossCameraLinker._best
    patches.install_link_margin(0)
    assert linking.CrossCameraLinker._best is before
