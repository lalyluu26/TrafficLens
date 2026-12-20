"""AI-fix overlay: every patch on the original objects, with the deterministic fakes of backend/tests."""

from __future__ import annotations

import base64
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
    engine = patches.install_colour_fix(make_engine(), margin=0.2, min_conf=0.0)
    assert set(colours(engine, (220, 20, 20))) == {"red"}
    unsure = patches.install_colour_fix(make_engine(), margin=0.2, min_conf=1.01)
    assert set(colours(unsure, (220, 20, 20))) == {None}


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
