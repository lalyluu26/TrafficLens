"""Tests of the Việc 2 tooling: reid_overlay (E4 imgsz, E6 ByteTrack high_conf_det_threshold) and the pure parts of
diagnose_classes.py. Run: backend/.venv/Scripts/python.exe -m pytest backend/scripts/eval/tests -q"""

from __future__ import annotations

import importlib
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))

import diagnose_classes as dc  # noqa: E402
from eval_common import GtBox, SequenceGt  # noqa: E402
from reid_overlay import overrides  # noqa: E402


# ------------------------------------------------------------------------------------------------ overlay
def test_eval_settings_default_is_no_change():
    assert overrides.eval_settings({}) == {"detector_imgsz": None, "track_high_conf": None}
    assert overrides.eval_settings({"TL_EVAL_DETECTOR_IMGSZ": " ", "TL_EVAL_TRACK_HIGH_CONF": ""}) == {
        "detector_imgsz": None, "track_high_conf": None}
    assert overrides.eval_settings({"TL_EVAL_DETECTOR_IMGSZ": "1280", "TL_EVAL_TRACK_HIGH_CONF": "0.35"}) == {
        "detector_imgsz": 1280, "track_high_conf": 0.35}
    with pytest.raises(ValueError):
        overrides.eval_settings({"TL_EVAL_DETECTOR_IMGSZ": "1000"})  # not a multiple of 32
    with pytest.raises(ValueError):
        overrides.eval_settings({"TL_EVAL_TRACK_HIGH_CONF": "1.5"})


class FakeModel:
    def __init__(self):
        self.calls = []

    def predict(self, image, **kwargs):
        self.calls.append(kwargs)
        return ["result"]


def test_detector_imgsz_is_bound_without_touching_detect():
    detector = SimpleNamespace(model=FakeModel())
    overrides.apply_detector_imgsz(detector, None)
    detector.model.predict("img", conf=0.35)
    overrides.apply_detector_imgsz(detector, 960)
    assert detector.model.predict("img", conf=0.35, verbose=False) == ["result"]
    assert detector.model.calls == [{"conf": 0.35}, {"imgsz": 960, "conf": 0.35, "verbose": False}]


def test_high_conf_factory_wraps_original_create():
    class Factory:
        fps, lost_seconds = 1, 3.0

        def create(self):
            return SimpleNamespace(high_conf_det_threshold=0.5)

    original = Factory()
    assert overrides.apply_tracker_high_conf(original, None) is original
    wrapped = overrides.apply_tracker_high_conf(original, 0.35)
    assert wrapped.create().high_conf_det_threshold == 0.35 and wrapped.fps == 1

    class Other:
        def create(self):
            return SimpleNamespace()

    with pytest.raises(RuntimeError):
        overrides.apply_tracker_high_conf(Other(), 0.35).create()


def test_e6_lets_a_moderately_confident_object_start_a_track():
    """Behaviour with the real trackers library and the ORIGINAL TrackerFactory/update_tracker: a motorbike seen
    at conf 0.4 never gets a local ID with high_conf_det_threshold 0.5, and does with 0.35."""
    pytest.importorskip("trackers")
    from trafficlens.ai.engine import TrackerFactory, update_tracker

    def run(factory):
        tracker, out = factory.create(), []
        for t in range(4):
            box = (100.0 + 3 * t, 100.0, 140.0 + 3 * t, 180.0)
            out.append(update_tracker(tracker, [("motorcycle", 0.4, box)], float(t)))
        return [tid for frame in out for tid, *_ in frame]

    assert run(TrackerFactory(1, 3.0)) == []
    assert run(overrides.apply_tracker_high_conf(TrackerFactory(1, 3.0), 0.35)) != []


def test_overlay_rebinds_build_engine(monkeypatch):
    main = importlib.import_module("trafficlens.ai.main")
    monkeypatch.setattr(main, "build_engine", lambda: SimpleNamespace(
        detector=SimpleNamespace(model=FakeModel()), tracker_factory=SimpleNamespace(create=lambda: None)))
    monkeypatch.setenv("TL_EVAL_DETECTOR_IMGSZ", "1280")
    monkeypatch.delenv("TL_EVAL_TRACK_HIGH_CONF", raising=False)
    monkeypatch.setenv("TL_PERF_ENABLED", "false")
    module = importlib.reload(sys.modules["reid_overlay.ai"]) if "reid_overlay.ai" in sys.modules \
        else importlib.import_module("reid_overlay.ai")
    assert main.build_engine is module.build_engine and module.app is main.app
    engine = main.build_engine()
    engine.detector.model.predict("img")
    assert engine.detector.model.calls == [{"imgsz": 1280}]


# ------------------------------------------------------------------------------------------------ diagnose
def rec(k, cls, conf, box, track=None, coco=None, seq="S"):
    return dc.box_record(seq, k, k, cls, conf, box, track, coco)


def test_voted_types_weight_by_confidence():
    boxes = [rec(1, "car", 0.9, (0, 0, 1, 1), 7), rec(2, "truck", 0.5, (0, 0, 1, 1), 7), rec(3, "truck", 0.5, (0, 0, 1, 1), 7),
             rec(1, "person", 0.6, (0, 0, 1, 1), 8)]
    assert dc.voted_types(boxes) == {("S", 7): "truck", ("S", 8): "person"}


def test_reid_stage_keeps_tracks_with_min_frames_and_an_embedding():
    frames = [{"gt_frame": 1}, {"gt_frame": 2}]
    replay = [{"detections": [{"trackNo": 1, "cls": "car", "conf": 0.8, "bbox": [0, 0, 10, 10], "embedded": True},
                              {"trackNo": 2, "cls": "motorcycle", "conf": 0.6, "bbox": [20, 0, 30, 10], "embedded": True},
                              {"trackNo": 3, "cls": "person", "conf": 0.6, "bbox": [40, 0, 50, 10], "embedded": False}]},
              {"detections": [{"trackNo": 1, "cls": "car", "conf": 0.8, "bbox": [1, 0, 11, 10], "embedded": False},
                              {"trackNo": 3, "cls": "person", "conf": 0.6, "bbox": [41, 0, 51, 10], "embedded": False}]}]
    tracker, kept = dc.reid_stage_from_replay("S", frames, replay, min_frames=2)
    assert len(tracker) == 5
    assert {b["track"] for b in kept} == {1}  # 2: one frame only; 3: never embedded
    _, kept1 = dc.reid_stage_from_replay("S", frames, replay, min_frames=1)
    assert {b["track"] for b in kept1} == {1, 2}


def make_gt():
    gt = SequenceGt("S")
    gt.frames = {1: [GtBox(1, "car", (0, 0, 100, 100), "van"), GtBox(2, "truck", (200, 0, 300, 100), "others"),
                     GtBox(3, "car", (500, 500, 600, 600), "car")]}
    gt.ignored = [(480, 480, 700, 700)]
    gt.raw_type = {1: "van", 2: "others", 3: "car"}
    return gt


def test_coverage_is_one_to_one_class_agnostic_and_ignores_regions():
    gt, frames = make_gt(), [{"gt_frame": 1}]
    boxes = [rec(1, "car", 0.9, (0, 0, 100, 100)), rec(1, "truck", 0.8, (2, 2, 100, 100)),  # duplicate on GT 1
             rec(1, "bus", 0.7, (205, 0, 300, 100)), rec(1, "car", 0.9, (500, 500, 600, 600))]  # last: ignored region
    covered, ids = dc.coverage(boxes, gt.frames, gt.ignored, frames)
    assert covered == Counter({"car": 1, "bus": 1}) and ids["bus"] == {2}
    assert dc.gt_totals(gt.frames, gt.ignored, frames) == (2, 2)
    rows = {r["cls"]: r for r in dc.stage_rows("S", "S2", "detection_system", boxes, gt, frames, ("car", "bus", "truck"), False)}
    assert rows["car"]["boxes"] == 2 and rows["car"]["boxes_in_ignored"] == 1 and rows["truck"]["gt_boxes_covered"] == 0
    assert rows["all"]["gt_boxes_covered"] == 2 and rows["all"]["gt_vehicles_total"] == 2 and rows["all"]["tracks"] == ""
    pooled = {r["cls"]: r for r in dc.pooled_rows(list(rows.values()) * 2)}
    assert pooled["all"]["gt_boxes_covered"] == 4 and pooled["all"]["tracks"] == ""


def test_assigned_class_uses_highest_iou_above_confidence():
    g = GtBox(1, "car", (0, 0, 100, 100), "van")
    boxes = [rec(1, "truck", 0.2, (0, 0, 100, 100), coco="truck"), rec(1, "car", 0.6, (0, 0, 100, 80), coco="car")]
    assert dc.assigned_class(g, boxes, 0.05) == ("truck", 0.2)
    assert dc.assigned_class(g, boxes, 0.35) == ("car", 0.6)
    assert dc.assigned_class(g, boxes, 0.7) == ("missed", None)
    assert dc.conf_bin(0.05) == "[0.05,0.15)" and dc.conf_bin(0.5) == "[0.50,1.00)" and dc.conf_bin(1.0) == "[0.50,1.00)"


# ------------------------------------------------------------------------------------------------ check_perf_logs
def test_check_perf_logs_verifies_the_overlay(tmp_path):
    import json

    from check_perf_logs import check
    from test_eval_metrics import _write_experiment

    d = _write_experiment(tmp_path, "e6")
    assert check(d, {}, search=False, expect_overlay={"track_high_conf": "0.35"})["errors"] == [
        "ai-host-1-abc: --expect-overlay given but no eval-overlay.json (worker not started via reid_overlay.ai)"]
    (d / "ai-host-1-abc.eval-overlay.json").write_text(json.dumps(
        {"instance": "ai-host-1-abc", "settings": {"detector_imgsz": None, "track_high_conf": 0.35}}), encoding="utf-8")
    assert check(d, {}, search=False, expect_overlay={"track_high_conf": "0.35"})["errors"] == []
    assert "overlay track_high_conf=0.35, expected '0.5'" in "\n".join(
        check(d, {}, search=False, expect_overlay={"track_high_conf": "0.5"})["errors"])
    assert "overlay active but not expected" in "\n".join(check(d, {}, search=False)["errors"])  # e.g. a baseline run


def test_manual_rows_count_stage_boxes_on_labelled_sampled_frames_only():
    labels = [{"seq": "S", "gt_frame": "1", "labeller": "Claude", "motorcycle_all": "2", "motorcycle_outside": "1",
               "bicycle_all": "0", "bicycle_outside": "0", "person_all": "3", "person_outside": "3"},
              {"seq": "S", "gt_frame": "9", "labeller": "Claude", "motorcycle_all": "5", "motorcycle_outside": "5",
               "bicycle_all": "", "bicycle_outside": "", "person_all": "0", "person_outside": "0"},  # not sampled
              {"seq": "S", "gt_frame": "2", "labeller": dc.MANUAL_PENDING, "motorcycle_all": "", "motorcycle_outside": "",
               "bicycle_all": "", "bicycle_outside": "", "person_all": "", "person_outside": ""}]  # not labelled
    stage = {"S2": [rec(1, "motorcycle", 0.6, (0, 0, 10, 10)), rec(1, "motorcycle", 0.6, (500, 500, 510, 510)),
                    rec(2, "motorcycle", 0.6, (0, 0, 10, 10))], "_frames": {1, 2}}
    rows = {r["cls"]: r for r in dc.manual_rows("S", labels, stage, [(480, 480, 700, 700)])}
    assert rows["motorcycle"]["frames"] == 1 and rows["motorcycle"]["manual_all"] == 2
    assert rows["motorcycle"]["S2_all"] == 2 and rows["motorcycle"]["S2_outside"] == 1
    assert rows["person"]["manual_outside"] == 3 and rows["person"]["S2_all"] == 0


def test_compare_experiments_reads_only_existing_files(tmp_path, monkeypatch):
    import json

    import compare_experiments as ce

    monkeypatch.setattr(ce, "EVAL_ROOT", tmp_path / "eval")
    monkeypatch.setattr(ce, "REPO", tmp_path)
    out = tmp_path / "eval" / "x"
    out.mkdir(parents=True)
    assert ce.metrics("x") == {"experiment": "x", "sample_fps": None, "confidence": None, "weights": None,
                               "min_frames": None, "imgsz": None, "high_conf": None, "frames_sampled": None}
    (out / "agreement.json").write_text(json.dumps({"A": {"frames_equal": True, "db_tracks": 3, "replay_tracks": 5,
                                                          "exact_track_matches": 3}}), encoding="utf-8")
    (out / "diagnose_manual.csv").write_text("seq,cls,manual_outside,S2_outside,S6_outside\nALL,person,7,4,2\n",
                                             encoding="utf-8")
    row = ce.metrics("x")
    assert row["replay_exact"] is True  # replay keeps tracks aggregation dropped; DB tracks must all match
    assert (row["man_person"], row["man_person_S2"], row["man_person_S6"]) == (7.0, 4.0, 2.0)
    md = ce.markdown([row], ["e"])
    assert "| e | — | — | — | — | — | — | — | True |" in md and "| e | — | — | — | — | — | — | 7 | 4 | 2 |" in md
