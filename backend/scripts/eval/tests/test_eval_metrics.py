"""Unit tests of the evaluation overlay (no Docker, no network, no UA-DETRAC data needed).

Run: cd backend && .venv/Scripts/python -m pytest -q scripts/eval/tests
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))

import eval_common as ec  # noqa: E402


# ------------------------------------------------------------------------------------------- retrieval metrics
def test_retrieval_metrics_counts_a_vehicle_once():
    ranked = ["a", None, "a", "b", None]  # second "a" is a duplicate track of a found vehicle
    m = ec.retrieval_metrics(ranked, n_relevant=4, ks=(1, 5))
    assert m["found"] == 2
    assert m["p@1"] == 1.0
    assert m["p@5"] == pytest.approx(2 / 5)
    assert m["r@5"] == pytest.approx(2 / 4)
    assert m["ap"] == pytest.approx((1 / 1 + 2 / 4) / 4)
    assert m["rr"] == 1.0


def test_retrieval_metrics_without_hits_and_without_relevant():
    assert ec.retrieval_metrics([None, None], 3)["rr"] == 0.0
    empty = ec.retrieval_metrics(["x"], 0)
    assert empty["ap"] is None and empty["p@5"] is None


def test_average_precision_voc_all_point():
    assert ec.average_precision([(0.9, True), (0.8, False), (0.7, True)], 2) == pytest.approx(0.5 + 0.5 * 2 / 3)
    assert ec.average_precision([], 0) is None
    assert ec.average_precision([(0.9, False)], 1) == 0.0


def test_percentile_matches_performance_py():
    assert ec.percentile([1, 2, 3, 4], 0.5) == 2.5
    assert ec.percentile([10], 0.95) == 10
    assert ec.percentile([], 0.5) is None


# ------------------------------------------------------------------------------------------- geometry
def test_iou_and_ignored_regions():
    assert ec.iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert ec.iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert ec.in_ignored((0, 0, 10, 10), [(5, 0, 20, 10)])  # half inside → ignored
    assert not ec.in_ignored((0, 0, 10, 10), [(6, 0, 20, 10)])


def test_match_frame_is_greedy_by_confidence_and_class():
    gts = [ec.GtBox(1, "car", (0, 0, 10, 10))]
    preds = [ec.Pred(1, "car", 0.5, (0, 0, 10, 10)), ec.Pred(1, "car", 0.9, (0, 0, 9, 10)), ec.Pred(1, "bus", 0.99, (0, 0, 10, 10))]
    pairs, used = ec.match_frame(preds, gts)
    matched = {p.conf: g.gt_id if g else None for p, g in pairs}
    assert matched == {0.99: None, 0.9: 1, 0.5: None}
    assert used == {1}


# ------------------------------------------------------------------------------------------- GT motion
@pytest.mark.parametrize("speeds, expected", [
    ([3.0] * 100, "moving"),
    ([0.1] * 100, "stopped"),
    ([3.0] * 40 + [0.1] * 80 + [3.0] * 40, "stop_go"),  # 80 still frames = 3.2 s at 25 fps, 50 % of the time
    ([3.0] * 40 + [0.1] * 50 + [3.0] * 40, "moving"),  # 2 s still: not a stop
    ([], None),
])
def test_gt_motion(speeds, expected):
    assert ec.gt_motion(list(enumerate(speeds, start=1))) == expected


# ------------------------------------------------------------------------------------------- sampling
def test_sampling_reproduces_the_simulator(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    path = tmp_path / "synthetic.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (64, 48))
    if not writer.isOpened():
        pytest.skip("OpenCV build without an MJPG writer")
    for i in range(60):  # 2.4 s → duration ceil = 3 s
        writer.write(np.full((48, 64, 3), i * 4 % 255, dtype=np.uint8))
    writer.release()
    assert ec.video_duration_seconds(path) == 3
    frames = [f for f, _ in ec.iter_sampled_frames(path, 2, with_images=False)]
    assert [f.index for f in frames] == [0, 13, 25, 38, 50]  # first frame at or after 0, .5, 1, 1.5, 2 s
    assert [f.frame_no for f in frames] == list(range(5))
    assert frames[1].offset_ms == 520 and frames[1].gt_frame == 14


# ------------------------------------------------------------------------------------------- eval_search
def test_search_normalisation_and_relevance():
    import eval_search as es

    parsed = {"intent": "search", "filters": {"vehicleType": ["car"], "cameras": ["DETRAC-20032"], "color": [],
                                              "timeRange": ["2026-11-30T00:00:00+00:00", "2026-11-30T00:10:00Z"],  # same instants, UTC
                                              "motion": "moving"}, "semanticText": None}
    expected = {"intent": "search", "vehicle_type": ["car"], "cameras": ["DETRAC-20032"], "color": [], "motion": "moving",
                "activity": None, "time_range": ["2026-11-30T07:00:00+07:00", "2026-11-30T07:10:00+07:00"], "semantic": False}
    got, want = es.normalise_parsed(parsed), es.normalise_expected(expected)
    assert all(got[k] == want[k] for k in es.SLOTS)
    assert es.instants(["2026-11-30T07:00:00+07:00"]) != es.instants(["2026-11-30T07:00:00+08:00"])
    t0 = datetime(2026, 11, 30, 7, 0, tzinfo=timezone(timedelta(hours=7)))
    vehicles = {("S", 1): {"camera": "C", "type": "car", "motion": "moving", "start": t0, "end": t0 + timedelta(seconds=5)},
                ("S", 2): {"camera": "C", "type": "car", "motion": "stopped", "start": t0, "end": t0},
                ("S", 3): {"camera": "C", "type": "bus", "motion": "moving", "start": t0, "end": t0},
                ("S", 4): {"camera": "C", "type": "car", "motion": "moving", "start": t0 + timedelta(hours=1),
                           "end": t0 + timedelta(hours=1)}}
    crit = {"types": ["car"], "cameras": ["C"], "motions": ["moving", "stop_go"],
            "window": ["2026-11-30T07:00:00+07:00", "2026-11-30T07:10:00+07:00"]}
    assert es.relevant_set(crit, vehicles) == {("S", 1)}


def test_search_run_query_uses_the_ui_commands():
    httpx = pytest.importorskip("httpx")
    import eval_search as es

    seen = []

    def handler(request):
        if request.method == "POST":
            seen.append(json.loads(request.content))
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(200, json={"search": {"parsed": {"intent": "count"}, "snapshotIds": ["t1", "t2"],
                                                    "latencyMs": 12, "stats": {"total": 7}}})

    with httpx.Client(base_url="http://api/api", transport=httpx.MockTransport(handler)) as client:
        r = es.run_query(client, "đếm ô tô", group=False)
    assert [c["type"] for c in seen] == ["search.update", "search.execute"]
    assert seen[0]["patch"]["query"] == "đếm ô tô" and seen[0]["patch"]["group"] is False
    assert seen[1]["history"] is False
    assert r["ids"] == ["t1", "t2"] and r["total"] == 7 and r["server_ms"] == 12


def test_queries_file_is_complete():
    yaml = pytest.importorskip("yaml")
    spec = yaml.safe_load((EVAL / "queries.yaml").read_text(encoding="utf-8"))
    queries = [q for n in spec["needs"] for q in n["queries"]]
    assert 20 <= len(queries) <= 60
    assert {q["lang"] for q in queries} == {"vi", "vi_nodiac", "en"}
    for need in spec["needs"]:
        assert set(need["expected"]) == {"intent", "vehicle_type", "cameras", "color", "motion", "activity", "time_range", "semantic"}
        if need["relevant"]:
            assert set(need["relevant"]["types"]) <= set(ec.VEHICLE_CLASSES)
            assert set(need["relevant"]["cameras"]) <= set(ec.SEQUENCES.values())


# ------------------------------------------------------------------------------------------- check_perf_logs
def _write_experiment(root: Path, exp: str, *, final=True, dropped=0, fps=1, foreign=False):
    d = root / exp
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"experiment_id": exp}), encoding="utf-8")
    from check_perf_logs import REQUIRED_OFFLINE

    for svc in {s for s, _, _ in REQUIRED_OFFLINE}:
        inst = f"{svc}-host-1-abc"
        rows = [{"timestamp": "2026-12-17T00:00:00+00:00", "experiment_id": "other" if foreign else exp, "service": svc,
                 "component": c, "operation": o, "status": "ok", "duration_ms": 5.0, "sample_fps": fps}
                for s, c, o in REQUIRED_OFFLINE if s == svc]
        (d / f"{inst}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        (d / f"{inst}.health.json").write_text(json.dumps({"instance": inst, "final": final, "dropped": dropped,
                                                           "errors": 0, "pending": 0}), encoding="utf-8")
        (d / f"{inst}.runtime.json").write_text(json.dumps({"service": svc, "instance": inst, "package_versions": {},
                                                            "settings": {"sample_fps": fps, "detector_confidence": 0.35}}),
                                                encoding="utf-8")
    return d


def test_check_perf_logs_accepts_a_complete_experiment(tmp_path):
    from check_perf_logs import check

    d = _write_experiment(tmp_path, "exp1")
    report = check(d, {"sample_fps": "1", "detector_confidence": "0.35"}, search=False)
    assert report["errors"] == [] and report["warnings"] == []


def test_check_perf_logs_flags_problems(tmp_path):
    from check_perf_logs import check

    d = _write_experiment(tmp_path, "exp2", final=False, dropped=3, fps=2, foreign=True)
    report = check(d, {"sample_fps": "1"}, search=True)
    text = "\n".join(report["errors"])
    assert "another experiment_id" in text
    assert "dropped" in text
    assert "sample_fps=2" in text  # runtime settings of the ai service differ from the expectation
    assert "operation=query_total" in text  # search events required but absent
    assert any("not final" in w for w in report["warnings"])


# ------------------------------------------------------------------------------------------- eval_reid
def _sample(group, local, t, gt, vec):
    np = pytest.importorskip("numpy")
    v = np.array(vec, dtype=float)
    return {"group": group, "local": local, "t": t, "gt": gt, "cls": "car", "v": v / np.linalg.norm(v)}


def test_reid_retrieval_excludes_own_track_and_respects_the_gate():
    import eval_reid as er

    samples = [
        _sample("S", 1, 0, "A", [1, 0]),        # query
        _sample("S", 1, 500, "A", [1, 0.01]),   # same local track: never in its gallery
        _sample("S", 2, 1000, "B", [0.9, 0.1]),  # negative, ranked first
        _sample("S", 3, 2000, "A", [0.7, 0.7]),  # positive (another local ID of vehicle A), ranked second
        _sample("S", 4, 99000, "A", [1, 0]),    # positive but outside a 30 s gate
        _sample("T", 5, 0, "A", [1, 0]),        # other camera: never in the gallery
    ]
    r = er.retrieval(samples, gate_ms=30000)
    # queries with a positive: samples 0, 1 (→ 3), 3 (→ 0/1); sample 2 (B) has none; 4 and 5 have none in gate/camera
    assert r["queries"] == 3 and r["queries_without_positive"] == 3
    # by hand: in all three queries the negative B is more similar than the positive (cos 0.99 / 0.78 vs 0.71)
    assert r["rank1"] == 0.0 and r["rank5"] == 1.0
    # queries 0, 1: one positive at rank 2 → AP 0.5; query 3: positives at ranks 2, 3 → AP (1/2 + 2/3) / 2
    assert r["mAP"] == pytest.approx((0.5 + 0.5 + (1 / 2 + 2 / 3) / 2) / 3)



def test_reid_verification_threshold_table():
    import eval_reid as er

    samples = [_sample("S", 1, 0, "A", [1, 0]), _sample("S", 2, 0, "A", [1, 0.2]), _sample("S", 3, 0, "B", [0, 1])]
    v = er.verification(samples, gate_ms=30000)
    assert (v["pairs"], v["positive_pairs"], v["negative_pairs"]) == (3, 1, 2)
    assert v["roc_auc"] == 1.0 and v["pr_ap"] == 1.0
    at = {t["threshold"]: t for t in v["thresholds"]}
    assert at[0.85]["tp"] == 1 and at[0.85]["fp"] == 0  # cos(A1, A2) = 0.98
