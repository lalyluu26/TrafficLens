"""The parts without a pipeline: riders, motion, matching, standard texts, Vietnamese relations, pair geometry."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from dualbranch_overlay.branches import branch_of, rider_boxes
from dualbranch_overlay.matching import (
    HIGHLY, IRRELEVANT, LIKELY, MODERATELY, fuse_descriptions, fuse_motion, match_control, prune, pruning_level, retrieval_metrics, vote_identity)
from dualbranch_overlay.motion import jumps, turn_angle, turn_of
from dualbranch_overlay.pairing import BEHIND, BESIDE, FRONT, NEAR, Candidate, SpatialRule, Trajectory, Weights, rerank
from dualbranch_overlay.relation import parse_relation, take_turn
from dualbranch_overlay.store import BranchIndex, Shot, pack_boxes, unpack_boxes
from dualbranch_overlay.text import standard_texts, standardise
from trafficlens.nlq.parser import RuleBasedParser


# ---------------------------------------------------------------------------------------------------- riders (MoRe)
def test_riders():
    bikes = [("motorcycle", 0.9, (0, 0, 40, 60)), ("motorcycle", 0.9, (45, 0, 85, 60))]
    rider = ("person", 0.8, (2, -20, 38, 40))
    assert rider_boxes([*bikes, rider]) == {0: (0, -20, 40, 60)}  # only the motorbike it overlaps most
    assert rider_boxes([*bikes, ("person", 0.2, rider[2])]) == {}  # score under 0.3
    assert rider_boxes([bikes[0], ("person", 0.9, (30, -40, 60, 10))]) == {}  # somebody walking past
    assert [branch_of(c) for c in ("car", "bus", "truck", "other", "motorcycle", "person", None)] == ["car"] * 4 + ["moto", None, None]


# ----------------------------------------------------------------------------------------------------- motion (MVR)
def path(turn_degrees: float, n: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Drives up the image, then (counter-clockwise = left) turns; 4 observations per second."""
    heading = np.radians(90 + np.clip((np.arange(n) - n / 3) / (n / 3), 0, 1) * turn_degrees)
    return np.arange(n) / 4, np.cumsum(np.stack([np.cos(heading), -np.sin(heading)], axis=1) * 15, axis=0)


def test_turns():
    for degrees, expected in ((0, "straight"), (90, "left"), (-90, "right")):
        t, xy = path(degrees)
        angle = turn_angle(t, xy, 50)
        assert angle == pytest.approx(degrees, abs=12) and turn_of(angle, "moving") == expected
    assert turn_of(None, "stopped") == "stop" and turn_of(None, "moving") is None
    assert turn_angle(t[:4], xy[:4], 50) is None  # too short
    assert turn_angle(t, xy * 0.01, 50) is None  # hardly moves
    noise = np.random.default_rng(0).normal(0, 200, xy.shape)
    assert turn_angle(t, xy + noise, 50) is None  # no line fits


def test_one_frame_on_another_object_is_removed():
    t, xy = path(0)
    swapped = xy.copy()
    swapped[5] += [90, 0]
    assert np.flatnonzero(jumps(t, swapped, 50)).tolist() == [5]
    assert not jumps(t, xy, 50).any() and not jumps(t[:2], xy[:2], 50).any()
    assert turn_angle(t, swapped, 50) == pytest.approx(0, abs=1)
    swapped[7] += [90, 0]  # A B A B: only the visits to B go
    assert np.flatnonzero(jumps(t, swapped, 50)).tolist() == [5, 7]
    both = np.concatenate([xy, xy + 500])  # two tracks one after the other
    assert not jumps(np.concatenate([t, t]), both, 50, np.repeat([0, 1], len(t))).any()


# ----------------------------------------------------------------------------------------- fusion, MCS, pruning, voting
def test_mvr_fusion_and_match_control():
    v = np.array([[0.2, 0.9], [0.4, 0.1], [0.6, 0.2]])
    paper = (0.5 * v.sum(axis=0) + 0.5 * v.max(axis=0)) / 2  # Eq. 6 as printed
    assert np.allclose(fuse_descriptions(v), paper * 2 / 2)  # three descriptions: divided by w1·3 + w2 = 2
    assert fuse_descriptions(np.ones((1, 1)))[0] == 1.0
    assert fuse_motion(0.4, 1) == pytest.approx(0.7)
    controlled = match_control(np.array([[0.9, 0.5], [0.8, 0.7]]), 0.3)
    assert np.allclose(controlled, [[0.9, 0.2], [0.5, 0.7]])  # each row lowers the column it has taken


def test_mvr_pruning():
    levels = {"a": pruning_level(True, True, ["left"], ["left"]), "b": pruning_level(False, True, ["left"], ["left"]),
              "c": pruning_level(True, True, ["left"], ["right"]), "d": pruning_level(True, True, list("wxy"), list("wxyz"))}
    assert levels == {"a": HIGHLY, "b": IRRELEVANT, "c": LIKELY, "d": MODERATELY}
    assert prune(["b", "d", "c", "a", "?"], levels) == ["a", "c", "d", "b", "?"]


def test_kse_voting():
    def ranking(*names, s=0.9):
        return [(n, s - k / 100) for k, n in enumerate(names)]

    assert vote_identity([ranking("a", "b")] * 4, 0.5, 6, 4).identity == "a"
    assert vote_identity([ranking("a", "b")] * 3, 0.5, 6, 4) is None
    assert vote_identity([ranking("a", s=0.4)] * 6, 0.5, 6, 4) is None  # not above τ
    mixed = [ranking(n) for n in "ababababab"]
    assert vote_identity(mixed, 0.5, 6, 4) is None  # never 4 of the last 6
    assert vote_identity([ranking(n) for n in "abaaca"], 0.5, 6, 4).votes == 4
    with pytest.raises(ValueError):
        vote_identity([], 0.5, 3, 4)


def test_retrieval_metrics():
    m = retrieval_metrics(np.array([[0.9, 0.1, 0.2], [0.9, 0.1, 0.5]]), [0, 2], (1, 2))
    assert m == {"MRR": 0.75, "R@1": 0.5, "R@2": 1.0}
    assert retrieval_metrics(np.zeros((2, 4)), [0, 1])["MRR"] == 0.25  # ties are not success


def test_standard_texts():
    assert standardise("A maroon SUV stops and then turns left behind a white truck.") == "red suv turn left"
    assert standardise("Something moves.") == "vehicle"
    assert standard_texts(["motorcycle"], ["blue", "green"]) == ["blue motorcycle", "green motorcycle"]
    assert standard_texts([], [], "right") == ["vehicle turn right"]


# --------------------------------------------------------------------------------------------------------- the question
RULES = RuleBasedParser({"hang xanh": "CAM-01"}, ["CAM-01", "CAM-02"])
NOW = datetime(2026, 7, 30, 15, 0, tzinfo=ZoneInfo("Asia/Ho_Chi_Minh"))


@pytest.mark.parametrize(("question", "subject", "relation", "anchor"), [
    ("xe máy đỏ cạnh ô tô xanh", ("motorcycle", "red"), BESIDE, ("car", "blue")),
    ("xe may do canh o to xanh", ("motorcycle", "red"), BESIDE, ("car", "blue")),
    ("ô tô trắng đi sau xe buýt", ("car", "white"), BEHIND, ("bus", None)),
    ("phía sau xe tải có xe máy đỏ", ("motorcycle", "red"), BEHIND, ("truck", None)),
    ("ô tô xanh có xe máy đỏ phía sau", ("car", "blue"), FRONT, ("motorcycle", "red")),
    ("xe máy đỏ và ô tô xanh đi cạnh nhau", ("motorcycle", "red"), BESIDE, ("car", "blue")),
    ("xe máy đen gần xe tải 10 phút trước", ("motorcycle", "black"), NEAR, ("truck", None)),
    ("a red motorbike in front of a bus", ("motorcycle", "red"), FRONT, ("bus", None)),
])
def test_relations(question, subject, relation, anchor):
    r = parse_relation(RULES, question, NOW)._relation
    assert r.relation == relation
    for slots, (kind, colour) in ((r.subject, subject), (r.anchor, anchor)):
        assert slots.types == (kind,) and (colour in slots.colours if colour else not slots.colours), slots


@pytest.mark.parametrize("question", [
    "xe máy đỏ", "10 phút trước xe máy đỏ", "người ngồi sau xe máy", "xe máy dừng trước trạm xe buýt", "xe cảnh sát xe máy",
    "xe máy gần bến xe buýt", "xe máy đỏ và ô tô xanh", "trước 8 giờ xe máy đỏ"])
def test_not_a_relation(question):
    assert parse_relation(RULES, question, NOW) is None


def test_people_in_relation_stay_with_their_vehicle():
    p = parse_relation(RULES, "xe máy chở hai người, người lái áo xám cạnh xe đạp có người đội mũ bạc", NOW)
    assert p.filters.rider_count == 2 and p.filters.riders[0].shirt_color == ["gray"]
    assert p._relation.anchor.riders[0].helmet_color == ["silver"]
    assert not p.filters.color and not p._relation.anchor.colours


def test_camera_time_and_turn():
    p = parse_relation(RULES, "xe máy đỏ rẽ trái cạnh ô tô xanh ở Hàng Xanh lúc 8 giờ sáng nay", NOW)
    assert p.filters.cameras == ["CAM-01"] and p.filters.time_range and p._relation.subject.turn == "left"
    assert take_turn("xe máy rẽ phải ở Hàng Xanh") == ("right", "xe máy ở Hàng Xanh")
    assert take_turn("hàng giá rẻ trái cây")[0] is None


# ------------------------------------------------------------------------------------------------------------ geometry
def drive(name, kind, x, y, w, h, vy=-40.0, t0=0, run="r", n=20) -> Trajectory:
    """(x, y): middle of the lower edge at the start; drives up the image, 4 observations per second."""
    t = np.arange(n) * 250 + t0
    foot = y + vy * t / 1000
    return Trajectory(name, run, kind, t.astype(np.int64), np.stack([np.full(n, x - w / 2), foot - h, np.full(n, x + w / 2), foot], axis=1))


CAR = drive("car", "car", 400, 500, 120, 90)


def related(subject: Trajectory, anchor: Trajectory = CAR) -> list[str]:
    side = [[Candidate(t, 0.5, 1.0)] for t in (subject, anchor)]
    return [r for r in (BESIDE, NEAR, FRONT, BEHIND) if rerank(*side, r)]


def test_relations_follow_the_direction_of_travel():
    moto = ("motorcycle",)
    assert related(drive("m", *moto, 500, 490, 40, 70)) == [BESIDE, NEAR]
    assert related(drive("m", *moto, 400, 410, 40, 70)) == [NEAR, FRONT]
    assert related(drive("m", *moto, 400, 580, 40, 70)) == [NEAR, BEHIND]
    assert related(drive("m", *moto, 900, 500, 40, 70)) == []
    down = drive("car", "car", 400, 300, 120, 90, vy=40)  # the same places, everybody drives towards the camera
    assert related(drive("m", *moto, 400, 210, 40, 70, vy=40), down) == [NEAR, BEHIND]


def test_only_real_pairs():
    beside = ("motorcycle", 500, 490, 40, 70)
    assert related(drive("m", *beside, run="other")) == []
    assert related(drive("m", *beside, t0=4750 + 1200)) == [BESIDE, NEAR]  # Δt = 1.2 s
    assert related(drive("m", *beside, t0=4750 + 2000)) == []
    assert related(drive("m", "truck", 400, 500, 116, 90)) == []  # one vehicle with two classes
    with_rider, without = drive("a", "motorcycle", 400, 480, 74, 145), drive("b", "motorcycle", 400, 510, 70, 115)
    assert related(with_rider, without) == []  # one motorbike with two boxes
    assert related(CAR) == []


def test_scores_and_order():
    w = Weights()
    assert w.score(1, 1, 1, 1) == pytest.approx(1) and w.score(1, 0, 0, 0) == pytest.approx(0.3)
    assert w.score(None, None, 1, 0) == pytest.approx(0.4)  # without CLIP: only the terms that exist
    near = drive("near", "motorcycle", 500, 490, 40, 70)
    good, inexact = Candidate(near, 0.1, 1.0), Candidate(drive("x", "motorcycle", 495, 490, 40, 70), 1.0, 0.5, exact=False)
    assert [p.subject for p in rerank([inexact, good], [Candidate(CAR, 1.0, 1.0)], BESIDE)] == [good, inexact]
    with pytest.raises(ValueError):
        rerank([good], [good], "trên", SpatialRule())


# ------------------------------------------------------------------------------------------------------------- storage
def test_boxes_round_trip():
    t, b = unpack_boxes(pack_boxes([0, 250], [[10, 20, 30, 40], [-5, 0, 960, 700]], 960, 540), 960, 540)
    assert t.tolist() == [0, 250] and np.allclose(b, [[10, 20, 30, 40], [0, 0, 960, 540]], atol=0.02)


def test_branch_index():
    from qdrant_client import QdrantClient

    index = BranchIndex(QdrantClient(":memory:"), {"car": "c", "moto": "m"}, 4, 3)
    index.ensure()
    index.ensure()
    x = np.eye(4)
    index.upsert("car", "a", [Shot(0, 1, False, {"clip": x[0]}), Shot(9, 1, False, {"clip": x[1], "reid": np.eye(3)[0]}, "car-1", 0.6)], {"run_id": "r1"})
    index.upsert("car", "b", [Shot(0, 1, False, {"clip": x[2]})], {"run_id": "r2"})
    found = index.similarities("car", "clip", x[:2], ["a", "b"])
    assert found["a"].shape == (2, 2) and found["a"].max(axis=1).tolist() == [1, 1] and found["b"].max() == 0
    assert set(index.similarities("car", "clip", x[:1], ["a", "b"], max_points=1)) == {"a"}
    features, encoder, tau = index.reid_features("car", "a")
    assert features.shape == (1, 3) and (encoder, tau) == ("car-1", 0.6)
    assert index.reid_features("car", "b")[1] is None
    index.delete_run("r1")
    assert set(index.similarities("car", "clip", x[:1], ["a", "b"])) == {"b"}
    with pytest.raises(RuntimeError, match="TL_DUAL_CAR_COLLECTION"):
        BranchIndex(index.client, index.collections, 8, 3).ensure()
