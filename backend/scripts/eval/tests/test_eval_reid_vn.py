"""File-name rules and the other-camera rule of eval_reid_vn.py, on made-up sets."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import eval_reid_vn as vn  # noqa: E402


def item(name, vehicle, camera):
    return Path(name), vehicle, camera


@pytest.fixture(autouse=True)
def plain_keys(monkeypatch):
    monkeypatch.setattr(vn, "key", lambda path: path.name)


def test_khoa_names(tmp_path):
    (tmp_path / "test.txt").write_text("car_1_cam1.jpg\ntruck_1_cam2.jpg\n", encoding="utf-8")
    got = [(p.name, v, c) for p, v, c in vn.read_khoa(tmp_path)]
    assert got == [("car_1_cam1.jpg", "car_1", "cam1"), ("truck_1_cam2.jpg", "truck_1", "cam2")]  # number 1 twice: two vehicles


def test_market_names(tmp_path):
    (tmp_path / "4002_c3_f000120.jpg").touch()
    assert [(v, c) for _, v, c in vn.read_market(tmp_path)] == [("4002", "c3")]


def test_images_of_the_query_camera_are_never_candidates():
    same_camera, other = item("a2", "A", "c1"), item("a3", "A", "c2")
    items = [item("a1", "A", "c1"), same_camera, other, item("b", "B", "c2")]
    features = {"a1": np.array([1.0, 0.0]), "a2": np.array([1.0, 0.0]), "a3": np.array([0.0, 1.0]), "b": np.array([0.9, 0.1])}
    values, vehicles = vn.evaluate(features, items[:1], items)
    # The identical picture a2 is from the same camera; among the other camera's pictures B comes first.
    assert values["rank1"].tolist() == [0.0] and values["map_full"].tolist() == [0.5] and vehicles.tolist() == ["A"]


def test_queries_without_a_correct_candidate_are_left_out():
    items = [item("a1", "A", "c1"), item("a2", "A", "c2"), item("c", "C", "c1")]
    features = {name: np.array([1.0, 0.0]) for name in ("a1", "a2", "c")}
    values, vehicles = vn.evaluate(features, items, items)
    assert sorted(vehicles.tolist()) == ["A", "A"] and values["rank1"].mean() == 1.0
