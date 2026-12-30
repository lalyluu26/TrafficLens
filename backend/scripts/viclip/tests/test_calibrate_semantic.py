"""Threshold sweep of calibrate_semantic.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibrate_semantic import candidates, f1, sweep  # noqa: E402


def test_candidates_apply_the_parsed_attribute_filters():
    tracks = [
        {"id": "a", "camera_id": "C1", "vehicle_type": "car", "motion": "moving"},
        {"id": "b", "camera_id": "C1", "vehicle_type": "bus", "motion": "stop_go"},
        {"id": "c", "camera_id": "C2", "vehicle_type": "car", "motion": "stopped"},
    ]
    assert [t["id"] for t in candidates(tracks, {"cameras": ["C1"], "motion": "moving"})] == ["a", "b"]
    assert [t["id"] for t in candidates(tracks, {"vehicleType": ["car"], "motion": "stopped"})] == ["c"]
    assert len(candidates(tracks, {})) == 3


def test_f1_and_sweep_fall_back_to_all_candidates_when_nothing_passes():
    assert f1({"a"}, {"a", "b"}) == pytest.approx(2 / 3)
    rows = [{"scores": {"a": 0.5, "b": 0.1}, "relevant": {"a"}}]
    by_t = {c["threshold"]: c for c in sweep(rows)}
    assert by_t[0.3]["mean_f1"] == 1.0 and by_t[0.3]["kept_share"] == 0.5
    assert by_t[0.0]["mean_f1"] == pytest.approx(2 / 3)
    assert by_t[0.6]["queries_empty"] == 1 and by_t[0.6]["mean_f1"] == pytest.approx(2 / 3)  # fallback: all
