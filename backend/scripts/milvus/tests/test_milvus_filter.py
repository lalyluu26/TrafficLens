"""VectorFilter → Milvus expression (no server needed)."""

from __future__ import annotations

import dataclasses

import pytest
from milvus_overlay.vectors import _HANDLED_FILTER_FIELDS, milvus_filter

from trafficlens.infra.vectors import VectorFilter


def test_no_filter_is_an_empty_expression():
    assert milvus_filter(None) == ("", {})
    assert milvus_filter(VectorFilter()) == ("", {})
    assert milvus_filter(VectorFilter(camera_ids=[], exclude_track_ids=[])) == ("", {})


def test_every_condition_is_and_ed_with_templated_values():
    expr, params = milvus_filter(
        VectorFilter(
            camera_ids=["CAM-01"],
            vehicle_types=["truck", "bus"],
            colors=["white"],
            run_ids=["run1"],
            track_ids=["r_run1_0_1"],
            exclude_track_ids=["r_run1_5_2"],
            first_ts_min=10,
            first_ts_max=20.5,
            last_ts_min=30.0,
            last_ts_max=40.0,
        )
    )
    assert expr == (
        "camera_id in {camera_ids} and vehicle_type in {vehicle_types} and color in {colors} and "
        "run_id in {run_ids} and track_id in {track_ids} and first_ts >= {first_ts_min} and "
        "first_ts <= {first_ts_max} and last_ts >= {last_ts_min} and last_ts <= {last_ts_max} and "
        "track_id not in {exclude_track_ids}"
    )
    assert params == {
        "camera_ids": ["CAM-01"], "vehicle_types": ["truck", "bus"], "colors": ["white"], "run_ids": ["run1"],
        "track_ids": ["r_run1_0_1"], "exclude_track_ids": ["r_run1_5_2"], "first_ts_min": 10.0,
        "first_ts_max": 20.5, "last_ts_min": 30.0, "last_ts_max": 40.0,
    }
    assert isinstance(params["first_ts_min"], float)


def test_open_ranges_like_cross_camera_linking():
    expr, params = milvus_filter(VectorFilter(camera_ids=["CAM-02"], last_ts_max=99.0, exclude_track_ids=["t1"]))
    assert expr == "camera_id in {camera_ids} and last_ts <= {last_ts_max} and track_id not in {exclude_track_ids}"
    assert params == {"camera_ids": ["CAM-02"], "last_ts_max": 99.0, "exclude_track_ids": ["t1"]}


def test_values_never_enter_the_expression():
    hostile = 'CAM" or camera_id != "x'
    expr, params = milvus_filter(VectorFilter(camera_ids=[hostile]))
    assert hostile not in expr and params["camera_ids"] == [hostile]


def test_every_field_of_the_original_filter_is_translated():
    assert {f.name for f in dataclasses.fields(VectorFilter)} == _HANDLED_FILTER_FIELDS


def test_a_new_filter_field_fails_instead_of_being_ignored():
    @dataclasses.dataclass
    class WithSpeed(VectorFilter):
        speed_min: float | None = None

    assert milvus_filter(WithSpeed(camera_ids=["CAM-01"]))[0] == "camera_id in {camera_ids}"
    with pytest.raises(NotImplementedError, match="speed_min"):
        milvus_filter(WithSpeed(speed_min=3.0))
