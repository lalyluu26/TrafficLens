"""MilvusVectorIndex ≡ the original Qdrant VectorIndex on the same traffic events.

Both indexes receive the same events; every lookup must return the same events, in the same order, with the
same cosine scores and payloads. Needs TL_MILVUS_TEST_URI (see conftest.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from milvus_overlay.vectors import MilvusVectorIndex

from trafficlens.infra.vectors import VectorFilter, VectorHit, VectorIndex

DIM = 8
_rng = np.random.default_rng(363)


def _vec() -> list[float]:
    return [float(x) for x in _rng.normal(size=DIM)]


def _event(run: str, sec: int, no: int, camera: str, vehicle: str, color: str | None, first: float,
           last: float, **extra: Any) -> tuple[str, list[float], dict[str, Any]]:
    payload: dict[str, Any] = {
        "run_id": run, "camera_id": camera, "vehicle_type": vehicle, "motion": "moving", "activity": None,
        "color": color, "plate": None, "plate_conf": 0.0, "first_ts": first, "last_ts": last,
        "best_ts": (first + last) / 2, "global_id": None,
    }
    payload.update(extra)
    return f"r_{run}_{sec}_{no}", _vec(), payload


# Three cameras along one road (CAM-01 → CAM-02 → CAM-03), timestamps in epoch seconds.
EVENTS = [
    _event("run1", 0, 1, "CAM-01", "truck", "white", 1000.0, 1008.0, global_id="g_truck"),
    _event("run1", 4, 2, "CAM-01", "car", "red", 1004.0, 1010.0, plate="51F12345", plate_conf=0.91),
    _event("run1", 9, 3, "CAM-01", "motorbike", None, 1009.0, 1012.0),
    _event("run1", 12, 4, "CAM-01", "person", "black", 1012.0, 1030.0, motion="stopped", activity="standing"),
    _event("run2", 0, 1, "CAM-02", "truck", "white", 1040.0, 1047.0),
    _event("run2", 3, 2, "CAM-02", "bus", "yellow", 1043.0, 1070.0, motion="stopped", activity="bus_stop"),
    _event("run2", 8, 3, "CAM-02", "car", "red", 1048.0, 1052.0, plate="51F12346", plate_conf=0.62),
    _event("run3", 0, 1, "CAM-03", "truck", "white", 1100.0, 1106.0),
    _event("run3", 5, 2, "CAM-03", "car", "silver", 1105.0, 1111.0),
    _event("run3", 7, 3, "CAM-03 \"Hàng Xanh\"", "car", "blue", 1107.0, 1113.0),
]
QUERIES = [_vec() for _ in range(3)] + [EVENTS[0][1]]

FILTERS: dict[str, VectorFilter | None] = {
    "none": None,
    "camera": VectorFilter(camera_ids=["CAM-02"]),
    "cameras": VectorFilter(camera_ids=["CAM-01", "CAM-03"]),
    "vehicle_and_color": VectorFilter(vehicle_types=["truck", "car"], colors=["white", "red"]),
    "color_skips_null": VectorFilter(colors=["white", "black", "red", "yellow", "silver", "blue"]),
    "runs": VectorFilter(run_ids=["run1", "run3"]),
    "track_ids_prefilter": VectorFilter(track_ids=[e[0] for e in EVENTS[::2]]),
    "exclude": VectorFilter(exclude_track_ids=[EVENTS[0][0], EVENTS[4][0]]),
    "first_ts_window": VectorFilter(first_ts_min=1004.0, first_ts_max=1048.0),
    "last_ts_open_low": VectorFilter(last_ts_min=1052.0),
    "last_ts_open_high": VectorFilter(last_ts_max=1010.0),
    # CrossCameraLinker.best_previous: the candidate left CAM-01 within the travel-time window before CAM-02.
    "linking_backward": VectorFilter(
        camera_ids=["CAM-01"], last_ts_min=1040.0 - 120, last_ts_max=1040.0 - 1, exclude_track_ids=[EVENTS[4][0]]
    ),
    # CrossCameraLinker.best_successor: the candidate entered CAM-03 within the window after CAM-02.
    "linking_forward": VectorFilter(camera_ids=["CAM-03"], first_ts_min=1047.0 + 1, first_ts_max=1047.0 + 120),
    # SearchService._similar_candidates: image search inside the searchable runs, reference excluded.
    "similar": VectorFilter(run_ids=["run1", "run2"], camera_ids=None, exclude_track_ids=[EVENTS[0][0]]),
    "special_chars": VectorFilter(camera_ids=['CAM-03 "Hàng Xanh"']),
    "injection_attempt": VectorFilter(camera_ids=['CAM-01" or camera_id != "']),
    "empty_window": VectorFilter(first_ts_min=2000.0, first_ts_max=1000.0),
}


@pytest.fixture
def indexes(milvus_factory) -> tuple[VectorIndex, MilvusVectorIndex]:
    qdrant = VectorIndex.connect(":memory:", "parity", DIM)
    milvus = milvus_factory(DIM)
    for track_id, vector, payload in EVENTS:
        qdrant.upsert(track_id, vector, payload)
        milvus.upsert(track_id, vector, payload)
    return qdrant, milvus


def assert_same_hits(got: list[VectorHit], expected: list[VectorHit]) -> None:
    assert [h.track_id for h in got] == [h.track_id for h in expected]
    for g, e in zip(got, expected):
        assert g.score == pytest.approx(e.score, abs=1e-4)
        keys = set(g.payload) | set(e.payload)  # Milvus lists unset nullable columns as None, Qdrant omits them
        assert {k: g.payload.get(k) for k in keys} == {k: e.payload.get(k) for k in keys}


@pytest.mark.parametrize("flt", list(FILTERS.values()), ids=list(FILTERS))
def test_search_returns_the_same_events_as_qdrant(indexes, flt):
    qdrant, milvus = indexes
    for query in QUERIES:
        for limit in (1, 3, 50):
            assert_same_hits(milvus.search(query, flt, limit), qdrant.search(query, flt, limit))


def test_filters_select_the_expected_events(indexes):
    _, milvus = indexes
    query = QUERIES[0]
    assert {h.track_id for h in milvus.search(query, FILTERS["linking_backward"], 10)} == {e[0] for e in EVENTS[:4]}
    assert {h.track_id for h in milvus.search(query, FILTERS["linking_forward"], 10)} == {EVENTS[7][0], EVENTS[8][0]}
    assert [h.track_id for h in milvus.search(query, FILTERS["special_chars"], 10)] == [EVENTS[9][0]]
    assert milvus.search(query, FILTERS["injection_attempt"], 10) == []
    assert EVENTS[2][0] not in {h.track_id for h in milvus.search(query, FILTERS["color_skips_null"], 10)}


def test_same_vector_scores_one_and_payload_is_complete(indexes):
    _, milvus = indexes
    track_id, vector, payload = EVENTS[1]
    best = milvus.search(vector, None, 1)[0]
    assert best.track_id == track_id and best.score == pytest.approx(1.0, abs=1e-5)
    assert best.payload == {**payload, "track_id": track_id}


def test_vector_of_returns_the_stored_embedding(indexes):
    """Milvus keeps the embedding as given (float32); Qdrant stores COSINE vectors normalised. Image search and
    trace only use the vector as a cosine query, so the direction is what must match."""
    qdrant, milvus = indexes
    for track_id, vector, _ in EVENTS:
        stored = milvus.vector_of(track_id)
        assert stored == pytest.approx(vector, abs=1e-5)
        assert _unit(stored) == pytest.approx(_unit(qdrant.vector_of(track_id)), abs=1e-5)
    assert milvus.vector_of("r_unknown_0_0") is None and qdrant.vector_of("r_unknown_0_0") is None


def _unit(v: list[float] | None) -> list[float]:
    a = np.asarray(v, dtype=float)
    return list(a / np.linalg.norm(a))


def test_set_payload_merges_like_qdrant_and_keeps_the_vector(indexes):
    qdrant, milvus = indexes
    track_id, vector, _ = EVENTS[3]
    before = milvus.vector_of(track_id)
    for index in (qdrant, milvus):
        index.set_payload(track_id, {"activity": "waiting_bus"})  # TrackSink._mark_waiting_people
        index.set_payload(EVENTS[0][0], {"global_id": "g_merged"})  # TrackSink._set_global
    assert milvus.vector_of(track_id) == before
    assert milvus.count() == qdrant.count() == len(EVENTS)
    for flt in (None, VectorFilter(track_ids=[track_id, EVENTS[0][0]])):
        assert_same_hits(milvus.search(vector, flt, 50), qdrant.search(vector, flt, 50))
    assert milvus.search(vector, None, 1)[0].payload["activity"] == "waiting_bus"


def test_set_payload_of_an_unknown_event_is_ignored(indexes):
    _, milvus = indexes
    milvus.set_payload("r_unknown_0_0", {"global_id": "g"})  # Qdrant raises; the Spark batch keeps going here
    assert milvus.count() == len(EVENTS)


def test_delete_run_and_count_match_qdrant(indexes):
    qdrant, milvus = indexes
    assert milvus.count() == qdrant.count() == len(EVENTS)
    for index in (qdrant, milvus):
        index.delete_run("run1")
        index.delete_run("run_unknown")
    assert milvus.count() == qdrant.count() == len(EVENTS) - 4
    assert_same_hits(milvus.search(QUERIES[0], None, 50), qdrant.search(QUERIES[0], None, 50))


def test_upsert_replaces_an_event(indexes):
    qdrant, milvus = indexes
    track_id, _, payload = EVENTS[5]
    vector = _vec()
    for index in (qdrant, milvus):
        index.upsert(track_id, vector, {**payload, "activity": "bus_stop", "global_id": "g_bus"})
    assert milvus.count() == len(EVENTS)
    assert_same_hits(milvus.search(vector, None, 3), qdrant.search(vector, None, 3))


def test_limit_above_search_ef_is_served(milvus_factory):
    """SearchService ranks up to 1000 pre-filtered events at once: ef is raised to the limit (Milvus needs ef >= k)."""
    milvus = milvus_factory(DIM)
    ids = []
    for i in range(300):
        track_id, vector, payload = _event("run9", i, i, f"CAM-0{i % 3 + 1}", "car", "red", 1000.0 + i, 1005.0 + i)
        milvus.upsert(track_id, vector, payload)
        ids.append(track_id)
    hits = milvus.search(QUERIES[0], VectorFilter(track_ids=ids), limit=1000)
    assert len(hits) == 300 and len({h.track_id for h in hits}) == 300
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_reconnect_keeps_events_and_refuses_another_dimension(milvus_factory):
    from milvus_overlay.vectors import MilvusSchemaError

    first = milvus_factory(DIM)
    track_id, vector, payload = EVENTS[0]
    first.upsert(track_id, vector, payload)
    again = milvus_factory(DIM, collection=first.collection)  # API and Spark driver both call ensure()
    assert again.count() == 1 and again.search(vector, None, 1)[0].track_id == track_id
    with pytest.raises(MilvusSchemaError, match="dim"):
        milvus_factory(DIM * 2, collection=first.collection)


def test_ping(indexes):
    _, milvus = indexes
    assert milvus.ping() is True
