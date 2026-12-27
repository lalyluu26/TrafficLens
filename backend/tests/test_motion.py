"""Moving objects: people, motion state (moving / stopped / stop-and-go) and activities.

Covers the questions "xe buýt dừng trạm", "ô tô / xe máy / xe đạp đang chuyển động", "người đi bộ" and
"người đứng chờ xe buýt" from parsing to storage and search filters.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import create_engine, inspect, text

from trafficlens.ai.engine import without_riders
from trafficlens.db.models import TrackRow
from trafficlens.db.session import Database
from trafficlens.domain.vocabulary import activity_of, result_title
from trafficlens.infra.storage import LocalObjectStore
from trafficlens.infra.vectors import VectorIndex
from trafficlens.nlq.parser import RuleBasedParser
from trafficlens.pipeline.aggregation import FinalTrack, Observation, TrackAggregator, motion_of
from trafficlens.pipeline.processor import TrackSink
from trafficlens.repositories.tracks import TrackQuery, TrackRepository
from trafficlens.services.search_service import _motion_filters

NOW = datetime(2026, 11, 30, 21, 0, tzinfo=ZoneInfo("Asia/Ho_Chi_Minh"))
PARSER = RuleBasedParser({"giao lo a": "CAM-01"}, ["CAM-01", "CAM-02"])


# ---------------------------------------------------------------------------------------- parser
@pytest.mark.parametrize(
    ("text", "types", "motion", "activity"),
    [
        ("Xe buýt dừng trạm", ["bus"], "stopped", None),
        ("xe buyt dung tram", ["bus"], "stopped", None),
        ("Xe ô tô đang chuyển động", ["car"], "moving", None),
        ("Xe máy đang chuyển động", ["motorcycle"], "moving", None),
        ("Xe đạp đang chuyển động", ["bicycle"], "moving", None),
        ("Người đi bộ", ["person"], "moving", None),
        ("Người đứng chờ xe buýt", ["person"], "stopped", "waiting_bus"),  # the bus is context, not a type
        ("nguoi dung cho xe buyt", ["person"], "stopped", "waiting_bus"),
        ("người đứng ở trạm xe buýt", ["person"], "stopped", "waiting_bus"),
        ("xe buýt dừng ở trạm xe buýt", ["bus"], "stopped", None),
        ("people waiting for the bus", ["person"], "stopped", "waiting_bus"),
        ("ô tô đỏ dừng đèn đỏ", ["car"], "stopped", None),
        ("người đạp xe", ["bicycle"], "moving", None),
        ("xe máy chạy từ trái sang phải", ["motorcycle"], "moving", None),
    ],
)
def test_motion_questions(text, types, motion, activity):
    parsed = PARSER.parse(text, NOW)
    assert parsed.filters.vehicle_type == types
    assert parsed.filters.motion == motion
    assert parsed.filters.activity == activity
    assert parsed.semantic_text is None


def test_ambiguous_words_are_not_motion():
    # Without diacritics "đúng" (correct) is "dung" like "dừng"/"đứng": only after an object word.
    assert PARSER.parse("tìm đúng xe tải màu trắng", NOW).filters.motion is None
    # "đi qua" stays a plain trace question, it does not exclude vehicles that stopped.
    assert PARSER.parse("xe tải màu xanh đi qua giao lộ A rồi đi đâu?", NOW).filters.motion is None
    assert PARSER.parse("có bao nhiêu người đi bộ ở giao lộ A", NOW).intent == "count"


# ---------------------------------------------------------------------------------------- motion state
def _samples(positions: list[float], step_ms: int = 500, size: float = 100.0, y: float = 200.0):
    return [(i * step_ms, x, y, size) for i, x in enumerate(positions)]


def test_motion_state_from_trajectory():
    jitter = [300 + (3 if i % 2 else -3) for i in range(20)]  # parked: a few pixels of detector jitter
    assert motion_of(_samples(jitter))[0] == "stopped"
    assert motion_of(_samples([10 + 60 * i for i in range(10)]))[0] == "moving"  # 1.2 sizes / s
    arrive_stop_leave = [10 + 80 * i for i in range(4)] + [330] * 12 + [330 + 80 * i for i in range(1, 5)]
    motion, still, _ = motion_of(_samples(arrive_stop_leave))
    assert motion == "stop_go" and still >= 5
    assert motion_of(_samples([300, 301, 300]))[0] == "stopped"  # short track, still while visible
    assert motion_of(_samples([300]))[0] is None  # one sighting: unknown
    # a gap (occlusion) is not a stop
    assert motion_of([(0, 0, 0, 100), (500, 60, 0, 100), (9500, 60, 0, 100), (10000, 120, 0, 100)])[0] == "moving"


def test_activities_and_titles():
    assert activity_of("bus", "stopped") == "bus_stop" and activity_of("bus", "stop_go") == "bus_stop"
    assert activity_of("bus", "moving") is None
    assert activity_of("person", "moving", speed=1.3) == "walking"
    assert activity_of("person", "moving", speed=9.0) is None  # too fast to walk: a missed rider
    assert activity_of("person", "stopped") == "standing"
    # stood and walked: labelled by what the person did most of the time
    assert activity_of("person", "stop_go", speed=1.2, still_share=0.7) == "standing"
    assert activity_of("person", "stop_go", speed=1.2, still_share=0.3) == "walking"
    assert activity_of("car", "stopped") is None
    assert result_title("bus", "yellow", None, "stop_go", "bus_stop") == "Xe buýt màu vàng · dừng đón/trả khách"
    assert result_title("car", "white", None, "moving") == "Ô tô màu trắng · đang chuyển động"
    assert result_title("motorcycle", None, None, "stopped") == "Xe máy · đang dừng"
    assert result_title("person", "black", None, "stopped", "waiting_bus") == "Người đứng chờ xe buýt mặc đồ đen"
    assert result_title("person", None, None, "moving", "walking") == "Người đi bộ"
    assert result_title("truck", "white", None) == "Xe tải màu trắng"  # tracks indexed before motion existed


def test_motion_filters_for_vehicles_and_people():
    # vehicles: a stop-and-go bus answers both "đang dừng" and "đang chạy"
    assert _motion_filters(["bus"], "stopped", None) == (["stopped", "stop_go"], [])
    assert _motion_filters(["car"], "moving", None) == (["moving", "stop_go"], [])
    # people: by activity, so "người đi bộ" never lists someone labelled "Người đứng"
    assert _motion_filters(["person"], "moving", None) == ([], ["walking"])
    assert _motion_filters(["person"], "stopped", None) == ([], ["standing", "waiting_bus"])
    assert _motion_filters(["person"], "stopped", "waiting_bus") == ([], ["waiting_bus"])
    assert _motion_filters(["person"], None, None) == ([], [])


def test_aggregator_reports_motion():
    when = datetime(2026, 11, 30, tzinfo=timezone.utc)
    agg = TrackAggregator(timeout_seconds=3, min_frames=2)
    for i in range(12):  # a bus standing at the stop for 5.5 s
        agg.observe("run", "CAM-01", "src", 1, Observation(
            offset_ms=i * 500, event_time=when + timedelta(milliseconds=i * 500), vehicle_type="bus", conf=0.9,
            bbox=(100 + (i % 2), 50, 400, 250), frame_w=640, frame_h=360, quality=0.5, embedding=[1.0, 0.0],
            thumbnail_b64="AA=="))
    (track,) = agg.flush("run")
    assert track.motion == "stopped" and track.activity == "bus_stop" and track.stop_seconds >= 5


def test_riders_and_passengers_are_not_pedestrians():
    motorbike = ("motorcycle", 0.9, (100.0, 150.0, 160.0, 250.0))
    rider = ("person", 0.8, (105.0, 90.0, 155.0, 200.0))  # sits on the motorbike
    bus = ("bus", 0.9, (300.0, 50.0, 600.0, 300.0))
    passenger = ("person", 0.6, (350.0, 80.0, 380.0, 140.0))  # behind a bus window
    pedestrian = ("person", 0.85, (620.0, 100.0, 650.0, 200.0))  # on the pavement next to the bus
    kept = without_riders([motorbike, rider, bus, passenger, pedestrian])
    assert kept == [motorbike, bus, pedestrian]


# ---------------------------------------------------------------------------------------- storage
class _NoLinks:
    def best_previous(self, *_args, **_kwargs):
        return None


def _final(no: int, kind: str, start_s: float, end_s: float, motion: str, activity: str | None) -> FinalTrack:
    base = datetime(2026, 11, 30, 0, 0, tzinfo=timezone.utc)
    return FinalTrack(
        run_id="run1", camera_id="CAM-01", source_id="src", track_no=no, vehicle_type=kind, vehicle_conf=0.9,
        color=None, color_conf=0.0, plate=None, plate_conf=0.0, first_offset_ms=int(start_s * 1000),
        last_offset_ms=int(end_s * 1000), best_offset_ms=int(start_s * 1000), first_time=base + timedelta(seconds=start_s),
        last_time=base + timedelta(seconds=end_s), best_time=base + timedelta(seconds=start_s), frames=10, quality=0.5,
        direction=None, embedding=[1.0, 0.0, 0.0, 0.0], thumbnail_b64=None, path=[], motion=motion,
        stop_seconds=end_s - start_s if motion != "moving" else 0.0, activity=activity,
    )


def test_people_standing_while_a_bus_stops_are_waiting_for_it(tmp_path: Path, settings):
    db = Database(f"sqlite:///{tmp_path / 'motion.db'}")
    db.create_schema()
    sink = TrackSink(db, VectorIndex.connect(":memory:", "tracks", 4), LocalObjectStore(tmp_path / "obj"), _NoLinks(), settings)
    sink.write([
        _final(1, "person", 0, 30, "stopped", "standing"),  # waits, bus arrives at 20 s: written first
        _final(2, "person", 40, 50, "moving", "walking"),  # walks past after the bus left
        _final(3, "bus", 20, 32, "stop_go", "bus_stop"),
        _final(4, "person", 25, 45, "stopped", "standing"),  # written after the bus
        _final(5, "person", 100, 120, "stopped", "standing"),  # no bus around
    ])
    with db.session() as session:
        rows = {r.track_no: r for r in session.query(TrackRow)}
        assert {n: rows[n].activity for n in rows} == {
            1: "waiting_bus", 2: "walking", 3: "bus_stop", 4: "waiting_bus", 5: "standing",
        }
        repo = TrackRepository(session)
        stopped_buses = repo.query(TrackQuery(vehicle_types=["bus"], motions=["stopped", "stop_go"]))
        assert [t.track_no for t in stopped_buses] == [3]
        walking = repo.query(TrackQuery(vehicle_types=["person"], motions=["moving", "stop_go"]))
        assert [t.track_no for t in walking] == [2]


def test_existing_database_gets_the_new_columns(tmp_path: Path):
    url = f"sqlite:///{tmp_path / 'old.db'}"
    engine = create_engine(url)
    with engine.begin() as conn:  # "tracks" as created by the first release (no motion columns)
        conn.execute(text("CREATE TABLE tracks (id VARCHAR(160) PRIMARY KEY, run_id VARCHAR(64), vehicle_type VARCHAR(32))"))
        conn.execute(text("INSERT INTO tracks (id, run_id, vehicle_type) VALUES ('t1', 'r1', 'car')"))
    engine.dispose()
    db = Database(url)
    db.create_schema()
    db.create_schema()  # idempotent
    columns = {c["name"] for c in inspect(db.engine).get_columns("tracks")}
    assert {"motion", "stop_seconds", "activity", "boxes"} <= columns
    with db.engine.connect() as conn:
        assert conn.execute(text("SELECT vehicle_type, motion FROM tracks")).one() == ("car", None)
