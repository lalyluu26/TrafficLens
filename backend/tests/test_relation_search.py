from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from helpers import cmd, state

from trafficlens.db.models import CameraRow, RunRow, SourceRow, TrackRow
from trafficlens.nlq.parser import RuleBasedParser

NOW = datetime(2026, 12, 27, 9, 0, tzinfo=ZoneInfo("Asia/Ho_Chi_Minh"))


def test_relation_parser_splits_anchor_and_target():
    parser = RuleBasedParser({}, ["CAM-01", "CAM-02"])
    p = parser.parse("xe ô tô màu đỏ đi bên cạnh xe ô tô màu trắng", NOW)
    assert p.intent == "search"
    assert p.filters.vehicle_type == ["car"] and p.filters.color == ["red"]
    assert p.semantic_text is None
    assert p.relation is not None
    assert p.relation.type == "next_to"
    assert p.relation.anchor.color == ["red"]
    assert p.relation.target.vehicle_type == ["car"] and p.relation.target.color == ["white"]
    assert any("bên cạnh" in note for note in p.notes)


def _track(tid: str, run_id: str, source_id: str, color: str, cx: float,
           t0: datetime, vehicle_type: str = "car") -> TrackRow:
    path = [[i * 1000, round(cx + i * 0.01, 4), 0.5] for i in range(3)]
    return TrackRow(
        id=tid, run_id=run_id, camera_id="CAM-01", source_id=source_id, track_no=int(tid[-1]),
        vehicle_type=vehicle_type, vehicle_conf=0.9, color=color, color_conf=0.9,
        plate=None, plate_conf=0.0, first_offset_ms=0, last_offset_ms=2000, best_offset_ms=1000,
        first_time=t0, last_time=t0 + timedelta(seconds=2), best_time=t0 + timedelta(seconds=1),
        frames=3, quality=0.8, direction="ltr", motion="moving", stop_seconds=0.0, activity=None,
        thumbnail_key=None, global_id=None, link_score=None, path=path, indexed_at=t0, created_at=t0,
    )


def test_bbox_aware_relation_and_overlap_ratio(container):
    search = container.search
    def pts(path):
        return search._relation_points(path)
    # Hai box cạnh nhau, chồng lên nhau theo trục dọc
    a = pts([[0, 0.40, 0.50, 0.10, 0.10], [1000, 0.40, 0.50, 0.10, 0.10]])
    b = pts([[0, 0.55, 0.50, 0.10, 0.10], [1000, 0.55, 0.50, 0.10, 0.10]])
    assert search._paths_next_to(a, b)
    # Cách xa nhau theo trục ngang
    c = pts([[0, 0.90, 0.50, 0.10, 0.10], [1000, 0.90, 0.50, 0.10, 0.10]])
    assert not search._paths_next_to(a, c)
    # Chỉ gần 1/5 khung -> thấp hơn relation_min_overlap_ratio = 0.25 => loại
    a5 = pts([[i * 1000, 0.40, 0.50, 0.10, 0.10] for i in range(5)])
    b5 = pts([[0, 0.55, 0.50, 0.10, 0.10]] + [[i * 1000, 0.90, 0.50, 0.10, 0.10] for i in range(1, 5)])
    assert not search._paths_next_to(a5, b5)


def test_relation_search_keeps_only_close_anchor(container):
    t0 = datetime(2026, 12, 27, 2, 0, tzinfo=timezone.utc)
    with container.ctx.db.session() as session:
        if session.get(CameraRow, "CAM-01") is None:
            session.add(CameraRow(id="CAM-01", name="Giao lộ A", location="", fps=2, state="ready", seq=1))
        session.add(SourceRow(id="src1", name="cam1.mp4", duration=10, size=1000, scene=0, tags=[],
                              created_at=t0, object_key="videos/src1.mp4"))
        session.flush()
        session.add(RunRow(id="run1", camera_id="CAM-01", source_id="src1", mode="streaming",
                           status="played", elapsed=10, indexed=10, seq=1, start_at=t0))
        session.flush()
        session.add(_track("r_run1_1_1", "run1", "src1", "red", 0.50, t0))
        session.add(_track("r_run1_1_2", "run1", "src1", "white", 0.60, t0))
        session.add(_track("r_run1_1_3", "run1", "src1", "red", 0.10, t0))

    cmd(container, {"type": "search.update", "patch": {
        "mode": "text", "query": "xe ô tô màu đỏ đi bên cạnh xe ô tô màu trắng"}})
    cmd(container, {"type": "search.execute", "history": False})
    s = state(container)
    assert s["search"]["parsed"]["relation"]["type"] == "next_to"
    assert s["search"]["parsed"]["relation"]["target"]["color"] == ["white"]
    ids = s["search"]["snapshotIds"]
    assert ids == ["r_run1_1_1"], ids
