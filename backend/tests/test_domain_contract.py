"""Port of ``src/services/mock/pipeline.test.ts``: the backend enforces the same domain contract."""

from __future__ import annotations

import pytest
from helpers import add_source, advance, camera, cmd, state

from trafficlens.core.errors import DomainError
from trafficlens.db.models import TrackRow
from trafficlens.pipeline.messages import ProgressMessage
from trafficlens.simulator.checkpoint import ProducerCheckpoint
from trafficlens.domain.rules import (
    REPROCESS_SAVED,
    REPROCESS_STREAMING,
    RESET_INCOMPLETE,
    RESET_OFFLINE,
    RESET_SAVED,
)


def queue_ids(cam: dict) -> list[str]:
    return [p["id"] for p in cam["playlist"] if p["status"] == "waiting"]


def acknowledge_pause(container, run_id):
    run = next(p for p in camera(container, "CAM-01")["playlist"] if p["id"] == run_id)
    assert run["status"] == "pausing"
    container.controller.apply_progress(ProgressMessage(run_id=run_id, camera_id="CAM-01", stage="camera",
        value=run["elapsed"], control_at=run["progress"]["camera"]["pauseRequestedAt"], paused=True))


def test_enqueue_references_without_autoplay_or_indexing(container):
    sid = add_source(container, "a.mp4", 10)
    cmd(container, {"type": "queue.add", "cameraId": "CAM-01", "sourceIds": [sid, sid]})
    cam = camera(container, "CAM-01")
    assert cam["state"] == "ready"
    assert len(cam["playlist"]) == 1
    run = cam["playlist"][0]
    assert run["status"] == "waiting" and run["indexed"] == 0 and run["startAt"] is None
    assert len(state(container)["sources"]) == 1  # reference only, no copy


def test_control_publishes_start_and_pause(container, bus):
    sid = add_source(container, "a.mp4", 10)
    cmd(container, {"type": "queue.add", "cameraId": "CAM-01", "sourceIds": [sid]})
    cmd(container, {"type": "camera.control", "id": "CAM-01"})
    cam = camera(container, "CAM-01")
    assert cam["state"] == "playing" and cam["playlist"][0]["status"] == "playing"
    cmd(container, {"type": "camera.control", "id": "CAM-01"})
    actions = [p["action"] for t, _k, p in bus.published if t == "tl.control"]
    assert actions == ["start", "pause"]
    assert camera(container, "CAM-01")["state"] == "pausing"
    acknowledge_pause(container, cam["playlist"][0]["id"])
    assert camera(container, "CAM-01")["state"] == "paused"


def test_control_without_queue_is_refused(container):
    with pytest.raises(DomainError, match="Thêm video vào hàng chờ trước."):
        cmd(container, {"type": "camera.control", "id": "CAM-03"})


def test_offline_finishes_without_streaming_and_gates_search(container):
    sid = add_source(container, "off.mp4", 6)
    cmd(container, {"type": "offline.process", "cameraId": "CAM-02", "sourceId": sid})
    run = camera(container, "CAM-02")["playlist"][0]
    assert run["mode"] == "offline" and run["status"] == "processing"
    with container.ctx.db.session() as s:
        assert run["id"] not in container.search._searchable_runs(s)
    advance(container, run["id"], "CAM-02", 6, 6)
    run = camera(container, "CAM-02")["playlist"][0]
    assert run["status"] == "played" and run["elapsed"] == 6
    with container.ctx.db.session() as s:
        assert run["id"] in container.search._searchable_runs(s)
    with pytest.raises(DomainError, match="Video đã được gán"):
        cmd(container, {"type": "offline.process", "cameraId": "CAM-02", "sourceId": sid})


def test_waits_for_ai_before_history_and_next_run(container):
    a, b = add_source(container, "a.mp4", 5), add_source(container, "b.mp4", 4)
    cmd(container, {"type": "queue.add", "cameraId": "CAM-01", "sourceIds": [a, b]})
    cmd(container, {"type": "camera.control", "id": "CAM-01"})
    first, second = (p["id"] for p in camera(container, "CAM-01")["playlist"])
    advance(container, first, "CAM-01", 5, 3)  # playback done, AI still behind
    cam = camera(container, "CAM-01")
    assert cam["playlist"][0]["status"] == "playing"
    assert cam["playlist"][1]["status"] == "waiting"
    advance(container, first, "CAM-01", 5, 5)
    cam = camera(container, "CAM-01")
    assert cam["playlist"][0]["status"] == "played"
    assert cam["playlist"][1]["status"] == "playing"
    advance(container, second, "CAM-01", 4, 4)
    assert camera(container, "CAM-01")["state"] == "finished"


def test_stage_order_never_indexes_unplayed_frames(container):
    sid = add_source(container, "a.mp4", 30)
    cmd(container, {"type": "queue.add", "cameraId": "CAM-01", "sourceIds": [sid]})
    cmd(container, {"type": "camera.control", "id": "CAM-01"})
    run_id = camera(container, "CAM-01")["playlist"][0]["id"]
    advance(container, run_id, "CAM-01", 4, 9)  # out-of-order report from a later stage
    run = camera(container, "CAM-01")["playlist"][0]
    assert run["indexed"] <= run["ai"] <= run["spark"] <= run["kafka"] <= run["elapsed"] == 4


def test_pause_drains_and_resumes_at_same_position(container, bus):
    sid = add_source(container, "a.mp4", 20)
    cmd(container, {"type": "queue.add", "cameraId": "CAM-01", "sourceIds": [sid]})
    cmd(container, {"type": "camera.control", "id": "CAM-01"})
    run_id = camera(container, "CAM-01")["playlist"][0]["id"]
    advance(container, run_id, "CAM-01", 8, 6)
    cmd(container, {"type": "camera.control", "id": "CAM-01"})
    # This counter-only contract test explicitly supplies the simulator ack and
    # seeds the durable producer cursor from its broker acknowledgement snapshot.
    acknowledge_pause(container, run_id)
    advance(container, run_id, "CAM-01", 8, 8)  # received frames keep draining while paused
    run = camera(container, "CAM-01")["playlist"][0]
    assert run["status"] == "paused" and run["elapsed"] == 8 and run["indexed"] == 8
    assert ProducerCheckpoint(container.ctx.db, run_id).position()[0] == 16
    cmd(container, {"type": "camera.control", "id": "CAM-01"})
    start = [p for t, _k, p in bus.published if t == "tl.control" and p["action"] == "start"][-1]
    assert start["from_second"] == 8  # broker cursor, independent of any AI checkpoint


def test_cameras_run_independently(container):
    a, b = add_source(container, "a.mp4", 5), add_source(container, "b.mp4", 5)
    cmd(container, {"type": "queue.add", "cameraId": "CAM-01", "sourceIds": [a]})
    cmd(container, {"type": "queue.add", "cameraId": "CAM-02", "sourceIds": [b]})
    cmd(container, {"type": "camera.control", "id": "CAM-01"})
    cmd(container, {"type": "camera.control", "id": "CAM-02"})
    run_a = camera(container, "CAM-01")["playlist"][0]["id"]
    advance(container, run_a, "CAM-01", 5, 5)
    assert camera(container, "CAM-01")["state"] == "finished"
    assert camera(container, "CAM-02")["state"] == "playing"


def _completed_stream(container, camera_id="CAM-01", duration=4):
    sid = add_source(container, f"{camera_id}.mp4", duration)
    cmd(container, {"type": "queue.add", "cameraId": camera_id, "sourceIds": [sid]})
    cmd(container, {"type": "camera.control", "id": camera_id})
    run_id = camera(container, camera_id)["playlist"][0]["id"]
    advance(container, run_id, camera_id, duration, duration)
    return sid, run_id


def test_reset_only_completed_stream_preserves_offline_and_appends(container):
    sid, run_id = _completed_stream(container)
    other = add_source(container, "other.mp4", 6)
    cmd(container, {"type": "offline.process", "cameraId": "CAM-01", "sourceId": other})
    cmd(container, {"type": "stream.reset", "cameraId": "CAM-01", "runId": run_id})
    cam = camera(container, "CAM-01")
    assert [p["mode"] for p in cam["playlist"]] == ["offline", "streaming"]
    assert cam["playlist"][-1]["status"] == "waiting" and cam["playlist"][-1]["id"] != run_id
    assert cam["state"] == "ready"
    assert any(p["action"] == "stop" and p["run_id"] == run_id for t, _k, p in container.ctx.bus.published if t == "tl.control")


def test_reset_refused_when_saved_reference_exists(container):
    _sid, run_id = _completed_stream(container)
    cmd(container, {"type": "saved.add", "id": f"r_{run_id}_2_1"})
    with pytest.raises(DomainError) as err:
        cmd(container, {"type": "stream.reset", "cameraId": "CAM-01", "runId": run_id})
    assert err.value.message == RESET_SAVED
    assert camera(container, "CAM-01")["playlist"][0]["id"] == run_id


def test_reset_refused_for_waiting_or_offline(container):
    a = add_source(container, "a.mp4", 5)
    cmd(container, {"type": "queue.add", "cameraId": "CAM-01", "sourceIds": [a]})
    b = add_source(container, "b.mp4", 5)
    cmd(container, {"type": "offline.process", "cameraId": "CAM-01", "sourceId": b})
    waiting, offline = camera(container, "CAM-01")["playlist"]
    with pytest.raises(DomainError, match=RESET_INCOMPLETE):
        cmd(container, {"type": "stream.reset", "cameraId": "CAM-01", "runId": waiting["id"]})
    with pytest.raises(DomainError, match=RESET_OFFLINE):
        cmd(container, {"type": "stream.reset", "cameraId": "CAM-01", "runId": offline["id"]})


def _completed_offline(container, camera_id: str = "CAM-02", duration: int = 6) -> tuple[str, str]:
    sid = add_source(container, "off.mp4", duration)
    cmd(container, {"type": "offline.process", "cameraId": camera_id, "sourceId": sid})
    run_id = camera(container, camera_id)["playlist"][0]["id"]
    advance(container, run_id, camera_id, duration, duration)
    return sid, run_id


def test_offline_reprocess_replaces_index_and_restarts_from_zero(container):
    sid, run_id = _completed_offline(container)
    other = add_source(container, "stream.mp4", 5)
    cmd(container, {"type": "queue.add", "cameraId": "CAM-02", "sourceIds": [other]})  # an independent source
    with container.ctx.db.session() as s:  # one indexed vehicle of the old run
        s.add(TrackRow(id=f"r_{run_id}_1_1", run_id=run_id, camera_id="CAM-02", source_id=sid, track_no=1,
                       vehicle_type="car", first_offset_ms=0, last_offset_ms=1000, best_offset_ms=1000,
                       first_time=_t(), last_time=_t(), best_time=_t(), created_at=_t()))
    container.ctx.bus.published.clear()
    cmd(container, {"type": "offline.reprocess", "cameraId": "CAM-02", "runId": run_id})
    cam = camera(container, "CAM-02")
    fresh = cam["playlist"][0]  # same place in the history, before the Streaming run
    assert fresh["mode"] == "offline" and fresh["status"] == "processing" and fresh["id"] != run_id
    assert fresh["indexed"] == 0 and [p["mode"] for p in cam["playlist"]] == ["offline", "streaming"]
    with container.ctx.db.session() as s:
        assert s.get(TrackRow, f"r_{run_id}_1_1") is None  # old index removed
        assert fresh["id"] not in container.search._searchable_runs(s)  # searchable again only once complete
    control = [(p["action"], p["run_id"], p.get("from_second")) for t, _k, p in container.ctx.bus.published if t == "tl.control"]
    assert control == [("stop", run_id, 0), ("start", fresh["id"], 0)]
    advance(container, fresh["id"], "CAM-02", 6, 6)
    assert camera(container, "CAM-02")["playlist"][0]["status"] == "played"


def test_offline_reprocess_recovers_a_stuck_run(container):
    sid = add_source(container, "stuck.mp4", 6)
    cmd(container, {"type": "offline.process", "cameraId": "CAM-03", "sourceId": sid})
    stuck = camera(container, "CAM-03")["playlist"][0]
    assert stuck["status"] == "processing" and stuck["indexed"] == 0  # pipeline was down
    cmd(container, {"type": "offline.reprocess", "cameraId": "CAM-03", "runId": stuck["id"]})
    run = camera(container, "CAM-03")["playlist"][0]
    assert run["status"] == "processing" and run["id"] != stuck["id"]


def test_offline_reprocess_refused_for_streaming_or_saved_results(container):
    _sid, stream_id = _completed_stream(container)
    with pytest.raises(DomainError, match=REPROCESS_STREAMING):
        cmd(container, {"type": "offline.reprocess", "cameraId": "CAM-01", "runId": stream_id})
    _sid, run_id = _completed_offline(container)
    cmd(container, {"type": "saved.add", "id": f"r_{run_id}_2_1"})
    with pytest.raises(DomainError) as err:
        cmd(container, {"type": "offline.reprocess", "cameraId": "CAM-02", "runId": run_id})
    assert err.value.message == REPROCESS_SAVED
    assert camera(container, "CAM-02")["playlist"][0]["id"] == run_id


def _t():
    from datetime import datetime, timezone

    return datetime(2026, 11, 30, tzinfo=timezone.utc)


def test_reorder_and_remove_queue_without_deleting_file(container):
    ids = [add_source(container, f"{i}.mp4", 5) for i in range(3)]
    cmd(container, {"type": "queue.add", "cameraId": "CAM-01", "sourceIds": ids})
    q = queue_ids(camera(container, "CAM-01"))
    cmd(container, {"type": "queue.reorder", "cameraId": "CAM-01", "runId": q[2], "direction": -1})
    assert queue_ids(camera(container, "CAM-01")) == [q[0], q[2], q[1]]
    cmd(container, {"type": "queue.remove", "cameraId": "CAM-01", "runId": q[0]})
    assert queue_ids(camera(container, "CAM-01")) == [q[2], q[1]]
    assert len(state(container)["sources"]) == 3


def test_delete_collection_keeps_saved_results_and_notes(container):
    cmd(container, {"type": "collection.save", "name": "Xe tải", "description": ""})
    col = state(container)["collections"][0]["id"]
    cmd(container, {"type": "saved.add", "id": "r_x_1_1"})
    cmd(container, {"type": "saved.collections", "id": "r_x_1_1", "collectionIds": [col, "missing"]})
    cmd(container, {"type": "saved.note", "id": "r_x_1_1", "note": "  xem lại  "})
    saved = state(container)["saved"][0]
    assert saved["collectionIds"] == [col] and saved["note"] == "xem lại"
    with pytest.raises(DomainError, match="Tên bộ sưu tập đã tồn tại."):
        cmd(container, {"type": "collection.save", "name": "xe tai", "description": ""})
    cmd(container, {"type": "collection.delete", "id": col})
    saved = state(container)["saved"][0]
    assert saved["collectionIds"] == [] and saved["note"] == "xem lại"


def test_search_snapshot_and_history_without_duplicate_on_refresh(container):
    cmd(container, {"type": "search.update", "patch": {"query": "xe tải", "mode": "text"}})
    cmd(container, {"type": "search.execute", "history": True})
    cmd(container, {"type": "search.execute", "history": False})
    s = state(container)
    assert s["search"]["executed"] is True
    assert len(s["history"]) == 1 and s["history"][0]["query"] == "xe tải"
    cmd(container, {"type": "search.update", "patch": {"query": " "}})
    with pytest.raises(DomainError, match="Nhập mô tả cần tìm."):
        cmd(container, {"type": "search.execute", "history": True})
    cmd(container, {"type": "history.delete"})
    assert state(container)["history"] == []


def test_block_source_deletion_while_referenced_and_duplicate_streams(container):
    sid, _run = _completed_stream(container)
    with pytest.raises(DomainError, match="Video còn được tham chiếu."):
        cmd(container, {"type": "video.delete", "id": sid})
    with pytest.raises(DomainError, match="Video đã được gán"):
        cmd(container, {"type": "queue.add", "cameraId": "CAM-01", "sourceIds": [sid]})


def test_camera_lifecycle(container):
    cmd(container, {"type": "camera.create", "input": {"name": " Cầu D ", "location": "Cầu D"}})
    created = state(container)["cameras"][-1]
    assert created["id"] == "CAM-04" and created["name"] == "Cầu D" and created["fps"] == 2
    cmd(container, {"type": "camera.update", "id": "CAM-04", "input": {"name": "Cầu E", "location": ""}})
    assert state(container)["cameras"][-1]["name"] == "Cầu E"
    cmd(container, {"type": "camera.delete", "id": "CAM-04"})
    assert [c["id"] for c in state(container)["cameras"]] == ["CAM-01", "CAM-02", "CAM-03"]
    with pytest.raises(DomainError, match="Nhập tên camera."):
        cmd(container, {"type": "camera.create", "input": {"name": " ", "location": ""}})
