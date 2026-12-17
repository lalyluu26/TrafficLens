"""Progress measures successful work, including reordered delivery and replay."""
from helpers import add_source, camera, cmd
from trafficlens.pipeline.messages import ProgressMessage


def started(container):
    sid = add_source(container, "progress.mp4", 4)
    cmd(container, {"type": "queue.add", "cameraId": "CAM-01", "sourceIds": [sid]})
    cmd(container, {"type": "camera.control", "id": "CAM-01"})
    return camera(container, "CAM-01")["playlist"][0]["id"]


def send(container, rid, stage, **kwargs):
    container.controller.apply_progress(ProgressMessage(
        run_id=rid, camera_id="CAM-01", stage=stage, value=4, **kwargs))


def test_reordered_stage_watermarks_are_not_lost(container):
    rid = started(container)
    for stage in ("indexed", "ai", "spark", "kafka"):
        send(container, rid, stage, total_frames=8, finished=True)
    run = camera(container, "CAM-01")["playlist"][0]
    assert run["indexed"] == 0 and run["status"] == "playing"
    send(container, rid, "camera", total_frames=8, finished=True)
    send(container, rid, "committed", total_frames=8, finished=True)
    run = camera(container, "CAM-01")["playlist"][0]
    assert run["status"] == "played"
    assert [run[s] for s in ("elapsed", "kafka", "spark", "ai", "indexed")] == [4] * 5


def test_duration_and_error_cannot_complete_a_run(container):
    rid = started(container)
    for stage in ("camera", "kafka", "spark", "ai"):
        send(container, rid, stage, total_frames=8, finished=True)
    send(container, rid, "indexed", total_frames=8)
    assert camera(container, "CAM-01")["playlist"][0]["status"] == "playing"
    send(container, rid, "indexed", total_frames=99, finished=True, error="write failed")
    run = camera(container, "CAM-01")["playlist"][0]
    assert run["status"] == "playing"
    assert run["progress"]["indexed"]["frames"] == 8
    assert run["progress"]["indexed"]["error"] == "write failed"
    send(container, rid, "indexed", total_frames=8, finished=True)
    send(container, rid, "committed", total_frames=8, finished=True)
    assert camera(container, "CAM-01")["playlist"][0]["status"] == "played"


def test_retry_with_new_timestamp_does_not_double_count_metrics(container, monkeypatch):
    rid = started(container)
    deltas = []
    monkeypatch.setattr(container.ctx.metrics, "record_stage", lambda stage, frames, *args, **kw: deltas.append(frames))
    for at, total in ((100, 4), (101, 4), (102, 8), (103, 4)):
        send(container, rid, "kafka", total_frames=total, frames=4, at=at)
    assert camera(container, "CAM-01")["playlist"][0]["progress"]["kafka"]["frames"] == 8
    assert sum(deltas) == 8


def test_stale_removed_run_and_wrong_camera_do_not_record_metrics(container, monkeypatch):
    rid = started(container)
    recorded = []
    monkeypatch.setattr(container.ctx.metrics, "record_stage", lambda *args, **kw: recorded.append(args))
    container.controller.apply_progress(ProgressMessage(run_id=rid, camera_id="CAM-02", stage="kafka", value=4, total_frames=8))
    cmd(container, {"type": "queue.remove", "cameraId": "CAM-01", "runId": rid})
    send(container, rid, "kafka", total_frames=8)
    assert not recorded


def test_finished_messages_wait_for_durable_checkpoint(container):
    from trafficlens.core.util import utcnow
    from trafficlens.db.models import PipelineStateRow
    rid = started(container)
    with container.ctx.db.session() as s:
        s.add(PipelineStateRow(run_id=rid, state=b"unused", last_frame=7, finished=0, updated_at=utcnow()))
    for stage in ("camera", "kafka", "spark", "ai", "indexed"):
        send(container, rid, stage, total_frames=8, finished=True)
    assert camera(container, "CAM-01")["playlist"][0]["status"] == "playing"
    with container.ctx.db.session() as s:
        s.get(PipelineStateRow, rid).finished = 1
    send(container, rid, "indexed", total_frames=8, finished=True)
    send(container, rid, "committed", total_frames=8, finished=True)
    assert camera(container, "CAM-01")["playlist"][0]["status"] == "played"


def test_kafka_ack_gap_cannot_report_success_or_finish(settings, bus, monkeypatch):
    from trafficlens.pipeline.messages import ControlMessage, FrameMessage
    from trafficlens.simulator.player import VirtualCameraPlayer
    callbacks = []
    original = bus.publish
    def publish(topic, key, payload, on_delivery=None):
        if topic == settings.topic_frames:
            callbacks.append(on_delivery)
        else:
            original(topic, key, payload, on_delivery)
    monkeypatch.setattr(bus, "publish", publish)
    player = VirtualCameraPlayer(ControlMessage(action="start", run_id="r", camera_id="c", duration=4),
                                 settings, bus, None, lambda _: None)
    for no in range(3):
        player._frame(FrameMessage(run_id="r", camera_id="c", source_id="s", mode="streaming",
                                   frame_no=no, offset_ms=no * 500, event_time="2026-01-01T00:00:00Z",
                                   produced_at=1, final=no == 2, duration=4))
    callbacks[1](True)
    callbacks[0](False)
    callbacks[2](True)
    progress = [p for topic, _, p in bus.published if topic == settings.topic_progress]
    assert progress and all(not p["finished"] for p in progress)
    assert all(p["total_frames"] is None for p in progress)
    callbacks[0](True)
    last = bus.published[-1][2]
    assert last["total_frames"] == 2 and last["finished"] and not last["error"]
