"""Stored MP4 -> real durable actor -> search, with broker operations forbidden."""
from __future__ import annotations

import pytest
import time
from sqlalchemy import func, select, text

from fakes import make_engine, write_video
from helpers import add_source, camera, cmd, state
from trafficlens.core.errors import DomainError, ServiceUnavailableError
from trafficlens.db.models import ControlOutboxRow, PipelineStateRow, RunRow, TrackRow
from trafficlens.pipeline.worker import RunWorker
from trafficlens.services.offline import Cancelled, OfflineRunner


class NoBroker:
    def close(self):
        pass

    def publish(self, *args, **kwargs):
        raise AssertionError("Direct Offline must not publish broker messages")

    def flush(self, *args, **kwargs):
        raise AssertionError("Direct Offline must not wait for a broker")


@pytest.fixture
def direct(container, monkeypatch):
    settings = container.ctx.settings
    settings.offline_backend = "direct"
    settings.streaming_enabled = False
    settings.airflow_enabled = True  # A direct job must never depend on the DAG.
    settings.ai_batch_size = 2
    settings.ai_retry_backoff_seconds = 0
    monkeypatch.setattr(container.ctx, "bus", NoBroker())
    return container


def install_actor(container, monkeypatch, engine=None):
    ctx = container.ctx
    actor = RunWorker(ctx.settings, ctx.db, engine or make_engine(), ctx.store, ctx.vectors, NoBroker())
    monkeypatch.setattr(ctx.ai, "process_pipeline", actor.process, raising=False)
    return actor


def enqueue(client, container, tmp_path, name="cam1.mp4", camera_id="CAM-01"):
    path = write_video(tmp_path / name, seconds=3)
    response = client.post("/api/videos", files=[("files", (name, path.read_bytes(), "video/mp4"))])
    assert response.status_code == 201, response.text
    source_id = response.json()["ids"][0]
    cmd(container, {"type": "offline.process", "cameraId": camera_id, "sourceId": source_id})
    return camera(container, camera_id)["playlist"][-1]["id"]


def test_direct_video_becomes_searchable_without_streaming(client, direct, monkeypatch, tmp_path):
    actor = install_actor(direct, monkeypatch)
    run_id = enqueue(client, direct, tmp_path)
    pending = camera(direct, "CAM-01")["playlist"][0]
    assert pending["execution"] == "direct" and pending["status"] == "waiting"
    assert "committed" not in pending["progress"]
    assert OfflineRunner(direct).run_once()
    run = camera(direct, "CAM-01")["playlist"][0]
    assert run["status"] == "played" and run["indexed"] == 3, run
    assert run["progress"].keys() == {"camera", "ai", "indexed"}
    assert all(stage["finished"] and stage["frames"] == 6 for stage in run["progress"].values())
    with direct.ctx.db.session() as session:
        assert session.get(PipelineStateRow, run_id).finished
        assert not session.scalar(select(func.count()).select_from(ControlOutboxRow))
    cmd(direct, {"type": "search.update", "patch": {"query": "xe tải màu trắng"}})
    cmd(direct, {"type": "search.execute", "history": False})
    result = state(direct)["results"][0]
    assert result["playlistId"] == run_id and result["vehicleType"] == "truck"
    assert client.get(result["thumbnailUrl"].replace("http://testserver", "")).status_code == 200
    assert not OfflineRunner(direct).run_once()


def test_new_offline_job_uses_profile_fps_even_for_existing_camera(client, direct, monkeypatch, tmp_path):
    install_actor(direct, monkeypatch)
    assert camera(direct, "CAM-01")["fps"] == 2
    direct.ctx.settings.sample_fps = 5
    enqueue(client, direct, tmp_path)
    assert OfflineRunner(direct).run_once()
    saved = camera(direct, "CAM-01")
    assert saved["fps"] == 5
    assert saved["playlist"][0]["progress"]["indexed"]["frames"] == 15


def test_api_and_ai_restart_continue_the_same_tracker(client, direct, monkeypatch, tmp_path):
    actor = install_actor(direct, monkeypatch)
    baseline = enqueue(client, direct, tmp_path, "cam2.mp4", "CAM-02")
    OfflineRunner(direct).run_once()
    with direct.ctx.db.session() as session:
        expected = [(t.track_no, t.frames) for t in session.scalars(select(TrackRow).where(TrackRow.run_id == baseline))]
    run_id = enqueue(client, direct, tmp_path)

    def interrupted(frames):
        actor.process(frames)
        raise Cancelled()  # API shutdown after a durable ACK, before progress was saved.

    monkeypatch.setattr(direct.ctx.ai, "process_pipeline", interrupted)
    OfflineRunner(direct).run_once()
    with direct.ctx.db.session() as session:
        checkpoint = session.get(PipelineStateRow, run_id)
        assert checkpoint.last_frame == 1 and not checkpoint.finished
    recovered = install_actor(direct, monkeypatch, make_engine())
    sent = []

    def resumed(frames):
        sent.extend(frame["frame_no"] for frame in frames if not frame["final"])
        return recovered.process(frames)

    monkeypatch.setattr(direct.ctx.ai, "process_pipeline", resumed)
    OfflineRunner(direct).run_once()
    assert sent == [2, 3, 4, 5]
    with direct.ctx.db.session() as session:
        tracks = list(session.scalars(select(TrackRow).where(TrackRow.run_id == run_id)))
        assert [(t.track_no, t.frames) for t in tracks] == expected and len(tracks) == 1
    assert camera(direct, "CAM-01")["playlist"][0]["status"] == "played"


def test_lost_http_ack_retries_without_detecting_the_frames_twice(client, direct, monkeypatch, tmp_path):
    actor = install_actor(direct, monkeypatch)
    enqueue(client, direct, tmp_path)
    calls = []

    def lost_ack(frames):
        result = actor.process(frames)
        calls.append(result)
        if len(calls) == 1:
            raise ServiceUnavailableError("Connection closed after commit")
        return result

    monkeypatch.setattr(direct.ctx.ai, "process_pipeline", lost_ack)
    OfflineRunner(direct).run_once()
    assert calls[0]["accepted"] == 2 and calls[1].get("duplicate")
    run = camera(direct, "CAM-01")["playlist"][0]
    assert run["status"] == "played" and run["progress"]["indexed"]["frames"] == 6


def test_recovery_after_final_checkpoint_does_not_process_the_video_again(client, direct, monkeypatch, tmp_path):
    actor = install_actor(direct, monkeypatch)
    run_id = enqueue(client, direct, tmp_path)

    def interrupted_at_eof(frames):
        result = actor.process(frames)
        assert len(frames) <= direct.ctx.settings.ai_batch_size
        if frames[-1]["final"]:
            raise Cancelled()
        return result

    monkeypatch.setattr(direct.ctx.ai, "process_pipeline", interrupted_at_eof)
    OfflineRunner(direct).run_once()
    with direct.ctx.db.session() as session:
        assert session.get(PipelineStateRow, run_id).finished
        assert session.get(RunRow, run_id).status == "processing"
    monkeypatch.setattr(direct.ctx.ai, "process_pipeline", lambda frames: pytest.fail("Already committed EOF"))
    OfflineRunner(direct).run_once()
    assert camera(direct, "CAM-01")["playlist"][0]["status"] == "played"


def test_storage_failure_never_marks_the_video_complete(client, direct, monkeypatch, tmp_path):
    actor = install_actor(direct, monkeypatch)
    run_id = enqueue(client, direct, tmp_path)
    monkeypatch.setattr(actor.sink, "write", lambda tracks: (_ for _ in ()).throw(OSError("storage unavailable")))
    OfflineRunner(direct).run_once()
    run = camera(direct, "CAM-01")["playlist"][0]
    assert run["status"] == "processing" and run["database"]["failed"] == 1
    assert any(stage.get("error") for stage in run["progress"].values())
    with direct.ctx.db.session() as session:
        assert not session.get(PipelineStateRow, run_id).finished
        assert run_id not in direct.search._searchable_runs(session)
    assert not OfflineRunner(direct).run_once()  # A failed video does not spin on the CPU.


def test_detaching_cancels_a_direct_job_and_removes_its_checkpoint(client, direct, monkeypatch, tmp_path):
    actor = install_actor(direct, monkeypatch)
    run_id = enqueue(client, direct, tmp_path)

    def detached(frames):
        result = actor.process(frames)
        cmd(direct, {"type": "queue.remove", "cameraId": "CAM-01", "runId": run_id})
        return result

    monkeypatch.setattr(direct.ctx.ai, "process_pipeline", detached)
    OfflineRunner(direct).run_once()
    with direct.ctx.db.session() as session:
        assert session.get(RunRow, run_id) is None
        assert session.get(PipelineStateRow, run_id) is None
        assert not list(session.scalars(select(TrackRow).where(TrackRow.run_id == run_id)))


def test_offline_mode_reports_only_the_dependencies_it_uses(client, direct, monkeypatch):
    direct.monitor._probes.update(database=True, vectors=True, store=True)
    direct.monitor.worker_health = [{"healthy": True}]
    monkeypatch.setattr(direct.monitor, "probe", lambda: None)
    payload = client.get("/api/pipeline/health").json()
    assert payload["ready"] and payload["checks"].keys() == {"database", "vectors", "store", "workers"}
    assert state(direct)["streamingEnabled"] is False
    assert {node["name"] for node in state(direct)["monitor"]["nodes"]} == {
        "Video Offline", "AI Service", "Vector Database"}
    for command in (
        {"type": "queue.add", "cameraId": "CAM-01", "sourceIds": []},
        {"type": "camera.control", "id": "CAM-01"},
        {"type": "stream.reset", "cameraId": "CAM-01", "runId": "legacy"},
    ):
        with pytest.raises(DomainError, match="chỉ xử lý video Offline"):
            cmd(direct, command)


def test_api_background_worker_picks_up_uploaded_video(client, direct, monkeypatch, tmp_path):
    install_actor(direct, monkeypatch)
    enqueue(client, direct, tmp_path)
    monkeypatch.setattr(direct.monitor, "start", lambda: None)
    direct.start_workers()
    try:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            run = camera(direct, "CAM-01")["playlist"][0]
            if run["status"] == "played":
                break
            assert not any(stage.get("error") for stage in run["progress"].values()), run
            time.sleep(0.05)
        assert run["status"] == "played", run
    finally:
        direct.stop_workers()
        for thread in direct._threads:
            thread.join(timeout=2)


def test_schema_upgrade_preserves_legacy_run_execution(container):
    source_id = add_source(container, "legacy.mp4", 3)
    cmd(container, {"type": "queue.add", "cameraId": "CAM-01", "sourceIds": [source_id]})
    run_id = camera(container, "CAM-01")["playlist"][0]["id"]
    with container.ctx.db.engine.begin() as connection:
        connection.execute(text("ALTER TABLE runs DROP COLUMN execution"))
    container.ctx.db.create_schema(retries=1)
    with container.ctx.db.session() as session:
        run = session.get(RunRow, run_id)
        assert run.execution is None and run.mode == "streaming" and run.status == "waiting"
        assert "committed" in run.progress
