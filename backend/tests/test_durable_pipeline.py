"""Worker recovery, output-intent retries, assignment exclusivity and Airflow mode barrier."""
import pytest
from sqlalchemy import select, delete

from fakes import write_video, make_engine
from helpers import PipelineHarness, camera, cmd, add_source, advance
from trafficlens.core.errors import DomainError
from trafficlens.db.models import PipelineStateRow, TrackRow, RunRow
from trafficlens.pipeline.worker import RunWorker
from trafficlens.services.orchestration import OfflineCoordinator


def frames_for(client, container, bus, tmp_path):
    path = write_video(tmp_path / "cam1.mp4", seconds=4)
    sid = client.post("/api/videos", files=[("files", (path.name, path.read_bytes(), "video/mp4"))]).json()["ids"][0]
    cmd(container, {"type": "offline.process", "cameraId": "CAM-01", "sourceId": sid})
    harness = PipelineHarness(container, bus)
    bus.drain(["tl.control"], "trafficlens-simulator", harness.simulator.handle)
    for player in list(harness.simulator.players.values()):
        player.join(10)
        assert not player.is_alive()
    frames = []
    bus.drain(["tl.frames"], "spark", lambda _t, f: frames.append(f))
    assert frames[-1]["final"]
    return sid, frames


def worker(container, bus):
    ctx = container.ctx
    return RunWorker(ctx.settings, ctx.db, make_engine(), ctx.store, ctx.vectors, bus)


def test_checkpoint_survives_worker_replacement_and_retry(client, container, bus, tmp_path):
    sid, frames = frames_for(client, container, bus, tmp_path)
    first = worker(container, bus)
    first.process(frames[:4])
    replacement = worker(container, bus)
    assert replacement.process(frames[:4])["duplicate"]
    replacement.process(frames[4:])
    replacement.process(frames)
    with container.ctx.db.session() as s:
        checkpoint = s.get(PipelineStateRow, frames[0]["run_id"])
        tracks = list(s.scalars(select(TrackRow)))
        assert checkpoint.finished == 1
        assert len(tracks) == 1
        assert tracks[0].frames == len(frames) - 2  # ByteTrack confirms the object on its second observation
        assert tracks[0].indexed_at is not None
    assert container.ctx.vectors.count() == 1
    cmd(container, {"type": "queue.remove", "cameraId": "CAM-01", "runId": frames[0]["run_id"]})
    assert replacement.process(frames)["stale"]
    assert container.ctx.vectors.count() == 0
    assert container.ctx.store.size(f"videos/{sid}.mp4") > 0
    cmd(container, {"type": "queue.add", "cameraId": "CAM-02", "sourceIds": [sid]})


def test_output_failure_replays_durable_intent_without_retracking(client, container, bus, tmp_path, monkeypatch):
    _, frames = frames_for(client, container, bus, tmp_path)
    actor = worker(container, bus)
    original = container.ctx.store.put_bytes
    monkeypatch.setattr(container.ctx.store, "put_bytes", lambda *args: (_ for _ in ()).throw(OSError("storage unavailable")))
    with pytest.raises(OSError):
        actor.process(frames)
    with container.ctx.db.session() as s:
        assert s.get(PipelineStateRow, frames[0]["run_id"]).finished == 0
    failed = camera(container, "CAM-01")["playlist"][0]
    assert failed["database"]["failed"] == 1
    assert failed["database"]["saved"] == 0
    assert failed["status"] != "played"
    progress = [p for topic, _, p in bus.published if topic == "tl.progress"]
    assert any(p["stage"] == "ai" and p["finished"] for p in progress)
    assert not any(p["stage"] == "indexed" and p["finished"] for p in progress)
    monkeypatch.setattr(container.ctx.store, "put_bytes", original)
    worker(container, bus).process(frames)
    with container.ctx.db.session() as s:
        tracks = list(s.scalars(select(TrackRow)))
        assert len(tracks) == 1 and tracks[0].frames == len(frames) - 2
    summary = camera(container, "CAM-01")["playlist"][0]["database"]
    assert summary == {"saved": 1, "aggregating": 0, "pending": 0, "failed": 0, "error": None}


def test_partial_track_write_retry_keeps_saved_failed_and_aggregating_separate(client, container, bus, tmp_path, monkeypatch):
    import pickle
    from dataclasses import replace
    _, frames = frames_for(client, container, bus, tmp_path)
    actor = worker(container, bus)
    actor.process(frames[:4])
    summary = camera(container, "CAM-01")["playlist"][0]["database"]
    assert summary["aggregating"] == 1 and summary["saved"] == 0
    original = actor.sink.write
    monkeypatch.setattr(actor.sink, "write", lambda tracks: (_ for _ in ()).throw(OSError("offline")))
    with pytest.raises(OSError):
        actor.process(frames[4:])
    rid = frames[0]["run_id"]
    with container.ctx.db.session() as s:
        row = s.get(PipelineStateRow, rid)
        saved = pickle.loads(row.state)
        saved["pending"].append(replace(saved["pending"][0], track_no=999))
        row.state = pickle.dumps(saved)
    calls = []
    def partial(tracks):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("second track failed")
        return original(tracks)
    monkeypatch.setattr(actor.sink, "write", partial)
    with pytest.raises(OSError):
        actor.process(frames)
    summary = camera(container, "CAM-01")["playlist"][0]["database"]
    assert summary["saved"] == 1 and summary["failed"] == 1 and summary["aggregating"] == 0
    replacement = worker(container, bus)
    replacement.process(frames)
    replacement.process(frames)
    summary = camera(container, "CAM-01")["playlist"][0]["database"]
    assert summary["saved"] == 2 and summary["failed"] == 0 and not summary["error"]


def test_frame_gap_never_commits_or_finishes(client, container, bus, tmp_path):
    _, frames = frames_for(client, container, bus, tmp_path)
    with pytest.raises(ValueError, match="Frame gap"):
        worker(container, bus).process(frames[1:])
    with container.ctx.db.session() as s:
        assert s.get(PipelineStateRow, frames[0]["run_id"]) is None


def test_missing_checkpoint_cannot_silently_restart_tracker_from_frame_zero(client, container, bus, tmp_path):
    _, frames = frames_for(client, container, bus, tmp_path)
    worker(container, bus).process(frames[:4])
    with container.ctx.db.session() as s:
        s.execute(delete(PipelineStateRow).where(PipelineStateRow.run_id == frames[0]["run_id"]))
    with pytest.raises(RuntimeError, match="Missing tracking checkpoint"):
        worker(container, bus).process(frames[:4])


def test_source_is_exclusive_across_cameras_modes_and_completion(container):
    sid = add_source(container, "source.mp4", 5)
    cmd(container, {"type": "queue.add", "cameraId": "CAM-01", "sourceIds": [sid]})
    for camera_id in ("CAM-01", "CAM-02"):
        with pytest.raises(DomainError, match="được gán"):
            cmd(container, {"type": "offline.process", "cameraId": camera_id, "sourceId": sid})
        with pytest.raises(DomainError, match="được gán"):
            cmd(container, {"type": "queue.add", "cameraId": camera_id, "sourceIds": [sid]})
    cmd(container, {"type": "camera.control", "id": "CAM-01"})
    run_id = camera(container, "CAM-01")["playlist"][0]["id"]
    advance(container, run_id, "CAM-01", 5, 5)
    with pytest.raises(DomainError, match="được gán"):
        cmd(container, {"type": "queue.add", "cameraId": "CAM-02", "sourceIds": [sid]})


def test_airflow_queues_offline_until_streaming_ends(container):
    container.ctx.settings.airflow_enabled = True
    a, b = add_source(container, "stream.mp4", 5), add_source(container, "offline.mp4", 5)
    cmd(container, {"type": "queue.add", "cameraId": "CAM-01", "sourceIds": [a]})
    cmd(container, {"type": "camera.control", "id": "CAM-01"})
    cmd(container, {"type": "offline.process", "cameraId": "CAM-02", "sourceId": b})
    rid = camera(container, "CAM-02")["playlist"][0]["id"]
    co = OfflineCoordinator(container)
    assert not co.advance([rid])
    assert camera(container, "CAM-02")["playlist"][0]["status"] == "waiting"
    stream = camera(container, "CAM-01")["playlist"][0]["id"]
    advance(container, stream, "CAM-01", 5, 5)
    assert not co.advance([rid])
    assert camera(container, "CAM-02")["playlist"][0]["status"] == "processing"
    assert not co.verify([rid], finalize=True)


def test_airflow_never_finalizes_an_inconsistent_index(client, container, bus, tmp_path):
    _, frames = frames_for(client, container, bus, tmp_path)
    container.ctx.settings.airflow_enabled = True
    worker(container, bus).process(frames)
    rid = frames[0]["run_id"]
    container.ctx.vectors.delete_run(rid)
    # A worker acknowledgement no longer stands in for a Spark commit. Verify
    # store consistency after all stage and commit confirmations have arrived.
    advance(container, rid, "CAM-01", 4, 4)
    with pytest.raises(DomainError, match="Qdrant"):
        OfflineCoordinator(container).verify([rid], finalize=True)
    assert camera(container, "CAM-01")["playlist"][0]["status"] == "processing"


def test_bootstrap_import_is_idempotent_and_detachment_is_respected(container, tmp_path):
    container.ctx.settings.airflow_enabled = True
    container.ctx.settings.dataset_root = tmp_path
    write_video(tmp_path / "bootstrap.mp4", seconds=2)
    config = container.ctx.settings.dataset_config
    config.write_text(config.read_text(encoding="utf-8") + '\noffline:\n  - {file: bootstrap.mp4, camera_id: CAM-01}\n', encoding="utf-8")
    coordinator = OfflineCoordinator(container)
    ids = coordinator.dataset()
    assert len(ids) == 1 and coordinator.dataset() == ids
    assert len(container.state.build().sources) == 1
    cmd(container, {"type": "queue.remove", "cameraId": "CAM-01", "runId": ids[0]})
    assert coordinator.dataset() == []
    assert len(container.state.build().sources) == 1


def test_detaching_waiting_source_does_not_stop_another_live_run(container):
    a, b = add_source(container, "a.mp4", 5), add_source(container, "b.mp4", 5)
    cmd(container, {"type": "queue.add", "cameraId": "CAM-01", "sourceIds": [a, b]})
    cmd(container, {"type": "camera.control", "id": "CAM-01"})
    waiting = camera(container, "CAM-01")["playlist"][1]
    cmd(container, {"type": "queue.remove", "cameraId": "CAM-01", "runId": waiting["id"]})
    assert camera(container, "CAM-01")["state"] == "playing"


def test_delayed_start_control_cannot_restart_a_paused_or_removed_run(container, bus):
    sid = add_source(container, "source.mp4", 5)
    cmd(container, {"type": "queue.add", "cameraId": "CAM-01", "sourceIds": [sid]})
    cmd(container, {"type": "camera.control", "id": "CAM-01"})
    start = next(payload for topic, _, payload in bus.published if topic == "tl.control" and payload["action"] == "start")
    cmd(container, {"type": "camera.control", "id": "CAM-01"})
    simulator = PipelineHarness(container, bus).simulator
    simulator.handle("tl.control", start)
    assert not simulator.players
    cmd(container, {"type": "queue.remove", "cameraId": "CAM-01", "runId": start["run_id"]})
    simulator.handle("tl.control", start)
    assert not simulator.players


def test_legacy_completed_run_is_preserved_without_blocking_new_dag_work(container):
    sid = add_source(container, "legacy.mp4", 5)
    cmd(container, {"type": "offline.process", "cameraId": "CAM-01", "sourceId": sid})
    rid = camera(container, "CAM-01")["playlist"][0]["id"]
    advance(container, rid, "CAM-01", 5, 5)
    assert OfflineCoordinator(container).dataset() == []
    assert camera(container, "CAM-01")["playlist"][0]["status"] == "played"


def test_completed_cancellation_tombstone_reconciles_late_artifacts(client, container, bus, tmp_path):
    _, frames = frames_for(client, container, bus, tmp_path)
    worker(container, bus).process(frames)
    with container.ctx.db.session() as s:
        old = s.scalar(select(TrackRow))
    vector = container.ctx.vectors.vector_of(old.id)
    evidence = container.ctx.store.read_bytes(old.thumbnail_key)
    cmd(container, {"type": "queue.remove", "cameraId": "CAM-01", "runId": old.run_id})
    # Simulate a write already in flight when a DB lease was lost. PostgreSQL FK fences SQL writes;
    # SQLite deliberately permits the orphan here so the reconciliation path is also exercised.
    with container.ctx.db.session() as s:
        s.merge(old)
    container.ctx.vectors.upsert(old.id, vector, {"run_id": old.run_id})
    container.ctx.store.put_bytes(old.thumbnail_key, evidence, "image/jpeg")
    OfflineCoordinator(container).cleanup()
    with container.ctx.db.session() as s:
        assert s.get(TrackRow, old.id) is None
    assert container.ctx.vectors.count() == 0
    with pytest.raises(FileNotFoundError):
        container.ctx.store.read_bytes(old.thumbnail_key)
