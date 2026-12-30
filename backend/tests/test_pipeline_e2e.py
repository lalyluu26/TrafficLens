"""Upload video → virtual camera → Kafka (in-memory) → Spark batch processor → AI → index → search/trace."""

from __future__ import annotations

from pathlib import Path
import base64

import cv2
import numpy as np

from fakes import write_video
from helpers import PipelineHarness, camera, cmd, state


def upload(client, paths: list[Path]) -> list[str]:
    files = [("files", (p.name, p.read_bytes(), "video/mp4")) for p in paths]
    response = client.post("/api/videos", files=files)
    assert response.status_code == 201, response.text
    return response.json()["ids"]


def test_offline_upload_to_search_and_cross_camera_trace(client, container, bus, tmp_path):
    videos = [write_video(tmp_path / f"cam{i}.mp4", seconds=4) for i in (1, 2, 3)]
    ids = upload(client, videos)
    s = state(container)
    assert [v["name"] for v in s["sources"]] == ["cam1.mp4", "cam2.mp4", "cam3.mp4"]
    assert s["sources"][0]["local"] is True and s["sources"][0]["objectUrl"].endswith(f"/media/videos/{ids[0]}")
    assert s["sources"][0]["recordedAt"].startswith("2026-11-30T00:00:00")
    assert s["sources"][0]["duration"] == 4

    harness = PipelineHarness(container, bus)
    for cam_id, source_id in zip(("CAM-01", "CAM-02", "CAM-03"), ids):
        cmd(container, {"type": "offline.process", "cameraId": cam_id, "sourceId": source_id})
        harness.pump()  # sequential, so CAM-01's track exists when CAM-02's is linked

    for cam_id in ("CAM-01", "CAM-02", "CAM-03"):
        run = camera(container, cam_id)["playlist"][0]
        assert run["status"] == "played" and run["indexed"] == 4, run

    # Natural-language search: attribute pre-filter (truck, white) + camera from the gazetteer.
    cmd(container, {"type": "search.update", "patch": {"mode": "text", "query": "xe tải màu trắng ở ngã tư Hàng Xanh"}})
    cmd(container, {"type": "search.execute", "history": True})
    s = state(container)
    parsed = s["search"]["parsed"]
    assert parsed["filters"]["vehicleType"] == ["truck"] and parsed["filters"]["cameras"] == ["CAM-01"]
    assert parsed["filters"]["color"] == ["white"]
    assert len(s["search"]["snapshotIds"]) == 1
    result = next(r for r in s["results"] if r["id"] == s["search"]["snapshotIds"][0])
    assert result["id"].startswith(f"r_{camera(container, 'CAM-01')['playlist'][0]['id']}_")
    assert result["cameraId"] == "CAM-01" and result["vehicleType"] == "truck" and result["color"] == "white"
    # The box crosses the frame left → right: motion state measured on the real ByteTrack trajectory.
    assert result["motion"] == "moving" and result.get("activity") is None
    assert result["title"] == "Xe tải màu trắng · đang chuyển động"
    assert result["time"].startswith("2026-11-30T00:00:0")  # event time = recorded_at + offset
    thumb = client.get(result["thumbnailUrl"].replace("http://testserver", ""))
    assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg"
    boxes_url = result["boxesUrl"].replace("http://testserver", "")
    response = client.get(boxes_url)
    assert response.status_code == 200
    samples = response.json()["samples"]
    assert len(samples) >= 2 and samples[0][0] < samples[-1][0]
    assert all(0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1 for _, x1, y1, x2, y2 in samples)
    assert samples[0][1] < samples[-1][1]  # moving left to right, in original-video time
    assert any(sample[0] == result["offset"] * 1000 for sample in samples)
    assert "boxes" not in result and "samples" not in result  # polling stays small

    from trafficlens.db.models import TrackRow
    with container.ctx.db.session() as session:
        session.get(TrackRow, result["id"]).boxes = None  # existing result before this feature
    assert client.get(boxes_url).json() == {"samples": []}
    assert client.get("/api/media/tracks/missing/boxes").status_code == 404

    # Online MTMC linking gave the three sightings one global identity.
    globals_ = {r["globalId"] for r in s["results"]}
    assert len(globals_) == 1

    # "... rồi đi đâu?" → trace intent → route over the three cameras.
    cmd(container, {"type": "search.update", "patch": {"query": "xe tải màu trắng qua Hàng Xanh ngày 30/11/2026 rồi đi đâu"}})
    cmd(container, {"type": "search.execute", "history": False})
    s = state(container)
    assert s["search"]["parsed"]["intent"] == "trace"
    trace = s["trace"]
    assert trace["status"] == "done" and trace["method"] == "global_id"
    assert [step["cameraId"] for step in trace["steps"]] == ["CAM-01", "CAM-02", "CAM-03"]
    assert {step["resultId"] for step in trace["steps"]} <= {r["id"] for r in s["results"]}

    # Count intent → statistics.
    cmd(container, {"type": "search.update", "patch": {"query": "có bao nhiêu xe tải"}})
    cmd(container, {"type": "search.execute", "history": False})
    stats = state(container)["search"]["stats"]
    assert stats["total"] == 3 and stats["byCamera"] == {"CAM-01": 1, "CAM-02": 1, "CAM-03": 1}

    # Motion filter: the three trucks crossed the frame, none of them stood still.
    for query, total in (("có bao nhiêu xe tải đang chuyển động", 3), ("có bao nhiêu xe tải đang dừng", 0)):
        cmd(container, {"type": "search.update", "patch": {"query": query}})
        cmd(container, {"type": "search.execute", "history": False})
        assert state(container)["search"]["stats"]["total"] == total, query

    # "Tìm cảnh tương tự" from a result uses its appearance vector.
    cmd(container, {"type": "search.update", "patch": {"mode": "image", "referenceId": result["id"], "imageName": "ref"}})
    cmd(container, {"type": "search.execute", "history": False})
    similar = state(container)["search"]["snapshotIds"]
    assert result["id"] not in similar and len(similar) == 2

    # Uploaded pixels use the same image embedder and Qdrant index as pipeline crops.
    ok, encoded = cv2.imencode(".png", np.full((80, 150, 3), 255, dtype=np.uint8))
    assert ok
    image_b64 = base64.b64encode(encoded.tobytes()).decode()
    cmd(container, {"type": "search.update", "patch": {
        "mode": "image", "referenceId": None, "imageName": "white.png", "camera": "CAM-02",
    }})
    response = client.post("/api/commands", json={"type": "search.execute", "history": True, "imageB64": image_b64})
    assert response.status_code == 204, response.text
    uploaded = state(container)
    matches = [r for r in uploaded["results"] if r["id"] in uploaded["search"]["snapshotIds"]]
    assert len(matches) == 1 and matches[0]["cameraId"] == "CAM-02"
    assert matches[0]["score"] > 0.99
    assert uploaded["history"][0]["imageName"] == "white.png"
    assert "imageB64" not in str(uploaded)
    cmd(container, {"type": "search.update", "patch": {"date": "2020-01-01"}})
    assert client.post("/api/commands", json={"type": "search.execute", "imageB64": image_b64}).status_code == 204
    assert state(container)["search"]["snapshotIds"] == []


def test_trace_by_expansion_without_global_ids(client, container, bus, tmp_path):
    ids = upload(client, [write_video(tmp_path / f"cam{i}.mp4", seconds=4) for i in (1, 2)])
    harness = PipelineHarness(container, bus)
    for cam_id, source_id in zip(("CAM-01", "CAM-02"), ids):
        cmd(container, {"type": "offline.process", "cameraId": cam_id, "sourceId": source_id})
        harness.pump()
    from trafficlens.db.models import TrackRow

    with container.ctx.db.session() as s:  # forget online links: force topology expansion
        for row in s.query(TrackRow):
            row.global_id = None
        seed = s.query(TrackRow).filter(TrackRow.camera_id == "CAM-01").one().id
    cmd(container, {"type": "trace.start", "resultId": seed})
    trace = state(container)["trace"]
    assert trace["method"] == "expansion"
    assert [step["cameraId"] for step in trace["steps"]] == ["CAM-01", "CAM-02"]
    assert trace["steps"][1]["method"] == "reid"
    cmd(container, {"type": "trace.clear"})
    assert "trace" not in state(container)


def test_streaming_run_plays_in_real_time_and_reset_purges_index(client, container, bus, tmp_path):
    (source_id,) = upload(client, [write_video(tmp_path / "cam1.mp4", seconds=3)])
    cmd(container, {"type": "queue.add", "cameraId": "CAM-01", "sourceIds": [source_id]})
    cmd(container, {"type": "camera.control", "id": "CAM-01"})
    PipelineHarness(container, bus).pump(timeout=20)
    cam = camera(container, "CAM-01")
    run = cam["playlist"][0]
    assert run["status"] == "played" and run["elapsed"] == 3 and run["indexed"] == 3
    assert run["kafka"] == run["spark"] == run["ai"] == 3
    assert cam["state"] == "finished"
    assert container.ctx.vectors.count() == 1
    monitor = state(container)["monitor"]
    assert monitor["tracksIndexed"] == 1 and sum(monitor["ingestRate"]) > 0

    cmd(container, {"type": "stream.reset", "cameraId": "CAM-01", "runId": run["id"]})
    assert container.ctx.vectors.count() == 0
    cam = camera(container, "CAM-01")
    assert cam["playlist"][0]["status"] == "waiting" and cam["state"] == "ready"
    assert state(container)["monitor"]["tracksIndexed"] == 0


def test_offline_reprocess_replaces_the_index_through_the_real_pipeline(client, container, bus, tmp_path):
    (source_id,) = upload(client, [write_video(tmp_path / "cam1.mp4", seconds=3)])
    cmd(container, {"type": "offline.process", "cameraId": "CAM-01", "sourceId": source_id})
    harness = PipelineHarness(container, bus)
    harness.pump()
    old = camera(container, "CAM-01")["playlist"][0]
    assert old["status"] == "played" and container.ctx.vectors.count() == 1

    cmd(container, {"type": "offline.reprocess", "cameraId": "CAM-01", "runId": old["id"]})
    assert container.ctx.vectors.count() == 0 and state(container)["monitor"]["tracksIndexed"] == 0
    harness.pump()
    new = camera(container, "CAM-01")["playlist"][0]
    assert new["id"] != old["id"] and new["status"] == "played" and new["indexed"] == 3
    cmd(container, {"type": "search.update", "patch": {"mode": "text", "query": "xe tải đang chuyển động"}})
    cmd(container, {"type": "search.execute", "history": False})
    (result_id,) = state(container)["search"]["snapshotIds"]
    assert result_id.startswith(f"r_{new['id']}_")  # only the new run's vehicle, re-detected by the AI
