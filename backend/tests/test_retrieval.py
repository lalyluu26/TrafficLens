"""Offline contracts only. Synthetic orthogonal vectors are never quality evidence."""
import base64
import time
from io import BytesIO
from PIL import Image
from trafficlens.retrieval.media import samples
from trafficlens.pipeline.messages import FrameMessage
import sqlite3

import cv2
import numpy as np
import pytest

from helpers import cmd
from trafficlens.core.errors import ServiceUnavailableError
from trafficlens.db.models import KeyframeRow, RetrievalCursor, RunRow, TrackRow
from trafficlens.retrieval.encoders import validate_vector
from trafficlens.retrieval.ranking import fuse, fuse_clip_hits, temporal_join, TemporalWindow
from trafficlens.retrieval.search import TextQuery
from trafficlens.core.util import parse_iso


def video(tmp_path, name="cam1.mp4"):
    path = tmp_path / name
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 96))
    for color in ((20, 20, 220), (220, 40, 20), (255, 255, 255)):
        for _ in range(20):
            writer.write(np.full((96, 160, 3), color, dtype=np.uint8))
    writer.release()
    return path.read_bytes()


def add_run(client, container, data, mode="offline", status="played", indexed=6):
    response = client.post("/api/videos", files={"files": ("cam1.mp4", data, "video/mp4")})
    assert response.status_code == 201, response.text
    source = response.json()["ids"][0]
    with container.ctx.db.session() as session:
        session.add(RunRow(id="run1", source_id=source, camera_id="CAM-01", mode=mode, status=status,
                           indexed=indexed, elapsed=indexed, start_at=parse_iso("2026-11-30T07:00:00+07:00")))
    return source


@pytest.fixture(autouse=True)
def offline_contract(container, monkeypatch):
    def basis(i):
        out = [0.0]*1024
        out[i] = 1.0
        return out

    def image(value):
        with Image.open(BytesIO(base64.b64decode(value))) as img:
            red, _, blue = img.convert("RGB").getpixel((0, 0))
            return basis(2 if min(red, blue)>180 else int(blue > red))

    model = container.search.frames.model()
    monkeypatch.setattr(model, "image", image)
    monkeypatch.setattr(model, "text", lambda text: basis(1 if "xanh" in text else 2 if "trắng" in text else 0))


def index(container):
    frames = container.search.frames
    with container.ctx.db.session() as db:
        from trafficlens.db.models import SourceRow
        run = db.get(RunRow, "run1")
        source = db.get(SourceRow, run.source_id)
    before = frames.model().index.count()
    payload = dict(run_id=run.id, camera_id=run.camera_id, source_id=source.id, mode=run.mode,
                   duration=6, event_time="2026-11-30T00:00:00.000Z", produced_at=time.time(), interval_ms=2000)
    data = container.ctx.store.read_bytes(source.object_key)
    for i, item in enumerate(samples(BytesIO(data), 2000, run.indexed*1000)):
        frame = FrameMessage(**payload, frame_no=i, offset_ms=item.offset_ms, source_frame_no=item.number,
                             pts=item.pts, webp_b64=base64.b64encode(item.data).decode())
        frame.event_time = f"2026-11-30T00:00:0{item.offset_ms//1000}.000Z"
        frames.consume(frame)
    if run.indexed == 6:
        frames.consume(FrameMessage(**payload, frame_no=3, offset_ms=6000, final=True))
    return frames.model().index.count() - before


def search(client, **patch):
    response = client.post("/api/commands", json={"type": "search.update", "patch": patch})
    assert response.status_code == 204, response.text
    response = client.post("/api/commands", json={"type": "search.execute"})
    assert response.status_code == 204, response.text
    return client.get("/api/state").json()


def test_command_and_reference_roundtrip_without_tracks(tmp_path, client, container):
    source = add_run(client, container, video(tmp_path))
    assert index(container) == 3 and index(container) == 0
    info = client.get("/api/search/capabilities").json()
    assert info["frames"] == 3 and info["models"]["dfn5b"]["finished"] == 1
    with container.ctx.db.session() as session:
        assert session.query(TrackRow).count() == 0
    s = search(client, query="cảnh: đèn xanh", group=False)
    assert len(s["search"]["snapshotIds"]) == 3
    first = s["results"][0]
    assert first["sourceId"] == source and first["offset"] == 2 and first["id"] == "r_run1_frame_20"
    assert first["time"] == "2026-11-30T00:00:02.000Z"
    picture = client.get(first["thumbnailUrl"])
    assert picture.status_code == 200 and picture.content[8:12] == b"WEBP"
    cmd(container, {"type": "saved.add", "id": first["id"]})
    s = search(client, query="đỏ => xanh", date="2026-11-30", start="07:00", end="07:00")
    assert s["results"][0]["offset"] == 0 and "0 và 2" in s["search"]["parsed"]["notes"][-1]
    s = search(client, mode="image", referenceId=first["id"], imageName="frame")
    assert first["id"] not in s["search"]["snapshotIds"] and len(s["search"]["snapshotIds"]) == 2
    assert first["id"] in [r["id"] for r in s["results"]]
    s = search(client, camera="CAM-02")
    assert not s["search"]["snapshotIds"]
    s = search(client, camera="all", date="2020-01-01")
    assert not s["search"]["snapshotIds"]
    cmd(container, {"type": "queue.remove", "cameraId": "CAM-01", "runId": "run1"})
    assert client.get(first["thumbnailUrl"]).status_code == 404
    assert container.search.frames.model().index.count() == 0
    assert client.get("/api/search/capabilities").json()["frames"] == 0
    assert client.get("/api/state").json()["search"].get("referenceId") is None


def test_stream_visibility_resume_and_retry(tmp_path, client, container, monkeypatch):
    add_run(client, container, video(tmp_path), "streaming", "playing", 2)
    assert index(container) == 1
    assert client.post("/api/search", json={"query": "đỏ"}).json()["count"] == 1
    with container.ctx.db.session() as session:
        session.get(RunRow, "run1").indexed = 5
    frames = container.search.frames
    with monkeypatch.context() as patch:
        patch.setattr(frames.model().index, "upsert", lambda *args: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            index(container)
        with container.ctx.db.session() as session:
            assert session.query(RetrievalCursor).one().frame_no == 0
            assert session.query(KeyframeRow).count() == 1
    assert index(container) == 2
    result = client.post("/api/search", json={"First_query": "trắng", "top_k": 3}).json()
    assert result["kq"][0]["entity"]["frame_id"] == 40
    assert [r["timestamp_ms"] for r in result["results"]][0] == 4000
    with container.ctx.db.session() as session:
        session.get(RunRow, "run1").mode = "offline"
    assert client.post("/api/search", json={"query": "đỏ"}).json()["count"] == 0


def test_media_clip_image_and_invalid_queries(tmp_path, client, container):
    data = video(tmp_path)
    add_run(client, container, data)
    assert index(container) == 3
    image = client.get("/api/media/thumbnails/r_run1_frame_20").content
    response = client.post("/api/search/media?kind=image&top_k=1", content=image)
    assert response.status_code == 200, response.text
    assert response.json()["results"][0]["frame_id"] == 20
    cmd(container, {"type": "search.update", "patch": {"mode": "image", "imageName": "img.jpg", "group": False}})
    cmd(container, {"type": "search.execute", "imageB64": base64.b64encode(image).decode()})
    state = client.get("/api/state").json()
    assert state["search"]["snapshotIds"][0] == "r_run1_frame_20" and "imageB64" not in str(state)
    response = client.post("/api/search/media?kind=video", content=data)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["query"]["frames"] == 6 and result["query"]["duration_seconds"] == 6
    assert result["count"] == 3 and result["results"][0]["video_score"] > 0.99
    response = client.post("/api/search/media?kind=video&verify=true&top_k=1", content=data)
    alignment = response.json()["results"][0]["alignment"]
    assert alignment["start_seconds"] == 0 and alignment["mean_pixel_squared_error"] == 0
    assert alignment["samples"] == 60 and alignment["end_seconds"] == 6
    for kind in ("video", "image"):
        assert client.post("/api/search/media?kind=" + kind, content=b"broken").status_code == 400
    assert client.post("/api/search/media", content=b"").status_code == 422
    for extra in ({"topk": 0}, {"top_k": 101}, {"query": " "}, {"mode": "temporal"},
                  {"models": ["x", "x"]}, {"weights": {"clip": -1}}, {"unknown": True},
                  {"mode": "temporal", "Next_query": "a", "temporal": {"max_gap_seconds": 0}}):
        assert client.post("/api/search", json={"query": "red", **extra}).status_code == 422
    assert client.post("/api/search", json={"query": "red", "models": ["multilingual"]}).status_code == 503


def test_temporal_and_catalog(tmp_path, client, container):
    source = add_run(client, container, video(tmp_path))
    assert index(container) == 3
    body = {"First_query": "red", "Next_query": "xanh", "mode": "temporal", "topk": 3}
    result = client.post("/api/TextQuery", json=body).json()["kq"][0]
    assert result["entity"]["timestamp_ms"] == 0 and result["temporal"]["next"]["entity"]["timestamp_ms"] == 2000
    assert result["temporal"]["gap_seconds"] == 2
    assert client.post("/api/search", json={**body, "temporal": {"max_gap_seconds": 1}}).json()["count"] == 0
    assert client.post("/api/search", json={"query": "a", "asr": "foo"}).status_code == 503
    path = tmp_path / "catalog.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript("""
          CREATE TABLE meta (key, value);
          INSERT INTO meta VALUES ('schema_version','1');
          CREATE TABLE frames (video_id,frame_id,time);
          CREATE TABLE coverage (video_id,frame_id,kind);
          CREATE TABLE objects (video_id,frame_id,label,count);
          CREATE TABLE ocr (video_id,frame_id,text);
          CREATE TABLE asr (video_id,frame_id,text);
        """)
        db.execute("INSERT INTO frames VALUES (?,20,2)", (source,))
        for kind in ("ocr", "asr", "objects"):
            db.execute("INSERT INTO coverage VALUES (?,20,?)", (source, kind))
        db.execute("INSERT INTO ocr VALUES (?,20,'Đèn xanh')", (source,))
        db.execute("INSERT INTO asr VALUES (?,20,'Trời mưa')", (source,))
        db.execute("INSERT INTO objects VALUES (?,20,'bus',2)", (source,))
    container.ctx.settings.retrieval_catalog = path
    query = {"query": "red", "ocr": "den Xanh", "asr": "mua", "filters": {"objects": {"bus": 2}}}
    response = client.post("/api/search", json=query)
    assert response.status_code == 200, response.text
    assert response.json()["count"] == 1 and response.json()["results"][0]["frame_id"] == 20
    assert client.post("/api/search", json={**query, "asr": "sun"}).json()["count"] == 0


def test_model_contract_fusion_and_missing_pts(tmp_path, client, container, monkeypatch):
    add_run(client, container, video(tmp_path))
    frames = container.search.frames
    assert index(container) == 3
    assert set(frames.models) == {"dfn5b"}
    body = {"query": "xanh", "models": ["clip"], "weights": {"clip": 1}}
    result = client.post("/api/search", json={**body, "collections": ["baseline"], "expand": True}).json()
    assert result["results"][0]["frame_id"] == 20
    assert result["metadata"]["scenes"][0]["fallback"]
    assert client.post("/api/search", json={**body, "collections":["unknown"]}).status_code == 503
    monkeypatch.setattr(frames, "_expand", lambda text: (["đỏ"], {"used": True}))
    assert frames.text_search(TextQuery(**body, expand=True))[1]["scenes"][0]["variant_count"] == 1
    vector = [1.0]+[0.0]*1023
    for bad in ([1.0], [0.0] * 1024, [True] + vector[1:], [float("nan")] + vector[1:]):
        with pytest.raises(ServiceUnavailableError):
            validate_vector(bad, 1024)
    with pytest.raises(ServiceUnavailableError):
        temporal_join([{"entity": {}}], [], TemporalWindow(), 1)
    h = {"id": "a", "score": 1, "entity": {"video_id": "video1", "frame_id": 1}}
    assert fuse({"a": [h, h], "b": []}, {"a": 1, "b": 1}, 1)[0]["score"] == 0
    assert fuse_clip_hits([[h, h], []], 1)[0]["video_score"] == 0.5


def test_websocket_video_and_pixel_options(tmp_path, client, container):
    data = video(tmp_path)
    add_run(client, container, data)
    index(container)
    with client.websocket_connect("/api/ws") as ws:
        ws.send_json({"type":"temporal_query","firstQuery":"đỏ","secondQuery":"xanh","request_id":"q1"})
        reply = ws.receive_json()
        assert reply["request_id"] == "q1" and reply["results"][0]["temporal"]["gap_seconds"] == 2
    cmd(container, {"type":"search.update","patch":{"mode":"video","imageName":"clip.mp4",
                                                    "options":{"pixel":True,"verify":True}}})
    assert client.post("/api/commands/media", content=data).status_code == 204
    result = client.get("/api/state").json()["results"][0]
    assert result["alignmentStart"] == 0 and result["alignmentError"] == 0
    assert result["pixelMse"] >= 0


def test_capacity_follows_durable_cursor_on_resume(tmp_path, client, container):
    from trafficlens.simulator.checkpoint import ProducerCheckpoint
    add_run(client, container, video(tmp_path), mode="streaming", status="playing", indexed=2)
    cp = ProducerCheckpoint(container.ctx.db, "run1")
    assert cp.has_capacity(3, 4)
    assert not cp.has_capacity(4, 4)
    assert cp.has_capacity(4, 0)
    assert index(container) == 1
    resumed = ProducerCheckpoint(container.ctx.db, "run1")
    assert resumed.has_capacity(4, 4)
    assert not resumed.has_capacity(5, 4)


def test_waiting_camera_is_interruptible(container, monkeypatch):
    from types import SimpleNamespace
    from trafficlens.pipeline.messages import ControlMessage
    from trafficlens.simulator.player import VirtualCameraPlayer
    camera = ControlMessage(action="start", run_id="r", camera_id="C")
    cp = SimpleNamespace(has_capacity=lambda sequence, limit: False)
    player = VirtualCameraPlayer(camera, container.ctx.settings, None, None, None, cp)
    monkeypatch.setattr(player.stop_event, "wait", lambda _: player.stop())
    assert not player._wait_for_capacity(4)
    assert not player._acks
