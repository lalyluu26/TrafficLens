"""HTTP contract consumed by ``src/services/fastapi.ts``."""

from __future__ import annotations

from fakes import write_video

APPSTATE_KEYS = {"version", "sources", "cameras", "search", "history", "saved", "collections", "ui", "updatedAt"}
SEARCH_KEYS = {"mode", "query", "camera", "date", "start", "end", "sort", "group", "imageName", "referenceId",
               "executed", "snapshotIds", "page"}
UI_KEYS = {"manageTab", "sourceFilter", "cameraFilter", "playlistTab", "collection", "savedFilter", "guideSection"}
CAMERA_KEYS = {"id", "name", "location", "fps", "state", "playlist"}


def test_state_matches_frontend_types(client):
    body = client.get("/api/state").json()
    assert APPSTATE_KEYS <= set(body)
    assert body["version"] == 3
    assert SEARCH_KEYS <= set(body["search"]) and body["search"]["referenceId"] is None
    assert set(body["ui"]) == UI_KEYS
    assert [c["id"] for c in body["cameras"]] == ["CAM-01", "CAM-02", "CAM-03"]
    assert all(set(c) == CAMERA_KEYS for c in body["cameras"])
    assert body["search"]["query"] == "xe tải màu trắng"
    assert {n["name"] for n in body["monitor"]["nodes"]} == {
        "Camera Simulator", "Kafka", "Spark", "AI Service", "Vector Database"}


def test_command_errors_carry_vietnamese_detail(client):
    response = client.post("/api/commands", json={"type": "camera.control", "id": "CAM-02"})
    assert response.status_code == 400
    assert response.json() == {"detail": "Thêm video vào hàng chờ trước."}
    response = client.post("/api/commands", json={"type": "no.such.command"})
    assert response.status_code == 400 and response.json()["detail"].startswith("Lệnh không hợp lệ")
    response = client.post("/api/commands", json={"type": "video.reselect", "id": "x"})
    assert response.json()["detail"] == "FastAPI dùng URL video từ server; không cần chọn lại file."


def test_commands_return_204_and_mutate_state(client):
    response = client.post("/api/commands", json={"type": "ui.update", "patch": {"manageTab": "cameras"}})
    assert response.status_code == 204
    assert client.get("/api/state").json()["ui"]["manageTab"] == "cameras"
    client.post("/api/commands", json={"type": "search.update", "patch": {"referenceId": None, "camera": "CAM-02"}})
    search = client.get("/api/state").json()["search"]
    assert search["camera"] == "CAM-02" and search["referenceId"] is None


def test_upload_validation_and_range_streaming(client, tmp_path):
    bad = client.post("/api/videos", files=[("files", ("note.txt", b"hello", "text/plain"))])
    assert bad.status_code == 400 and bad.json()["detail"] == "Bản mẫu hỗ trợ video MP4."
    broken = client.post("/api/videos", files=[("files", ("broken.mp4", b"not a video", "video/mp4"))])
    assert broken.status_code == 400 and "MP4 H.264" in broken.json()["detail"]
    assert client.get("/api/state").json()["sources"] == []  # all-or-nothing

    path = write_video(tmp_path / "clip.mp4", seconds=2)
    ok = client.post("/api/videos", files=[("files", (path.name, path.read_bytes(), "video/mp4"))])
    assert ok.status_code == 201
    source = client.get("/api/state").json()["sources"][0]
    assert source["name"] == "clip.mp4" and source["size"] == path.stat().st_size and source["duration"] == 2
    url = source["objectUrl"].replace("http://testserver", "")
    partial = client.get(url, headers={"Range": "bytes=0-99"})
    assert partial.status_code == 206 and len(partial.content) == 100
    assert partial.headers["content-range"] == f"bytes 0-99/{path.stat().st_size}"
    full = client.get(url)
    assert full.status_code == 200 and full.content == path.read_bytes()
    assert client.get(url, headers={"Range": f"bytes={10**9}-"}).status_code == 416


def test_image_upload_requires_actual_image(client):
    client.post("/api/commands", json={"type": "search.update", "patch": {"mode": "image", "imageName": "a.png"}})
    response = client.post("/api/commands", json={"type": "search.execute", "history": True})
    assert response.status_code == 400 and "Chọn lại ảnh" in response.json()["detail"]


def test_invalid_image_upload_is_rejected(client):
    import base64

    client.post("/api/commands", json={"type": "search.update", "patch": {"mode": "image", "imageName": "a.png"}})
    for image in ("not base64!", "", base64.b64encode(b"not an image").decode()):
        response = client.post("/api/commands", json={"type": "search.execute", "imageB64": image})
        assert response.status_code == 400
    assert not client.get("/api/state").json()["search"]["executed"]
