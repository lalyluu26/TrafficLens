"""Image retrieval filters type but treats uncertain colour as missing evidence, not exclusion."""
import base64
import json

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from helpers import add_source, cmd, state
from trafficlens.ai.main import app
from trafficlens.core.errors import DomainError
from trafficlens.core.util import utcnow
from trafficlens.db.models import RunRow, TrackRow
from trafficlens.domain.vocabulary import IMAGE_TYPE_PROMPTS
from trafficlens.infra.ai_client import HttpAiClient


def encode(image):
    ok, data = cv2.imencode(".png", image)
    assert ok
    return base64.b64encode(data.tobytes()).decode()


def sample_image():
    # White car against a larger red background: describe the detected vehicle, not the scene.
    image = np.full((100, 140, 3), (0, 0, 220), dtype=np.uint8)
    image[25:75, 40:100] = 255
    return encode(image)


def car_detector(image):
    return [("car", 0.95, (40, 25, 100, 75))]


def test_search_image_endpoint_describes_object_crop_without_creating_tracks(ai, monkeypatch):
    monkeypatch.setattr(ai.engine.detector, "detect", car_detector)
    monkeypatch.setattr(app.state, "engine", ai.engine, raising=False)
    client = TestClient(app)
    response = client.post("/v1/search/image", json={"imageB64": sample_image()})
    assert response.status_code == 200, response.text
    description = response.json()
    assert description["vehicleType"] == "car" and description["color"] == "white"
    assert description["colorConf"] >= 0.4
    assert len(description["vector"]) == 512
    assert ai.engine._runs == {}
    for invalid in ("!invalid", "", base64.b64encode(b"not an image").decode()):
        assert client.post("/v1/search/image", json={"imageB64": invalid}).status_code == 400


@pytest.mark.parametrize("winner", ["car", "background", "unknown", None])
def test_tight_crop_fallback_accepts_clear_type_and_rejects_background_or_ambiguity(ai, monkeypatch, winner):
    monkeypatch.setattr(ai.engine.detector, "detect", lambda _: [])
    image = np.full((40, 50, 3), 255, dtype=np.uint8)
    vector = ai.engine.image_embedder.embed_images([image])[0]
    matrix = np.stack([-vector] * len(IMAGE_TYPE_PROMPTS))
    if winner is None:
        matrix[:] = vector  # equally plausible classes must not become an arbitrary type filter
    else:
        matrix[list(IMAGE_TYPE_PROMPTS).index(winner)] = vector
    monkeypatch.setattr(ai.engine.image_embedder, "embed_prompts", lambda _: matrix)
    if winner == "car":
        description = ai.describe_image(encode(image))
        assert description["vehicleType"] == "car" and description["color"] == "white"
    else:
        with pytest.raises(ValueError, match="Chưa nhận diện rõ"):
            ai.describe_image(encode(image))


@pytest.fixture
def indexed(container, ai, monkeypatch):
    monkeypatch.setattr(ai.engine.detector, "detect", car_detector)
    source_id = add_source(container, "colours.mp4", 20)
    now = utcnow()
    description = ai.describe_image(sample_image())
    query = np.asarray(description["vector"])
    # The correct white car has LOWER cosine than every incorrect result. Limit=1 verifies
    # that attribute constraints are applied before ANN top-K, rather than after it.
    alternate = query.copy()
    alternate[10] = 0.4
    alternate /= np.linalg.norm(alternate)
    specs = [
        ("black-car", "car", "black", query),
        ("silver-car", "car", "silver", query),
        ("unknown-car", "car", None, query),
        ("white-bike", "motorcycle", "white", query),
        ("white-truck", "truck", "white", query),
        ("white-car", "car", "white", alternate),
    ]
    with container.ctx.db.session() as session:
        session.add(RunRow(id="image-run", camera_id="CAM-01", source_id=source_id,
                          mode="offline", status="played", indexed=20, elapsed=20))
        for i, (track_id, cls, color, _) in enumerate(specs):
            session.add(TrackRow(id=track_id, run_id="image-run", camera_id="CAM-01", source_id=source_id,
                                 track_no=i, vehicle_type=cls, vehicle_conf=0.95, color=color, color_conf=0.9,
                                 first_offset_ms=1000, best_offset_ms=2000, last_offset_ms=3000,
                                 first_time=now, best_time=now, last_time=now, created_at=now))
    for track_id, cls, color, vector in specs:
        container.ctx.vectors.upsert(track_id, vector.tolist(), {
            "run_id": "image-run", "camera_id": "CAM-01", "vehicle_type": cls, "color": color,
        })
    return container


def test_uploaded_white_car_filters_type_before_top_k_and_keeps_unknown_colour(indexed):
    indexed.ctx.settings.search_limit = 1
    cmd(indexed, {"type": "search.update", "patch": {
        "mode": "image", "imageName": "white-car.png", "camera": "CAM-01", "group": False,
    }})
    cmd(indexed, {"type": "search.execute", "imageB64": sample_image()})
    result = state(indexed)
    assert len(result["search"]["snapshotIds"]) == 1
    assert result["search"]["stats"]["byVehicleType"] == {"car": 4}
    # The preparation pool is larger than the final page. Colour cannot discard
    # the correct car just because its classifier was uncertain or mistaken.
    prepared = indexed.search.prepare(sample_image())
    assert set(prepared.image_scores) == {"white-car", "unknown-car", "silver-car", "black-car"}
    assert "imageB64" not in json.dumps(result)


def test_user_selected_bike_overrides_car_and_is_part_of_search_scope(indexed):
    cmd(indexed, {"type": "search.update", "patch": {
        "mode": "image", "imageName": "bike.png", "imageTarget": "motorcycle"}})
    prepared = indexed.search.prepare(sample_image())
    assert set(prepared.image_scores) == {"white-bike"}
    assert prepared.image_color is None
    cmd(indexed, {"type": "search.execute", "imageB64": sample_image()})
    assert state(indexed)["search"]["snapshotIds"] == ["white-bike"]
    cmd(indexed, {"type": "search.update", "patch": {"imageTarget": None}})
    with indexed.ctx.db.session() as session, pytest.raises(DomainError, match="Bộ lọc"):
        indexed.search.execute(session, False, prepared)


def test_target_selects_small_motorcycle_before_larger_car(ai, monkeypatch):
    monkeypatch.setattr(ai.engine.detector,"detect",lambda _: [
        ("car",.91,(0,0,90,90)), ("motorcycle",.38,(95,20,130,70))])
    monkeypatch.setattr(app.state, "engine",ai.engine,raising=False)
    response = TestClient(app).post("/v1/search/image",json={
        "imageB64":sample_image(), "imageTarget":"motorcycle"})
    assert response.status_code == 200
    data = response.json()
    assert data["vehicleType"] == "motorcycle" and data["vehicleConf"] == .38
    assert cv2.imdecode(np.frombuffer(base64.b64decode(data["cropB64"]),np.uint8),1).shape[1] < 50


def test_reference_white_car_filters_type_and_excludes_only_the_reference(indexed):
    cmd(indexed, {"type": "search.update", "patch": {
        "mode": "image", "referenceId": "white-car", "imageName": "reference", "group": False,
    }})
    cmd(indexed, {"type": "search.execute"})
    assert set(state(indexed)["search"]["snapshotIds"]) == {"unknown-car", "silver-car", "black-car"}


def test_stale_vector_attributes_do_not_admit_another_type(indexed):
    with indexed.ctx.db.session() as session:
        session.get(TrackRow, "white-car").vehicle_type = "motorcycle"
    cmd(indexed, {"type": "search.update", "patch": {"mode": "image", "imageName": "white-car.png"}})
    cmd(indexed, {"type": "search.execute", "imageB64": sample_image()})
    assert "white-car" not in state(indexed)["search"]["snapshotIds"]


@pytest.mark.parametrize("case", ["missing", "multiple"])
def test_unclear_image_is_rejected_without_unrestricted_search(client, ai, monkeypatch, case):
    detections = {"missing": [], "multiple": [("car", 0.95, (0, 0, 60, 70)), ("car", 0.95, (70, 0, 130, 70))]}
    monkeypatch.setattr(ai.engine.detector, "detect", lambda _: detections.get(case, car_detector(None)))
    client.post("/api/commands", json={"type": "search.update", "patch": {
        "mode": "image", "imageName": "query.png",
    }})
    response = client.post("/api/commands", json={"type": "search.execute", "imageB64": sample_image()})
    assert response.status_code == 400
    assert not client.get("/api/state").json()["search"]["executed"]


def test_unknown_query_colour_still_searches_the_identified_type(indexed, ai, monkeypatch):
    original = ai.describe_image

    def uncertain(encoded):
        description = original(encoded)
        description.update(color=None, colorConf=0.2)
        return description

    monkeypatch.setattr(ai, "describe_image", uncertain)
    cmd(indexed, {"type": "search.update", "patch": {"mode": "image", "imageName": "uncertain.png", "group": False}})
    cmd(indexed, {"type": "search.execute", "imageB64": sample_image()})
    result = state(indexed)
    assert result["search"]["stats"]["byVehicleType"] == {"car": 4}
    assert "unknown-car" in result["search"]["snapshotIds"]


def test_engine_does_not_reject_a_query_with_clear_type_and_uncertain_colour(ai, monkeypatch):
    monkeypatch.setattr(ai.engine.detector, "detect", car_detector)

    def uncertain(pending):
        pending[0][0]["crop"] = {"embedding": [1.0] * 512, "color": "white", "colorConf": 0.2}

    monkeypatch.setattr(ai.engine, "_describe", uncertain)
    assert ai.describe_image(sample_image())["color"] is None


def test_image_grouping_keeps_different_cars_with_same_attributes(indexed):
    with indexed.ctx.db.session() as session:
        session.get(TrackRow, "silver-car").color = "black"
    cmd(indexed, {"type": "search.update", "patch": {"mode": "image", "imageName": "query.png", "group": True}})
    cmd(indexed, {"type": "search.execute", "imageB64": sample_image()})
    assert {"black-car", "silver-car"}.issubset(state(indexed)["search"]["snapshotIds"])


def test_date_filter_is_applied_before_top_k(indexed):
    from datetime import timedelta
    with indexed.ctx.db.session() as session:
        car = session.get(TrackRow, "white-car")
        car.best_time += timedelta(days=1)
        date = car.best_time.astimezone(indexed.search.tz).strftime("%Y-%m-%d")
    indexed.ctx.settings.search_limit = 1
    indexed.ctx.settings.image_candidate_limit = 1
    cmd(indexed, {"type": "search.update", "patch": {"mode": "image", "imageName": "query.png", "date": date}})
    cmd(indexed, {"type": "search.execute", "imageB64": sample_image()})
    assert state(indexed)["search"]["snapshotIds"] == ["white-car"]


def test_filter_change_during_preparation_requires_a_retry(indexed):
    cmd(indexed, {"type": "search.update", "patch": {"mode": "image", "imageName": "query.png"}})
    prepared = indexed.search.prepare(sample_image())
    cmd(indexed, {"type": "search.update", "patch": {"camera": "CAM-02"}})
    with indexed.ctx.db.session() as session, pytest.raises(DomainError, match="Bộ lọc đã thay đổi"):
        indexed.search.execute(session, False, prepared)


def test_detail_verification_can_promote_same_image_with_unknown_colour(indexed):
    from trafficlens.schemas.state import SearchState
    from trafficlens.services.search_service import PreparedQuery
    from test_appearance import texture

    query = texture(7)
    with indexed.ctx.db.session() as session:
        correct, other = session.get(TrackRow, "white-car"), session.get(TrackRow, "black-car")
        correct.thumbnail_key, other.thumbnail_key = "thumbs/correct.png", "thumbs/other.png"
        for track, image in ((correct, query), (other, texture(19))):
            indexed.ctx.store.put_bytes(track.thumbnail_key, base64.b64decode(encode(image)), "image/png")
        prepared = PreparedQuery("image", "", 0, image_description={"cropB64": encode(query)})
        scores = indexed.search._rerank_image_candidates(session, SearchState(mode="image"), [correct, other],
                                                         {correct.id: 0.8, other.id: 0.82}, prepared)
    assert scores["white-car"] > scores["black-car"]


def test_image_reranking_storage_reads_happen_outside_global_lock(indexed, monkeypatch):
    from test_appearance import texture

    seen = []
    original = indexed.ctx.store.read_bytes
    with indexed.ctx.db.session() as session:
        track = session.get(TrackRow, "white-car")
        track.thumbnail_key = "thumbs/white.png"
        indexed.ctx.store.put_bytes(track.thumbnail_key, base64.b64decode(encode(texture(7))), "image/png")

    def read_bytes(key):
        seen.append(indexed.ctx.lock._is_owned())
        return original(key)

    monkeypatch.setattr(indexed.ctx.store, "read_bytes", read_bytes)
    cmd(indexed, {"type": "search.update", "patch": {"mode": "image", "referenceId": "white-car", "imageName": "reference"}})
    cmd(indexed, {"type": "search.execute"})
    assert seen and not any(seen)


def test_http_ai_client_preserves_uncertain_image_message():
    message = "Chưa xác định rõ màu đối tượng. Chọn ảnh rõ màu thân xe hoặc quần áo."
    ai = HttpAiClient("http://ai", 1)
    ai._client.close()
    with httpx.Client(base_url="http://ai", transport=httpx.MockTransport(
        lambda request: httpx.Response(400, json={"detail": message})
    )) as client:
        ai._client = client
        with pytest.raises(DomainError, match="Chưa xác định rõ màu"):
            ai.describe_image(sample_image())
