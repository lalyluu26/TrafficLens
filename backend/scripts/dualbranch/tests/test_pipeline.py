"""Video file → detection → tracks with boxes → car_vecs / moto_vecs → "xe máy đỏ cạnh ô tô xanh" → pair and evidence."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
import scene
from helpers import PipelineHarness, advance, cmd, state
from sqlalchemy import select

from dualbranch_overlay.store import CLIP, TrackBoxesRow, unpack_boxes
from trafficlens.db.models import TrackRow
from trafficlens.pipeline.worker import RunWorker

STREET = [
    scene.Painted("blue", 100, 150, 180, 90, speed=45),  # a blue car …
    scene.Painted("red", 170, 236, 60, 90, speed=45, rider=True),  # … and a red motorbike in the next lane
    scene.Painted("red", 780, 400, 60, 90, speed=-25),  # another red motorbike, far from every car
    scene.Painted("white", 620, 40, 180, 80, speed=-25),  # and a white car on the other side of the road
]


def index(client, container, bus, path, camera="CAM-01") -> str:
    response = client.post("/api/videos", files=[("files", (path.name, path.read_bytes(), "video/mp4"))])
    assert response.status_code == 201, response.text
    cmd(container, {"type": "offline.process", "cameraId": camera, "sourceId": response.json()["ids"][0]})
    PipelineHarness(container, bus).pump()
    return next(c for c in state(container)["cameras"] if c["id"] == camera)["playlist"][-1]["id"]


def ask(container, question, **form) -> dict:
    # group=False: "Gộp các khung hình gần nhau" would merge the two red motorbikes, as in every other search
    cmd(container, {"type": "search.update", "patch": {"mode": "text", "query": question, "group": False, **form}})
    cmd(container, {"type": "search.execute", "history": False})
    s = state(container)
    by_id = {r["id"]: r for r in s["results"]}
    return {**s["search"], "results": [by_id[i] for i in s["search"]["snapshotIds"]]}


def tracks_of(container) -> dict[str, TrackRow]:
    with container.ctx.db.session() as s:
        return {f"{t.color} {t.vehicle_type} {'left' if t.path[0][1] < 0.45 else 'right'}": t for t in s.scalars(select(TrackRow))}


@pytest.fixture
def street(client, container, bus, tmp_path):
    index(client, container, bus, scene.write(tmp_path / "cam1.mp4", STREET, seconds=8))
    return container


def test_tracks_keep_boxes_turn_and_branch_vectors(street):
    tracks = tracks_of(street)
    assert set(tracks) == {"blue car left", "red motorcycle left", "red motorcycle right", "white car right"}
    with street.ctx.db.session() as s:
        rows = {r.track_id: r for r in s.scalars(select(TrackBoxesRow))}
    assert set(rows) == {t.id for t in tracks.values()}
    t, boxes = unpack_boxes(rows[tracks["blue car left"].id].boxes, *scene.SIZE)
    expected = np.array([STREET[0].at(ms / 1000) for ms in t])
    assert np.abs(boxes - expected).max() < 6  # codec blur and rounding
    assert rows[tracks["blue car left"].id].turn == "straight"

    index = street.ctx.vectors.dual
    sizes = {branch: index.client.count(name).count for branch, name in index.collections.items()}
    assert sizes["car"] >= 2 and sizes["moto"] >= 2
    points, _ = index.client.scroll(index.collections["moto"], limit=100, with_payload=True)
    ridden = {p.payload["track_id"] for p in points if p.payload["rider"]}
    assert ridden == {tracks["red motorcycle left"].id}  # the crop shows the rider too


def test_pair_question(street, client, monkeypatch):
    tracks = tracks_of(street)
    found = ask(street, "xe máy đỏ cạnh ô tô xanh")
    assert [r["id"] for r in found["results"]] == [tracks["red motorcycle left"].id]
    (card,) = found["results"]
    assert card["title"].endswith("cạnh ô tô màu xanh dương") and card["title"].startswith("Xe máy màu đỏ")
    assert any(n.startswith("Quan hệ: “xe máy đỏ” — cạnh — “ô tô xanh”") for n in found["parsed"]["notes"])
    assert found["parsed"]["filters"]["vehicleType"] == ["motorcycle"] and found["stats"]["total"] == 1

    pairs = client.get("/api/dual/pairs").json()
    (pair,) = pairs["results"]
    assert pairs["noAnchor"] is False and pairs["relation"]["type"] == "cạnh"
    assert pair["subject"]["trackId"] == tracks["red motorcycle left"].id and pair["anchor"]["trackId"] == tracks["blue car left"].id
    assert pair["cameraId"] == "CAM-01" and abs(pair["subject"]["offsetMs"] - pair["anchor"]["offsetMs"]) <= 1500
    assert card["offset"] == pair["subject"]["offsetMs"] / 1000 and card["time"] == pair["time"]

    # Existing dualbranch results work even without the newly introduced core box column.
    with street.ctx.db.session() as session:
        session.get(TrackRow, card["id"]).boxes = None
        stored = session.get(TrackBoxesRow, card["id"])
        times, coords = unpack_boxes(stored.boxes, 1, 1)
    boxes = client.get(card["boxesUrl"].replace("http://testserver", ""))
    assert boxes.status_code == 200
    samples = np.asarray(boxes.json()["samples"])
    # Consistent detections survive even when playback adds samples on either side.
    assert np.all(np.diff(samples[:, 0]) > 0)
    stored_samples = samples[np.isin(samples[:, 0], times)]
    assert np.array_equal(stored_samples[:, 0], times)
    assert np.allclose(stored_samples[:, 1:], coords)
    duration = next(v["duration"] for v in state(street)["sources"] if v["id"] == card["sourceId"])
    assert np.all(samples[:, 0] < duration * 1000)
    assert np.all((samples[:, 1:] >= 0) & (samples[:, 1:] <= 1))

    from trafficlens.services import playback

    def unexpected_decode(*args, **kwargs):
        raise AssertionError("An unchanged trajectory should reuse its completed video analysis")

    with monkeypatch.context() as cache_check:
        cache_check.setattr(playback, "extend_boxes", unexpected_decode)
        repeated = client.get(card["boxesUrl"].replace("http://testserver", ""))
        assert repeated.json() == boxes.json()

    image = client.get(card["thumbnailUrl"].replace("http://testserver", ""))
    assert image.status_code == 200 and image.headers["content-type"] == "image/jpeg"
    picture = cv2.imdecode(np.frombuffer(image.content, np.uint8), cv2.IMREAD_COLOR)
    assert picture.shape == (360, 640, 3)
    blue, red = ((np.abs(picture[:, :, ::-1].astype(int) - scene.RGB[c]).max(axis=2) < 40).sum() for c in ("blue", "red"))
    assert blue > 2000 and red > 500  # both objects are in the picture

    # a question about one object clears the pairs and shows the ordinary card again
    plain = ask(street, "xe máy đỏ")
    assert len(plain["results"]) == 2 and all("cạnh" not in r["title"] for r in plain["results"])
    assert client.get("/api/dual/pairs").json()["results"] == []


def test_other_side_of_the_relation_and_no_anchor(street, client):
    tracks = tracks_of(street)
    assert [r["id"] for r in ask(street, "ô tô xanh có xe máy đỏ bên cạnh")["results"]] == [tracks["blue car left"].id]

    nobody = ask(street, "xe máy đỏ cạnh ô tô trắng")  # both exist, never side by side
    assert {r["id"] for r in nobody["results"]} == {tracks["red motorcycle left"].id, tracks["red motorcycle right"].id}
    assert any("no_anchor" in n for n in nobody["parsed"]["notes"])
    assert all("cạnh" not in r["title"] for r in nobody["results"])
    assert client.get("/api/dual/pairs").json()["noAnchor"] is True

    count = ask(street, "có bao nhiêu xe máy đỏ cạnh ô tô xanh")
    assert count["parsed"]["intent"] == "count" and count["stats"]["total"] == 1
    assert ask(street, "có bao nhiêu xe máy đỏ cạnh ô tô trắng")["stats"]["total"] == 0  # the fallback is not an answer
    trace = ask(street, "xe máy đỏ cạnh ô tô trắng rồi đi đâu")
    assert trace["parsed"]["intent"] == "search" and "trace" not in state(street)


def test_stateless_route_and_filters(street, client):
    def post(query, **form):
        return client.post("/api/dual/search", json={"query": query, **form})

    before = state(street)["search"]
    answer = post("xe máy đỏ cạnh ô tô xanh").json()
    assert len(answer["results"]) == 1 and answer["relation"]["anchor"]["vehicleType"] == ["car"] and answer["noAnchor"] is False
    assert state(street)["search"] == before
    assert post("xe máy đỏ cạnh ô tô xanh", camera="CAM-02").json()["results"] == []
    assert post("xe máy đỏ cạnh ô tô xanh", date="2020-01-01").json()["results"] == []
    assert post("xe máy đỏ cạnh ô tô xanh", date="2026-11-30").json()["noAnchor"] is False
    assert post("xe máy đỏ").status_code == 400
    assert post("xe máy đỏ cạnh ô tô xanh", start="09:00", end="08:00").status_code == 400


def test_deleting_a_run_removes_everything(street, client):
    tracks = tracks_of(street)
    pair = client.post("/api/dual/search", json={"query": "xe máy đỏ cạnh ô tô xanh"}).json()["results"][0]
    run_id = next(iter(tracks.values())).run_id
    cmd(street, {"type": "queue.remove", "cameraId": "CAM-01", "runId": run_id})
    with street.ctx.db.session() as s:
        assert list(s.scalars(select(TrackBoxesRow))) == []
    dual = street.ctx.vectors.dual
    assert all(dual.client.count(name).count == 0 for name in dual.collections.values())
    assert client.get(pair["evidenceUrl"].replace("http://testserver", "")).status_code == 404


def test_worker_restart_keeps_the_trajectory(client, container, bus, tmp_path, overlay):
    """State pickled into the database after every chunk and restored by another worker (pipeline/worker.py)."""
    path = scene.write(tmp_path / "cam1.mp4", STREET, seconds=8)
    source = client.post("/api/videos", files=[("files", (path.name, path.read_bytes(), "video/mp4"))]).json()["ids"][0]
    cmd(container, {"type": "offline.process", "cameraId": "CAM-01", "sourceId": source})
    harness = PipelineHarness(container, bus)
    bus.drain(["tl.control"], "trafficlens-simulator", harness.simulator.handle)
    for player in list(harness.simulator.players.values()):
        player.join(20)
    frames = []
    bus.drain(["tl.frames"], "spark", lambda _t, f: frames.append(f))

    ctx = container.ctx
    for start in range(0, len(frames), 3):  # a new process for every chunk
        RunWorker(ctx.settings, ctx.db, scene.make_engine(overlay), ctx.store, ctx.vectors, bus).process(frames[start : start + 3])
    advance(container, frames[0]["run_id"], "CAM-01", 8, 8)  # the progress messages of Spark: the run may be searched
    with ctx.db.session() as s:
        tracks = list(s.scalars(select(TrackRow)))
        boxes = {r.track_id: unpack_boxes(r.boxes, r.frame_w, r.frame_h) for r in s.scalars(select(TrackBoxesRow))}
    assert len(tracks) == 4 and all(len(boxes[t.id][0]) == t.frames for t in tracks)
    assert all(boxes[t.id][0][0] == t.first_offset_ms and boxes[t.id][0][-1] == t.last_offset_ms for t in tracks)
    answer = client.post("/api/dual/search", json={"query": "xe máy đỏ cạnh ô tô xanh"}).json()
    assert answer["noAnchor"] is False and len(answer["results"]) == 1


def test_tracks_from_before_the_overlay(street, client):
    """No boxes and no branch vectors: found as before, but they cannot form a pair."""
    with street.ctx.db.session() as s:
        for row in s.scalars(select(TrackBoxesRow)):
            s.delete(row)
    dual = street.ctx.vectors.dual
    for t in tracks_of(street).values():
        dual.delete_run(t.run_id)
    answer = client.post("/api/dual/search", json={"query": "xe máy đỏ cạnh ô tô xanh"}).json()
    assert answer["noAnchor"] is True and len(answer["results"]) == 2
    assert any("Xử lý lại" in n for n in answer["notes"])
    assert all(r["similarity"]["subject"] == 1.0 for r in answer["results"])  # from the original index


def test_turn_question(street):
    found = ask(street, "xe máy đi thẳng")
    assert len(found["results"]) == 2 and any("đi thẳng" in n for n in found["parsed"]["notes"])
    assert ask(street, "xe máy rẽ trái")["results"] == []


def test_branch_vectors_are_the_ones_searched(street):
    """similarities(): track → (descriptions × crops)."""
    tracks, dual = tracks_of(street), street.ctx.vectors.dual
    red = tracks["red motorcycle right"].id
    m = dual.similarities("moto", CLIP, [scene.vector(scene.RGB["red"]), scene.vector(scene.RGB["blue"])], [red])[red]
    assert m.shape[0] == 2 and m[0].min() > 0.95 and m[1].max() < 0.7
