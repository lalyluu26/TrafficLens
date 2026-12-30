"""What changes once car_encoder.pt / moto_encoder.pt exist: their vectors, the text side of the car encoder and voting
between cameras. The networks are replaced by functions of the colour; the real ones are tested in ../training."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import scene
from test_pipeline import STREET, ask, index, tracks_of

from dualbranch_overlay import ingest
from dualbranch_overlay.encoders import BranchEncoders, cut
from dualbranch_overlay.store import CLIP, JOINT, REID, Shot, TrackBoxesRow, pack_boxes
from trafficlens.db.models import TrackRow
from trafficlens.pipeline.linking import TrackSignature

META = {"calibration": {"text_low": 0.2, "text_high": 0.8, "reid_tau": 0.6}, "metrics": {}}


class TrainedEncoders(BranchEncoders):
    def __init__(self, embedder, settings):
        super().__init__(embedder, settings.encoder_dir, settings.encoder_dim, settings.rider_enlarge)
        self.models = {"car": object(), "moto": object()}
        self.meta = {k: {**META, "id": f"{k}-test"} for k in self.models}
        self.texts, self.shapes = [], []

    def _moto(self, crops):
        self.shapes.extend(c.shape[:2] for c in crops)
        return self.image_embedder.embed_images(crops)

    def _car(self, views):
        vectors = self.image_embedder.embed_images([cut(v.frame, v.box) for v in views])
        return {JOINT: vectors, REID: vectors}

    def embed_texts(self, texts):
        self.texts.append(list(texts))
        return {"encoder": "car-test", "vectors": self.image_embedder.embed_texts(texts).tolist(), "low": 0.2, "high": 0.8}


@pytest.fixture
def trained(ai, overlay) -> TrainedEncoders:
    encoders = TrainedEncoders(scene.PaintEmbedder(), overlay)
    ai.engine = scene.make_engine(overlay, encoders)
    return encoders


def test_trained_encoders_through_the_pipeline(trained, client, container, bus, tmp_path):
    index(client, container, bus, scene.write(tmp_path / "cam1.mp4", STREET, seconds=6))
    assert max(h for h, _ in trained.shapes) > 130  # 90 px of motorbike + rider above it + 10 %: not the plain box
    dual = container.ctx.vectors.dual
    tracks = tracks_of(container)
    car, moto = tracks["blue car left"].id, tracks["red motorcycle left"].id
    assert dual.reid_features("car", car)[1:] == ("car-test", 0.6) and dual.reid_features("moto", moto)[1:] == ("moto-test", 0.6)
    assert [r["id"] for r in ask(container, "xe máy đỏ cạnh ô tô xanh")["results"]] == [moto]
    # The anchor went through the text encoder of the car branch, the motorbike did not: its encoder reads images only.
    assert trained.texts and all("car" in t for group in trained.texts for t in group)
    trained.texts.clear()
    ask(container, "xe máy đỏ cạnh xe cứu thương")  # not in the vocabulary of the standard texts
    assert trained.texts == []


def test_voting_between_cameras(container):
    """Three motorbikes passed CAM-01; the mean CLIP vector points to the wrong one, four crops vote for the right one."""
    vectors, linker = container.ctx.vectors, container.trace.linker
    e = np.eye(512)

    def add(track, reid, clip, encoder="moto-1", when=100.0):
        payload = {"run_id": "r", "camera_id": "CAM-01", "vehicle_type": "motorcycle", "first_ts": when - 5, "last_ts": when}
        vectors.upsert(track, clip.tolist(), {**payload, "global_id": None, "plate": None, "plate_conf": 0})
        vectors.dual.upsert("moto", track, [Shot(k, 1, True, {CLIP: clip, REID: reid}, encoder, 0.6) for k in range(4)], payload)

    add("looks_alike", e[1], e[0])
    add("same", e[2], e[0] + 0.1 * e[5])
    add("old_checkpoint", e[2], e[9], encoder="moto-0")
    new = TrackSignature("new", "CAM-02", "motorcycle", None, 0.0, 130.0, 135.0)

    def find(shots):
        vectors.dual.pending = {"new": shots}
        try:
            found = linker.best_previous(new, e[0].tolist(), ["CAM-01", "CAM-02"], 0.5, exclude=["new"])
        finally:
            vectors.dual.pending = {}
        return found and found[0].track_id

    assert find([Shot(k, 1, True, {CLIP: e[0], REID: e[2]}, "moto-1", 0.6) for k in range(4)]) == "same"
    assert find([Shot(k, 1, True, {CLIP: e[0], REID: e[7]}, "moto-1", 0.6) for k in range(4)]) is None  # nobody above τ
    assert find([Shot(k, 1, True, {CLIP: e[0], REID: e[2]}, "moto-1", 0.6) for k in range(3)]) == "looks_alike"  # too few: old rule
    assert find([Shot(0, 1, True, {CLIP: e[0]})]) == "looks_alike"  # no checkpoint: old rule
    new = replace(new, first_ts=5000.0)  # outside the travel time of the camera graph
    assert find([Shot(k, 1, True, {CLIP: e[0], REID: e[2]}, "moto-1", 0.6) for k in range(4)]) is None


def test_plate_of_a_motorbike_seen_from_the_front(overlay):
    from array import array

    def finish(kind, y_speed, growth):
        box, t = array("f"), array("i")
        for k in range(10):
            h = 60 * growth**k
            t.append(k * 250)
            box.extend([100, 200 + y_speed * k - h, 100 + h * 0.6, 200 + y_speed * k])
        final = SimpleNamespace(vehicle_type=kind, motion="moving", plate="59X112345", plate_conf=0.9, track_id="t")
        ingest._finish(final, {"t": t, "box": box, "w": 960, "h": 540, "shots": []}, overlay)
        return final.plate

    assert finish("motorcycle", 25, 1.05) is None  # towards the camera: no plate there
    assert finish("motorcycle", -15, 0.95) == "59X112345"  # drives away: its back is visible
    assert finish("car", 25, 1.05) == "59X112345"  # cars have a front plate


def test_evidence_of_two_frames_and_without_video(client, container, bus, tmp_path):
    index(client, container, bus, scene.write(tmp_path / "cam1.mp4", STREET, seconds=6))
    tracks = tracks_of(container)
    moto, car = tracks["red motorcycle left"], tracks["blue car left"]

    def picture(t, u):
        response = client.get(f"/api/dual/evidence/{moto.id}/{car.id}?t={t}&u={u}")
        assert response.status_code == 200, response.text
        return cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)

    def share(image, colour):
        return (np.abs(image[:, :, ::-1].astype(int) - scene.RGB[colour]).max(axis=2) < 40).mean()

    two = picture(2000, 3000)  # each half shows its own moment
    assert two.shape == (360, 640, 3) and share(two[:, 316:324], "red") == 0 and share(two[:, 324:], "blue") > 0.02
    container.ctx.store.delete(f"videos/{moto.source_id}.mp4")
    stored = picture(2500, 2500)  # from the two thumbnails
    assert share(stored[:, :318], "red") > 0.1 and share(stored[:, 322:], "blue") > 0.2
    assert client.get(f"/api/dual/evidence/{moto.id}/nobody?t=0&u=0").status_code == 404


def test_many_tracks_stay_fast(container):
    """5000 tracks: Top-K1 and Top-K2 keep the answer interactive (the limit is generous, the machine may be busy)."""
    import time
    from datetime import timedelta

    from trafficlens.core.util import utcnow
    from trafficlens.db.models import RunRow, SourceRow

    rng, now, rows = np.random.default_rng(0), utcnow(), []
    with container.ctx.db.session() as s:
        s.add(SourceRow(id="v", name="v", duration=900, size=1, scene=0, tags=[], created_at=now, object_key="videos/v.mp4"))
        s.flush()
        s.add(RunRow(id="run", camera_id="CAM-01", source_id="v", mode="streaming", status="played", elapsed=900, indexed=900,
                     progress={}, start_at=now, seq=1))
        s.flush()
        for k in range(5000):
            t0, (x, y) = int(rng.integers(0, 880)) * 1000, rng.uniform(50, 450, 2)
            t = t0 + np.arange(24) * 250
            boxes = np.stack([x + t * 0, y + (t - t0) / 100, x + 60 + t * 0, y + (t - t0) / 100 + 50], axis=1)
            kind = "motorcycle" if k % 2 else "car"
            times = {n: now + timedelta(milliseconds=int(v)) for n, v in (("first_time", t[0]), ("last_time", t[-1]), ("best_time", t[5]))}
            s.add(TrackRow(id=f"t{k}", run_id="run", camera_id="CAM-01", source_id="v", track_no=k, vehicle_type=kind, vehicle_conf=0.8,
                           color="red" if k % 2 else "blue", color_conf=0.9, plate=None, plate_conf=0, first_offset_ms=int(t[0]),
                           last_offset_ms=int(t[-1]), best_offset_ms=int(t[5]), frames=24, quality=0.5, path=[], motion="moving",
                           stop_seconds=0, indexed_at=now, created_at=now, **times))
            rows.append(TrackBoxesRow(track_id=f"t{k}", frame_w=960, frame_h=540, boxes=pack_boxes(t, boxes, 960, 540)))
        s.flush()
        s.add_all(rows)
    container.search.dual._add_similarity = lambda *args: None  # the in-memory Qdrant is not what runs in production
    started = time.perf_counter()
    answer = ask(container, "xe máy đỏ cạnh ô tô xanh")
    print("5000 tracks:", round(time.perf_counter() - started, 2), "s,", len(answer["results"]), "results")
    assert answer["results"] and time.perf_counter() - started < 20
