"""Direct Offline preserves dualbranch pair search and evidence without a broker."""
import scene
from helpers import cmd, state
from test_pipeline import STREET, ask, tracks_of

from trafficlens.pipeline.worker import RunWorker
from trafficlens.services.offline import OfflineRunner


class NoBroker:
    def close(self):
        pass

    def publish(self, *args, **kwargs):
        raise AssertionError("Offline used a broker")

    def flush(self, *args, **kwargs):
        raise AssertionError("Offline waited for a broker")


def test_direct_video_keeps_pair_search_and_its_evidence(client, container, ai, tmp_path, monkeypatch):
    ctx = container.ctx
    ctx.settings.offline_backend = "direct"
    ctx.settings.streaming_enabled = False
    ctx.settings.ai_batch_size = 4
    monkeypatch.setattr(ctx, "bus", NoBroker())
    actor = RunWorker(ctx.settings, ctx.db, ai.engine, ctx.store, ctx.vectors, NoBroker())
    monkeypatch.setattr(ai, "process_pipeline", actor.process, raising=False)
    path = scene.write(tmp_path / "cam1.mp4", STREET, seconds=6)
    response = client.post("/api/videos", files=[("files", (path.name, path.read_bytes(), "video/mp4"))])
    assert response.status_code == 201, response.text
    cmd(container, {"type": "offline.process", "cameraId": "CAM-01", "sourceId": response.json()["ids"][0]})
    OfflineRunner(container).run_once()
    run = state(container)["cameras"][0]["playlist"][0]
    assert run["status"] == "played", run
    tracks = tracks_of(container)
    found = ask(container, "xe máy đỏ cạnh ô tô xanh")
    assert [r["id"] for r in found["results"]] == [tracks["red motorcycle left"].id]
    card = found["results"][0]
    image = client.get(card["thumbnailUrl"].replace("http://testserver", ""))
    assert image.status_code == 200 and image.headers["content-type"] == "image/jpeg"
