"""Upload → pipeline → search with Re-ID main vectors and the CLIP side collection; only the models are fakes."""

from __future__ import annotations

import numpy as np
import pytest
from fakes import BlobDetector, ColorEmbedder, ColorTextEmbedder, EngineAi, write_video
from fastapi.testclient import TestClient
from helpers import PipelineHarness, cmd, state
from nlsearch_overlay.textindex import TextIndexWriter

from trafficlens.ai.engine import InferenceEngine, TrackerFactory
from trafficlens.api.container import Container
from trafficlens.api.main import create_app
from trafficlens.db.session import Database
from trafficlens.infra.storage import LocalObjectStore
from trafficlens.infra.vectors import VectorIndex
from trafficlens.services.search_service import SearchService

BGR = {"white": (255, 255, 255), "red": (20, 20, 220)}


class ShapeEmbedder:
    """A Re-ID space that knows nothing about colours or words."""

    def embed_images(self, images):
        out = np.zeros((len(images), 512), np.float32)
        out[:, 7] = 1.0
        return out

    def embed_prompts(self, prompts):
        raise NotImplementedError


@pytest.fixture
def engine():
    return InferenceEngine(BlobDetector(), ShapeEmbedder(), ColorTextEmbedder(), TrackerFactory(2, 3.0), color_embedder=ColorEmbedder())


@pytest.fixture
def everything_means_white(monkeypatch):
    """A question matrix whose effect cannot be missed."""
    from nlsearch_overlay import ranking

    white = ColorTextEmbedder().embed_texts(["trắng"])[0].tolist()
    monkeypatch.setattr(ranking, "question_map", lambda enabled: (lambda vector: white) if enabled else None)


@pytest.fixture
def world(request, settings, bus, engine, monkeypatch):
    """The API and the pipeline with the overlay's vector index, and a white and a red truck already processed."""
    from aifix_overlay.patches import install_full_question
    from nlsearch_overlay.ranking import install_text_ranking

    monkeypatch.setattr(SearchService, "prepare", SearchService.prepare)  # both are restored after the test
    monkeypatch.setattr(SearchService, "_text_candidates", SearchService._text_candidates)
    install_text_ranking(trained=getattr(request, "param", False))
    install_full_question()
    assert settings.embedding_backend == "reid"
    store = LocalObjectStore(settings.local_storage_dir)
    text = VectorIndex.connect(":memory:", "tracks_text", 512)
    vectors = TextIndexWriter(VectorIndex.connect(":memory:", settings.qdrant_collection, settings.vector_dim), text, store,
                              lambda image: engine.color_embedder.embed_images([image])[0].astype(float).tolist())
    container = Container.build(settings, db=Database(settings.database_url), store=store, vectors=vectors, bus=bus, ai=EngineAi(engine))
    with TestClient(create_app(settings, container_factory=lambda _s: container, start_workers=False)) as client:
        yield container, client, PipelineHarness(container, bus)


def process(world, tmp_path, colours=("white", "red")):
    container, client, harness = world
    files = [("files", (f"cam{i}.mp4", write_video(tmp_path / f"cam{i}.mp4", seconds=4, color_bgr=BGR[c]).read_bytes(), "video/mp4"))
             for i, c in enumerate(colours, start=1)]
    for i, source in enumerate(client.post("/api/videos", files=files).json()["ids"], start=1):
        cmd(container, {"type": "offline.process", "cameraId": f"CAM-0{i}", "sourceId": source})
        harness.pump()


def search(world, query):
    """Through the HTTP command, so that prepare() and execute() both run as in the app."""
    container, client, _ = world
    cmd(container, {"type": "search.update", "patch": {"mode": "text", "query": query}})
    response = client.post("/api/commands", json={"type": "search.execute", "history": False})
    assert response.status_code == 204, response.text
    s = state(container)
    found = {r["id"]: r for r in s["results"]}
    return [found[i] for i in s["search"]["snapshotIds"]], s["search"]["parsed"]


def test_free_description_is_ranked_by_the_clip_collection(world, tmp_path):
    process(world, tmp_path)
    results, parsed = search(world, "xe tải chở hàng đỏ")
    assert parsed["filters"]["vehicleType"] == ["truck"] and parsed["filters"]["color"] == []
    assert parsed["semanticText"] == "hàng"  # what the parser leaves; CLIP still gets the whole question
    assert [r["color"] for r in results][0] == "red", results
    assert results[0]["score"] > 0.99
    assert not any("vector Re-ID" in n for n in parsed["notes"]), parsed["notes"]
    results, _ = search(world, "xe tải chở hàng trắng")
    assert results[0]["color"] == "white"


@pytest.mark.parametrize(("world", "first"), [(True, "white"), (False, "red")], indirect=["world"])
def test_the_trained_matrix_is_applied_to_the_question(everything_means_white, world, first, tmp_path):
    process(world, tmp_path)
    results, parsed = search(world, "xe tải chở hàng đỏ")
    assert parsed["filters"]["color"] == [] and results[0]["color"] == first


def test_plain_attribute_question_is_unchanged(world, tmp_path):
    process(world, tmp_path)
    results, parsed = search(world, "xe tải")
    assert len(results) == 2 and parsed["semanticText"] is None and parsed["notes"] == []


def test_tracks_indexed_before_the_overlay_are_still_listed(world, tmp_path):
    process(world, tmp_path)
    container = world[0]
    for run in [t.payload["run_id"] for t in container.ctx.vectors.text.search([1.0] * 512, None, 10)]:
        container.ctx.vectors.text.delete_run(run)
    results, parsed = search(world, "xe tải chở hàng đỏ")
    assert len(results) == 2 and any("Xử lý lại" in n for n in parsed["notes"]), parsed["notes"]


def test_a_failing_text_model_falls_back_to_attributes(world, tmp_path, monkeypatch):
    from trafficlens.core.errors import ServiceUnavailableError

    process(world, tmp_path)

    def down(texts):
        raise ServiceUnavailableError("down")

    monkeypatch.setattr(world[0].ctx.ai, "embed_text", down)
    results, parsed = search(world, "xe tải chở hàng đỏ")
    assert len(results) == 2 and any("chỉ lọc theo thuộc tính" in n for n in parsed["notes"]), parsed["notes"]


def test_a_failing_text_index_never_stops_the_pipeline(world, tmp_path, monkeypatch):
    def broken(image):
        raise RuntimeError("CLIP failed")

    monkeypatch.setattr(world[0].ctx.vectors, "embed", broken)
    process(world, tmp_path)
    assert world[0].ctx.vectors.count() == 2 and world[0].ctx.vectors.text.count() == 0
    assert len(search(world, "xe tải")[0]) == 2


def test_deleting_a_run_clears_both_collections(world, tmp_path):
    process(world, tmp_path)
    vectors = world[0].ctx.vectors
    assert (vectors.count(), vectors.text.count()) == (2, 2)
    run = vectors.text.search([1.0] * 512, None, 1)[0].payload["run_id"]
    vectors.delete_run(run)
    assert (vectors.count(), vectors.text.count()) == (1, 1)
