"""The overlay entry points hand a Milvus index to the original API and AI worker, which stay unchanged."""

from __future__ import annotations

import importlib
import inspect
import os
import sys

import pytest
from fastapi.testclient import TestClient
from milvus_overlay.vectors import MilvusVectorIndex

from trafficlens.api.main import create_app

MILVUS_URI = os.environ.get("TL_MILVUS_TEST_URI", "")
MILVUS_TOKEN = os.environ.get("TL_MILVUS_TEST_TOKEN", "")


def test_api_entry_point_imports_without_connecting():
    from milvus_overlay import app as overlay_app

    assert overlay_app.app.title == "TrafficLens API"  # the original FastAPI app, built by create_app
    assert {"/api/state", "/api/commands", "/api/health"} <= set(overlay_app.app.openapi()["paths"])


def test_api_container_uses_milvus_and_health_checks_it(settings, monkeypatch):
    if not MILVUS_URI:
        pytest.skip("TL_MILVUS_TEST_URI is not set: no Milvus server for this test")
    from milvus_overlay.app import build_container

    collection = "tl_test_api_wiring"
    monkeypatch.setenv("TL_MILVUS_URI", MILVUS_URI)
    monkeypatch.setenv("TL_MILVUS_TOKEN", MILVUS_TOKEN)
    monkeypatch.setenv("TL_MILVUS_COLLECTION", collection)
    built = {}

    def factory(s):
        built["container"] = build_container(s)
        return built["container"]

    app = create_app(settings, container_factory=factory, start_workers=False)
    try:
        with TestClient(app) as client:
            vectors = built["container"].ctx.vectors
            assert isinstance(vectors, MilvusVectorIndex) and vectors.collection == collection
            health = client.get("/api/health").json()
            assert health["checks"]["vector_db"] == "ok" and health["status"] == "ok"
            assert client.get("/api/state").json()["monitor"]["tracksIndexed"] == 0
    finally:
        if "container" in built:
            built["container"].ctx.vectors.client.drop_collection(collection)


def test_ai_worker_entry_point_runs_the_original_service_with_milvus(monkeypatch):
    from trafficlens.ai import main as ai_main

    # The original lifespan still gets the worker's index through the module-level factory the overlay rebinds.
    assert "build_worker_vectors(s)" in inspect.getsource(ai_main.lifespan)
    monkeypatch.setattr(ai_main, "build_worker_vectors", ai_main.build_worker_vectors)  # restored after the test
    monkeypatch.delitem(sys.modules, "milvus_overlay.ai", raising=False)  # re-run the overlay's rebinding
    overlay_ai = importlib.import_module("milvus_overlay.ai")
    assert overlay_ai.app is ai_main.app  # the original FastAPI app, not a copy
    assert ai_main.build_worker_vectors is overlay_ai.build_worker_vectors

    sentinel, calls = object(), []

    def fake_connect(milvus_settings, dim):
        calls.append((milvus_settings.uri, milvus_settings.collection, dim))
        return sentinel

    monkeypatch.setenv("TL_MILVUS_URI", "http://milvus:19530")
    monkeypatch.setenv("TL_MILVUS_COLLECTION", "traffic_events")
    monkeypatch.setattr(MilvusVectorIndex, "connect", staticmethod(fake_connect))
    s = ai_main.get_settings()
    assert ai_main.build_worker_vectors(s) is sentinel  # the same call the lifespan makes
    assert calls == [("http://milvus:19530", "traffic_events", s.vector_dim)]
