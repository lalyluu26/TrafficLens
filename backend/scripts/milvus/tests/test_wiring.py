"""The overlay entry points hand a Milvus index to the original API and Spark job, which stay unchanged."""

from __future__ import annotations

import inspect
import os
import sys
import types
from pathlib import Path
from unittest import mock

import pytest
from fastapi.testclient import TestClient
from milvus_overlay.vectors import MilvusVectorIndex

from trafficlens.api.main import create_app

BACKEND = Path(__file__).resolve().parents[3]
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


def _stub_pyspark(monkeypatch) -> None:
    """spark/stream_job.py imports pyspark at module level; the wiring test does not start Spark."""
    try:
        import pyspark.sql  # noqa: F401
        return
    except ImportError:
        pass
    pyspark = types.ModuleType("pyspark")
    sql = types.ModuleType("pyspark.sql")
    sql.DataFrame, sql.SparkSession = mock.MagicMock(), mock.MagicMock()
    sql.functions, sql.types = mock.MagicMock(), mock.MagicMock()
    pyspark.sql = sql
    for name, module in {"pyspark": pyspark, "pyspark.sql": sql, "pyspark.sql.functions": sql.functions,
                         "pyspark.sql.types": sql.types}.items():
        monkeypatch.setitem(sys.modules, name, module)


def test_spark_entry_point_runs_the_original_job_with_milvus(monkeypatch):
    _stub_pyspark(monkeypatch)
    monkeypatch.syspath_prepend(str(BACKEND / "scripts" / "milvus"))
    for name in ("spark_milvus_job", "spark.stream_job"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import spark_milvus_job
    from spark import stream_job

    # The original main() still connects its index through the module-level name the overlay rebinds.
    assert "VectorIndex.connect(settings.qdrant_url, settings.qdrant_collection, settings.vector_dim)" in (
        inspect.getsource(stream_job.main)
    )
    monkeypatch.setattr(stream_job, "VectorIndex", stream_job.VectorIndex)  # restored after the test
    sentinel = object()
    calls = []

    def fake_connect(milvus_settings, dim):
        calls.append((milvus_settings.uri, milvus_settings.collection, dim))
        return sentinel

    def original_main_call():  # what stream_job.main() does with the index, without Spark/Kafka
        s = stream_job.get_settings()
        return stream_job.VectorIndex.connect(s.qdrant_url, s.qdrant_collection, s.vector_dim)

    monkeypatch.setenv("TL_MILVUS_URI", "http://milvus:19530")
    monkeypatch.setenv("TL_MILVUS_COLLECTION", "traffic_events")
    monkeypatch.setattr(MilvusVectorIndex, "connect", staticmethod(fake_connect))
    result = {}
    monkeypatch.setattr(stream_job, "main", lambda: result.setdefault("index", original_main_call()))
    spark_milvus_job.main()
    assert result["index"] is sentinel
    assert calls == [("http://milvus:19530", "traffic_events", stream_job.get_settings().vector_dim)]
