"""Small deterministic checks; no model download, video benchmark or live services."""
import csv
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from trafficlens.core import performance as perf

spec = importlib.util.spec_from_file_location("performance_cli", Path(__file__).parents[1] / "scripts/performance.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


@pytest.fixture
def capture(monkeypatch):
    events = []
    monkeypatch.setenv("TL_PERF_ENABLED", "true")
    monkeypatch.setattr(perf, "_recorder", SimpleNamespace(emit=events.append))
    return events


def test_timer_and_context_are_exact_and_nested(capture, monkeypatch):
    ticks = iter([10, 10.005, 10.015, 10.025])
    monkeypatch.setattr(perf, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    with perf.context(run_id="run-1", camera_id="CAM-01", mode="offline"):
        with perf.measure("pipeline", "parent"):
            with perf.measure("ai", "child", input_count=2):
                pass
    assert [e["duration_ms"] for e in capture] == pytest.approx([10, 25])
    assert capture[0]["parent_operation"] == "parent"
    assert capture[1]["run_id"] == "run-1"
    assert perf.current_context() == {}


def test_original_exception_and_return_survive(capture):
    @perf.timed("test", "call")
    def call(value):
        if value < 0:
            raise LookupError("private failure text")
        return value + 1

    assert call(2) == 3
    with pytest.raises(LookupError):
        call(-1)
    assert capture[-1]["status"] == "error"
    assert "private failure" not in json.dumps(capture)


def test_disabled_does_no_io_and_preserves_result(monkeypatch, tmp_path):
    monkeypatch.setenv("TL_PERF_ENABLED", "false")
    monkeypatch.setattr(perf, "Recorder", lambda *a: pytest.fail("disabled logger opened files"))
    @perf.timed("ai", "batch", count_arg=0)
    def call(values):
        return values
    values = [1, 2]
    assert call(values) is values
    with perf.measure("test", "disabled"):
        perf.emit(operation="ignored")
    assert list(tmp_path.iterdir()) == []


def test_disabled_measure_yields_mutable_fields(monkeypatch):
    # Regression: spark stream_job does `sample['input_count'] += 1` inside measure(); disabled must not KeyError.
    monkeypatch.setenv("TL_PERF_ENABLED", "false")
    monkeypatch.setattr(perf, "Recorder", lambda *a: pytest.fail("disabled logger opened files"))
    monkeypatch.setattr(perf, "emit", lambda **_: pytest.fail("disabled measure emitted"))
    with perf.measure("spark", "micro_batch", input_count=0, unit="frames") as sample:
        sample["input_count"] += 1
        sample["input_count"] += 1
    assert sample["input_count"] == 2


def test_manifest_error_does_not_break_business(monkeypatch, tmp_path):
    monkeypatch.setenv("TL_PERF_ENABLED", "true")
    monkeypatch.setenv("TL_PERF_DIR", str(tmp_path / "missing"))
    monkeypatch.setenv("TL_EXPERIMENT_ID", "invalid/../id")
    monkeypatch.setattr(perf, "_recorder", None)
    with perf.measure("business", "call"):
        result = 42
    assert result == 42


def make_recorder(tmp_path, name):
    directory = tmp_path / name
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps({"experiment_id": name}), encoding="utf-8")
    return perf.Recorder(tmp_path, name, "test-service")


def test_jsonl_allowlist_experiments_and_runtime(tmp_path):
    for name in ["one", "two"]:
        writer = make_recorder(tmp_path, name)
        writer.emit({"component": "ai", "operation": "batch", "duration_ms": 12.5,
                     "input_count": 2, "status": "ok", "run_id": "r",
                     "jpeg_b64": "SECRET_IMAGE", "vector": [1, 2], "api_key": "SECRET_KEY"})
        writer.close()
        rows = [json.loads(l) for l in writer.path.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 1
        assert rows[0]["experiment_id"] == name
        assert rows[0]["duration_ms"] == 12.5
        assert datetime.fromisoformat(rows[0]["timestamp"]).tzinfo
        assert not {"jpeg_b64", "vector", "api_key"} & rows[0].keys()
        runtime = json.loads(next(writer.directory.glob("*.runtime.json")).read_text(encoding="utf-8"))
        assert "database_url" not in runtime["settings"]
        assert writer.errors == 0


def test_disk_failure_is_contained(tmp_path, monkeypatch):
    original = Path.open
    def failing_open(path, *args, **kwargs):
        if path.suffix == ".jsonl":
            raise OSError("disk full")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", failing_open)
    writer = make_recorder(tmp_path, "broken")
    writer.emit({"operation": "still safe"})
    writer.close()
    assert writer.errors == 1


def test_summary_percentiles_counts_isolation_and_no_parent_sum(tmp_path):
    directory = tmp_path / "one"
    directory.mkdir()
    (directory / "config.json").write_text('{"experiment_id":"one"}', encoding="utf-8")
    records = []
    for i, duration in enumerate([10, 20, 30]):
        records.append({"experiment_id": "one", "event_id": str(i), "timestamp": datetime.fromtimestamp(100 + i, timezone.utc).isoformat(),
                        "service": "ai", "component": "ai", "operation": "batch", "status": "ok",
                        "unit": "frames", "input_count": 2, "duration_ms": duration})
    records += [{**records[0], "event_id": "parent", "operation": "parent", "duration_ms": 1000},
                records[0], {**records[0], "experiment_id": "other", "event_id": "foreign"}]
    (directory / "ai.jsonl").write_text("\n".join(json.dumps(r) for r in records) + '\n{"partial":', encoding="utf-8")
    rows = cli.summarize(directory)
    batch = next(r for r in rows if r["operation"] == "batch")
    assert batch["samples"] == 3
    assert batch["mean_ms"] == 20
    assert batch["p50_ms"] == 20
    assert batch["p95_ms"] == 29
    assert batch["input_count"] == 6
    assert batch["mean_processing_ms_per_frame"] == 10
    assert batch["throughput_per_second"] == pytest.approx(6 / 2.01)
    assert "success_frames" not in batch  # no invented success from an input count
    assert json.loads((directory / "summary-health.json").read_text())["rejected_lines"] == 2
    with (directory / "summary.csv").open(newline="", encoding="utf-8") as stream:
        assert len(list(csv.DictReader(stream))) == 2


def test_prepare_never_overwrites_and_records_dirty_state(tmp_path):
    first = cli.prepare(tmp_path, "same label", "qdrant")
    second = cli.prepare(tmp_path, "same label", "milvus")
    assert first != second
    config = json.loads((first / "config.json").read_text())
    assert config["git"]["branch"] == cli.git("branch", "--show-current")
    assert isinstance(config["git"]["dirty"], bool)
    assert config["runtime"] == []


def test_wall_clock_invalid_and_mixed_identity(capture):
    perf.wall_latency(10, 9, operation="queue")
    assert capture[-1]["status"] == "invalid_clock"
    assert "duration_ms" not in capture[-1]
    assert perf.identity([{"runId": "a", "frameNo": 1}, {"runId": "b", "frameNo": 2}]) == {}


@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.parametrize("logging_on", [False, True])
def test_pipeline_coverage_and_retry_do_not_change_progress(container, bus, capture, failure, logging_on, monkeypatch):
    from helpers import add_source, camera, cmd
    from trafficlens.pipeline.messages import FrameMessage
    from trafficlens.pipeline.processor import BatchProcessor
    from trafficlens.core.util import utcnow
    import time

    monkeypatch.setenv("TL_PERF_ENABLED", str(logging_on).lower())
    source_id = add_source(container, "synthetic.mp4", 1)
    cmd(container, {"type": "offline.process", "cameraId": "CAM-01", "sourceId": source_id})
    run_id = camera(container, "CAM-01")["playlist"][0]["id"]
    class FakeAi:
        calls = 0
        def detect(self, frames):
            self.calls += 1
            if failure:
                raise RuntimeError("injected")
            return [{"frameNo": f["frameNo"], "detections": []} for f in frames]
    ai = FakeAi()
    settings = container.ctx.settings.model_copy(update={"ai_retries": 2, "ai_retry_backoff_seconds": 0})
    processor = BatchProcessor.from_settings(settings, container.ctx.db, ai, container.ctx.store, container.ctx.vectors, bus)
    frame = FrameMessage(run_id=run_id, camera_id="CAM-01", source_id=source_id, mode="offline",
                         frame_no=0, offset_ms=0, event_time=utcnow().isoformat(), produced_at=time.time())
    if failure:
        with pytest.raises(RuntimeError, match="exhausted retries"):
            processor.process([frame])
    else:
        processor.process([frame])
    assert ai.calls == (2 if failure else 1)
    progress = [p for topic, _, p in bus.published if topic == settings.topic_progress]
    assert any(p["stage"] == "indexed" and p["frames"] == 1 for p in progress) is (not failure)
    if logging_on:
        sample = next(e for e in capture if e.get("operation") == "frame_chunk")
        assert sample["failed_frames" if failure else "success_frames"] == 1
        assert sample["run_id"] == run_id
    else:
        assert capture == []


def test_engine_outputs_match_with_logging_enabled(capture, monkeypatch):
    import base64
    import cv2
    import numpy as np
    from fakes import make_engine

    image = np.zeros((96, 128, 3), dtype=np.uint8)
    image[20:70, 20:100] = 255
    encoded = base64.b64encode(cv2.imencode(".jpg", image)[1]).decode()
    frames = [{"runId": "r", "cameraId": "c", "mode": "streaming", "frameNo": i,
               "offsetMs": i * 500, "jpegB64": encoded} for i in range(2)]
    plain = make_engine()
    instrumented = make_engine()
    monkeypatch.setenv("TL_PERF_ENABLED", "false")
    expected = plain.detect(frames)
    monkeypatch.setenv("TL_PERF_ENABLED", "true")
    actual = instrumented.detect(frames)
    assert actual == expected
    assert {r["component"] for r in capture} >= {"ai", "detection", "tracking", "image_embedding"}
    batch = next(r for r in capture if r["component"] == "ai")
    assert batch["input_count"] == 2 and "frame_no" not in batch
    assert batch["mean_processing_ms_per_frame"] == batch["duration_ms"] / 2


def test_queue_full_cannot_block_business(tmp_path, monkeypatch):
    # Stop an empty writer, then substitute a bounded queue without consuming it.
    import queue
    writer = make_recorder(tmp_path, "bounded")
    writer.close()
    writer.queue = queue.Queue(maxsize=1)
    writer.emit({"operation": "one"})
    writer.emit({"operation": "two"})
    assert writer.queue.qsize() == 1 and writer.dropped == 1


def test_text_request_context_crosses_http_without_logging_body(capture):
    import httpx
    from trafficlens.infra.ai_client import HttpAiClient
    from trafficlens.ai.main import embed_text, TextRequest

    observed = []
    def respond(request):
        observed.append(request.headers.get("X-TL-Performance-Request"))
        return httpx.Response(200, json={"vectors": [[1.0]]})
    client = HttpAiClient("http://ai", 1)
    client._client.close()
    client._client = httpx.Client(base_url="http://ai", transport=httpx.MockTransport(respond))
    with perf.context(request_id="request-1"):
        assert client.embed_text(["private query"]) == [[1.0]]
    client._client.close()
    class Engine:
        def embed_text(self, texts):
            assert perf.current_context()["request_id"] == "request-1"
            return [[1.0]]
    request = SimpleNamespace(headers={"X-TL-Performance-Request": "request-1"},
                              app=SimpleNamespace(state=SimpleNamespace(engine=Engine())))
    assert embed_text(TextRequest(texts=["private query"]), request) == {"vectors": [[1.0]]}
    assert observed == ["request-1"]
    assert "private query" not in json.dumps(capture)


def test_milvus_adapter_timers_with_fake_client(capture, monkeypatch):
    # Load the real adapter, replacing only its optional SDK import. No server or SDK install.
    import sys
    import types
    package = types.ModuleType("_performance_milvus")
    directory = Path(__file__).parents[1] / "scripts/milvus/milvus_overlay"
    package.__path__ = [str(directory)]
    monkeypatch.setitem(sys.modules, "_performance_milvus", package)
    sdk = types.ModuleType("pymilvus")
    sdk.DataType, sdk.MilvusClient = SimpleNamespace(), object
    monkeypatch.setitem(sys.modules, "pymilvus", sdk)
    spec = importlib.util.spec_from_file_location("_performance_milvus.vectors", directory / "vectors.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    class FakeClient:
        def upsert(self, collection, **kwargs):
            assert kwargs["data"][0]["embedding"] == [1.0, 0.0]
        def search(self, collection, **kwargs):
            return [[{"track_id": "track", "distance": .9, "entity": {"run_id": "run"}}]]
    index = module.MilvusVectorIndex(FakeClient(), "test", 2)
    index.upsert("track", [1.0, 0.0], {"run_id": "run", "camera_id": "camera"})
    assert index.search([1.0, 0.0], None, 1)[0].track_id == "track"
    assert [(r["operation"], r["implementation"]) for r in capture] == [
        ("index", "MilvusVectorIndex"), ("search", "MilvusVectorIndex")]
    assert all("embedding" not in r for r in capture)
