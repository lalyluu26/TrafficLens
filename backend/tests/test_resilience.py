"""Demo-safety guarantees: small AI requests, retries, runs never stuck, no slow call under the global lock."""

from __future__ import annotations

from fakes import write_video
from helpers import PipelineHarness, camera, cmd, state

from trafficlens.core.errors import ServiceUnavailableError


def _upload(client, path):
    response = client.post("/api/videos", files=[("files", (path.name, path.read_bytes(), "video/mp4"))])
    assert response.status_code == 201, response.text
    return response.json()["ids"][0]


class RecordingAi:
    """Wraps the in-process AI: records request sizes, can fail the first N detect calls."""

    def __init__(self, inner, fail_first: int = 0, always_fail: bool = False) -> None:
        self.inner = inner
        self.fail_first = fail_first
        self.always_fail = always_fail
        self.sizes: list[int] = []

    def detect(self, frames):
        self.sizes.append(len(frames))
        if self.always_fail or self.fail_first > 0:
            self.fail_first -= 1
            raise ServiceUnavailableError("AI service không phản hồi (giả lập)")
        return self.inner.detect(frames)

    def embed_text(self, texts):
        return self.inner.embed_text(texts)

    def release_run(self, run_id):
        self.inner.release_run(run_id)

    def health(self):
        return True


def _harness(container, bus, ai, **overrides):
    harness = PipelineHarness(container, bus)
    harness.processor.ai = ai
    harness.processor.settings = container.ctx.settings.model_copy(update={"ai_retry_backoff_seconds": 0, **overrides})
    return harness


def test_ai_requests_are_chunked(client, container, bus, ai, tmp_path):
    source_id = _upload(client, write_video(tmp_path / "cam1.mp4", seconds=6))
    recording = RecordingAi(ai)
    harness = _harness(container, bus, recording, ai_batch_size=4)
    cmd(container, {"type": "offline.process", "cameraId": "CAM-01", "sourceId": source_id})
    harness.pump()
    assert recording.sizes and max(recording.sizes) <= 4
    assert camera(container, "CAM-01")["playlist"][0]["status"] == "played"


def test_transient_ai_failure_is_retried_without_losing_vehicles(client, container, bus, ai, tmp_path):
    source_id = _upload(client, write_video(tmp_path / "cam1.mp4", seconds=4))
    recording = RecordingAi(ai, fail_first=1)
    harness = _harness(container, bus, recording, ai_retries=3)
    cmd(container, {"type": "offline.process", "cameraId": "CAM-01", "sourceId": source_id})
    harness.pump()
    assert camera(container, "CAM-01")["playlist"][0]["status"] == "played"
    assert state(container)["monitor"]["tracksIndexed"] == 1


def test_run_completes_and_reports_error_when_ai_is_down(client, container, bus, ai, tmp_path):
    source_id = _upload(client, write_video(tmp_path / "cam1.mp4", seconds=4))
    harness = _harness(container, bus, RecordingAi(ai, always_fail=True), ai_retries=2)
    cmd(container, {"type": "offline.process", "cameraId": "CAM-01", "sourceId": source_id})
    harness.pump()
    run = camera(container, "CAM-01")["playlist"][0]
    assert run["status"] == "played" and run["indexed"] == 4  # not stuck "processing" forever
    logs = state(container)["monitor"]["logs"]
    assert any(log["level"] == "error" and "Bỏ qua" in log["message"] for log in logs)


def test_text_embedding_happens_outside_the_global_lock(container, ai):
    held: list[bool] = []
    original = ai.embed_text

    def embed_text(texts):
        held.append(container.ctx.lock._is_owned())  # RLock: owned by the calling thread?
        return original(texts)

    ai.embed_text = embed_text
    cmd(container, {"type": "search.update", "patch": {"mode": "text", "query": "ô tô có thùng phủ bạt"}})
    cmd(container, {"type": "search.execute", "history": True})
    assert held == [False]
    assert state(container)["search"]["parsed"]["semanticText"] == "thùng phủ bạt"


def test_health_checks_real_dependencies(client, ai):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["checks"] == {"database": "ok", "vector_db": "ok", "object_store": "ok", "ai_service": "ok"}
    ai.healthy = False
    response = client.get("/api/health")
    assert response.status_code == 200 and response.json()["checks"]["ai_service"] == "down"
