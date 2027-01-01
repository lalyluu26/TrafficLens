"""AI inference service: ``uvicorn trafficlens.ai.main:app --port 8100``."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import cv2
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from ..core.config import get_settings
from ..core.logging import configure_logging
from ..core.performance import context
from ..schemas.state import ImageTarget
from .engine import InferenceEngine, TrackerFactory
from .models import ClipImageEmbedder, MultilingualTextEmbedder, PaddlePlateReader, YoloDetector

logger = logging.getLogger(__name__)


class _Model(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class FrameIn(_Model):
    run_id: str
    frame_no: int
    offset_ms: int
    jpeg_b64: str
    source_jpeg_b64: str | None = None
    width: int = 0
    height: int = 0
    camera_id: str | None = None
    source_id: str | None = None
    mode: str | None = None
    batch_id: str | None = None


class DetectRequest(_Model):
    frames: list[FrameIn] = Field(default_factory=list)


class TextRequest(_Model):
    texts: list[str]


class ImageRequest(_Model):
    image_b64: str = Field(max_length=14_000_000)
    image_target: ImageTarget | None = None


class ReleaseRequest(_Model):
    run_id: str


def build_engine() -> InferenceEngine:
    s = get_settings()
    logger.info("Loading models on %s: %s, %s, %s", s.device, s.detector_weights, s.image_embed_model, s.text_embed_model)
    plate_reader = PaddlePlateReader() if s.enable_ocr else None
    return InferenceEngine(
        detector=YoloDetector(s.detector_weights, s.detector_confidence, s.device),
        image_embedder=ClipImageEmbedder(s.image_embed_model, s.device),
        text_embedder=MultilingualTextEmbedder(s.text_embed_model, s.device),
        tracker_factory=TrackerFactory(s.sample_fps, s.track_timeout_seconds),
        plate_reader=plate_reader,
        foreground_color=s.foreground_color,
        trained_colors=s.trained_colors,
        color_device=s.device,
        rider_attributes=s.rider_attributes,
        color_min_conf=s.color_min_conf,
    )


def build_worker_vectors(settings):
    from ..infra.vectors import VectorIndex
    return VectorIndex.connect(settings.qdrant_url, settings.qdrant_collection, settings.vector_dim)


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    app.state.engine = build_engine()
    from ..db.session import Database
    from ..infra.storage import build_store
    from ..infra.vectors import VectorIndex
    from ..infra.bus import build_bus
    from ..pipeline.worker import RunWorker
    s = get_settings()
    db = Database(s.database_url)
    db.create_schema()
    bus = build_bus(s.bus_backend if s.streaming_enabled else "memory", s.kafka_bootstrap, "trafficlens-ai-worker")
    app.state.worker = RunWorker(s, db, app.state.engine, build_store(s),
        build_worker_vectors(s), bus)
    import os
    import threading
    import time
    stopping = threading.Event()
    def watchdog():
        while not stopping.wait(5):
            since = app.state.worker.active_since
            if since is not None and time.monotonic() - since > s.ai_timeout_seconds + 30:
                logger.critical("Worker processing deadline exceeded; restart from durable checkpoint")
                os._exit(1)  # Docker restarts the process; uncommitted work is replayed safely.
    threading.Thread(target=watchdog, name="worker-watchdog", daemon=True).start()
    logger.info("AI service ready")
    yield
    stopping.set()
    bus.close()


app = FastAPI(title="TrafficLens AI Service", version="1.0.0", lifespan=lifespan)


class PipelineRequest(BaseModel):
    frames: list[dict] = Field(min_length=1, max_length=256)


@app.post("/v1/pipeline")
def pipeline(body: PipelineRequest, request: Request) -> dict:
    try:
        return request.app.state.worker.process(body.frames)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


def _engine(request: Request) -> InferenceEngine:
    return request.app.state.engine


@app.post("/v1/detect")
def detect(body: DetectRequest, request: Request) -> dict:
    try:
        frames = _engine(request).detect([f.model_dump(by_alias=True) for f in body.frames])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"frames": frames}


@app.post("/v1/embed/text")
def embed_text(body: TextRequest, request: Request) -> dict:
    request_id = request.headers.get("X-TL-Performance-Request", "")[:128] or None
    with context(request_id=request_id):
        return {"vectors": _engine(request).embed_text(body.texts)}


@app.post("/v1/embed/image")
def embed_image(body: ImageRequest, request: Request) -> dict:
    try:
        return {"vector": _engine(request).embed_image(body.image_b64)}
    except (ValueError, cv2.error) as exc:
        raise HTTPException(status_code=400, detail="Ảnh tải lên không hợp lệ hoặc không đọc được.") from exc


@app.post("/v1/search/image")
def describe_image(body: ImageRequest, request: Request) -> dict:
    try:
        return _engine(request).describe_image(body.image_b64, body.image_target)
    except cv2.error as exc:
        raise HTTPException(status_code=400, detail="Ảnh tải lên không hợp lệ hoặc không đọc được.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/v1/runs/release")
def release(body: ReleaseRequest, request: Request) -> dict:
    _engine(request).release(body.run_id)
    return {"released": body.run_id}


@app.get("/health")
def health(request: Request) -> dict:
    if getattr(request.app.state, "engine", None) is None:
        raise HTTPException(status_code=503, detail="loading")
    import socket
    worker = request.app.state.worker
    colors = getattr(request.app.state.engine, "track_colors", None)
    return {"status": "ok", "worker_id": socket.gethostname(), "active_run": worker.active_run,
            "trained_colors": colors.version if colors and not colors.error else None,
            "color_error": colors.error if colors else getattr(request.app.state.engine, "color_error", None),
            "last_error": worker.last_error, "last_success": worker.last_success}
