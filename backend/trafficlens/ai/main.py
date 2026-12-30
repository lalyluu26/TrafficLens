"""AI inference service: ``uvicorn trafficlens.ai.main:app --port 8100``."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import cv2
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from ..core.config import Settings, get_settings
from ..core.logging import configure_logging
from ..core.performance import context
from .engine import InferenceEngine, TrackerFactory
from .models import ClipImageEmbedder, MultilingualTextEmbedder, PaddlePlateReader, ReIDImageEmbedder, YoloDetector

logger = logging.getLogger(__name__)


class _Model(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class FrameIn(_Model):
    run_id: str
    frame_no: int
    offset_ms: int
    jpeg_b64: str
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


class ReleaseRequest(_Model):
    run_id: str


def build_ai_engine(s: Settings) -> InferenceEngine:
    """Build the real inference engine (paper stack: fine-tuned YOLO + DeepSORT + OSNet/MobileNetV2)."""
    color_embedder = ClipImageEmbedder(s.image_embed_model, s.device)
    if s.embedding_backend == "reid":
        image_embedder = ReIDImageEmbedder(s.reid_model, s.reid_weights, s.device)
        if image_embedder.dim != s.vector_dim:
            raise ValueError(
                f"Re-ID model {image_embedder.model_name} produces {image_embedder.dim}-d vectors "
                f"but TL_VECTOR_DIM/Qdrant expects {s.vector_dim}."
            )
        logger.info(
            "Loading models on %s: detector=%s, ReID=%s (%s, %sd), colour=%s, text=%s, tracker=%s",
            s.device, s.detector_weights, image_embedder.model_name, image_embedder.weights,
            image_embedder.dim, s.image_embed_model, s.text_embed_model, s.tracker_backend,
        )
    else:
        image_embedder = color_embedder
        logger.info(
            "Loading models on %s: detector=%s, image=%s, text=%s, tracker=%s",
            s.device, s.detector_weights, s.image_embed_model, s.text_embed_model, s.tracker_backend,
        )
    return InferenceEngine(
        detector=YoloDetector(s.detector_weights, s.detector_confidence, s.device),
        image_embedder=image_embedder,
        text_embedder=MultilingualTextEmbedder(s.text_embed_model, s.device),
        tracker_factory=TrackerFactory(
            s.sample_fps,
            s.track_timeout_seconds,
            backend=s.tracker_backend,
            max_age=s.deepsort_max_age,
            n_init=s.deepsort_n_init,
            max_iou_distance=s.deepsort_max_iou_distance,
            max_cosine_distance=s.deepsort_max_cosine_distance,
        ),
        plate_reader=PaddlePlateReader() if s.enable_ocr else None,
        color_embedder=color_embedder if s.embedding_backend == "reid" else None,
        foreground_color=s.foreground_color,
        color_min_conf=s.color_min_conf,
        max_embeddings=s.max_shot_embeddings,
        min_quality_ratio=s.shot_min_quality_ratio,
        min_shot_gap_ms=s.shot_min_gap_ms,
    )


def build_engine() -> InferenceEngine:
    return build_ai_engine(get_settings())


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
        return _engine(request).describe_image(body.image_b64)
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
    return {"status": "ok", "worker_id": socket.gethostname(), "active_run": worker.active_run,
            "last_error": worker.last_error, "last_success": worker.last_success}
