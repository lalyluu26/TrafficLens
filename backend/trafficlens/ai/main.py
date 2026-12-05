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
    width: int = 0
    height: int = 0


class DetectRequest(_Model):
    frames: list[FrameIn] = Field(default_factory=list)


class TextRequest(_Model):
    texts: list[str]


class ImageRequest(_Model):
    image_b64: str = Field(max_length=14_000_000)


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
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    app.state.engine = build_engine()
    logger.info("AI service ready")
    yield


app = FastAPI(title="TrafficLens AI Service", version="1.0.0", lifespan=lifespan)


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
    return {"vectors": _engine(request).embed_text(body.texts)}


@app.post("/v1/embed/image")
def embed_image(body: ImageRequest, request: Request) -> dict:
    try:
        return {"vector": _engine(request).embed_image(body.image_b64)}
    except (ValueError, cv2.error) as exc:
        raise HTTPException(status_code=400, detail="Ảnh tải lên không hợp lệ hoặc không đọc được.") from exc


@app.post("/v1/runs/release")
def release(body: ReleaseRequest, request: Request) -> dict:
    _engine(request).release(body.run_id)
    return {"released": body.run_id}


@app.get("/health")
def health(request: Request) -> dict:
    if getattr(request.app.state, "engine", None) is None:
        raise HTTPException(status_code=503, detail="loading")
    return {"status": "ok"}
