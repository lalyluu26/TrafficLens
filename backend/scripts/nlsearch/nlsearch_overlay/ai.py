"""AI worker:  uvicorn nlsearch_overlay.ai:app --host 0.0.0.0 --port 8100 --workers 1

The original build_engine() and build_worker_vectors() run first; the lifespan looks both names up in the module, in
this order, so the CLIP model already loaded for colours also fills the text collection."""

from __future__ import annotations

import logging

from trafficlens.ai import main as original
from trafficlens.core.config import get_settings

from . import deepsort_fix, trained, vehicle_type
from .config import NlsearchSettings
from .detector import TwoDetectors
from .speed import FastReidEmbedder, round_denormals_to_zero
from .textindex import TextIndexWriter

logger = logging.getLogger(__name__)
settings = NlsearchSettings()
if settings.fast_reid and get_settings().embedding_backend == "reid":
    round_denormals_to_zero()  # here, in the main thread and before any model runs: see speed.py
_build_engine = original.build_engine
_build_worker_vectors = original.build_worker_vectors
_engine = None


def needs_text_index(s) -> bool:
    """With CLIP as the main vector the original search already ranks by text."""
    return settings.text_index and s.embedding_backend == "reid"


def build_engine():
    global _engine
    s = get_settings()
    deepsort_fix.install()
    engine = _build_engine()
    if settings.second_detector and s.embedding_backend == "reid":
        from trafficlens.ai.models import YoloDetector

        second = YoloDetector(settings.second_weights, settings.second_confidence, s.device)
        engine.detector = TwoDetectors(engine.detector, second, settings.same_iou)
    if settings.fast_reid and s.embedding_backend == "reid":
        engine.image_embedder = FastReidEmbedder(engine.image_embedder)
    if settings.clip_types and s.embedding_backend == "reid":
        vehicle_type.install(engine)
        engine.type_prompts = trained.types(engine.type_prompts, settings.trained_types)
    logger.warning("nlsearch_overlay (AI) active: engine=%s detector=%s text_index=%s %s", type(engine).__name__,
                   type(engine.detector).__name__, needs_text_index(s), settings.model_dump())
    _engine = engine
    return engine


def build_worker_vectors(s):
    vectors = _build_worker_vectors(s)
    if not needs_text_index(s):
        return vectors
    from trafficlens.infra.storage import build_store
    from trafficlens.infra.vectors import VectorIndex

    engine = _engine

    def embed(image) -> list[float]:
        with engine._lock:  # one model call at a time, as for every other request of this service
            return engine.color_embedder.embed_images([image])[0].astype(float).tolist()

    text = VectorIndex.connect(s.qdrant_url, settings.text_collection, settings.text_dim)
    return TextIndexWriter(vectors, text, build_store(s), embed)


original.build_engine = build_engine
original.build_worker_vectors = build_worker_vectors
app = original.app
