"""The original AI service with ViCLIP-OT (see __init__.py):

  uvicorn viclip_overlay.ai:app --host 0.0.0.0 --port 8100 --workers 1     (PYTHONPATH=/opt/overlay, cwd /app)

The ORIGINAL build_engine() builds the engine (YOLO, ByteTrack, CLIP, optional OCR); this module then swaps the
embedders according to TL_VICLIP_MODE / TL_VICLIP_COLOR, like scripts/eval/reid_overlay/ai.py.
"""

from __future__ import annotations

import logging

import numpy as np
from fastapi import Request
from pydantic import BaseModel

from trafficlens.ai import main as original
from trafficlens.ai.engine import InferenceEngine, decode
from trafficlens.core.performance import measure

from .config import ViclipSettings
from .models import ViclipImageEmbedder, ViclipTextEmbedder
from .rerank import SideIndexedVectors

logger = logging.getLogger(__name__)

_original_build_engine = original.build_engine
_original_build_worker_vectors = original.build_worker_vectors


class ViclipEngine(InferenceEngine):
    """Replace mode with TL_VICLIP_COLOR=clip: colour from CLIP (original ``_describe``), embeddings from ViCLIP-OT."""

    viclip_images: ViclipImageEmbedder

    def _describe(self, pending):
        super()._describe(pending)
        done = [(det, crop) for det, crop in pending if "crop" in det]
        if not done:
            return
        with measure("image_embedding", "embed", implementation="ViclipImageEmbedder", input_count=len(done), unit="crops"):
            vectors = self.viclip_images.embed_images([crop for _, crop in done])
        for (det, _), vector in zip(done, vectors, strict=True):
            det["crop"]["embedding"] = [round(float(v), 6) for v in vector]

    def embed_image(self, image_b64: str) -> list[float]:
        import cv2

        try:
            image = decode(image_b64)
        except cv2.error as exc:
            raise ValueError("Ảnh tải lên không đọc được") from exc
        with self._lock:
            return self.viclip_images.embed_images([image])[0].astype(float).tolist()


def apply(engine: InferenceEngine, settings: ViclipSettings, model=None) -> InferenceEngine:
    if settings.mode == "rerank":
        return engine  # CLIP everywhere; ViCLIP-OT only for the side index and the re-ranking query
    images = ViclipImageEmbedder(settings, model)
    engine.text_embedder = ViclipTextEmbedder(settings, images.model)
    if settings.color == "viclip":
        engine.image_embedder = images
        engine._color_vectors = images.embed_prompts(_color_prompts())
        engine._person_color_vectors = images.embed_prompts(_person_color_prompts())
    else:
        engine.__class__ = ViclipEngine
        engine.viclip_images = images
    return engine


def _color_prompts() -> list[str]:
    from trafficlens.domain.vocabulary import COLOR_PROMPTS

    return [COLOR_PROMPTS[c] for c in COLOR_PROMPTS]


def _person_color_prompts() -> list[str]:
    from trafficlens.domain.vocabulary import PERSON_COLOR_PROMPTS

    return [PERSON_COLOR_PROMPTS[c] for c in PERSON_COLOR_PROMPTS]


def build_engine() -> InferenceEngine:
    settings = ViclipSettings()
    engine = apply(_original_build_engine(), settings)
    logger.info("ViCLIP-OT overlay: mode=%s colour=%s model=%s@%s", settings.mode, settings.color, settings.model, settings.revision[:7])
    return engine


def build_worker_vectors(s):
    vectors = _original_build_worker_vectors(s)
    settings = ViclipSettings()
    if settings.mode != "rerank":
        return vectors
    from trafficlens.infra.storage import build_store
    from trafficlens.infra.vectors import VectorIndex

    side = VectorIndex.connect(s.qdrant_url, settings.side_collection, 768)
    images = ViclipImageEmbedder(settings)
    return SideIndexedVectors(vectors, side, build_store(s), lambda image: images.embed_images([image])[0].astype(float).tolist())


class _Texts(BaseModel):
    texts: list[str]


def viclip_embed_text(body: _Texts, request: Request) -> dict:
    """ViCLIP-OT text vectors whatever the mode (the API's re-ranking query in rerank mode)."""
    embedder = ViclipTextEmbedder(ViclipSettings())
    with measure("text_embedding", "embed", implementation="ViclipTextEmbedder", input_count=len(body.texts), unit="texts"):
        vectors = embedder.embed_texts(body.texts)
    return {"vectors": np.asarray(vectors, dtype=float).tolist()}


# The lifespan looks both names up in the module at startup.
original.build_engine = build_engine
original.build_worker_vectors = build_worker_vectors
app = original.app
if not any(getattr(r, "path", None) == "/v1/viclip/embed/text" for r in app.routes):
    app.post("/v1/viclip/embed/text")(viclip_embed_text)
