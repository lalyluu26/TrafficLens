"""AI worker with two branches:  uvicorn dualbranch_overlay.ai:app --host 0.0.0.0 --port 8100 --workers 1

The base application (TL_DUAL_AI_BASE, default aifix_overlay.ai) is imported first and installs its own patches; this
module extends whatever is installed then.
"""

from __future__ import annotations

import importlib
import json
import logging

from fastapi import Request
from pydantic import BaseModel, Field

from trafficlens.ai import main as original
from trafficlens.core.config import get_settings

from . import ingest, linking, store
from .config import DualSettings
from .encoders import BranchEncoders

logger = logging.getLogger(__name__)

settings = DualSettings()
base = importlib.import_module(settings.ai_base)
_build_engine, _build_worker_vectors = original.build_engine, original.build_worker_vectors


def build_engine():
    engine = _build_engine()
    engine.dual_encoders = BranchEncoders(engine.image_embedder, settings.encoder_dir, settings.encoder_dim, settings.rider_enlarge,
                                          get_settings().device)
    record(engine.dual_encoders)
    return ingest.install_encoders(engine, engine.dual_encoders)


def build_worker_vectors(s):
    vectors = _build_worker_vectors(s)
    store.attach(vectors, store.BranchIndex(store.connect(vectors, s.qdrant_url), settings.collections, s.vector_dim, settings.encoder_dim))
    return vectors


def record(encoders: BranchEncoders) -> None:
    """Which settings and checkpoints produced the data, next to the performance log (like aifix_overlay.ai)."""
    active = {"settings": settings.model_dump(mode="json"), "encoders": {k: {"id": m["id"], "metrics": m["metrics"]} for k, m in encoders.meta.items()}}
    logger.warning("dualbranch_overlay (AI) active: %s", active)
    try:
        from trafficlens.core.performance import recorder

        target = recorder()
        if target:
            path = target.directory / f"{target.instance}.dualbranch-overlay.json"
            path.write_text(json.dumps({"instance": target.instance, "overlay": "dualbranch_overlay", **active}, indent=2), encoding="utf-8")
    except Exception:  # noqa: BLE001 - provenance only
        logger.exception("dualbranch_overlay: could not write the provenance file")


class Texts(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=64)


def embed_text(body: Texts, request: Request) -> dict:
    """Standardised English descriptions in the space of the car encoder; ``encoder`` is null when it is not installed."""
    return request.app.state.engine.dual_encoders.embed_texts(body.texts)


ingest.install_engine_hooks(settings)
ingest.install_pipeline_hooks(settings)
if settings.vote:
    linking.install_voting(settings)
original.build_engine, original.build_worker_vectors = build_engine, build_worker_vectors  # looked up by the lifespan
app = base.app
app.post("/v1/dual/embed/text")(embed_text)
