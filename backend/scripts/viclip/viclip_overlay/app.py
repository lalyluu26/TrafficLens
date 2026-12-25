"""The original API (create_app, Container.build) with the ViCLIP-OT re-ranking of fallback (ii):

  uvicorn viclip_overlay.app:app --host 0.0.0.0 --port 8000      (PYTHONPATH=/opt/overlay, cwd /app)

TL_VICLIP_MODE=replace → the original container (only TL_VECTOR_DIM / TL_QDRANT_COLLECTION differ).
TL_VICLIP_MODE=rerank  → Container.build gets a RerankVectorIndex and a TextMemo AI client (see rerank.py).
"""

from __future__ import annotations

import httpx

from trafficlens.api.container import Container
from trafficlens.api.main import create_app
from trafficlens.core.config import Settings, get_settings
from trafficlens.infra.ai_client import HttpAiClient
from trafficlens.infra.vectors import VectorIndex

from .config import ViclipSettings
from .rerank import RerankVectorIndex, TextMemo

__all__ = ["app", "build_container"]


def build_container(settings: Settings) -> Container:
    viclip = ViclipSettings()
    if viclip.mode != "rerank":
        return Container.build(settings)
    memo = TextMemo(HttpAiClient(settings.ai_service_url, settings.ai_timeout_seconds))
    client = httpx.Client(base_url=settings.ai_service_url.rstrip("/"), timeout=viclip.timeout_seconds)

    def embed_query(text: str) -> list[float]:
        response = client.post("/v1/viclip/embed/text", json={"texts": [text]})
        response.raise_for_status()
        return response.json()["vectors"][0]

    vectors = RerankVectorIndex(
        VectorIndex.connect(settings.qdrant_url, settings.qdrant_collection, settings.vector_dim),
        VectorIndex.connect(settings.qdrant_url, viclip.side_collection, 768),
        memo,
        embed_query,
        min_score=settings.semantic_min_score,
        top_n=viclip.rerank_top_n,
        k=viclip.rrf_k,
    )
    return Container.build(settings, vectors=vectors, ai=memo)


app = create_app(get_settings(), container_factory=build_container)

# On the UA-DETRAC stack the API also runs detrac_overlay (GET /api/events); keep that route when it is mounted.
try:
    from detrac_overlay.events import router as _detrac_events
except ImportError:
    _detrac_events = None
if _detrac_events is not None:
    app.include_router(_detrac_events, prefix=get_settings().api_prefix)
