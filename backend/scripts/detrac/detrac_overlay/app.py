"""ASGI entry point of the UA-DETRAC overlay: ``uvicorn detrac_overlay.app:app`` (docker-compose.detrac.yml).

The original application object ``trafficlens.api.main:app`` is imported as it is (same lifespan, workers,
routes, CORS and error handlers); the overlay only adds the read-only GeoJSON route GET {api_prefix}/events
over the PostGIS table created by scripts/detrac/alembic.
"""

from __future__ import annotations

import logging
import os

from trafficlens.api.main import app  # the original FastAPI application, unchanged
from trafficlens.core.config import get_settings

from .events import router as events_router

__all__ = ["app"]

settings = get_settings()
app.include_router(events_router, prefix=settings.api_prefix)

_videos = [v for v in os.environ.get("TL_DETRAC_VIDEOS", "").split(",") if v.strip()]
logging.getLogger("trafficlens.detrac_overlay").info(
    "UA-DETRAC overlay: GET %s/events (GeoJSON); dataset %s; %d/%d MP4 of TL_DETRAC_VIDEOS present",
    settings.api_prefix, settings.dataset_config, sum(os.path.isfile(v) for v in _videos), len(_videos),
)
