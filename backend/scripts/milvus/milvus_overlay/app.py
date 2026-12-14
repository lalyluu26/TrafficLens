"""ASGI entry point of the Milvus overlay: ``uvicorn milvus_overlay.app:app`` (docker-compose.milvus.yml).

The original factory trafficlens.api.main.create_app and Container.build are used as they are (same lifespan,
workers, routes, CORS, error handlers, /api/health); the only difference is the vector index given to
Container.build: Milvus instead of Qdrant. Search, image search, trace, Reset/Delete, the Monitor page and the
"vector_db" check of /api/health therefore all run against Milvus.
"""

from __future__ import annotations

import logging

from trafficlens.api.container import Container
from trafficlens.api.main import create_app  # the original application factory, unchanged
from trafficlens.core.config import Settings, get_settings

from .config import MilvusSettings
from .vectors import MilvusVectorIndex

__all__ = ["app", "build_container"]

logger = logging.getLogger("trafficlens.milvus_overlay")


def build_container(settings: Settings) -> Container:
    milvus = MilvusSettings()
    logger.info("Milvus overlay: traffic events indexed in %s, collection %r", milvus.uri, milvus.collection)
    return Container.build(settings, vectors=MilvusVectorIndex.connect(milvus, settings.vector_dim))


app = create_app(get_settings(), container_factory=build_container)
