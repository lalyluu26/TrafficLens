"""FastAPI application: ``uvicorn trafficlens.api.main:app``."""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ..core.config import Settings, get_settings
from ..core.errors import DomainError, ServiceUnavailableError
from ..core.logging import configure_logging
from .container import Container
from .routers import commands, media, state, videos

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    container_factory: Callable[[Settings], Container] | None = None,
    start_workers: bool = True,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        container = (container_factory or Container.build)(settings)
        app.state.container = container
        if start_workers:
            container.start_workers()
        logger.info("TrafficLens API ready")
        try:
            yield
        finally:
            container.stop_workers()

    app = FastAPI(title="TrafficLens API", version="1.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["Content-Range", "Accept-Ranges", "Content-Length"],
    )

    @app.exception_handler(DomainError)
    async def domain_error(_: Request, exc: DomainError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    @app.exception_handler(ServiceUnavailableError)
    async def unavailable(_: Request, exc: ServiceUnavailableError) -> JSONResponse:
        logger.warning("Dependency unavailable: %s", exc.message)
        return JSONResponse(status_code=503, content={"detail": exc.message})

    for router in (state.router, commands.router, videos.router, media.router):
        app.include_router(router, prefix=settings.api_prefix)

    @app.get(f"{settings.api_prefix}/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


# The container (database, Kafka, Qdrant...) is only built in the lifespan, so importing is cheap.
app = create_app()
