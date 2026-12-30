"""FastAPI application: ``uvicorn trafficlens.api.main:app``."""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from ..core.config import Settings, get_settings
from ..core.errors import DomainError, ServiceUnavailableError
from ..core.logging import configure_logging
from .container import Container
from .routers import commands, media, state, videos, orchestration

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

    for router in (state.router, commands.router, videos.router, media.router, orchestration.router):
        app.include_router(router, prefix=settings.api_prefix)

    @app.get(f"{settings.api_prefix}/health")
    def health(request: Request) -> JSONResponse:
        """Real readiness check: PostgreSQL and Qdrant must answer (AI/object store are reported too)."""
        ctx = request.app.state.container.ctx
        checks: dict[str, str] = {}
        try:
            with ctx.db.session() as session:
                session.execute(text("SELECT 1"))
            checks["database"] = "ok"
        except Exception as exc:  # noqa: BLE001 - any driver error means "down"
            checks["database"] = f"down: {exc.__class__.__name__}"
        checks["vector_db"] = "ok" if ctx.vectors.ping() else "down"
        checks["object_store"] = "ok" if ctx.store.ping() else "down"
        checks["ai_service"] = "ok" if ctx.ai.health() else "down"
        healthy = checks["database"] == "ok" and checks["vector_db"] == "ok"
        return JSONResponse(
            status_code=200 if healthy else 503,
            content={"status": "ok" if healthy else "degraded", "checks": checks},
        )

    @app.get(f"{settings.api_prefix}/pipeline/health")
    def pipeline_health(request: Request):
        container = request.app.state.container
        monitor = container.monitor
        monitor.probe()
        dependencies = ("database", "vectors", "store", "kafka") if settings.streaming_enabled else ("database", "vectors", "store")
        checks = {name: bool(monitor._probes.get(name)) for name in dependencies}
        checks["workers"] = bool(monitor.worker_health) and all(w["healthy"] for w in monitor.worker_health)
        if settings.streaming_enabled:
            checks["spark"] = monitor._heartbeat("spark.heartbeat") == "ok"
            checks["simulator"] = monitor._heartbeat("simulator.heartbeat") == "ok"
        return {"ready": all(checks.values()), "checks": checks, "workers": monitor.worker_health,
                "kafka_lag": monitor.kafka_lag}

    return app


# The container (database, Kafka, Qdrant...) is only built in the lifespan, so importing is cheap.
app = create_app()
