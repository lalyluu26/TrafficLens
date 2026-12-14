"""Internal Spark executor HTTP sink, one ordered chunk at a time per run."""
from contextlib import asynccontextmanager
import logging
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..api.container import Container
from ..core.config import get_settings
from ..core.logging import configure_logging
from ..pipeline.messages import FrameMessage, ProgressMessage
from .identity import CHECKPOINT, DIMENSION, EXPECTED_SHA256, MODEL

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app):
    configure_logging()
    container = Container.build(get_settings(), seed=False)
    app.state.indexer = container.search.frames
    try:
        yield
    finally:
        app.state.indexer.close()
        container.ctx.bus.close()


app = FastAPI(lifespan=lifespan)


class Chunk(BaseModel):
    frames: list[FrameMessage] = Field(min_length=1, max_length=128)


@app.get("/health")
def health():
    encoder = app.state.indexer.models["dfn5b"].encoder
    try:
        detail = encoder.http.get("health", timeout=5).raise_for_status().json()
        if (detail["model"], detail["checkpoint"], detail["dimension"], detail["checkpoint_sha256"]) != (
            MODEL, CHECKPOINT, DIMENSION, EXPECTED_SHA256
        ) or not detail["model_loaded"]:
            raise ValueError("Encoder identity mismatch")
        return detail
    except Exception as exc:
        raise HTTPException(503, "DFN5B unavailable") from exc


@app.post("/v1/pipeline")
def pipeline(body: Chunk):
    worker = app.state.indexer
    settings = worker.ctx.settings
    for frame in body.frames:
        for attempt in range(max(1, settings.ai_retries)):
            try:
                worker.consume(frame)
                break
            except Exception as exc:
                logger.exception("Failed run=%s sequence=%s", frame.run_id, frame.frame_no)
                if attempt + 1 >= settings.ai_retries:
                    msg = ProgressMessage(run_id=frame.run_id, camera_id=frame.camera_id, stage="indexed",
                                          value=0, error=type(exc).__name__)
                    worker.ctx.bus.publish(settings.topic_progress, frame.camera_id, msg.model_dump())
                    worker.ctx.bus.flush(30)
                    raise HTTPException(503, "Batch not committed") from exc
                time.sleep(settings.ai_retry_backoff_seconds * (attempt + 1))
    worker.ctx.bus.flush(30)
    return {"acknowledged": len(body.frames)}
