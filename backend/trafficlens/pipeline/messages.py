"""Kafka message contracts between API, Virtual Camera simulator, Spark driver and AI service."""

from __future__ import annotations

import time
from typing import Literal

from pydantic import BaseModel, Field

Stage = Literal["camera", "kafka", "spark", "ai", "indexed"]


class ControlMessage(BaseModel):
    """API → simulator (topic ``tl.control``, key = camera id)."""

    action: Literal["start", "pause", "stop"]
    run_id: str
    camera_id: str
    source_id: str = ""
    object_key: str = ""
    mode: Literal["offline", "streaming"] = "streaming"
    from_second: int = 0
    duration: int = 0
    fps: int = 2
    event_base: str = ""
    issued_at: float = Field(default_factory=time.time)


class FrameMessage(BaseModel):
    """Simulator → Spark (topic ``tl.frames``, key = camera id to keep per-camera order)."""

    run_id: str
    camera_id: str
    source_id: str
    mode: Literal["offline", "streaming"]
    frame_no: int
    offset_ms: int
    event_time: str
    produced_at: float
    width: int = 0
    height: int = 0
    jpeg_b64: str = ""
    final: bool = False  # end-of-run marker: flush all open tracks of this run
    duration: int = 0


class ProgressMessage(BaseModel):
    """Any stage → API (topic ``tl.progress``): the furthest video second reached by ``stage``."""

    run_id: str
    camera_id: str
    stage: Stage
    value: int
    frames: int = 0
    latency_seconds: float | None = None
    finished: bool = False
    error: str | None = None
    at: float = Field(default_factory=time.time)


class EventMessage(BaseModel):
    """Any process → API (topic ``tl.events``): log line for the Monitor page."""

    component: str
    level: Literal["info", "error"] = "info"
    message: str
    at: float = Field(default_factory=time.time)
