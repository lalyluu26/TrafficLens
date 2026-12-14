"""Kafka message contracts between API, Virtual Camera simulator, Spark driver and AI service."""

from __future__ import annotations

import time
from typing import Literal

from pydantic import BaseModel, Field

Stage = Literal["camera", "kafka", "spark", "ai", "indexed", "committed"]


class ControlMessage(BaseModel):
    """API → simulator (topic ``tl.control``, key = camera id)."""

    action: Literal["start", "pause", "stop"]
    run_id: str
    camera_id: str
    source_id: str = ""
    object_key: str = ""
    mode: Literal["offline", "streaming"] = "streaming"
    from_second: float = 0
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
    frame_no: int = Field(ge=0)
    offset_ms: int = Field(ge=0)
    event_time: str
    produced_at: float = Field(gt=0, allow_inf_nan=False)
    performance_created_at: float | None = None  # telemetry only
    batch_id: str | None = None
    width: int = 0
    height: int = 0
    jpeg_b64: str = ""  # backwards-compatible envelope, unused for DFN5B
    webp_b64: str = ""
    source_frame_no: int | None = Field(default=None, ge=0)
    pts: int | None = None
    interval_ms: int | None = None
    final: bool = False  # end-of-run marker: close the contiguous frame sequence
    duration: int = 0


class ProgressMessage(BaseModel):
    """Any stage → API (topic ``tl.progress``): the furthest video second reached by ``stage``."""

    run_id: str
    camera_id: str
    stage: Stage
    value: int
    frames: int = 0
    # Successful contiguous prefix, independent of batch boundaries and retry time.
    total_frames: int | None = Field(default=None, ge=0)
    latency_seconds: float | None = None
    latency_kind: Literal["batch_frame_ack"] | None = None
    latency_produced_at: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    finished: bool = False
    error: str | None = None
    paused: bool = False
    control_at: float | None = None
    at: float = Field(default_factory=time.time)


class EventMessage(BaseModel):
    """Any process → API (topic ``tl.events``): log line for the Monitor page."""

    component: str
    level: Literal["info", "error"] = "info"
    message: str
    at: float = Field(default_factory=time.time)
