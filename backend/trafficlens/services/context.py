"""Dependency container for the API process."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..core.config import Settings
from ..db.session import Database
from ..domain.topology import Topology
from ..infra.ai_client import AiBackend
from ..infra.bus import EventBus
from ..infra.storage import ObjectStore
from ..infra.vectors import VectorIndex
from ..pipeline.messages import ControlMessage
from .metrics import PipelineMetrics


@dataclass
class AppContext:
    settings: Settings
    db: Database
    store: ObjectStore
    vectors: VectorIndex
    bus: EventBus
    ai: AiBackend
    topology: Topology
    metrics: PipelineMetrics = field(default_factory=PipelineMetrics)
    # Serialises state mutations coming from HTTP commands and from the progress consumer.
    lock: threading.RLock = field(default_factory=threading.RLock)
    query_llm: Callable[[str, dict[str, Any]], dict[str, Any] | None] | None = None

    def video_url(self, source_id: str) -> str:
        return f"{self.settings.public_api_url.rstrip('/')}/media/videos/{source_id}"

    def thumbnail_url(self, track_id: str) -> str:
        return f"{self.settings.public_api_url.rstrip('/')}/media/thumbnails/{track_id}"

    def publish_control(self, messages: list[ControlMessage]) -> None:
        for msg in messages:
            self.bus.publish(self.settings.topic_control, msg.camera_id, msg.model_dump())
        if messages:
            self.bus.flush(5)
