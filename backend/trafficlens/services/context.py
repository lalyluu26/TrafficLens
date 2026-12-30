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

    def boxes_url(self, track_id: str) -> str:
        return f"{self.settings.public_api_url.rstrip('/')}/media/tracks/{track_id}/boxes"

    def publish_control(self, messages: list[ControlMessage]) -> None:
        from sqlalchemy import select
        from ..db.locking import pipeline_lock
        from ..db.models import ControlOutboxRow, RunRow
        if messages:
            with self.db.session() as session:
                pipeline_lock(session, shared=True)
                self.stage_control(session, messages)
        with self.db.session() as session:
            pipeline_lock(session, shared=True)
            for row in session.scalars(select(ControlOutboxRow).order_by(ControlOutboxRow.issued_at).with_for_update()):
                msg = ControlMessage.model_validate(row.payload)
                run = session.get(RunRow, msg.run_id)
                if run and run.execution == "direct":
                    session.delete(row)
                    continue
                if not self.settings.streaming_enabled:
                    continue  # Keep legacy Streaming controls for the next full-stack start.
                if msg.action != "start" or (run and run.status in ("playing", "processing")):
                    self.bus.publish(self.settings.topic_control, msg.camera_id, msg.model_dump())
                    self.bus.flush(30)
                session.delete(row)

    @staticmethod
    def stage_control(session, messages):
        import hashlib
        from ..db.models import ControlOutboxRow
        for msg in messages:
            key = hashlib.sha256(f"{msg.run_id}:{msg.action}:{msg.issued_at}".encode()).hexdigest()
            session.merge(ControlOutboxRow(id=key, payload=msg.model_dump(), issued_at=msg.issued_at))
