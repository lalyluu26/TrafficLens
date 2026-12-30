"""Wires context, services and background workers of the API process."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any

from ..core.config import Settings
from ..core.logging import log_buffer
from ..core.util import utcnow
from ..db.models import CameraRow
from ..db.session import Database
from ..domain.topology import Topology
from ..infra.ai_client import AiBackend, HttpAiClient
from ..infra.bus import EventBus, build_bus
from ..infra.storage import ObjectStore, build_store
from ..infra.vectors import VectorIndex
from ..nlq.llm import DEFAULT_LOCAL_LLM, LlmQueryParser, LocalLlmQueryParser
from ..nlq.understanding import QueryUnderstanding
from ..pipeline.messages import EventMessage, ProgressMessage
from ..repositories.catalog import CameraRepository
from ..repositories.library import DocumentRepository
from ..schemas.state import SearchState, UiState
from ..services.camera_controller import CameraController
from ..services.command_service import CommandService
from ..services.context import AppContext
from ..services.monitor_service import MonitorService
from ..services.search_service import SearchService
from ..services.state_service import StateService
from ..services.trace_service import TraceService
from ..services.video_service import VideoService

logger = logging.getLogger(__name__)


@dataclass
class Container:
    ctx: AppContext
    controller: CameraController
    search: SearchService
    trace: TraceService
    commands: CommandService
    videos: VideoService
    monitor: MonitorService
    state: StateService
    _stop: threading.Event = field(default_factory=threading.Event)
    _threads: list[threading.Thread] = field(default_factory=list)

    @classmethod
    def build(
        cls,
        settings: Settings,
        *,
        db: Database | None = None,
        store: ObjectStore | None = None,
        vectors: VectorIndex | None = None,
        bus: EventBus | None = None,
        ai: AiBackend | None = None,
    ) -> "Container":
        db = db or Database(settings.database_url)
        db.create_schema()
        topology = Topology.load(
            settings.dataset_config, settings.default_min_travel_seconds, settings.default_max_travel_seconds
        )
        ctx = AppContext(
            settings=settings,
            db=db,
            store=store or build_store(settings),
            vectors=vectors or VectorIndex.connect(settings.qdrant_url, settings.qdrant_collection, settings.vector_dim),
            bus=bus or build_bus(settings.bus_backend if settings.streaming_enabled else "memory",
                                 settings.kafka_bootstrap, "trafficlens-api"),
            ai=ai or HttpAiClient(settings.ai_service_url, settings.ai_timeout_seconds),
            topology=topology,
        )
        llm = None
        if settings.llm_local:
            llm = LocalLlmQueryParser(
                settings.llm_model or DEFAULT_LOCAL_LLM,
                settings.device,
                settings.llm_timeout_seconds,
            )
        elif settings.llm_base_url and settings.llm_model:
            llm = LlmQueryParser(settings.llm_base_url, settings.llm_api_key, settings.llm_model, settings.llm_timeout_seconds)
        controller = CameraController(ctx)
        search = SearchService(ctx, QueryUnderstanding(topology, llm))
        trace = TraceService(ctx)
        monitor = MonitorService(ctx)
        container = cls(
            ctx=ctx,
            controller=controller,
            search=search,
            trace=trace,
            commands=CommandService(ctx, controller, search, trace),
            videos=VideoService(ctx),
            monitor=monitor,
            state=StateService(ctx, search, monitor),
        )
        container.seed()
        return container

    def seed(self) -> None:
        """First start: cameras from the dataset manifest and default UI documents."""
        with self.ctx.db.session() as session:
            docs = DocumentRepository(session)
            if docs.get("ui") is None:
                docs.put("ui", UiState().to_json_dict())
            if docs.get("search") is None:
                docs.put("search", SearchState(query="xe tải màu trắng").to_json_dict())
            cameras = CameraRepository(session)
            if self.ctx.settings.seed_cameras and not cameras.ids():
                for seq, spec in enumerate(self.ctx.topology.cameras, start=1):
                    cameras.add(
                        CameraRow(
                            id=spec.id,
                            name=spec.name,
                            location=spec.location,
                            fps=self.ctx.settings.sample_fps,
                            state="ready",
                            seq=seq,
                        )
                    )

    # ------------------------------------------------------------------ background workers
    def start_workers(self) -> None:
        self.controller.recover_after_restart()
        self.monitor.start()
        s = self.ctx.settings
        if s.streaming_enabled:
            worker = threading.Thread(
                target=self.ctx.bus.consume,
                args=([s.topic_progress, s.topic_events], f"{s.consumer_group_prefix}-api", self.handle_message, self._stop),
                kwargs={"on_recovered": self.recover_consumer},
                name="progress-consumer",
                daemon=True,
            )
            worker.start()
            self._threads.append(worker)
        if s.offline_backend == "direct":
            from ..services.offline import OfflineRunner
            offline = threading.Thread(target=OfflineRunner(self).run, name="offline-video-worker", daemon=True)
            offline.start()
            self._threads.append(offline)
        def cleanup_loop():
            from ..services.orchestration import OfflineCoordinator
            while not self._stop.is_set():
                try:
                    OfflineCoordinator(self).cleanup()
                except Exception:
                    logger.exception("Artifact cleanup will be retried")
                self._stop.wait(10)
        janitor = threading.Thread(target=cleanup_loop, name="artifact-cleanup", daemon=True)
        janitor.start()
        self._threads.append(janitor)
        log_buffer.add("API", "info", "Backend TrafficLens đã khởi động.", utcnow())

    def recover_consumer(self) -> None:
        self.controller.reconcile()
        self.controller.resend_active()

    def handle_message(self, topic: str, payload: dict[str, Any]) -> None:
        s = self.ctx.settings
        if topic == s.topic_progress:
            self.controller.apply_progress(ProgressMessage.model_validate(payload))
            return
        event = EventMessage.model_validate(payload)
        if event.message.startswith("heartbeat:"):
            self.ctx.metrics.touch(event.message.removeprefix("heartbeat:"))
            return
        if event.message == "simulator.ready":
            self.ctx.metrics.touch("simulator.heartbeat")
            log_buffer.add(event.component, "info", "Bộ giả lập camera sẵn sàng; gửi lại các lượt đang chạy.")
            self.controller.resend_active()
            return
        log_buffer.add(event.component, event.level, event.message)

    def stop_workers(self) -> None:
        self._stop.set()
        self.monitor.stop()
        self.ctx.bus.close()
