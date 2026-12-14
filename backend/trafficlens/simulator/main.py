"""Virtual Camera Simulator service: ``python -m trafficlens.simulator.main``.

Consumes ``tl.control`` and runs one ``VirtualCameraPlayer`` per active run. A camera never plays two
Streaming runs at once: a new ``start`` for a camera stops its previous Streaming player.
"""

from __future__ import annotations

import logging
import signal
import threading
from pathlib import Path
from typing import Any

from ..core.config import Settings, get_settings
from ..core.logging import configure_logging
from ..core.util import iso
from ..db.session import Database
from ..db.models import RunRow, SourceRow, CameraRow
from ..infra.bus import EventBus, build_bus
from ..infra.storage import build_store
from ..pipeline.messages import ControlMessage, EventMessage, ProgressMessage
from .player import VideoCache, VirtualCameraPlayer
from .checkpoint import ProducerCheckpoint

logger = logging.getLogger(__name__)


class SimulatorService:
    def __init__(self, settings: Settings, bus: EventBus, cache: VideoCache) -> None:
        self.settings = settings
        self.bus = bus
        self.cache = cache
        self.db = Database(settings.database_url)
        self.players: dict[str, VirtualCameraPlayer] = {}
        self.lock = threading.Lock()
        self.stop = threading.Event()

    def handle(self, _topic: str, payload: dict[str, Any]) -> None:
        msg = ControlMessage.model_validate(payload)
        if msg.action == "pause":
            with self.db.session() as session:
                current = session.get(RunRow, msg.run_id)
                if current is None or current.status not in ("pausing", "paused"):
                    return  # pause delivered after a newer resume
        if msg.action == "start":
            # A delayed/retried control message must not revive a paused or detached run.
            with self.db.session() as session:
                run = session.get(RunRow, msg.run_id)
                if run is None or run.status not in ("playing", "processing"):
                    return
                camera = session.get(CameraRow, run.camera_id)
                source = session.get(SourceRow, run.source_id)
                if camera is None or source is None:
                    raise RuntimeError("Active run has no camera/source")
                msg = msg.model_copy(update={"camera_id": camera.id, "source_id": source.id,
                    "mode": run.mode, "object_key": source.object_key, "duration": source.duration,
                    "fps": camera.fps, "event_base": iso(run.start_at) or "",
                    "from_second": 0})
        producer = ProducerCheckpoint(self.db, msg.run_id)
        if msg.action != "stop":
            next_frame, eof = producer.position()
            if not producer.command(msg.issued_at):
                return
            if msg.action == "start":
                if eof:
                    # Recover progress publication after a crash between persisting
                    # the broker acknowledgement and publishing its watermark.
                    for stage in ("camera", "kafka"):
                        self.bus.publish(self.settings.topic_progress, msg.camera_id, ProgressMessage(
                            run_id=msg.run_id, camera_id=msg.camera_id, stage=stage, value=msg.duration,
                            total_frames=next_frame, finished=True).model_dump())
                    self.bus.flush(30)
                    return  # Source is exhausted; Spark/AI still drain independently.
                msg = msg.model_copy(update={"from_second": next_frame / max(msg.fps, 1)})
        stopped = []
        with self.lock:
            if msg.action == "start":
                if msg.run_id in self.players:
                    return  # repeated delivery or orchestration retry: do not duplicate a live producer
                if msg.mode == "streaming":
                    for run_id, player in list(self.players.items()):
                        if player.control.camera_id == msg.camera_id and player.control.mode == "streaming":
                            stopped.append(player)
                            self._stop_run(run_id)
            else:
                player = self.players.get(msg.run_id)
                if player:
                    stopped.append(player)
                self._stop_run(msg.run_id)
        # A stop is acknowledged only after the producer exits. Never join under the callback lock.
        for player in stopped:
            player.join(timeout=30)
            if player.is_alive():
                raise RuntimeError(f"Producer did not stop: {player.control.run_id}")
            if player.error and msg.action == "pause":
                raise RuntimeError(f"Producer has not safely paused: {player.error}")
        if msg.action == "pause":
            # Also handles retries and recovery after the simulator process has exited.
            self.bus.flush(30)
            next_frame, eof = producer.position()
            with self.db.session() as session:
                current = session.get(RunRow, msg.run_id)
                source = session.get(SourceRow, current.source_id) if current else None
            duration = source.duration if source else msg.duration
            self.bus.publish(self.settings.topic_progress, msg.camera_id, ProgressMessage(
                run_id=msg.run_id, camera_id=msg.camera_id, stage="camera",
                value=duration if eof else max(0, next_frame - 1) * self.settings.retrieval_interval_ms // 1000,
                total_frames=next_frame, finished=eof, paused=True, control_at=msg.issued_at).model_dump())
            if eof:
                self.bus.publish(self.settings.topic_progress, msg.camera_id, ProgressMessage(
                    run_id=msg.run_id, camera_id=msg.camera_id, stage="kafka", value=duration,
                    total_frames=next_frame, finished=True).model_dump())
            self.bus.flush(30)
        if msg.action == "start":
            with self.lock:
                player = VirtualCameraPlayer(msg, self.settings, self.bus, self.cache, self._exited, producer)
                self.players[msg.run_id] = player
                player.start()
                logger.info("Start %s run %s from %ss (%s)", msg.camera_id, msg.run_id, msg.from_second, msg.mode)

    def _stop_run(self, run_id: str) -> None:
        # Never join while holding the lock: the player's exit callback needs it.
        player = self.players.pop(run_id, None)
        if player is not None:
            player.stop()

    def _exited(self, player: VirtualCameraPlayer) -> None:
        with self.lock:
            if self.players.get(player.control.run_id) is player:
                self.players.pop(player.control.run_id, None)

    def _event(self, message: str) -> None:
        self.bus.publish(
            self.settings.topic_events,
            "Camera Simulator",
            EventMessage(component="Camera Simulator", message=message).model_dump(),
        )

    def heartbeat(self) -> None:
        while not self.stop.wait(5):
            self._event("heartbeat:simulator.heartbeat")

    def run(self) -> None:
        threading.Thread(target=self.heartbeat, name="heartbeat", daemon=True).start()
        consumer = threading.Thread(
            target=self.bus.consume,
            args=([self.settings.topic_control], f"{self.settings.consumer_group_prefix}-simulator", self.handle, self.stop),
            name="control-consumer",
            daemon=True,
        )
        consumer.start()
        # Ask the API to re-send runs that were active before this process (re)started.
        self.stop.wait(3)
        self._event("simulator.ready")
        self.stop.wait()
        with self.lock:
            players = list(self.players.values())
            for run_id in list(self.players):
                self._stop_run(run_id)
        for player in players:
            player.join(timeout=5)
        self.bus.close()


def main() -> None:
    configure_logging()
    settings = get_settings()
    bus = build_bus(settings.bus_backend, settings.kafka_bootstrap, "trafficlens-simulator")
    service = SimulatorService(settings, bus, VideoCache(build_store(settings), Path(settings.cache_dir)))
    signal.signal(signal.SIGTERM, lambda *_: service.stop.set())
    signal.signal(signal.SIGINT, lambda *_: service.stop.set())
    service.run()


if __name__ == "__main__":
    main()
