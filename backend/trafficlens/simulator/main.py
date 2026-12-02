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
from ..infra.bus import EventBus, build_bus
from ..infra.storage import build_store
from ..pipeline.messages import ControlMessage, EventMessage
from .player import VideoCache, VirtualCameraPlayer

logger = logging.getLogger(__name__)


class SimulatorService:
    def __init__(self, settings: Settings, bus: EventBus, cache: VideoCache) -> None:
        self.settings = settings
        self.bus = bus
        self.cache = cache
        self.players: dict[str, VirtualCameraPlayer] = {}
        self.lock = threading.Lock()
        self.stop = threading.Event()

    def handle(self, _topic: str, payload: dict[str, Any]) -> None:
        msg = ControlMessage.model_validate(payload)
        with self.lock:
            if msg.action == "start":
                self._stop_run(msg.run_id)
                if msg.mode == "streaming":
                    for run_id, player in list(self.players.items()):
                        if player.control.camera_id == msg.camera_id and player.control.mode == "streaming":
                            self._stop_run(run_id)
                player = VirtualCameraPlayer(msg, self.settings, self.bus, self.cache, self._exited)
                self.players[msg.run_id] = player
                player.start()
                logger.info("Start %s run %s from %ss (%s)", msg.camera_id, msg.run_id, msg.from_second, msg.mode)
            else:
                self._stop_run(msg.run_id)
                logger.info("%s run %s on %s", msg.action.capitalize(), msg.run_id, msg.camera_id)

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
            args=([self.settings.topic_control], "trafficlens-simulator", self.handle, self.stop),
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
