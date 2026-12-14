from __future__ import annotations

import time
from typing import Any

from trafficlens.api.container import Container
from trafficlens.core.util import uid, utcnow
from trafficlens.db.models import SourceRow
from trafficlens.infra.bus import InMemoryBus
from trafficlens.pipeline.messages import ProgressMessage
from trafficlens.pipeline.processor import BatchProcessor
from trafficlens.schemas.commands import command_adapter
from trafficlens.simulator.main import SimulatorService
from trafficlens.simulator.player import VideoCache


def cmd(container: Container, payload: dict[str, Any]) -> None:
    container.commands.execute(command_adapter.validate_python(payload))


def state(container: Container) -> dict[str, Any]:
    return container.state.build().to_json_dict()


def camera(container: Container, camera_id: str) -> dict[str, Any]:
    return next(c for c in state(container)["cameras"] if c["id"] == camera_id)


def add_source(container: Container, name: str, duration: int) -> str:
    source_id = uid("src")
    with container.ctx.db.session() as s:
        s.add(SourceRow(id=source_id, name=name, duration=duration, size=1000, scene=0, tags=[],
                        created_at=utcnow(), object_key=f"videos/{source_id}.mp4"))
    return source_id


def progress(container: Container, run_id: str, camera_id: str, stage: str, value: int) -> None:
    with container.ctx.db.session() as s:
        from trafficlens.db.models import RunRow
        run = s.get(RunRow, run_id)
        source = s.get(SourceRow, run.source_id) if run else None
    container.controller.apply_progress(ProgressMessage(run_id=run_id, camera_id=camera_id, stage=stage, value=value,
                                                       total_frames=value * next(c.fps for c in container.state.build().cameras if c.id == camera_id),
                                                       finished=bool(source and value >= source.duration)))  # type: ignore[arg-type]


def advance(container: Container, run_id: str, camera_id: str, played: int, indexed: int) -> None:
    """Simulate the pipeline: playback reached ``played`` seconds, indexing reached ``indexed``."""
    progress(container, run_id, camera_id, "camera", played)
    for stage in ("kafka", "spark", "ai", "indexed", "committed"):
        progress(container, run_id, camera_id, stage, indexed)


class PipelineHarness:
    """Runs simulator → (frames) → Spark batch processor → (progress) → API in one process."""

    def __init__(self, container: Container, bus: InMemoryBus) -> None:
        s = container.ctx.settings
        self.container = container
        self.bus = bus
        self.simulator = SimulatorService(s, bus, VideoCache(container.ctx.store, s.cache_dir))
        self.processor = BatchProcessor.from_settings(
            s, container.ctx.db, container.ctx.ai, container.ctx.store, container.ctx.vectors, bus
        )

    def pump(self, timeout: float = 30.0) -> None:
        s = self.container.ctx.settings
        deadline = time.time() + timeout
        while time.time() < deadline:
            self.bus.drain([s.topic_control], "trafficlens-simulator", self.simulator.handle)
            frames: list[dict[str, Any]] = []
            self.bus.drain([s.topic_frames], "spark", lambda _t, p, sink=frames: sink.append(p))
            for i in range(0, len(frames), 8):
                chunk = frames[i : i + 8]
                self.processor.process(chunk)
                # The harness replaces Spark with an in-process batch; emulate
                # its successful checkpoint acknowledgement after processing.
                for frame in chunk:
                    self.bus.publish(s.topic_progress, frame['camera_id'], ProgressMessage(
                        run_id=frame['run_id'], camera_id=frame['camera_id'], stage='committed',
                        value=frame['duration'] if frame['final'] else frame['offset_ms']//1000,
                        total_frames=frame['frame_no'] if frame['final'] else frame['frame_no']+1,
                        finished=frame['final']).model_dump())
            handled = self.bus.drain([s.topic_progress, s.topic_events], "trafficlens-api", self.container.handle_message)
            busy = any(p.is_alive() for p in self.simulator.players.values())
            if not frames and not handled and not busy:
                return
            time.sleep(0.05)
        raise TimeoutError("pipeline did not settle")
