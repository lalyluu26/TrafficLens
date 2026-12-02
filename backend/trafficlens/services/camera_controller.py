"""Virtual-camera orchestration: run lifecycle, control messages and pipeline progress.

The backend owns the state machine that ``src/services/mock/pipeline.ts`` simulates in the browser:

* a camera plays one Streaming run at a time at 1× speed; Offline runs are processed at full speed;
* a run becomes ``played`` only when BOTH playback and indexing reached the end of the video;
* then the next waiting run starts automatically if the camera is still playing, otherwise the camera
  becomes ``ready`` (more waiting) or ``finished`` ("Đã phát hết").
"""

from __future__ import annotations

import logging
from datetime import timedelta

from sqlalchemy.orm import Session

from ..core.errors import DomainError
from ..core.logging import log_buffer
from ..core.util import as_utc, iso, utcnow
from ..db.models import CameraRow, RunRow, SourceRow
from ..domain import rules
from ..pipeline.messages import ControlMessage, ProgressMessage
from ..repositories.catalog import CameraRepository, RunRepository, SourceRepository
from .context import AppContext

logger = logging.getLogger(__name__)


class CameraController:
    def __init__(self, ctx: AppContext) -> None:
        self.ctx = ctx

    # ------------------------------------------------------------------ control messages
    def _control(self, action: str, camera: CameraRow, run: RunRow, source: SourceRow | None) -> ControlMessage:
        return ControlMessage(
            action=action,  # type: ignore[arg-type]
            run_id=run.id,
            camera_id=camera.id,
            source_id=run.source_id,
            object_key=source.object_key if source else "",
            mode=run.mode,  # type: ignore[arg-type]
            from_second=run.indexed if run.mode == "offline" else run.elapsed,
            duration=source.duration if source else 0,
            fps=camera.fps,
            event_base=iso(run.start_at) or "",
        )

    def begin(self, session: Session, camera: CameraRow, run: RunRow, outbox: list[ControlMessage]) -> None:
        """Start or resume a Streaming run (``begin`` in mock/pipeline.ts)."""
        source = SourceRepository(session).get(run.source_id)
        if source is None:
            raise DomainError("Chọn lại video nguồn để phát.")
        run.mode = "streaming"
        run.status = "playing"
        if run.start_at is None:
            # Event time base: the original recording time when the dataset declares it (needed for
            # cross-camera travel-time constraints), otherwise the wall-clock start of playback.
            run.start_at = as_utc(source.recorded_at) if source.recorded_at else utcnow() - timedelta(
                seconds=run.elapsed
            )
        run.kafka = run.indexed if run.kafka is None else run.kafka
        run.spark = run.indexed if run.spark is None else run.spark
        run.ai = run.indexed if run.ai is None else run.ai
        camera.state = "playing"
        outbox.append(self._control("start", camera, run, source))

    def pause(self, camera: CameraRow, run: RunRow | None, outbox: list[ControlMessage]) -> None:
        camera.state = "paused"
        if run is not None:
            run.status = "paused"
            outbox.append(self._control("pause", camera, run, None))

    def start_offline(self, session: Session, camera: CameraRow, run: RunRow, outbox: list[ControlMessage]) -> None:
        source = SourceRepository(session).get(run.source_id)
        if source is None:
            raise DomainError("Nguồn video hoặc camera không hợp lệ.")
        outbox.append(self._control("start", camera, run, source))

    def stop(self, camera_id: str, run: RunRow, outbox: list[ControlMessage]) -> None:
        outbox.append(
            ControlMessage(action="stop", run_id=run.id, camera_id=camera_id, source_id=run.source_id, mode=run.mode)  # type: ignore[arg-type]
        )

    # ------------------------------------------------------------------ progress
    def apply_progress(self, msg: ProgressMessage) -> None:
        self.ctx.metrics.record_stage(msg.stage, msg.frames, msg.at, msg.latency_seconds)
        if msg.error:
            log_buffer.add(_component(msg.stage), "error", msg.error)
        outbox: list[ControlMessage] = []
        with self.ctx.lock, self.ctx.db.session() as session:
            run = RunRepository(session).get(msg.run_id)
            if run is None:
                return  # run was reset/removed while frames were in flight
            source = SourceRepository(session).get(run.source_id)
            camera = CameraRepository(session).get(run.camera_id)
            if source is None or camera is None:
                return
            self._update_counters(run, msg, source.duration)
            self._complete_if_done(session, camera, run, source, outbox)
        self.ctx.publish_control(outbox)

    @staticmethod
    def _update_counters(run: RunRow, msg: ProgressMessage, duration: int) -> None:
        value = max(0, min(msg.value, duration))
        if run.mode == "offline":
            if msg.stage == "indexed":
                run.indexed = max(run.indexed, value)
                run.elapsed = run.indexed
            return
        if run.status == "waiting":
            return
        current = {
            "camera": run.elapsed,
            "kafka": run.kafka or 0,
            "spark": run.spark or 0,
            "ai": run.ai or 0,
            "indexed": run.indexed,
        }
        current[msg.stage] = max(current[msg.stage], value)
        run.elapsed = current["camera"]
        run.kafka, run.spark, run.ai, run.indexed = rules.clamp_stages(
            current["camera"], current["kafka"], current["spark"], current["ai"], current["indexed"]
        )

    def _complete_if_done(
        self, session: Session, camera: CameraRow, run: RunRow, source: SourceRow, outbox: list[ControlMessage]
    ) -> None:
        duration = source.duration
        if run.mode == "offline":
            if run.status == "processing" and run.indexed >= duration:
                run.status = "played"
                run.completed_at = utcnow()
                log_buffer.add("Vector Database", "info", f"Hoàn tất Offline {source.name} tại {camera.id}.")
            return
        if run.status not in ("playing", "paused") or run.elapsed < duration or run.indexed < duration:
            return
        run.status = "played"
        run.completed_at = utcnow()
        log_buffer.add("Vector Database", "info", f"Đã lập chỉ mục toàn bộ {source.name} tại {camera.id}.")
        session.flush()
        waiting = rules.queue(camera)
        if waiting and camera.state == "playing":
            try:
                self.begin(session, camera, waiting[0], outbox)  # type: ignore[arg-type]
            except DomainError:
                camera.state = "ready"
        else:
            camera.state = "ready" if waiting else "finished"

    # ------------------------------------------------------------------ recovery
    def recover_after_restart(self) -> None:
        """Like the mock after reload: playing cameras become paused; Offline work is re-issued."""
        outbox: list[ControlMessage] = []
        with self.ctx.lock, self.ctx.db.session() as session:
            for camera in CameraRepository(session).list():
                if camera.state == "playing":
                    camera.state = "paused"
                for run in camera.runs:
                    if run.status == "playing":
                        run.status = "paused"
                    if run.mode == "offline" and run.status == "processing":
                        self.start_offline(session, camera, run, outbox)
        self.ctx.publish_control(outbox)

    def resend_active(self) -> None:
        """The simulator restarted: send ``start`` again for every run it should be producing."""
        outbox: list[ControlMessage] = []
        with self.ctx.lock, self.ctx.db.session() as session:
            sources = SourceRepository(session)
            for camera in CameraRepository(session).list():
                for run in camera.runs:
                    if run.status in ("playing", "processing"):
                        outbox.append(self._control("start", camera, run, sources.get(run.source_id)))
        self.ctx.publish_control(outbox)


def _component(stage: str) -> str:
    return {
        "camera": "Camera Simulator",
        "kafka": "Kafka",
        "spark": "Spark",
        "ai": "AI Service",
        "indexed": "Vector Database",
    }.get(stage, stage)
