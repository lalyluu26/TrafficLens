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
from sqlalchemy import select
from ..db.locking import pipeline_lock

from ..core.errors import DomainError
from ..core.logging import log_buffer
from ..core.util import as_utc, iso, utcnow
from ..db.models import (CameraRow, RunRow, SourceRow, PipelineStateRow, CleanupRow,
                         ProducerStateRow, SparkReceiptRow, SparkCommitRow, PipelineOffsetRow, TrackRow)
from sqlalchemy import func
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
        with self.ctx.db.session() as session:
            checkpoint = session.get(ProducerStateRow, run.id)
            resume = checkpoint.next_frame / max(camera.fps, 1) if checkpoint else 0
        return ControlMessage(
            action=action,  # type: ignore[arg-type]
            run_id=run.id,
            camera_id=camera.id,
            source_id=run.source_id,
            object_key=source.object_key if source else "",
            mode=run.mode,  # type: ignore[arg-type]
            from_second=resume,
            duration=source.duration if source else 0,
            fps=camera.fps,
            event_base=iso(run.start_at) or "",
        )

    def begin(self, session: Session, camera: CameraRow, run: RunRow, outbox: list[ControlMessage]) -> None:
        """Start or resume a Streaming run (``begin`` in mock/pipeline.ts)."""
        if not self.ctx.settings.streaming_enabled:
            raise DomainError("Chế độ hiện tại chỉ xử lý video Offline.")
        pipeline_lock(session, shared=True)
        if session.scalar(select(CleanupRow.run_id).where(CleanupRow.source_id == run.source_id, CleanupRow.completed_at.is_(None))):
            raise DomainError("Đang dọn kết quả cũ; hãy chờ hoàn tất.")
        if session.scalar(select(RunRow.id).where(RunRow.mode == "offline", RunRow.status == "processing")):
            raise DomainError("Offline đang xử lý; hãy chờ hoàn tất trước khi phát Streaming.")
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
        if run is not None:
            with self.ctx.db.session() as session:
                producer = session.get(ProducerStateRow, run.id)
                if producer and producer.eof:
                    # The broker already acknowledged EOF. There is no live
                    # source to pause; keep draining, without auto-playing queue.
                    camera.state = "paused"
                    run.status = "playing"
                    source = session.get(SourceRow, run.source_id)
                    if source:
                        self._restore_source_eof(run, source, producer.next_frame)
                    return
        camera.state = "pausing"
        if run is not None:
            run.status = "pausing"
            control = self._control("pause", camera, run, None)
            progress = dict(run.progress or {})
            progress["camera"] = {**progress.get("camera", {}), "pauseRequestedAt": control.issued_at}
            run.progress = progress
            outbox.append(control)

    def start_offline(self, session: Session, camera: CameraRow, run: RunRow, outbox: list[ControlMessage]) -> None:
        if run.execution == "direct":
            return  # The API's Offline worker claims the persisted job; no control message.
        pipeline_lock(session)
        if session.scalar(select(RunRow.id).where(RunRow.mode == "streaming", RunRow.status.in_(["playing", "pausing", "paused"]))):
            raise DomainError("Streaming chưa kết thúc; yêu cầu Offline phải chờ.")
        source = SourceRepository(session).get(run.source_id)
        if source is None:
            raise DomainError("Nguồn video hoặc camera không hợp lệ.")
        outbox.append(self._control("start", camera, run, source))

    def stop(self, camera_id: str, run: RunRow, outbox: list[ControlMessage]) -> None:
        if run.execution == "direct":
            return  # Deleting the assignment fences the direct worker at its next batch.
        outbox.append(
            ControlMessage(action="stop", run_id=run.id, camera_id=camera_id, source_id=run.source_id, mode=run.mode)  # type: ignore[arg-type]
        )

    # ------------------------------------------------------------------ progress
    def apply_progress(self, msg: ProgressMessage) -> None:
        if msg.error:
            log_buffer.add(_component(msg.stage), "error", msg.error)
        outbox: list[ControlMessage] = []
        with self.ctx.lock, self.ctx.db.session() as session:
            run = RunRepository(session).get(msg.run_id)
            if run is None:
                return  # run was reset/removed while frames were in flight
            source = SourceRepository(session).get(run.source_id)
            camera = CameraRepository(session).get(run.camera_id)
            if source is None or camera is None or msg.camera_id != run.camera_id or run.status in ("waiting", "played"):
                return
            lifecycle = msg.finished or msg.error is not None or msg.paused
            if lifecycle:
                pipeline_lock(session, shared=True)
                session.refresh(camera)
            # Ordinary counters only lock their run; an exclusive global lock here serializes workers.
            run = session.scalar(select(RunRow).where(RunRow.id == msg.run_id).with_for_update(key_share=True)
                                 .execution_options(populate_existing=True))
            if run is None:
                return
            delta = self._update_counters(run, msg, source.duration)
            if msg.paused and not msg.error and run.status == "pausing" and msg.control_at == (
                run.progress or {}).get("camera", {}).get("pauseRequestedAt"):
                camera.state = "paused"
                run.status = "playing" if (run.progress or {}).get("camera", {}).get("finished") else "paused"
            if lifecycle:
                self._complete_if_done(session, camera, run, source, outbox)
            self.ctx.stage_control(session, outbox)
        if not msg.error:
            self.ctx.metrics.record_stage(msg.stage, delta, msg.at, msg.latency_seconds,
                                          event_id=(msg.run_id, msg.stage, msg.total_frames, msg.finished)
                                          if msg.total_frames is not None else (msg.run_id, msg.stage, msg.at),
                                          latency_kind=msg.latency_kind if not msg.finished else None)
        if outbox:
            self.ctx.publish_control(outbox)

    @staticmethod
    def _update_counters(run: RunRow, msg: ProgressMessage, duration: int) -> int:
        value = max(0, min(msg.value, duration))
        progress = dict(run.progress or {})
        previous = progress.get(msg.stage, {})
        stage = dict(previous)
        delta = 0
        if msg.at >= previous.get("at", 0):
            stage.update(at=msg.at, error=msg.error)
            if msg.error:
                stage["finished"] = False
        if not msg.error:
            stage["value"] = max(previous.get("value", 0), value)
            if msg.total_frames is not None:
                delta = max(0, msg.total_frames - previous.get("frames", 0))
                stage["frames"] = max(previous.get("frames", 0), msg.total_frames)
            if msg.finished and msg.at >= previous.get("at", 0):
                stage["finished"] = True
        progress[msg.stage] = stage
        run.progress = progress
        current = {
            "camera": run.elapsed,
            "kafka": run.kafka or 0,
            "spark": run.spark or 0,
            "ai": run.ai or 0,
            "indexed": run.indexed,
        }
        # Keep raw acknowledged watermarks: messages from different producers may arrive out of order.
        for name, entry in progress.items():
            if name not in current:
                continue
            current[name] = max(current[name], entry.get("value", 0))
        run.elapsed = current["camera"]
        if run.execution == "direct":
            run.ai = min(run.elapsed, current["ai"])
            run.indexed = min(run.ai, current["indexed"])
            return delta
        run.kafka, run.spark, run.ai, run.indexed = rules.clamp_stages(
            current["camera"], current["kafka"], current["spark"], current["ai"], current["indexed"]
        )
        return delta

    def _complete_if_done(
        self, session: Session, camera: CameraRow, run: RunRow, source: SourceRow, outbox: list[ControlMessage]
    ) -> None:
        if run.execution == "direct":
            return  # OfflineCoordinator verifies the durable output before finalizing.
        duration = source.duration
        if "committed" in (run.progress or {}) and not run.progress["committed"].get("finished"):
            return
        if "committed" in (run.progress or {}):
            expected = run.progress.get("camera", {}).get("frames")
            if expected is None or any(run.progress.get(stage, {}).get("frames") != expected
                                       for stage in ("kafka", "spark", "ai", "indexed", "committed")):
                return
        checkpoint = session.get(PipelineStateRow, run.id)
        if checkpoint and (not checkpoint.finished or any(
            (checkpoint.summary or {}).get(key) for key in ("error", "failed", "pending", "aggregating")
        )):
            return
        if not run.progress or any(
            not run.progress.get(stage, {}).get("finished") or run.progress.get(stage, {}).get("error")
            for stage in ("camera", "kafka", "spark", "ai", "indexed") + (("committed",) if "committed" in run.progress else ())
        ):
            return
        if run.mode == "offline":
            if run.status == "processing" and run.indexed >= duration and not self.ctx.settings.airflow_enabled:
                run.status = "played"
                run.completed_at = utcnow()
                log_buffer.add("Vector Database", "info", f"Hoàn tất Offline {source.name} tại {camera.id}.")
            return
        if run.status not in ("playing", "pausing", "paused") or run.elapsed < duration or run.indexed < duration:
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
    @staticmethod
    def _restore_source_eof(run, source, total):
        progress = {k: dict(v) for k, v in (run.progress or {}).items()}
        for stage in ("camera", "kafka"):
            entry = progress.setdefault(stage, {})
            if not entry.get("error"):
                entry.update(value=source.duration, frames=max(total, entry.get("frames", 0)), finished=True)
        run.progress = progress
        run.elapsed = run.kafka = source.duration

    def reconcile(self) -> None:
        """Restore lifecycle from durable facts after assignment/reconnection.

        Do not synthesize latency samples, touch tracker bytes or rewrite played
        history. A delivered Spark intent is only produced by the real commit
        relay; also require its final Kafka coordinate in committed offsets.
        """
        outbox = []
        with self.ctx.lock, self.ctx.db.session() as session:
            pipeline_lock(session, shared=True)
            runs = list(session.scalars(select(RunRow).where(
                RunRow.mode == "streaming", RunRow.status.in_(["playing", "pausing", "paused"]))))
            for run in runs:
                source = session.get(SourceRow, run.source_id)
                camera = session.get(CameraRow, run.camera_id)
                producer = session.get(ProducerStateRow, run.id)
                if not source or not camera or not producer or not producer.eof:
                    continue
                total = producer.next_frame
                self._restore_source_eof(run, source, total)
                progress = {k: dict(v) for k, v in run.progress.items()}
                if run.status in ("pausing", "paused"):
                    run.status = "playing"
                    camera.state = "paused"  # retain user's intent to stop queue advancement
                checkpoint = session.get(PipelineStateRow, run.id)
                final = session.scalar(select(SparkReceiptRow).where(
                    SparkReceiptRow.run_id == run.id, SparkReceiptRow.final == 1,
                    SparkReceiptRow.frame_no == total).limit(1))
                offset = session.get(PipelineOffsetRow, final.partition) if final else None
                commit = session.scalar(select(SparkCommitRow).where(
                    SparkCommitRow.run_id == run.id, SparkCommitRow.delivered == 1
                ).order_by(SparkCommitRow.batch_id.desc()).limit(1))
                image_filter = (SparkReceiptRow.run_id == run.id, SparkReceiptRow.final == 0)
                count, first, last = session.execute(select(
                    func.count(func.distinct(SparkReceiptRow.frame_no)),
                    func.min(SparkReceiptRow.frame_no), func.max(SparkReceiptRow.frame_no)
                ).where(*image_filter)).one()
                clean = checkpoint and checkpoint.finished and checkpoint.last_frame + 1 == total and not any(
                    (checkpoint.summary or {}).get(k) for k in ("pending", "failed", "aggregating", "error"))
                tracks, indexed = session.execute(select(func.count(TrackRow.id), func.count(TrackRow.indexed_at))
                    .where(TrackRow.run_id == run.id)).one()
                clean = clean and tracks == indexed == (checkpoint.summary or {}).get("saved", 0)
                covered = count == total and (not total or (first == 0 and last == total - 1))
                committed = commit and commit.payload.get("finished") and commit.payload.get("total_frames") == total
                if clean and covered and committed and final and offset and offset.next_offset > final.offset:
                    # A newer recorded failure still requires its own success ack.
                    if not any(v.get("error") and v.get("at", 0) > checkpoint.updated_at.timestamp()
                               for v in progress.values()):
                        for stage in ("camera", "kafka", "spark", "ai", "indexed", "committed"):
                            entry = progress.setdefault(stage, {})
                            entry.update(value=source.duration, frames=max(total, entry.get("frames", 0)),
                                         finished=True, error=None)
                        run.progress = dict(progress)
                        run.spark = run.ai = run.indexed = source.duration
                self._complete_if_done(session, camera, run, source, outbox)
            self.ctx.stage_control(session, outbox)
        if outbox:
            self.ctx.publish_control(outbox)

    def recover_after_restart(self) -> None:
        """Like the mock after reload: playing cameras become paused; Offline work is re-issued."""
        outbox: list[ControlMessage] = []
        with self.ctx.lock, self.ctx.db.session() as session:
            for camera in CameraRepository(session).list():
                for run in camera.runs:
                    if self.ctx.settings.streaming_enabled and run.status in ("playing", "pausing"):
                        self.pause(camera, run, outbox)
                    if (run.mode == "offline" and run.status == "processing" and not self.ctx.settings.airflow_enabled
                        and (run.execution == "direct" or self.ctx.settings.streaming_enabled)):
                        self.start_offline(session, camera, run, outbox)
            self.ctx.stage_control(session, outbox)
        self.ctx.publish_control(outbox)

    def resend_active(self) -> None:
        """The simulator restarted: send ``start`` again for every run it should be producing."""
        outbox: list[ControlMessage] = []
        with self.ctx.lock, self.ctx.db.session() as session:
            sources = SourceRepository(session)
            for camera in CameraRepository(session).list():
                for run in camera.runs:
                    if run.execution == "direct":
                        continue
                    if run.status in ("playing", "processing"):
                        outbox.append(self._control("start", camera, run, sources.get(run.source_id)))
                    elif run.status == "pausing":
                        control = self._control("pause", camera, run, None)
                        control.issued_at = run.progress["camera"]["pauseRequestedAt"]
                        outbox.append(control)
        self.ctx.publish_control(outbox)


def _component(stage: str) -> str:
    return {
        "camera": "Camera Simulator",
        "kafka": "Kafka",
        "spark": "Spark",
        "ai": "AI Service",
        "indexed": "Vector Database",
        "committed": "Spark checkpoint",
    }.get(stage, stage)
