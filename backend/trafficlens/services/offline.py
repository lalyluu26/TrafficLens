"""Read stored videos in bounded batches and call the durable AI worker directly.

No simulator, broker, Spark job or Airflow DAG participates. PostgreSQL owns the
queue and the AI checkpoint; a restarted API re-decodes the deterministic prefix
and continues after the last acknowledged frame without resetting the tracker.
"""
from __future__ import annotations

import base64
import logging
import time
from contextlib import contextmanager
from datetime import timedelta

import cv2
from sqlalchemy import select, text

from ..core.errors import ServiceUnavailableError
from ..core.logging import log_buffer
from ..core.util import iso, utcnow
from ..db.locking import pipeline_lock
from ..db.models import CameraRow, CleanupRow, PipelineStateRow, RunRow, SourceRow
from ..pipeline.messages import FrameMessage, ProgressMessage
from ..simulator.player import VideoCache

logger = logging.getLogger(__name__)


class Cancelled(Exception):
    """Shutdown or explicit detachment; retain the last durable checkpoint."""


class OfflineRunner:
    def __init__(self, container):
        self.c, self.ctx, self.stop = container, container.ctx, container._stop
        self.cache = VideoCache(self.ctx.store, self.ctx.settings.cache_dir / "offline")
        self.batch_size = min(256, max(1, self.ctx.settings.ai_batch_size))
        self.stage = "camera"

    def run(self):
        from .orchestration import OfflineCoordinator

        next_import = 0.0
        while not self.stop.is_set():
            try:
                if time.monotonic() >= next_import:
                    next_import = time.monotonic() + 60
                    try:
                        OfflineCoordinator(self.c).dataset()
                    except Exception:
                        logger.exception("Offline dataset import unavailable; uploaded videos can still be processed")
                worked = self.run_once()
            except Exception:
                logger.exception("Offline queue unavailable; retrying")
                worked = False
            self.stop.wait(0.1 if worked else 1)

    @contextmanager
    def _lease(self):
        # One direct job at a time, even if several API processes share the database.
        # This connection holds only an advisory lock, never a run/deletion fence.
        with self.ctx.db.engine.connect() as connection:
            postgres = connection.dialect.name == "postgresql"
            acquired = not postgres or connection.scalar(text("SELECT pg_try_advisory_lock(74819204)"))
            connection.commit()  # A session advisory lock survives commit; avoid an idle video-long transaction.
            try:
                yield acquired
            finally:
                if postgres and acquired:
                    connection.execute(text("SELECT pg_advisory_unlock(74819204)"))
                    connection.commit()

    def run_once(self):
        with self._lease() as acquired:
            if not acquired or self.stop.is_set():
                return False
            job = self._claim()
            if job is None:
                return False
            run, source, camera = job
            self.stage = "camera"
            try:
                self._process(run, source, camera)
            except Cancelled:
                pass
            except Exception as exc:
                logger.exception("Offline video failed: %s", run.id)
                self.c.controller.apply_progress(ProgressMessage(
                    run_id=run.id, camera_id=camera.id, stage=self.stage, value=0, error=str(exc)))
            return True

    def _claim(self):
        with self.ctx.lock, self.ctx.db.session() as session:
            pipeline_lock(session)
            if self.ctx.settings.streaming_enabled and session.scalar(select(RunRow.id).where(
                RunRow.mode == "streaming", RunRow.status.in_(["playing", "pausing", "paused"]))):
                return None
            jobs = session.scalars(select(RunRow).where(
                RunRow.mode == "offline", RunRow.execution == "direct",
                RunRow.status.in_(["waiting", "processing"])).order_by(RunRow.seq, RunRow.id))
            for run in jobs:
                if any(stage.get("error") for stage in (run.progress or {}).values()):
                    continue  # Visible failure; "Xử lý lại" creates a clean job.
                if session.scalar(select(CleanupRow.run_id).where(
                    CleanupRow.source_id == run.source_id, CleanupRow.completed_at.is_(None))):
                    continue
                source = session.get(SourceRow, run.source_id)
                camera = session.get(CameraRow, run.camera_id)
                if source is None or camera is None:
                    continue
                # Offline-only deployments select one sampling rate for both the
                # decoder and ByteTrack. Cameras may predate the active profile.
                if run.status == "waiting" and not self.ctx.settings.streaming_enabled:
                    camera.fps = self.ctx.settings.sample_fps
                run.status = "processing"
                run.start_at = run.start_at or source.recorded_at or utcnow()
                return run, source, camera
        return None

    def _check_live(self, run_id):
        if self.stop.is_set():
            raise Cancelled()
        with self.ctx.db.session() as session:
            run = session.get(RunRow, run_id)
            if run is None or run.execution != "direct" or run.status != "processing":
                raise Cancelled()

    def _progress(self, run, stage, value, total, *, finished=False):
        self.c.controller.apply_progress(ProgressMessage(
            run_id=run.id, camera_id=run.camera_id, stage=stage, value=value,
            total_frames=total, finished=finished))

    def _process(self, run, source, camera):
        from .orchestration import OfflineCoordinator

        if self.ctx.store.size(source.object_key) != source.size:
            raise RuntimeError("Video nguồn bị thiếu hoặc chưa được tải lên đầy đủ.")
        with self.ctx.db.session() as session:
            checkpoint = session.get(PipelineStateRow, run.id)
            last = checkpoint.last_frame if checkpoint else -1
            finished = bool(checkpoint and checkpoint.finished)
        total = last + 1
        if not finished:
            batch = []
            for frame in self._frames(run, source, camera):
                total = frame.frame_no + 1
                if frame.frame_no <= last:
                    continue
                batch.append(frame)
                if len(batch) >= self.batch_size:
                    self._send(run, batch)
                    batch = []
            if batch:
                self._send(run, batch)
            if total == 0:
                raise RuntimeError("Video không có khung hình hợp lệ để phân tích.")
            self._check_live(run.id)
            self._progress(run, "camera", source.duration, total, finished=True)
            end = FrameMessage(run_id=run.id, camera_id=run.camera_id, source_id=run.source_id,
                mode="offline", frame_no=total, offset_ms=source.duration * 1000,
                event_time=iso(run.start_at + timedelta(seconds=source.duration)),
                produced_at=time.time(), duration=source.duration, final=True)
            self._send(run, [end])
        # Also restores acknowledgements if the API exited after the AI committed EOF.
        self.stage = "indexed"
        self._check_live(run.id)
        for stage in ("camera", "ai", "indexed"):
            self._progress(run, stage, source.duration, total, finished=True)
        if not OfflineCoordinator(self.c).verify([run.id], finalize=True):
            raise RuntimeError("Kết quả Offline chưa đầy đủ; chưa thể đánh dấu hoàn tất.")
        log_buffer.add("Offline", "info", f"Đã phân tích video {source.name} tại {camera.id}.")

    def _send(self, run, frames):
        self._check_live(run.id)
        head = frames[-1]
        total = head.frame_no if head.final else head.frame_no + 1
        value = head.duration if head.final else head.offset_ms // 1000
        if not head.final:
            self._progress(run, "camera", value, total)
        self.stage = "ai"
        for attempt in range(max(1, self.ctx.settings.ai_retries)):
            try:
                result = self.ctx.ai.process_pipeline([f.model_dump() for f in frames])
                if result.get("stale"):
                    raise Cancelled()
                break
            except ServiceUnavailableError:
                if attempt + 1 >= max(1, self.ctx.settings.ai_retries):
                    raise
                if self.stop.wait(self.ctx.settings.ai_retry_backoff_seconds * (attempt + 1)):
                    raise Cancelled()
                self._check_live(run.id)
        self._check_live(run.id)
        with self.ctx.db.session() as session:
            checkpoint = session.get(PipelineStateRow, run.id)
            if (not checkpoint or checkpoint.last_frame + 1 < total or
                (head.final and not checkpoint.finished) or
                any((checkpoint.summary or {}).get(k) for k in ("error", "pending", "failed"))):
                raise RuntimeError("AI chưa xác nhận checkpoint và lưu kết quả của lô video.")
        self._progress(run, "ai", value, total, finished=head.final)
        self._progress(run, "indexed", value, total, finished=head.final)
        self.stage = "camera"

    def _frames(self, run, source, camera):
        capture = cv2.VideoCapture(str(self.cache.path(source.object_key)))
        try:
            if not capture.isOpened():
                raise RuntimeError("Không mở được file video để phân tích Offline.")
            next_sample, frame_no = 0.0, 0
            step = 1.0 / max(camera.fps, 1)
            while True:
                if self.stop.is_set():
                    raise Cancelled()
                if not capture.grab():
                    if capture.get(cv2.CAP_PROP_POS_FRAMES) + 1 < capture.get(cv2.CAP_PROP_FRAME_COUNT):
                        raise RuntimeError("Không đọc được video đến khung hình cuối.")
                    break
                position = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if position >= source.duration:
                    break
                if position + 1e-6 < next_sample:
                    continue
                ok, image = capture.retrieve()
                if not ok:
                    raise RuntimeError("Không giải mã được khung hình video.")
                h, w = image.shape[:2]
                from ..pipeline.images import attribute_source
                source_jpeg = attribute_source(image, self.ctx.settings)
                if w > self.ctx.settings.frame_max_width:
                    max_width = self.ctx.settings.frame_max_width
                    image = cv2.resize(image, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)
                    h, w = image.shape[:2]
                ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.ctx.settings.frame_jpeg_quality])
                if not ok:
                    raise RuntimeError("Không chuẩn bị được ảnh cho AI.")
                offset_ms = int(position * 1000)
                yield FrameMessage(run_id=run.id, camera_id=run.camera_id, source_id=run.source_id,
                    mode="offline", frame_no=frame_no, offset_ms=offset_ms,
                    event_time=iso(run.start_at + timedelta(milliseconds=offset_ms)),
                    produced_at=time.time(), width=w, height=h,
                    jpeg_b64=base64.b64encode(jpeg.tobytes()).decode(), source_jpeg_b64=source_jpeg or None, duration=source.duration)
                frame_no += 1
                next_sample += step
        finally:
            capture.release()
