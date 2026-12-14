"""Incremental Spark sink. SQL is the visibility fence for Qdrant and WebP."""
from __future__ import annotations

import base64
import hashlib
import logging
import time

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..core.util import parse_iso, utcnow
from ..db.locking import pipeline_lock
from ..db.models import KeyframeRow, PipelineStateRow, RetrievalCursor, RunRow, SourceRow
from ..domain.rules import is_complete, result_prefix
from ..pipeline.latency import image_ack_latency
from ..pipeline.messages import FrameMessage, ProgressMessage
from .encoders import FrameModel
from .identity import EXPECTED_SHA256

logger = logging.getLogger(__name__)


def searchable_runs(session: Session) -> list[RunRow]:
    rows = session.execute(
        select(RunRow, SourceRow.duration).join(SourceRow, RunRow.source_id == SourceRow.id)
        .where(RunRow.status != "waiting", select(KeyframeRow.id).where(KeyframeRow.run_id == RunRow.id).exists())
    )
    return [run for run, duration in rows if run.mode != "offline" or is_complete(run, duration)]


class FrameIndexer:
    def __init__(self, ctx):
        self.ctx = ctx
        self.models = {"dfn5b": FrameModel(ctx, "dfn5b")}
        self.errors = {}

    def close(self):
        for model in self.models.values():
            model.encoder.http.close()

    def consume(self, frame: FrameMessage):
        model = self.models["dfn5b"]
        rid = frame.run_id
        signature = f"dfn5b:{EXPECTED_SHA256}:{model.suffix}:{self.ctx.settings.retrieval_interval_ms}".encode()
        with self.ctx.db.session() as db:
            run = db.get(RunRow, rid)
            if run is None:
                return  # detached while buffered in Kafka
            if (run.camera_id, run.source_id, run.mode) != (frame.camera_id, frame.source_id, frame.mode):
                raise ValueError("Frame ownership mismatch")
            saved = db.get(PipelineStateRow, rid)
            expected = saved.last_frame + 1 if saved else 0
            if saved and saved.state != signature:
                raise ValueError("Incompatible checkpoint. Replay to a fresh namespace")
            if frame.frame_no > expected:
                raise ValueError("Gap in Spark sequence")
        if not frame.final and frame.frame_no == expected:
            if frame.source_frame_no is None or frame.pts is None or frame.interval_ms != self.ctx.settings.retrieval_interval_ms:
                raise ValueError("Expected a verified PTS frame with the configured cadence")
            data = base64.b64decode(frame.webp_b64, validate=True)
            if data[8:12] != b"WEBP":
                raise ValueError("Expected a WebP frame")
            vector = model.image(frame.webp_b64)  # never hold a database lock through inference

        with self.ctx.db.session() as db:
            pipeline_lock(db, shared=True)
            run = db.get(RunRow, rid, with_for_update=True)
            if run is None:
                return
            state = db.get(PipelineStateRow, rid)
            if not state:
                state = PipelineStateRow(run_id=rid, state=signature, last_frame=-1, finished=0, updated_at=utcnow())
                db.add(state)
            if state.state != signature:
                raise ValueError("Model changed during delivery")
            cursor = db.get(RetrievalCursor, (rid, model.suffix))
            if frame.final:
                if not cursor or frame.frame_no != state.last_frame + 1:
                    raise ValueError("Premature end marker")
                state.finished = 1
                cursor.finished = True
            elif frame.frame_no > state.last_frame:
                if state.finished or frame.frame_no != state.last_frame + 1:
                    raise ValueError("Non-contiguous sequence")
                if cursor and (cursor.last_pts >= frame.pts or cursor.frame_no >= frame.source_frame_no):
                    raise ValueError("Non-monotonic source position")
                key = f"{result_prefix(rid)}frame_{frame.source_frame_no}"
                thumbnail = f"thumbnails/{rid}/{key}.webp"
                event = parse_iso(frame.event_time)
                self.ctx.store.put_bytes(thumbnail, data, "image/webp")
                model.index.upsert(key, vector, {
                    "run_id": rid, "camera_id": run.camera_id, "source_id": run.source_id,
                    "frame_id": frame.source_frame_no, "offset_ms": frame.offset_ms, "pts": frame.pts,
                    "first_ts": event.timestamp(), "last_ts": event.timestamp(),
                    "checkpoint_sha256": EXPECTED_SHA256, "image_sha256": hashlib.sha256(data).hexdigest(),
                    "produced_at": frame.produced_at, "batch": frame.batch_id, "sequence": frame.frame_no,
                })
                db.add(KeyframeRow(id=key, run_id=rid, frame_no=frame.source_frame_no, pts=frame.pts,
                                   offset_ms=frame.offset_ms, event_time=event, thumbnail_key=thumbnail,
                                   created_at=utcnow()))
                db.merge(RetrievalCursor(run_id=rid, collection=model.suffix, next_ms=frame.offset_ms + frame.interval_ms,
                                         last_pts=frame.pts, frame_no=frame.source_frame_no, finished=False))
                state.last_frame = frame.frame_no
            total = state.last_frame + 1
            state.updated_at = utcnow()
            state.summary = {"saved": total, "aggregating": 0, "pending": 0, "failed": 0, "error": None}
        # Includes duplicate deliveries, so a crash after SQL commit can replay lost acknowledgements.
        now = time.time()
        for stage in ("ai", "indexed"):
            progress = ProgressMessage(
                stage=stage, run_id=rid, camera_id=frame.camera_id, finished=frame.final,
                total_frames=total, value=frame.duration if frame.final else frame.offset_ms // 1000, at=now)
            if stage == "indexed" and not frame.final and frame.frame_no == expected:
                progress.latency_seconds = image_ack_latency(frame.produced_at, now)
                progress.latency_produced_at = frame.produced_at
                progress.latency_kind = "batch_frame_ack"
                logger.info("indexed run=%s frame=%s batch=%s latency_s=%.4f",
                            rid, frame.frame_no, frame.batch_id, now - frame.produced_at)
            self.ctx.bus.publish(self.ctx.settings.topic_progress, frame.camera_id, progress.model_dump())
