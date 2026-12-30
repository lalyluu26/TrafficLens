"""Durable run actor. Spark sends ordered chunks; PostgreSQL fences deletion and retries.

Prepare (tracker + aggregator + output intent) commits before writing external stores. A retry
drains the same intent before accepting new frames. Only trusted database checkpoints are unpickled.
"""
from __future__ import annotations

import copy
import logging
import pickle
import threading
import time
from datetime import datetime, timedelta
from importlib.metadata import version
from sqlalchemy import select, func, text

from ..core.performance import enabled, identity, timed, wall_latency
from ..core.util import utcnow
from ..db.locking import pipeline_lock
from ..db.models import PipelineStateRow, RunRow, KeyValueRow, TrackRow
from ..infra.bus import InMemoryBus
from .messages import FrameMessage
from .processor import BatchProcessor
from .latency import image_ack_latency

CHECKPOINT_VERSION = 1
logger = logging.getLogger(__name__)


class EngineBackend:
    def __init__(self, engine):
        self.engine = engine

    def detect(self, frames):
        before = copy.deepcopy(self.engine._runs)
        try:
            return self.engine.detect(frames)
        except Exception:
            self.engine._runs = before
            raise

    def release_run(self, run_id):
        # Keep state until the durable completion intent has been committed.
        pass


class BufferedSink:
    def __init__(self):
        self.tracks = []

    def write(self, tracks):
        tracks = list(tracks)
        self.tracks.extend(tracks)
        return len(tracks)


class RunWorker:
    def __init__(self, settings, db, engine, store, vectors, bus):
        self.settings, self.db, self.engine, self.bus = settings, db, engine, bus
        self.processor = BatchProcessor.from_settings(settings, db, EngineBackend(engine), store, vectors, bus)
        self.sink = self.processor.sink
        # One model instance per process; replicas execute independent runs concurrently.
        self.lock = threading.RLock()
        self.active_run = None
        self.active_since = None
        self.last_error = None
        self.last_success = None
        self.direct = False
        self.signature = (settings.sample_fps, settings.detector_weights, settings.image_embed_model,
                          settings.embedding_backend, settings.reid_model, settings.reid_weights,
                          settings.tracker_backend, settings.foreground_color, settings.color_min_conf,
                          settings.max_shot_embeddings, settings.shot_min_quality_ratio, settings.shot_min_gap_ms,
                          settings.enable_ocr,
                          version("trackers"), version("supervision"), version("numpy"))

    @timed("pipeline", "worker_request", identify_arg=1)
    def process(self, raw):
        with self.lock:
            self.active_run = raw[0].get("run_id") if raw else None
            self.active_since = time.monotonic()
            self.failure_stage = "ai"
            self.direct = False
            try:
                result = self._process(raw)
                if enabled() and result.get("accepted", 0) > 0:
                    acknowledged = time.time()
                    for frame in raw:
                        if frame.get("final"):
                            continue
                        wall_latency(frame.get("produced_at"), acknowledged, operation="produced_to_worker_ack",
                                     **identity(frame), input_count=1, unit="frames",
                                     boundary="post-JPEG to durable worker ACK; open tracks may remain")
                        if frame.get("performance_created_at") is not None:
                            wall_latency(frame["performance_created_at"], acknowledged, operation="created_to_worker_ack",
                                         **identity(frame), input_count=1, unit="frames",
                                         boundary="sampled retrieve start to durable worker ACK; not search visibility")
                self.last_error, self.last_success = None, time.time()
                return result
            except Exception as exc:
                self.last_error = str(exc)
                from .messages import EventMessage, ProgressMessage
                try:
                    if self.direct:
                        logger.exception("Direct Offline worker failed: %s", self.active_run)
                    elif raw:
                        self.bus.publish(self.settings.topic_progress, raw[0]["camera_id"], ProgressMessage(
                            run_id=self.active_run, camera_id=raw[0]["camera_id"], stage=self.failure_stage,
                            value=0, error=str(exc)).model_dump())
                    if not self.direct:
                        self.bus.publish(self.settings.topic_events, "AI Worker", EventMessage(
                            component="AI Worker", level="error", message=f"{self.active_run}: {exc}").model_dump())
                        self.bus.flush(5)
                except Exception:
                    pass  # the original failure still propagates; no success/offset acknowledgement
                raise
            finally:
                self.active_run = None
                self.active_since = None

    def _process(self, raw):
        frames = [FrameMessage.model_validate(f) for f in raw]
        if not frames:
            return {"accepted": 0}
        run_id = frames[0].run_id
        if any(f.run_id != run_id for f in frames):
            raise ValueError("One run per worker request")
        with self.lock, self.db.session() as fence:
            pipeline_lock(fence, shared=True)
            # Serialize actors without blocking playback/status updates throughout inference.
            if fence.bind.dialect.name == "postgresql":
                import hashlib
                key = int.from_bytes(hashlib.sha256(run_id.encode()).digest()[:4], "big", signed=True)
                fence.execute(text("SELECT pg_advisory_xact_lock(74819203, :key)"), {"key": key})
            run = fence.scalar(select(RunRow).where(RunRow.id == run_id).with_for_update(read=True, key_share=True))
            if run is None:
                return {"accepted": 0, "stale": True}
            self.direct = run.execution == "direct"
            if self.direct and run.mode != "offline":
                raise ValueError("Direct processing requires an Offline run")
            if run.status == "waiting":
                raise ValueError("Run has not been scheduled")
            if any((f.camera_id, f.source_id, f.mode) != (run.camera_id, run.source_id, run.mode) for f in frames):
                raise ValueError("Frame identity does not match run assignment")
            if run.start_at is None:
                raise ValueError("Run has no event-time origin")
            for frame in frames:
                event = datetime.fromisoformat(frame.event_time.replace("Z", "+00:00"))
                if event.tzinfo is None or abs((event - run.start_at - timedelta(milliseconds=frame.offset_ms)).total_seconds()) > 0.001:
                    raise ValueError("event_time must equal run event origin plus offset_ms")
            with self.db.session() as s:
                row = s.get(PipelineStateRow, run_id)
                if row is None and s.get(KeyValueRow, f"worker_checkpoint_{run_id}"):
                    raise RuntimeError("Missing tracking checkpoint; explicitly reprocess this run")
                if row and row.finished:
                    return {"accepted": 0, "finished": True}
                saved = pickle.loads(row.state) if row else None
                last_frame = row.last_frame if row else -1
            if saved:
                if saved["version"] != CHECKPOINT_VERSION or saved.get("signature") != self.signature:
                    raise RuntimeError("Incompatible tracker checkpoint; explicitly reprocess this run")
                self._drain(run_id, saved, fence)
                if saved["finished"]:
                    return {"accepted": 0, "finished": True}
                self.engine._runs = {run_id: saved["tracker"]} if saved["tracker"] else {}
                self.processor.aggregator = saved["aggregator"]
            else:
                if run.indexed:
                    raise RuntimeError("Missing tracking checkpoint; explicitly reprocess this run")
                self.engine._runs = {}
                from .aggregation import TrackAggregator
                self.processor.aggregator = TrackAggregator(
                    self.settings.track_timeout_seconds, self.settings.track_min_frames,
                    max_embeddings=self.settings.max_shot_embeddings,
                    still_speed=self.settings.motion_still_speed,
                    min_stop_seconds=self.settings.motion_min_stop_seconds)
            # Do not silently evict a tracker during a paused run.
            if run_id in self.engine._runs:
                import time
                self.engine._runs[run_id].last_used = time.time()
            images = {f.frame_no: f for f in frames if not f.final and f.frame_no > last_frame}
            ordered = [images[n] for n in sorted(images)]
            for expected, frame in enumerate(ordered, start=last_frame + 1):
                if frame.frame_no != expected:
                    raise ValueError(f"Frame gap: expected {expected}, received {frame.frame_no}; reprocess if Kafka retention expired")
            finals = [f for f in frames if f.final]
            final = finals[-1] if finals else None
            last_new = ordered[-1].frame_no if ordered else last_frame
            if final and final.frame_no != last_new + 1:
                raise ValueError("End marker does not cover every sampled frame")
            if not ordered and not final:
                return {"accepted": 0, "duplicate": True}
            buffer, events = BufferedSink(), InMemoryBus()
            self.failure_stage = "ai"
            self.processor.sink, self.processor.bus = buffer, events
            try:
                self.processor.process(ordered + ([final] if final else []))
                self._check_lease(fence, run_id)
                saved = {"version": CHECKPOINT_VERSION, "signature": self.signature, "tracker": self.engine._runs.get(run_id),
                         "aggregator": self.processor.aggregator, "pending": buffer.tracks,
                         "events": [] if self.direct else events.published, "finished": final is not None,
                         "direct": self.direct}
                # Durable output intent precedes every external write, including evidence images.
                with self.db.session() as s:
                    previous = s.get(PipelineStateRow, run_id)
                    saved["saved_tracks"] = previous.summary["saved"] if previous and previous.summary else s.scalar(
                        select(func.count()).select_from(TrackRow).where(TrackRow.run_id == run_id))
                    s.merge(PipelineStateRow(run_id=run_id, state=pickle.dumps(saved), last_frame=last_new,
                                            finished=0, summary=self._summary(run_id, saved), updated_at=utcnow()))
                    s.merge(KeyValueRow(key=f"worker_checkpoint_{run_id}",
                                       value={"last_frame": last_new, "version": CHECKPOINT_VERSION}))
                self._drain(run_id, saved, fence)
            finally:
                self.processor.sink, self.processor.bus = self.sink, self.bus
            return {"accepted": len(ordered), "finished": final is not None}

    @staticmethod
    def _check_lease(fence, run_id):
        # Use the original locking connection: a DB reconnect must not silently replace its lease.
        if fence.scalar(select(RunRow.id).where(RunRow.id == run_id)) is None:
            raise RuntimeError("Run cancelled during processing")

    def _drain(self, run_id, saved, fence):
        if saved.get("delivered"):
            return
        self._check_lease(fence, run_id)
        self.failure_stage = "indexed"
        # AI and Spark work is durable already, even if storing its tracks must be retried.
        for topic, key, payload in saved["events"]:
            if payload.get("stage") == "spark":
                continue  # Receipt is acknowledged by Spark, never by the AI actor.
            if payload.get("stage") in ("spark", "ai"):
                payload["at"] = time.time()
                self.bus.publish(topic, key, payload)
        if not saved.get("direct"):
            self.bus.flush(30)
        # Upgrade old checkpoints lazily; never unpickle them in the state polling endpoint.
        if "saved_tracks" not in saved:
            with self.db.session() as s:
                pending_ids = [t.track_id for t in saved["pending"]]
                saved["saved_tracks"] = s.scalar(select(func.count()).select_from(TrackRow).where(
                    TrackRow.run_id == run_id, TrackRow.id.not_in(pending_ids)))
        while saved["pending"]:
            try:
                self.sink.write(saved["pending"][:1])
            except Exception as exc:
                self._save_intent(run_id, saved, error=str(exc))
                raise
            saved["pending"] = saved["pending"][1:]
            saved["saved_tracks"] += 1
            self._save_intent(run_id, saved)
        self._save_intent(run_id, saved)
        self._check_lease(fence, run_id)
        # Publish only after all stores acknowledge the output. Replaying messages uses max progress.
        for topic, key, payload in saved["events"]:
            if payload.get("stage") in ("spark", "ai"):
                continue
            if "stage" in payload:
                payload["at"] = time.time()
            if payload.get("stage") == "indexed":
                # Each buffered event carries its own last image timestamp. Old
                # checkpoints lack this evidence: omit their latency, never use
                # the legacy batch timestamp which may belong to an end marker.
                measured = (payload.get("frames", 0) > 0 and not payload.get("finished")
                            and payload.get("latency_kind") == "batch_frame_ack")
                payload["latency_seconds"] = image_ack_latency(
                    payload.get("latency_produced_at") if measured else None, payload["at"])
            self.bus.publish(topic, key, payload)
        if not saved.get("direct"):
            self.bus.flush(30)
        saved["pending"] = []
        saved["events"] = []
        saved["delivered"] = True
        with self.db.session() as s:
            row = s.get(PipelineStateRow, run_id)
            if row:
                row.state = pickle.dumps(saved)
                row.finished = int(saved["finished"])
                row.updated_at = utcnow()

    @staticmethod
    def _summary(run_id, saved, error=None):
        return {"saved": saved.get("saved_tracks", 0),
                "aggregating": saved["aggregator"].pending_count(run_id),
                "pending": max(0, len(saved["pending"]) - int(bool(error))),
                "failed": int(bool(error)), "error": error}

    def _save_intent(self, run_id, saved, error=None):
        with self.db.session() as s:
            row = s.get(PipelineStateRow, run_id)
            if row:
                row.state = pickle.dumps(saved)
                row.summary = self._summary(run_id, saved, error)
                row.updated_at = utcnow()
