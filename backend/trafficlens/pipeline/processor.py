"""Micro-batch processing executed by the Spark Structured Streaming driver (``spark/stream_job.py``).

For each micro-batch of ``tl.frames``: drop frames of runs that were reset/removed, send frames to the AI
service in event order per run, aggregate detections into tracks, persist finalised tracks (PostgreSQL +
Qdrant + MinIO thumbnails), link them across cameras online, then report stage progress to the API.
The processing is idempotent per track id, so replaying the Kafka log (Kappa) is safe.
"""

from __future__ import annotations

import base64
import logging
import time
from collections import defaultdict
from collections.abc import Iterable
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import select, update

from ..core.config import Settings
from ..core.util import parse_iso, uid, utcnow
from ..db.models import CameraRow, RunRow, TrackRow
from ..db.session import Database
from ..domain.topology import Topology
from ..infra.ai_client import AiBackend
from ..infra.bus import EventBus
from ..infra.storage import ObjectStore
from ..infra.vectors import VectorIndex
from .aggregation import FinalTrack, Observation, TrackAggregator
from .linking import CrossCameraLinker, LinkWeights, TrackSignature
from .messages import EventMessage, FrameMessage, ProgressMessage

logger = logging.getLogger(__name__)


class TrackSink:
    """Writes finalised tracks to the multi-model storage and assigns global identities."""

    def __init__(self, db: Database, vectors: VectorIndex, store: ObjectStore, linker: CrossCameraLinker, settings: Settings) -> None:
        self.db = db
        self.vectors = vectors
        self.store = store
        self.linker = linker
        self.settings = settings

    def write(self, tracks: Iterable[FinalTrack]) -> int:
        written = 0
        for track in tracks:
            try:
                self._write_one(track)
                written += 1
            except Exception:
                logger.exception("Could not persist track %s", track.track_id)
        return written

    def _write_one(self, t: FinalTrack) -> None:
        track_id = t.track_id
        thumb_key = None
        if t.thumbnail_b64:
            thumb_key = f"thumbnails/{t.run_id}/{track_id}.jpg"
            self.store.put_bytes(thumb_key, base64.b64decode(t.thumbnail_b64), "image/jpeg")
        activity = t.activity
        if activity == "standing" and self._stopped_bus_during(t):
            activity = "waiting_bus"
        payload: dict[str, Any] = {
            "run_id": t.run_id,
            "camera_id": t.camera_id,
            "vehicle_type": t.vehicle_type,
            "motion": t.motion,
            "activity": activity,
            "color": t.color,
            "plate": t.plate,
            "plate_conf": t.plate_conf,
            "first_ts": t.first_time.timestamp(),
            "last_ts": t.last_time.timestamp(),
            "best_ts": t.best_time.timestamp(),
        }
        signature = TrackSignature(track_id, t.camera_id, t.vehicle_type, t.plate, t.plate_conf,
                                   payload["first_ts"], payload["last_ts"])
        with self.db.session() as session:
            cameras = list(session.scalars(select(CameraRow.id)))
        link = self.linker.best_previous(signature, t.embedding, cameras, self.settings.link_threshold, exclude=[track_id])
        global_id, link_score = uid("g"), None
        if link is not None:
            previous, link_score = link
            global_id = previous.global_id or uid("g")
            if previous.global_id is None:
                self._set_global(previous.track_id, global_id)
        payload["global_id"] = global_id
        self.vectors.upsert(track_id, t.embedding, payload)
        with self.db.session() as session:
            session.merge(
                TrackRow(
                    id=track_id,
                    run_id=t.run_id,
                    camera_id=t.camera_id,
                    source_id=t.source_id,
                    track_no=t.track_no,
                    vehicle_type=t.vehicle_type,
                    vehicle_conf=t.vehicle_conf,
                    color=t.color,
                    color_conf=t.color_conf,
                    plate=t.plate,
                    plate_conf=t.plate_conf,
                    first_offset_ms=t.first_offset_ms,
                    last_offset_ms=t.last_offset_ms,
                    best_offset_ms=t.best_offset_ms,
                    first_time=t.first_time,
                    last_time=t.last_time,
                    best_time=t.best_time,
                    frames=t.frames,
                    quality=t.quality,
                    direction=t.direction,
                    motion=t.motion,
                    stop_seconds=t.stop_seconds,
                    activity=activity,
                    thumbnail_key=thumb_key,
                    global_id=global_id,
                    link_score=link_score,
                    path=t.path,
                    created_at=utcnow(),
                )
            )
        if activity == "bus_stop":
            self._mark_waiting_people(t)

    # ------------------------------------------------------------------ "người đứng chờ xe buýt"
    # A person standing still in the same video while a bus is stopped there (time windows overlap,
    # with a small slack) is waiting for that bus. Tracks end in any order, so both directions are
    # checked: a standing person written after the bus, and a bus written after the people.
    WAIT_SLACK = timedelta(seconds=2)

    def _stopped_bus_during(self, t: FinalTrack) -> bool:
        with self.db.session() as session:
            stmt = select(TrackRow.id).where(
                TrackRow.run_id == t.run_id,
                TrackRow.activity == "bus_stop",
                TrackRow.first_time <= t.last_time + self.WAIT_SLACK,
                TrackRow.last_time >= t.first_time - self.WAIT_SLACK,
            ).limit(1)
            return session.scalar(stmt) is not None

    def _mark_waiting_people(self, bus: FinalTrack) -> None:
        with self.db.session() as session:
            ids = list(
                session.scalars(
                    select(TrackRow.id).where(
                        TrackRow.run_id == bus.run_id,
                        TrackRow.activity == "standing",
                        TrackRow.first_time <= bus.last_time + self.WAIT_SLACK,
                        TrackRow.last_time >= bus.first_time - self.WAIT_SLACK,
                    )
                )
            )
            if ids:
                session.execute(update(TrackRow).where(TrackRow.id.in_(ids)).values(activity="waiting_bus"))
        for track_id in ids:
            self.vectors.set_payload(track_id, {"activity": "waiting_bus"})

    def _set_global(self, track_id: str, global_id: str) -> None:
        with self.db.session() as session:
            row = session.get(TrackRow, track_id)
            if row is not None:
                row.global_id = global_id
        self.vectors.set_payload(track_id, {"global_id": global_id})


class BatchProcessor:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        ai: AiBackend,
        sink: TrackSink,
        bus: EventBus,
        aggregator: TrackAggregator | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.ai = ai
        self.sink = sink
        self.bus = bus
        self.aggregator = aggregator or TrackAggregator(
            settings.track_timeout_seconds,
            settings.track_min_frames,
            still_speed=settings.motion_still_speed,
            min_stop_seconds=settings.motion_min_stop_seconds,
        )

    @classmethod
    def from_settings(cls, settings: Settings, db: Database, ai: AiBackend, store: ObjectStore,
                      vectors: VectorIndex, bus: EventBus) -> "BatchProcessor":
        topology = Topology.load(settings.dataset_config, settings.default_min_travel_seconds,
                                 settings.default_max_travel_seconds)
        linker = CrossCameraLinker(
            vectors,
            topology,
            LinkWeights(settings.link_weight_appearance, settings.link_weight_spatiotemporal,
                        settings.link_weight_plate, settings.plate_confidence),
        )
        return cls(settings, db, ai, TrackSink(db, vectors, store, linker, settings), bus)

    # ------------------------------------------------------------------ entry point
    def process(self, raw: Iterable[dict[str, Any] | FrameMessage]) -> None:
        frames = [f if isinstance(f, FrameMessage) else FrameMessage.model_validate(f) for f in raw]
        if not frames:
            return
        live = self._live_runs({f.run_id for f in frames})
        by_run: dict[str, list[FrameMessage]] = defaultdict(list)
        for frame in frames:
            if frame.run_id in live:
                by_run[frame.run_id].append(frame)
        for stale in set(self.aggregator.open_runs()) - live:
            self.aggregator.drop(stale)
        for run_id, run_frames in by_run.items():
            run_frames.sort(key=lambda f: (f.final, f.frame_no))
            head = run_frames[0]
            images = [f for f in run_frames if not f.final]
            final = next((f for f in run_frames if f.final), None)
            if images:
                try:
                    self._process_images(run_id, head, images)
                except Exception as exc:  # unexpected (database, bus...): report it, never block the run
                    logger.exception("Batch failed for run %s", run_id)
                    last = images[-1]
                    self._progress(last, "spark", last.offset_ms // 1000, 0, error=f"Lỗi xử lý {run_id}: {exc}")
            if final is not None:
                # The end-of-run marker is always handled, even if some frames failed above:
                # otherwise the run would never become "played" and the camera would stay stuck.
                self._finish_run(run_id, head, final)

    def _process_run(self, run_id: str, frames: list[FrameMessage]) -> None:
        """Process one run's frames of a micro-batch (images first, end-of-run marker last)."""
        head = frames[0]
        images = [f for f in frames if not f.final]
        final = next((f for f in frames if f.final), None)
        if images:
            self._process_images(run_id, head, images)
        if final is not None:
            self._finish_run(run_id, head, final)

    def _process_images(self, run_id: str, head: FrameMessage, images: list[FrameMessage]) -> None:
        self._progress(head, "spark", images[-1].offset_ms // 1000, len(images))
        size = max(1, self.settings.ai_batch_size)
        skipped = 0
        for start in range(0, len(images), size):
            chunk = images[start : start + size]
            detected = self._detect_with_retry(run_id, chunk)
            if detected is None:
                skipped += len(chunk)
            else:
                by_no = {f.frame_no: f for f in chunk}
                for result in detected:
                    frame = by_no.get(int(result["frameNo"]))
                    if frame is not None:
                        self._observe(frame, result.get("detections", []))
            last = chunk[-1]
            # Progress advances even over a skipped chunk: those seconds are reported, not silently lost.
            self._progress(head, "ai", last.offset_ms // 1000, len(chunk))
            written = self.sink.write(self.aggregator.expire(run_id, last.offset_ms))
            indexed_until = max(0, int((last.offset_ms - self.aggregator.timeout_ms) // 1000))
            latency = max(0.0, time.time() - last.produced_at) if last.mode == "streaming" else None
            self._progress(head, "indexed", indexed_until, len(chunk), latency=latency)
            if written:
                self._event("Vector Database", f"Đã lập chỉ mục {written} phương tiện từ {head.camera_id}.")
        if skipped:
            self._event(
                "AI Service",
                f"Bỏ qua {skipped}/{len(images)} khung hình của {head.camera_id} ({run_id}) vì AI không phản hồi.",
                level="error",
            )

    def _detect_with_retry(self, run_id: str, chunk: list[FrameMessage]) -> list[dict[str, Any]] | None:
        payload = [
            {
                "runId": f.run_id,
                "frameNo": f.frame_no,
                "offsetMs": f.offset_ms,
                "jpegB64": f.jpeg_b64,
                "width": f.width,
                "height": f.height,
            }
            for f in chunk
        ]
        attempts = max(1, self.settings.ai_retries)
        for attempt in range(1, attempts + 1):
            try:
                return self.ai.detect(payload)
            except Exception as exc:
                logger.warning("AI detect failed for %s (attempt %s/%s): %s", run_id, attempt, attempts, exc)
                if attempt < attempts:
                    time.sleep(self.settings.ai_retry_backoff_seconds * attempt)
        return None

    def _finish_run(self, run_id: str, head: FrameMessage, final: FrameMessage) -> None:
        written = 0
        try:
            written = self.sink.write(self.aggregator.flush(run_id))
        except Exception:
            logger.exception("Could not flush the last tracks of run %s", run_id)
        try:
            self.ai.release_run(run_id)
        except Exception:
            logger.warning("AI service could not release run %s", run_id)
        for stage in ("spark", "ai", "indexed"):
            self._progress(final, stage, final.duration, 0, finished=True)
        self._event("Spark", f"Hoàn tất lượt {run_id} ({head.camera_id}); {written} phương tiện cuối.")

    def _observe(self, frame: FrameMessage, detections: list[dict[str, Any]]) -> None:
        event_time: datetime = parse_iso(frame.event_time)
        for det in detections:
            crop = det.get("crop") or {}
            self.aggregator.observe(
                frame.run_id,
                frame.camera_id,
                frame.source_id,
                int(det["trackNo"]),
                Observation(
                    offset_ms=frame.offset_ms,
                    event_time=event_time,
                    vehicle_type=str(det["cls"]),
                    conf=float(det["conf"]),
                    bbox=tuple(float(v) for v in det["bbox"]),  # type: ignore[arg-type]
                    frame_w=frame.width,
                    frame_h=frame.height,
                    quality=float(det.get("quality", 0.0)),
                    embedding=crop.get("embedding"),
                    color=crop.get("color"),
                    color_conf=float(crop.get("colorConf") or 0.0),
                    plate=crop.get("plate"),
                    plate_conf=float(crop.get("plateConf") or 0.0),
                    thumbnail_b64=crop.get("jpegB64"),
                ),
            )

    # ------------------------------------------------------------------ helpers
    def _live_runs(self, run_ids: set[str]) -> set[str]:
        ids = run_ids | set(self.aggregator.open_runs())
        with self.db.session() as session:
            return set(session.scalars(select(RunRow.id).where(RunRow.id.in_(ids))))

    def _progress(self, frame: FrameMessage, stage: str, value: int, frames: int, *, latency: float | None = None,
                  finished: bool = False, error: str | None = None) -> None:
        msg = ProgressMessage(run_id=frame.run_id, camera_id=frame.camera_id, stage=stage, value=value,  # type: ignore[arg-type]
                              frames=frames, latency_seconds=latency, finished=finished, error=error)
        self.bus.publish(self.settings.topic_progress, frame.camera_id, msg.model_dump())

    def _event(self, component: str, message: str, level: str = "info") -> None:
        self.bus.publish(self.settings.topic_events, component,
                         EventMessage(component=component, level=level, message=message).model_dump())  # type: ignore[arg-type]
