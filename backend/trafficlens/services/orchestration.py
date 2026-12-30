"""Dataset import, output verification and legacy Spark Offline coordination."""
from pathlib import Path
import hashlib
import time
from datetime import timedelta
import yaml
from sqlalchemy import select

from ..core.errors import DomainError
from ..core.util import utcnow
from ..db.locking import pipeline_lock
from ..db.models import RunRow, SourceRow, PipelineStateRow, TrackRow, CleanupRow
from ..infra.vectors import point_id
from ..schemas.commands import OfflineProcess
from .video_service import IncomingFile


class OfflineCoordinator:
    def __init__(self, container):
        self.c = container
        self.ctx = container.ctx

    def dataset(self):
        from sqlalchemy import text
        with self.ctx.lock, self.ctx.db.session() as guard:
            if guard.bind.dialect.name == "postgresql":
                guard.execute(text("SELECT pg_advisory_xact_lock(74819203)"))
            return self._dataset()

    def _dataset(self):
        from ..repositories.library import DocumentRepository
        spec = yaml.safe_load(self.ctx.settings.dataset_config.read_text(encoding="utf-8")) or {}
        declared_sources = set()
        for item in spec.get("offline", []):
            path = (self.ctx.settings.dataset_root / item["file"]).resolve()
            if self.ctx.settings.dataset_root.resolve() not in path.parents or not path.is_file():
                raise DomainError(f"Dataset file unavailable: {item['file']}")
            stat = path.stat()
            cache_key = "dataset_file_" + hashlib.sha256(str(item["file"]).encode()).hexdigest()[:48]
            with self.ctx.db.session() as s:
                cached = DocumentRepository(s).get(cache_key)
            if cached and (cached["size"], cached["mtime_ns"]) == (stat.st_size, stat.st_mtime_ns):
                if cached["source_id"] in declared_sources:
                    raise DomainError("Dataset assigns the same video more than once")
                declared_sources.add(cached["source_id"])
                continue
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            source_id = "dataset_" + digest.hexdigest()[:48]
            if source_id in declared_sources:
                raise DomainError("Dataset assigns the same video more than once")
            declared_sources.add(source_id)
            with self.ctx.db.session() as s:
                exists = s.get(SourceRow, source_id) is not None
                assigned = s.scalar(select(RunRow.id).where(RunRow.source_id == source_id))
            if not exists:
                with path.open("rb") as stream:
                    self.c.videos.upload([IncomingFile(path.name, stream)], source_ids=[source_id])
            # Initial import is recorded independently from the assignment: detaching must not reassign it.
            marker = "bootstrap_" + source_id[-48:]
            with self.ctx.db.session() as s:
                done = DocumentRepository(s).get(marker)
            if not done:
                if not assigned:
                    self.c.commands.execute(OfflineProcess(type="offline.process", camera_id=item["camera_id"], source_id=source_id))
                with self.ctx.db.session() as s:
                    DocumentRepository(s).put(marker, {"source_id": source_id})
            with self.ctx.db.session() as s:
                DocumentRepository(s).put(cache_key, {"source_id": source_id, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
        with self.ctx.db.session() as s:
            # Legacy completed runs have no coverage checkpoint. Preserve them without certifying
            # them as new DAG work or blocking every new request until old footage is reprocessed.
            runs = list(s.scalars(select(RunRow).where(
                RunRow.mode == "offline",
                (RunRow.execution.is_(None)) | (RunRow.execution != "direct"),
                (RunRow.status != "played") | RunRow.id.in_(select(PipelineStateRow.run_id)),
            )))
            for run in runs:
                source = s.get(SourceRow, run.source_id)
                if not source or self.ctx.store.size(source.object_key) != source.size:
                    raise DomainError(f"Missing or incomplete source: {run.source_id}")
            # An empty manifest/library is a valid empty installation; future requests use the same DAG.
            return [r.id for r in runs]

    def advance(self, run_ids):
        from ..repositories.library import DocumentRepository
        outbox = []
        with self.ctx.lock, self.ctx.db.session() as s:
            pipeline_lock(s, shared=True)
            if s.scalar(select(RunRow.id).where(RunRow.mode == "streaming", RunRow.status.in_(["playing", "pausing", "paused"]))):
                return False
            complete = True
            for run_id in run_ids:
                run = s.get(RunRow, run_id)
                if run is None:  # explicit detachment cancels the requested work
                    continue
                if run.mode != "offline":
                    raise DomainError("Airflow only coordinates Offline runs")
                if run.execution == "direct":
                    continue
                if s.scalar(select(CleanupRow.run_id).where(CleanupRow.source_id == run.source_id, CleanupRow.completed_at.is_(None))):
                    complete = False
                    continue
                checkpoint = s.get(PipelineStateRow, run_id)
                dispatch_key = f"offline_dispatch_{run_id}"
                dispatch = DocumentRepository(s).get(dispatch_key) or {}
                quiet = time.time() - (checkpoint.updated_at.timestamp() if checkpoint else dispatch.get("at", 0))
                if run.status == "waiting" or (run.status == "processing" and quiet > 300 and time.time() - dispatch.get("at", 0) > 300):
                    run.status = "processing"
                    self.c.controller.start_offline(s, run.camera, run, outbox)
                    DocumentRepository(s).put(dispatch_key, {"at": time.time()})
                if not checkpoint or not checkpoint.finished:
                    complete = False
            self.ctx.stage_control(s, outbox)
        self.ctx.publish_control(outbox)
        self.ctx.bus.flush(30)
        return complete

    def verify(self, run_ids, *, finalize=False):
        with self.ctx.lock, self.ctx.db.session() as s:
            pipeline_lock(s)
            for run_id in run_ids:
                run = s.get(RunRow, run_id)
                if run is None:
                    continue
                if run.mode != "offline":
                    raise DomainError("Airflow only verifies Offline runs")
                if "committed" in (run.progress or {}) and not (run.progress["committed"].get("finished") and all(
                    run.progress.get(stage, {}).get("finished") for stage in ("camera", "kafka", "spark", "ai", "indexed"))):
                    return False
                checkpoint = s.get(PipelineStateRow, run_id)
                if not checkpoint or not checkpoint.finished:
                    return False
                if run.execution == "direct":
                    expected = checkpoint.last_frame + 1
                    if any(not run.progress.get(stage, {}).get("finished") or
                           run.progress.get(stage, {}).get("frames") != expected
                           for stage in ("camera", "ai", "indexed")):
                        return False
                if any((checkpoint.summary or {}).get(key) for key in ("error", "failed", "pending", "aggregating")) or any(
                    stage.get("error") for stage in (run.progress or {}).values()
                ):
                    return False
                tracks = list(s.scalars(select(TrackRow).where(TrackRow.run_id == run_id)))
                if run.execution == "direct" and len(tracks) != (checkpoint.summary or {}).get("saved"):
                    raise DomainError(f"Incomplete Offline output: {run_id}")
                points = self.ctx.vectors.client.retrieve(self.ctx.vectors.collection,
                    ids=[point_id(t.id) for t in tracks], with_payload=True, with_vectors=True) if tracks else []
                if len(points) != len(tracks):
                    raise DomainError(f"Qdrant missing tracks for {run_id}")
                from qdrant_client import models
                count = self.ctx.vectors.client.count(self.ctx.vectors.collection, exact=True,
                    count_filter=models.Filter(must=[models.FieldCondition(key="run_id", match=models.MatchValue(value=run_id))])).count
                if count != len(tracks):
                    raise DomainError(f"PostgreSQL/Qdrant mismatch for {run_id}")
                for track in tracks:
                    point = next(p for p in points if str(p.id) == point_id(track.id))
                    if (point.payload.get("run_id"), point.payload.get("track_id"), point.payload.get("global_id")) != (run_id, track.id, track.global_id):
                        raise DomainError(f"Qdrant payload mismatch: {track.id}")
                    if not isinstance(point.vector, list) or len(point.vector) != self.ctx.settings.vector_dim:
                        raise DomainError(f"Invalid embedding: {track.id}")
                    if track.thumbnail_key and self.ctx.store.size(track.thumbnail_key) <= 0:
                        raise DomainError(f"Missing evidence: {track.thumbnail_key}")
                if finalize and run.status != "played":
                    source = s.get(SourceRow, run.source_id)
                    run.indexed = run.elapsed = source.duration
                    run.status = "played"
                    run.completed_at = utcnow()
        return True

    def cleanup(self):
        self.ctx.publish_control([])
        with self.ctx.db.session() as s:
            # Keep minimal cancellation tombstones and sweep beyond the maximum worker lifetime.
            window = timedelta(seconds=max(600, self.ctx.settings.ai_timeout_seconds * 2 + 120))
            ids = list(s.scalars(select(CleanupRow.run_id).where(
                CleanupRow.completed_at.is_(None) | (CleanupRow.completed_at >= utcnow() - window))))
        for run_id in ids:
            self.c.commands._purge_run_artifacts(run_id)
