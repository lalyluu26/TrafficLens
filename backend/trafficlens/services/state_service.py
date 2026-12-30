"""Builds the full ``AppState`` returned by ``GET /api/state`` (polled every second by the frontend)."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..core.util import iso, utcnow
from ..db.models import CameraRow, RunRow, SourceRow, PipelineStateRow
from ..repositories.catalog import CameraRepository, SourceRepository
from ..repositories.library import (
    CollectionRepository,
    DocumentRepository,
    HistoryRepository,
    SavedRepository,
)
from ..repositories.tracks import TrackRepository
from ..schemas.state import (
    AppState,
    Camera,
    Collection,
    PlaybackRun,
    SavedResult,
    SearchHistory,
    SearchState,
    SourceVideo,
    TraceState,
    UiState,
)
from .context import AppContext
from .monitor_service import MonitorService
from .results import ResultMapper
from ..simulator.checkpoint import frame_statistics
from ..pipeline.spark_progress import receipt_statistics
from .search_service import SearchService


class StateService:
    def __init__(self, ctx: AppContext, search: SearchService, monitor: MonitorService) -> None:
        self.ctx = ctx
        self.search = search
        self.monitor = monitor
        self.mapper = ResultMapper(ctx)

    def build(self) -> AppState:
        with self.ctx.db.session() as session:
            return self._build(session)

    def _build(self, session: Session) -> AppState:
        docs = DocumentRepository(session)
        search = SearchState.model_validate(docs.get("search") or {})
        if search.executed:
            search.has_new_results = self.search.has_new_results(session)
        trace_doc = docs.get("trace")
        trace = TraceState.model_validate(trace_doc) if trace_doc else None
        saved = SavedRepository(session).list()

        result_ids = list(search.snapshot_ids) + [m.id for m in saved]
        if search.reference_id:
            result_ids.append(search.reference_id)
        if trace:
            result_ids.extend(step.result_id for step in trace.steps)
        results = self.mapper.load(session, result_ids, self.search.scores(session))
        database_summaries = dict(session.execute(select(PipelineStateRow.run_id, PipelineStateRow.summary)).all())
        frame_stats = {}
        for row in session.scalars(select(RunRow)):
            counters = frame_statistics(session, row.id)
            if counters is not None:
                counters['spark'] = receipt_statistics(session, row.id)
                frame_stats[row.id] = counters

        return AppState(
            streaming_enabled=self.ctx.settings.streaming_enabled,
            sources=[self._source(row) for row in SourceRepository(session).list()],
            cameras=[self._camera(row, database_summaries, frame_stats) for row in CameraRepository(session).list()],
            search=search,
            history=[
                SearchHistory.model_validate({**row.payload, "id": row.id, "time": iso(row.time)})
                for row in HistoryRepository(session).list()
            ],
            saved=[
                SavedResult(id=m.id, collection_ids=list(m.collection_ids), note=m.note, saved_at=iso(m.saved_at) or "")
                for m in saved
            ],
            collections=[Collection(id=c.id, name=c.name, description=c.description) for c in CollectionRepository(session).list()],
            ui=UiState.model_validate(docs.get("ui") or {}),
            updated_at=iso(utcnow()) or "",
            results=results,
            trace=trace,
            monitor=self.monitor.build(TrackRepository(session).count()),
        )

    def _source(self, row: SourceRow) -> SourceVideo:
        return SourceVideo(
            id=row.id,
            name=row.name,
            duration=row.duration,
            size=row.size,
            scene=row.scene,
            tags=list(row.tags or []),
            created_at=iso(row.created_at) or "",
            local=True,  # a real file: the frontend plays it in <video> instead of the SVG scene
            available=True,
            object_url=self.ctx.video_url(row.id),
            recorded_at=iso(row.recorded_at),
        )

    def _run(self, row: RunRow, summary: dict | None = None, counters: dict | None = None) -> PlaybackRun:
        return PlaybackRun(
            id=row.id,
            source_id=row.source_id,
            mode=row.mode,  # type: ignore[arg-type]
            execution="direct" if row.execution == "direct" else "spark",
            status=row.status,  # type: ignore[arg-type]
            elapsed=row.elapsed,
            indexed=row.indexed,
            start_at=iso(row.start_at),
            completed_at=iso(row.completed_at),
            kafka=row.kafka,
            spark=row.spark,
            ai=row.ai,
            progress=row.progress or {},
            database=summary,
            frame_statistics=counters,
        )

    def _camera(self, row: CameraRow, summaries: dict, counters: dict) -> Camera:
        return Camera(
            id=row.id,
            name=row.name,
            location=row.location,
            fps=row.fps,
            state=row.state,  # type: ignore[arg-type]
            playlist=[self._run(r, summaries.get(r.id), counters.get(r.id)) for r in sorted(row.runs, key=lambda r: r.seq)],
        )
