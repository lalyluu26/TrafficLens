"""Handles every ``DomainCommand`` inside one database transaction (port of ``mock/service.ts``)."""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy.orm import Session
from sqlalchemy import select, delete

from ..core.errors import DomainError, NotFoundError
from ..core.logging import log_buffer
from ..core.util import as_utc, norm, uid, utcnow
from ..db.models import CameraRow, CollectionRow, RunRow, SavedRow, CleanupRow, PipelineStateRow, TrackRow
from ..db.locking import pipeline_lock
from ..domain import rules
from ..domain.rules import MSG
from ..pipeline.messages import ControlMessage
from ..repositories.catalog import CameraRepository, SourceRepository
from ..repositories.library import (
    CollectionRepository,
    DocumentRepository,
    HistoryRepository,
    SavedRepository,
)
from ..repositories.tracks import TrackRepository
from ..schemas import commands as c
from ..schemas.state import SearchState, UiState
from .camera_controller import CameraController
from .context import AppContext
from .search_service import PreparedQuery, SearchService
from .trace_service import TraceService

logger = logging.getLogger(__name__)


class CommandService:
    def __init__(self, ctx: AppContext, controller: CameraController, search: SearchService, trace: TraceService) -> None:
        self.ctx = ctx
        self.controller = controller
        self.search = search
        self.trace = trace

    def execute(self, command: Any) -> None:
        outbox: list[ControlMessage] = []
        cleanup: list[str] = []  # run ids whose vectors/thumbnails must go once the transaction commits
        # Slow calls (LLM, text/image embedding by the AI service) happen BEFORE taking the global lock.
        prepared = self.search.prepare(command.image_b64) if command.type == "search.execute" else None
        with self.ctx.lock:
            with self.ctx.db.session() as session:
                # Playback control must not wait for an in-flight AI batch.
                if command.type != "camera.control":
                    pipeline_lock(session)
                if prepared is not None:
                    self._search_execute(session, command, outbox, cleanup, prepared=prepared)
                else:
                    handler = getattr(self, "_" + command.type.replace(".", "_"))
                    handler(session, command, outbox, cleanup)
                self.ctx.stage_control(session, outbox)
            self.ctx.publish_control(outbox)
            for run_id in cleanup:
                self._purge_run_artifacts(run_id)
        logger.info("Command %s executed", command.type)

    # ------------------------------------------------------------------ UI
    def _ui_update(self, s: Session, cmd: c.UiUpdate, *_: Any) -> None:
        docs = DocumentRepository(s)
        ui = UiState.model_validate(docs.get("ui") or {})
        patch = cmd.patch.model_dump(exclude_unset=True, by_alias=False)
        docs.put("ui", ui.model_copy(update={k: v for k, v in patch.items() if v is not None}).to_json_dict())

    # ------------------------------------------------------------------ cameras
    def _camera_create(self, s: Session, cmd: c.CameraCreate, *_: Any) -> None:
        name = cmd.input.name.strip()
        if not name:
            raise DomainError(MSG["camera_name_required"])
        cams = CameraRepository(s)
        cams.add(
            CameraRow(
                id=f"CAM-{cams.next_number():02d}",
                name=name,
                location=cmd.input.location.strip(),
                fps=self.ctx.settings.sample_fps,
                state="ready",
                seq=cams.next_seq(),
            )
        )

    def _camera_update(self, s: Session, cmd: c.CameraUpdate, *_: Any) -> None:
        camera = CameraRepository(s).get(cmd.id)
        if camera is None or not cmd.input.name.strip():
            raise DomainError(MSG["camera_name_invalid"])
        camera.name = cmd.input.name.strip()
        camera.location = cmd.input.location.strip()

    def _camera_delete(self, s: Session, cmd: c.CameraDelete, *_: Any) -> None:
        camera = CameraRepository(s).get(cmd.id)
        if camera is None or camera.runs:
            raise DomainError(MSG["camera_not_empty"])
        CameraRepository(s).delete(camera)

    def _camera_control(self, s: Session, cmd: c.CameraControl, outbox: list[ControlMessage], _c: list[str]) -> None:
        if not self.ctx.settings.streaming_enabled:
            raise DomainError("Chế độ hiện tại chỉ xử lý video Offline.")
        camera = CameraRepository(s).get(cmd.id, lock=True)
        if camera is None:
            raise NotFoundError(MSG["camera_not_found"])
        run = rules.active_run(camera)
        if camera.state == "pausing":
            raise DomainError("Đang chờ Simulator xác nhận tạm dừng.")
        if camera.state == "playing":
            self.controller.pause(camera, run, outbox)  # type: ignore[arg-type]
            return
        run = run or next(iter(rules.queue(camera)), None)
        if run is None:
            raise DomainError(MSG["queue_empty"])
        self.controller.begin(s, camera, run, outbox)  # type: ignore[arg-type]
        log_buffer.add("Camera Simulator", "info", f"{camera.id} bắt đầu phát.")

    # ------------------------------------------------------------------ sources
    def _video_delete(self, s: Session, cmd: c.VideoDelete, *_: Any) -> None:
        sources = SourceRepository(s)
        if sources.is_referenced(cmd.id):
            raise DomainError(MSG["video_referenced"])
        source = sources.get(cmd.id)
        if source is None:
            return
        key = source.object_key
        sources.delete(source)
        s.flush()
        try:
            self.ctx.store.delete(key)
        except Exception:
            logger.exception("Could not delete object %s", key)

    def _video_reselect(self, *_: Any) -> None:
        raise DomainError(MSG["reselect_api"])

    # ------------------------------------------------------------------ queue / runs
    @staticmethod
    def _new_run(camera_id: str, source_id: str, seq: int) -> RunRow:
        return RunRow(
            id=uid("play"),
            camera_id=camera_id,
            source_id=source_id,
            mode="streaming",
            status="waiting",
            elapsed=0,
            indexed=0,
            progress={"committed": {"value": 0, "frames": 0, "finished": False}},
            start_at=None,
            seq=seq,
        )

    def _queue_add(self, s: Session, cmd: c.QueueAdd, *_: Any) -> None:
        if not self.ctx.settings.streaming_enabled:
            raise DomainError("Chế độ hiện tại chỉ xử lý video Offline.")
        camera = CameraRepository(s).get(cmd.camera_id, lock=True)
        if camera is None:
            raise DomainError(MSG["camera_missing"])
        sources = SourceRepository(s)
        for source_id in dict.fromkeys(cmd.source_ids):
            self._assert_unassigned(s, source_id)
            if sources.get(source_id) is None:
                raise DomainError(MSG["source_not_ready"])
            camera.runs.append(self._new_run(camera.id, source_id, _next_seq(camera)))
        if camera.state == "finished":
            camera.state = "ready"

    def _queue_reorder(self, s: Session, cmd: c.QueueReorder, *_: Any) -> None:
        camera = CameraRepository(s).get(cmd.camera_id, lock=True)
        run = next((r for r in camera.runs if r.id == cmd.run_id), None) if camera else None
        if camera is None or run is None or run.status != "waiting":
            raise DomainError(MSG["reorder_waiting_only"])
        waiting = rules.queue(camera)
        index = waiting.index(run)
        target = index + cmd.direction
        if 0 <= target < len(waiting):
            other = waiting[target]
            run.seq, other.seq = other.seq, run.seq  # type: ignore[union-attr]

    def _queue_remove(self, s: Session, cmd: c.QueueRemove, outbox: list[ControlMessage], cleanup: list[str]) -> None:
        camera = CameraRepository(s).get(cmd.camera_id, lock=True)
        run = next((r for r in camera.runs if r.id == cmd.run_id), None) if camera else None
        if camera is None or run is None:
            raise DomainError(MSG["remove_waiting_only"])
        self.controller.stop(camera.id, run, outbox)
        s.merge(CleanupRow(run_id=run.id, source_id=run.source_id))
        prefix = f"r_{run.id}_"
        s.execute(delete(SavedRow).where(SavedRow.id.startswith(prefix, autoescape=True)))
        for history in HistoryRepository(s).list():
            if (history.payload.get("referenceId") or "").startswith(prefix):
                history.payload = {**history.payload, "referenceId": None, "imageName": ""}
        TrackRepository(s).delete_run(run.id)
        s.execute(delete(PipelineStateRow).where(PipelineStateRow.run_id == run.id))
        self.search.forget_run(s, run.id)
        self.trace.forget_run(s, run.id)
        cleanup.append(run.id)
        camera.runs.remove(run)
        if run.status in ("playing", "pausing", "paused"):
            camera.state = "ready"

    def _offline_process(self, s: Session, cmd: c.OfflineProcess, outbox: list[ControlMessage], _c: list[str]) -> None:
        self._assert_unassigned(s, cmd.source_id)
        camera = CameraRepository(s).get(cmd.camera_id, lock=True)
        source = SourceRepository(s).get(cmd.source_id)
        if camera is None or source is None:
            raise DomainError(MSG["offline_invalid"])
        run = self._new_run(camera.id, source.id, _next_seq(camera))
        run.id = uid("offline")
        run.mode = "offline"
        run.execution = "direct" if self.ctx.settings.offline_backend == "direct" else None
        run.progress = {} if run.execution == "direct" else run.progress
        run.status = "waiting" if run.execution == "direct" or self.ctx.settings.airflow_enabled else "processing"
        run.start_at = as_utc(source.recorded_at) if source.recorded_at else utcnow()
        camera.runs.append(run)
        s.flush()
        if run.execution != "direct" and not self.ctx.settings.airflow_enabled:
            self.controller.start_offline(s, camera, run, outbox)
        log_buffer.add("Video Ingestion", "info", f"Bắt đầu xử lý Offline {source.name} tại {camera.id}.")

    def _offline_reprocess(
        self, s: Session, cmd: c.OfflineReprocess, outbox: list[ControlMessage], cleanup: list[str]
    ) -> None:
        """Process an Offline video again with the current AI (new model, new rules, or a run that got
        stuck while the pipeline was down). The old index of the run is removed; the new run gets a new
        id, so frames of the old run still in Kafka are dropped by Spark, and keeps its history position."""
        camera = CameraRepository(s).get(cmd.camera_id, lock=True)
        run = next((r for r in camera.runs if r.id == cmd.run_id), None) if camera else None
        if camera is None or run is None:
            raise DomainError(MSG["offline_not_found"])
        source = SourceRepository(s).get(run.source_id)
        # Re-check references inside the transaction (no race with a concurrent "saved.add").
        reason = rules.reprocess_reason(run, SavedRepository(s).ids(), source is not None)
        if reason:
            raise DomainError(reason)
        TrackRepository(s).delete_run(run.id)
        self.search.forget_run(s, run.id)
        self.trace.forget_run(s, run.id)
        self.controller.stop(camera.id, run, outbox)
        s.merge(CleanupRow(run_id=run.id, source_id=run.source_id))
        camera.runs.remove(run)
        s.flush()
        fresh = self._new_run(camera.id, run.source_id, run.seq)
        fresh.id = uid("offline")
        fresh.mode = "offline"
        fresh.execution = "direct" if self.ctx.settings.offline_backend == "direct" else None
        fresh.progress = {} if fresh.execution == "direct" else fresh.progress
        fresh.status = "waiting" if fresh.execution == "direct" or self.ctx.settings.airflow_enabled else "processing"
        fresh.start_at = as_utc(source.recorded_at) if source.recorded_at else utcnow()
        camera.runs.append(fresh)
        s.flush()
        if fresh.execution != "direct" and not self.ctx.settings.airflow_enabled:
            self.controller.start_offline(s, camera, fresh, outbox)
        cleanup.append(run.id)
        log_buffer.add(
            "Video Ingestion", "info", f"Xử lý lại Offline {source.name} tại {camera.id}; đã xóa chỉ mục của lượt {run.id}."
        )

    def _stream_reset(self, s: Session, cmd: c.StreamReset, outbox: list[ControlMessage], cleanup: list[str]) -> None:
        if not self.ctx.settings.streaming_enabled:
            raise DomainError("Chế độ hiện tại chỉ xử lý video Offline.")
        camera = CameraRepository(s).get(cmd.camera_id, lock=True)
        run = next((r for r in camera.runs if r.id == cmd.run_id), None) if camera else None
        if camera is None or run is None:
            raise DomainError(MSG["stream_not_found"])
        source = SourceRepository(s).get(run.source_id)
        # Re-check references inside the transaction (no race with a concurrent "saved.add").
        reason = rules.reset_reason(run, source.duration if source else None, SavedRepository(s).ids(), source is not None)
        if reason:
            raise DomainError(reason)
        TrackRepository(s).delete_run(run.id)
        self.search.forget_run(s, run.id)
        self.trace.forget_run(s, run.id)
        self.controller.stop(camera.id, run, outbox)
        s.merge(CleanupRow(run_id=run.id, source_id=run.source_id))
        camera.runs.remove(run)
        s.flush()
        camera.runs.append(self._new_run(camera.id, run.source_id, _next_seq(camera)))
        if camera.state == "finished":
            camera.state = "ready"
        cleanup.append(run.id)
        log_buffer.add("Vector Database", "info", f"Reset lượt {run.id} tại {camera.id}; đã xóa chỉ mục của lượt.")

    def _purge_run_artifacts(self, run_id: str) -> None:
        try:
            with self.ctx.db.session() as s:
                tombstone = s.get(CleanupRow, run_id)
                already_clean = tombstone is not None and tombstone.completed_at is not None
            self.ctx.vectors.delete_run(run_id)
            self.ctx.store.delete_prefix(f"thumbnails/{run_id}/")
            from ..infra.ai_client import HttpAiClient
            if not already_clean and isinstance(self.ctx.ai, HttpAiClient):
                urls = {self.ctx.settings.ai_service_url, *self.ctx.settings.ai_worker_urls}
                for url in urls:
                    HttpAiClient(url, min(5, self.ctx.settings.ai_timeout_seconds)).release_run(run_id)
            elif not already_clean:
                self.ctx.ai.release_run(run_id)
            with self.ctx.db.session() as s:
                # Reconcile a late writer that lost its DB lease during a database restart.
                TrackRepository(s).delete_run(run_id)
                s.execute(delete(SavedRow).where(SavedRow.id.startswith(f"r_{run_id}_", autoescape=True)))
                s.execute(delete(PipelineStateRow).where(PipelineStateRow.run_id == run_id))
                DocumentRepository(s).put(f"offline_dispatch_{run_id}", None)
                DocumentRepository(s).put(f"worker_checkpoint_{run_id}", None)
                row = s.get(CleanupRow, run_id)
                if row:
                    row.completed_at = row.completed_at or utcnow()
                    row.error = None
        except Exception as exc:
            with self.ctx.db.session() as s:
                row = s.get(CleanupRow, run_id)
                if row:
                    row.error = str(exc)
            logger.exception("Could not purge artifacts of run %s", run_id)

    @staticmethod
    def _assert_unassigned(s: Session, source_id: str) -> None:
        s.flush()
        if s.scalar(select(RunRow.id).where(RunRow.source_id == source_id)) or s.scalar(
            select(CleanupRow.run_id).where(CleanupRow.source_id == source_id, CleanupRow.completed_at.is_(None))
        ):
            raise DomainError("Video đã được gán cho camera hoặc đang dọn dữ liệu. Hãy gỡ video trước khi dùng lại.")

    # ------------------------------------------------------------------ search
    def _search_update(self, s: Session, cmd: c.SearchUpdate, *_: Any) -> None:
        docs = DocumentRepository(s)
        state = SearchState.model_validate(docs.get("search") or {})
        patch = {name: getattr(cmd.patch, name) for name in cmd.patch.model_fields_set}
        docs.put("search", state.model_copy(update=patch).to_json_dict())

    def _search_execute(self, s: Session, cmd: c.SearchExecute, *_: Any, prepared: PreparedQuery | None = None) -> None:
        parsed = self.search.execute(s, add_history=cmd.history, prepared=prepared)
        if parsed is not None and parsed.intent == "trace":
            # "... rồi đi đâu?": trace the best match right away (the user can pick another seed later).
            q = SearchState.model_validate(DocumentRepository(s).get("search") or {})
            if q.snapshot_ids:
                self.trace.start(s, q.snapshot_ids[0], query=q.query)
            else:
                DocumentRepository(s).put("trace", None)

    def _history_delete(self, s: Session, cmd: c.HistoryDelete, *_: Any) -> None:
        HistoryRepository(s).delete(cmd.id)

    # ------------------------------------------------------------------ personal library
    def _saved_add(self, s: Session, cmd: c.SavedAdd, *_: Any) -> None:
        saved = SavedRepository(s)
        if saved.get(cmd.id) is None:
            saved.add(SavedRow(id=cmd.id, collection_ids=[], note="", saved_at=utcnow(), seq=saved.next_seq()))

    def _saved_remove(self, s: Session, cmd: c.SavedRemove, *_: Any) -> None:
        row = SavedRepository(s).get(cmd.id)
        if row:
            SavedRepository(s).delete(row)

    def _saved_note(self, s: Session, cmd: c.SavedNote, *_: Any) -> None:
        row = SavedRepository(s).get(cmd.id)
        if row:
            row.note = cmd.note.strip()

    def _saved_collections(self, s: Session, cmd: c.SavedCollections, *_: Any) -> None:
        row = SavedRepository(s).get(cmd.id)
        if row:
            valid = {col.id for col in CollectionRepository(s).list()}
            row.collection_ids = [cid for cid in cmd.collection_ids if cid in valid]

    def _collection_save(self, s: Session, cmd: c.CollectionSave, *_: Any) -> None:
        name = cmd.name.strip()
        if not name:
            raise DomainError(MSG["collection_name_required"])
        repo = CollectionRepository(s)
        existing = repo.list()
        if any(norm(col.name) == norm(name) and col.id != cmd.id for col in existing):
            raise DomainError(MSG["collection_exists"])
        row = repo.get(cmd.id) if cmd.id else None
        if row:
            row.name, row.description = name, cmd.description.strip()
        else:
            repo.add(CollectionRow(id=uid("col"), name=name, description=cmd.description.strip(), seq=repo.next_seq()))

    def _collection_delete(self, s: Session, cmd: c.CollectionDelete, *_: Any) -> None:
        repo = CollectionRepository(s)
        row = repo.get(cmd.id)
        if row:
            repo.delete(row)
        for saved in SavedRepository(s).list():
            if cmd.id in saved.collection_ids:
                saved.collection_ids = [cid for cid in saved.collection_ids if cid != cmd.id]

    # ------------------------------------------------------------------ trace (additive)
    def _trace_start(self, s: Session, cmd: c.TraceStart, *_: Any) -> None:
        self.trace.start(s, cmd.result_id)

    def _trace_clear(self, s: Session, cmd: c.TraceClear, *_: Any) -> None:
        DocumentRepository(s).put("trace", None)


def _next_seq(camera: CameraRow) -> int:
    return max((r.seq for r in camera.runs), default=0) + 1
