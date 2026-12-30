"""Cross-camera trace (thesis section 2.6.4).

1. The seed is a search result chosen by the user (or the top result of a "trace" question).
2. If the seed already has a global identity linked online by the pipeline, the journey is a single
   query by ``global_id``.
3. Otherwise the trace expands along the topology graph: from the seed's exit, search the Re-ID vector in
   the travel-time window of each adjacent camera, keep the best candidate above the threshold, repeat
   (forward and backward) until no candidate is confident enough.
"""

from __future__ import annotations

import logging

from sqlalchemy.orm import Session

from ..core.errors import DomainError
from ..core.util import iso, utcnow
from ..db.models import TrackRow, RunRow
from ..pipeline.linking import CrossCameraLinker, LinkWeights, TrackSignature, colors_compatible
from ..repositories.catalog import CameraRepository
from ..repositories.library import DocumentRepository
from ..repositories.tracks import TrackRepository
from ..schemas.state import TraceState, TraceStep
from .context import AppContext

logger = logging.getLogger(__name__)


def signature(track: TrackRow) -> TrackSignature:
    return TrackSignature(
        track_id=track.id,
        camera_id=track.camera_id,
        vehicle_type=track.vehicle_type,
        plate=track.plate,
        plate_conf=track.plate_conf,
        first_ts=track.first_time.timestamp(),
        last_ts=track.last_time.timestamp(),
        global_id=track.global_id,
        color=track.color,
        color_conf=track.color_conf,
    )


class TraceService:
    def __init__(self, ctx: AppContext) -> None:
        self.ctx = ctx
        s = ctx.settings
        self.linker = CrossCameraLinker(
            ctx.vectors,
            ctx.topology,
            LinkWeights(
                s.link_weight_appearance,
                s.link_weight_spatiotemporal,
                s.link_weight_plate,
                s.plate_confidence,
                min_appearance=s.reid_min_similarity if s.embedding_backend == "reid" else 0.0,
                same_type_only=s.link_same_type_only,
                same_color_only=s.link_same_color_only,
                color_min_confidence=s.link_color_min_confidence,
            ),
        )

    def start(self, session: Session, result_id: str, query: str | None = None) -> TraceState:
        repo = TrackRepository(session)
        seed = repo.get(result_id)
        if seed is None or session.get(RunRow, seed.run_id) is None:
            raise DomainError("Kết quả không còn trong chỉ mục; không thể truy vết.")
        names = CameraRepository(session).names()
        steps: list[tuple[TrackRow, float, str]] = []
        method = "none"
        if seed.global_id:
            threshold = self.ctx.settings.link_color_min_confidence
            linked = [
                row for row in repo.by_global(seed.global_id)
                if session.get(RunRow, row.run_id) is not None
                and (
                    not seed.vehicle_type or not row.vehicle_type or seed.vehicle_type == row.vehicle_type
                    or not self.ctx.settings.link_same_type_only
                )
                and (
                    not self.ctx.settings.link_same_color_only
                    or not seed.color or not row.color
                    or min(seed.color_conf, row.color_conf) < threshold
                    or colors_compatible(seed.color, row.color)
                )
            ]
            if len(linked) > 1:
                method = "global_id"
                steps = [(t, t.link_score or 1.0, "seed" if t.id == seed.id else "global_id") for t in linked]
        if not steps:
            steps = self._expand(session, seed)
            method = "expansion" if len(steps) > 1 else "none"
        trace = TraceState(
            seed_id=seed.id,
            status="done" if len(steps) > 1 else "empty",
            method=method,  # type: ignore[arg-type]
            steps=[
                TraceStep(
                    result_id=t.id,
                    camera_id=t.camera_id,
                    camera_name=names.get(t.camera_id, t.camera_id),
                    time=iso(t.best_time) or "",
                    offset=t.best_offset_ms // 1000,
                    score=round(score, 3),
                    method=step_method,  # type: ignore[arg-type]
                    thumbnail_url=self.ctx.thumbnail_url(t.id) if t.thumbnail_key else None,
                )
                for t, score, step_method in steps
            ],
            created_at=iso(utcnow()) or "",
            note=self._note(method, len(steps)),
            query=query,
        )
        DocumentRepository(session).put("trace", trace.to_json_dict())
        logger.info("Trace from %s: %s steps (%s)", seed.id, len(steps), method)
        return trace

    def forget_run(self, session: Session, run_id: str) -> None:
        docs = DocumentRepository(session)
        doc = docs.get("trace")
        if doc and any(step.get("resultId", "").startswith(f"r_{run_id}_") for step in doc.get("steps", [])):
            docs.put("trace", None)

    # ------------------------------------------------------------------ expansion
    def _expand(self, session: Session, seed: TrackRow) -> list[tuple[TrackRow, float, str]]:
        vector = self.ctx.vectors.vector_of(seed.id)
        if vector is None:
            return [(seed, 1.0, "seed")]
        getter = getattr(self.ctx.vectors, "track_embeddings", None)
        seed_embeddings = getter(seed.id) if callable(getter) else None
        if not seed_embeddings:
            seed_embeddings = [vector]
        repo = TrackRepository(session)
        cameras = CameraRepository(session).ids()
        threshold = self.ctx.settings.trace_threshold
        visited = [seed.id]
        forward: list[tuple[TrackRow, float, str]] = []
        current = signature(seed)
        for _ in range(self.ctx.settings.trace_max_steps):
            found = self.linker.best_successor(
                current, vector, cameras, threshold, exclude=visited, embeddings=seed_embeddings
            )
            if not found:
                break
            row = repo.get(found[0].track_id)
            if row is None or session.get(RunRow, row.run_id) is None:
                break
            forward.append((row, found[1], self._method(seed, row)))
            visited.append(row.id)
            current = signature(row)
        backward: list[tuple[TrackRow, float, str]] = []
        current = signature(seed)
        for _ in range(self.ctx.settings.trace_max_steps):
            found = self.linker.best_previous(
                current, vector, cameras, threshold, exclude=visited, embeddings=seed_embeddings
            )
            if not found:
                break
            row = repo.get(found[0].track_id)
            if row is None or session.get(RunRow, row.run_id) is None:
                break
            backward.append((row, found[1], self._method(seed, row)))
            visited.append(row.id)
            current = signature(row)
        return list(reversed(backward)) + [(seed, 1.0, "seed")] + forward

    def _method(self, seed: TrackRow, other: TrackRow) -> str:
        confident = self.ctx.settings.plate_confidence
        if seed.plate and other.plate and seed.plate == other.plate and min(seed.plate_conf, other.plate_conf) >= confident:
            return "plate"
        return "reid"

    @staticmethod
    def _note(method: str, steps: int) -> str:
        if steps <= 1:
            return "Chưa tìm thấy lần xuất hiện nào khác đủ tin cậy ở các camera kề."
        if method == "global_id":
            return "Lộ trình lấy từ định danh toàn cục đã liên kết trong pipeline."
        return "Lộ trình mở rộng theo topo camera và vector Re-ID trong cửa sổ thời gian hợp lệ."
