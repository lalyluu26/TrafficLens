"""Mapping of stored tracks to the frontend ``SearchResult`` DTO."""

from __future__ import annotations

from sqlalchemy.orm import Session

from ..core.util import iso
from ..db.models import RunRow, SourceRow, TrackRow
from ..domain.vocabulary import result_title
from ..repositories.tracks import TrackRepository
from ..schemas.state import SearchResult
from .context import AppContext
from .playback import playback_boxes


class ResultMapper:
    def __init__(self, ctx: AppContext) -> None:
        self.ctx = ctx

    def to_result(self, track: TrackRow, run: RunRow | None, source: SourceRow | None, score: float | None) -> SearchResult:
        return SearchResult(
            id=track.id,
            playlist_id=track.run_id,
            source_id=track.source_id,
            camera_id=track.camera_id,
            title=result_title(track.vehicle_type, track.color, track.plate, track.motion, track.activity),
            offset=track.best_offset_ms / 1000,
            best_offset_ms=track.best_offset_ms,
            available_until=run.elapsed if run else track.last_offset_ms // 1000,
            indexed_until=run.indexed if run else track.last_offset_ms // 1000,
            time=iso(track.best_time) or "",
            scene=source.scene if source else 0,
            score=round(score if score is not None else default_score(track), 3),
            thumbnail_url=self.ctx.thumbnail_url(track.id) if track.thumbnail_key else None,
            boxes_url=self.ctx.boxes_url(track.id),
            vehicle_type=track.vehicle_type,
            color=track.color,
            color_confidence=round(track.color_conf, 4),
            color_evidence=track.color_evidence,
            plate=track.plate,
            track_id=track.id,
            global_id=track.global_id,
            confidence=round(track.vehicle_conf, 3),
            first_offset=track.first_offset_ms // 1000,
            last_offset=track.last_offset_ms // 1000,
            motion=track.motion,
            activity=track.activity,
            stop_seconds=track.stop_seconds if track.motion else None,
        )

    def boxes(self, session: Session, track: TrackRow) -> list[list[float]]:
        """Loaded on demand, rather than in the state polled every second."""
        return playback_boxes(self.ctx, session, track, track.boxes or [])

    def load(self, session: Session, ids: list[str], scores: dict[str, float]) -> list[SearchResult]:
        tracks = TrackRepository(session).get_many(ids)
        if not tracks:
            return []
        runs = {r.id: r for r in session.query(RunRow).filter(RunRow.id.in_({t.run_id for t in tracks.values()}))}
        sources = {s.id: s for s in session.query(SourceRow).filter(SourceRow.id.in_({t.source_id for t in tracks.values()}))}
        out: list[SearchResult] = []
        for track_id in dict.fromkeys(ids):
            track = tracks.get(track_id)
            if track is None:
                continue
            out.append(self.to_result(track, runs.get(track.run_id), sources.get(track.source_id), scores.get(track_id)))
        return out


def default_score(track: TrackRow) -> float:
    """Attribute-only ranking score (no semantic text): detector and colour confidence, image quality."""
    return 0.5 * track.vehicle_conf + 0.3 * (track.color_conf or 0.0) + 0.2 * min(track.quality, 1.0)
