"""Mapping of stored tracks to the frontend ``SearchResult`` DTO."""

from __future__ import annotations

from sqlalchemy.orm import Session

from ..core.util import iso
from ..db.models import KeyframeRow, RunRow, SourceRow, TrackRow
from ..domain.vocabulary import result_title
from ..repositories.tracks import TrackRepository
from ..repositories.library import DocumentRepository
from ..schemas.state import SearchResult
from .context import AppContext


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
            offset=track.best_offset_ms // 1000,
            available_until=run.elapsed if run else track.last_offset_ms // 1000,
            indexed_until=run.indexed if run else track.last_offset_ms // 1000,
            time=iso(track.best_time) or "",
            scene=source.scene if source else 0,
            score=round(score if score is not None else default_score(track), 3),
            thumbnail_url=self.ctx.thumbnail_url(track.id) if track.thumbnail_key else None,
            vehicle_type=track.vehicle_type,
            color=track.color,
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

    def load(self, session: Session, ids: list[str], scores: dict[str, float]) -> list[SearchResult]:
        details = (DocumentRepository(session).get("search_internal") or {}).get("details", {})
        frame_ids = [i for i in ids if "_frame_" in i]
        frames = {r.id: r for r in session.query(KeyframeRow).filter(KeyframeRow.id.in_(frame_ids))} if frame_ids else {}
        tracks = TrackRepository(session).get_many(i for i in ids if "_frame_" not in i)
        if not tracks and not frames:
            return []
        run_ids = {t.run_id for t in tracks.values()} | {f.run_id for f in frames.values()}
        runs = {r.id: r for r in session.query(RunRow).filter(RunRow.id.in_(run_ids))}
        source_ids = {t.source_id for t in tracks.values()} | {r.source_id for r in runs.values()}
        sources = {s.id: s for s in session.query(SourceRow).filter(SourceRow.id.in_(source_ids))}
        out: list[SearchResult] = []
        for track_id in dict.fromkeys(ids):
            if track_id in frames:
                frame = frames[track_id]
                run = runs.get(frame.run_id)
                if run and run.source_id in sources:
                    source = sources[run.source_id]
                    out.append(SearchResult(
                        id=frame.id, playlist_id=run.id, source_id=source.id, camera_id=run.camera_id,
                        title=f"Toàn cảnh · khung hình {frame.frame_no}", offset=frame.offset_ms / 1000,
                        **details.get(frame.id, {}),
                        available_until=max(run.elapsed, frame.offset_ms // 1000 + 1), indexed_until=run.indexed, time=iso(frame.event_time) or "",
                        scene=source.scene, score=round(scores.get(frame.id, 0.0), 3),
                        thumbnail_url=self.ctx.thumbnail_url(frame.id),
                    ))
                continue
            track = tracks.get(track_id)
            if track is None:
                continue
            out.append(self.to_result(track, runs.get(track.run_id), sources.get(track.source_id), scores.get(track_id)))
        return out


def default_score(track: TrackRow) -> float:
    """Attribute-only ranking score (no semantic text): detector and colour confidence, image quality."""
    return 0.5 * track.vehicle_conf + 0.3 * (track.color_conf or 0.0) + 0.2 * min(track.quality, 1.0)
