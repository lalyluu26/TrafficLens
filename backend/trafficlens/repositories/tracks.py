"""Repository for track metadata (structured part of the multi-model storage)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime

from sqlalchemy import delete, func, or_, select
from sqlalchemy.orm import Session

from ..db.models import TrackRow
from ..schemas.state import RiderFilter
from .riders import filter_riders


@dataclass
class TrackQuery:
    camera_ids: list[str] = field(default_factory=list)
    vehicle_types: list[str] = field(default_factory=list)
    colors: list[str] = field(default_factory=list)
    motions: list[str] = field(default_factory=list)
    activities: list[str] = field(default_factory=list)
    plate_like: str | None = None  # SQL LIKE pattern on the normalised plate
    time_from: datetime | None = None
    time_to: datetime | None = None
    run_ids: list[str] | None = None  # restrict to searchable runs
    created_after: datetime | None = None
    limit: int | None = 500
    rider_count: int | str | None = None
    riders: list[RiderFilter] = field(default_factory=list)
    direction: str | None = None


class TrackRepository:
    def __init__(self, session: Session) -> None:
        self.s = session

    def add(self, row: TrackRow) -> None:
        self.s.merge(row)

    def get(self, track_id: str) -> TrackRow | None:
        return self.s.get(TrackRow, track_id)

    def get_many(self, track_ids: Iterable[str]) -> dict[str, TrackRow]:
        ids = list(set(track_ids))
        if not ids:
            return {}
        return {row.id: row for row in self.s.scalars(select(TrackRow).where(TrackRow.id.in_(ids)))}

    def by_global(self, global_id: str) -> list[TrackRow]:
        stmt = select(TrackRow).where(TrackRow.global_id == global_id).order_by(TrackRow.first_time)
        return list(self.s.scalars(stmt))

    def query(self, q: TrackQuery) -> list[TrackRow]:
        stmt = filter_riders(select(TrackRow), q.rider_count, q.riders)
        if q.direction:
            stmt = stmt.where(TrackRow.direction.is_(None) if q.direction == "unknown" else TrackRow.direction == q.direction)
        if q.camera_ids:
            stmt = stmt.where(TrackRow.camera_id.in_(q.camera_ids))
        if q.vehicle_types:
            stmt = stmt.where(TrackRow.vehicle_type.in_(q.vehicle_types))
        if q.colors:
            condition = TrackRow.color.in_(q.colors)
            if "unknown" in q.colors:
                condition = or_(condition, TrackRow.color.is_(None))
            stmt = stmt.where(condition)
        if q.motions:
            stmt = stmt.where(TrackRow.motion.in_(q.motions))
        if q.activities:
            stmt = stmt.where(TrackRow.activity.in_(q.activities))
        if q.plate_like:
            stmt = stmt.where(TrackRow.plate.is_not(None), TrackRow.plate.like(q.plate_like))
        # Overlap of [first_time, last_time] with the requested window.
        if q.time_from is not None:
            stmt = stmt.where(TrackRow.last_time >= q.time_from)
        if q.time_to is not None:
            stmt = stmt.where(TrackRow.first_time <= q.time_to)
        if q.created_after is not None:
            stmt = stmt.where(or_(TrackRow.created_at > q.created_after, TrackRow.attributes_updated_at > q.created_after))
        if q.run_ids is not None:
            if not q.run_ids:
                return []
            stmt = stmt.where(TrackRow.run_id.in_(q.run_ids))
        stmt = stmt.order_by(TrackRow.best_time.desc()).limit(q.limit)
        return list(self.s.scalars(stmt))

    def delete_run(self, run_id: str) -> list[str]:
        keys = [k for k in self.s.scalars(select(TrackRow.thumbnail_key).where(TrackRow.run_id == run_id)) if k]
        self.s.execute(delete(TrackRow).where(TrackRow.run_id == run_id))
        return keys

    def count(self) -> int:
        return int(self.s.scalar(select(func.count()).select_from(TrackRow)) or 0)
