"""Repositories for sources, cameras and playback runs."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from ..db.models import CameraRow, RunRow, SourceRow


class SourceRepository:
    def __init__(self, session: Session) -> None:
        self.s = session

    def list(self) -> list[SourceRow]:
        return list(self.s.scalars(select(SourceRow).order_by(SourceRow.seq, SourceRow.created_at)))

    def get(self, source_id: str) -> SourceRow | None:
        return self.s.get(SourceRow, source_id)

    def next_seq(self) -> int:
        return int(self.s.scalar(select(func.coalesce(func.max(SourceRow.seq), 0))) or 0) + 1

    def add(self, row: SourceRow) -> None:
        self.s.add(row)

    def delete(self, row: SourceRow) -> None:
        self.s.delete(row)

    def is_referenced(self, source_id: str) -> bool:
        return self.s.scalar(select(func.count()).select_from(RunRow).where(RunRow.source_id == source_id)) > 0

    def durations(self) -> dict[str, int]:
        return {sid: d for sid, d in self.s.execute(select(SourceRow.id, SourceRow.duration))}


class CameraRepository:
    def __init__(self, session: Session) -> None:
        self.s = session

    def list(self) -> list[CameraRow]:
        stmt = select(CameraRow).options(selectinload(CameraRow.runs)).order_by(CameraRow.seq, CameraRow.id)
        return list(self.s.scalars(stmt))

    def get(self, camera_id: str, lock: bool = False) -> CameraRow | None:
        stmt = select(CameraRow).options(selectinload(CameraRow.runs)).where(CameraRow.id == camera_id)
        if lock:
            stmt = stmt.with_for_update()
        return self.s.scalars(stmt).first()

    def ids(self) -> list[str]:
        return list(self.s.scalars(select(CameraRow.id).order_by(CameraRow.seq)))

    def names(self) -> dict[str, str]:
        return {cid: name for cid, name in self.s.execute(select(CameraRow.id, CameraRow.name))}

    def next_number(self) -> int:
        numbers = [0]
        for cid in self.ids():
            digits = "".join(ch for ch in cid.split("-")[-1] if ch.isdigit())
            if digits:
                numbers.append(int(digits))
        return max(numbers) + 1

    def next_seq(self) -> int:
        return int(self.s.scalar(select(func.coalesce(func.max(CameraRow.seq), 0))) or 0) + 1

    def add(self, row: CameraRow) -> None:
        self.s.add(row)

    def delete(self, row: CameraRow) -> None:
        self.s.delete(row)


class RunRepository:
    def __init__(self, session: Session) -> None:
        self.s = session

    def get(self, run_id: str) -> RunRow | None:
        return self.s.get(RunRow, run_id)
