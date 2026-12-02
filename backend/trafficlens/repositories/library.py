"""Repositories for the personal library (saved results, collections), search history and UI documents."""

from __future__ import annotations

from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from ..db.models import CollectionRow, HistoryRow, KeyValueRow, SavedRow


class SavedRepository:
    def __init__(self, session: Session) -> None:
        self.s = session

    def list(self) -> list[SavedRow]:
        return list(self.s.scalars(select(SavedRow).order_by(SavedRow.seq.desc())))

    def ids(self) -> list[str]:
        return list(self.s.scalars(select(SavedRow.id)))

    def get(self, saved_id: str) -> SavedRow | None:
        return self.s.get(SavedRow, saved_id)

    def next_seq(self) -> int:
        return int(self.s.scalar(select(func.coalesce(func.max(SavedRow.seq), 0))) or 0) + 1

    def add(self, row: SavedRow) -> None:
        self.s.add(row)

    def delete(self, row: SavedRow) -> None:
        self.s.delete(row)


class CollectionRepository:
    def __init__(self, session: Session) -> None:
        self.s = session

    def list(self) -> list[CollectionRow]:
        return list(self.s.scalars(select(CollectionRow).order_by(CollectionRow.seq)))

    def get(self, collection_id: str) -> CollectionRow | None:
        return self.s.get(CollectionRow, collection_id)

    def next_seq(self) -> int:
        return int(self.s.scalar(select(func.coalesce(func.max(CollectionRow.seq), 0))) or 0) + 1

    def add(self, row: CollectionRow) -> None:
        self.s.add(row)

    def delete(self, row: CollectionRow) -> None:
        self.s.delete(row)


class HistoryRepository:
    LIMIT = 30

    def __init__(self, session: Session) -> None:
        self.s = session

    def list(self) -> list[HistoryRow]:
        return list(self.s.scalars(select(HistoryRow).order_by(HistoryRow.seq.desc()).limit(self.LIMIT)))

    def add(self, row: HistoryRow) -> None:
        row.seq = int(self.s.scalar(select(func.coalesce(func.max(HistoryRow.seq), 0))) or 0) + 1
        self.s.add(row)
        self.s.flush()
        keep = list(self.s.scalars(select(HistoryRow.id).order_by(HistoryRow.seq.desc()).limit(self.LIMIT)))
        self.s.execute(delete(HistoryRow).where(HistoryRow.id.not_in(keep)))

    def delete(self, history_id: str | None) -> None:
        stmt = delete(HistoryRow)
        if history_id:
            stmt = stmt.where(HistoryRow.id == history_id)
        self.s.execute(stmt)


class DocumentRepository:
    """JSON documents keyed by name (``ui``, ``search``, ``trace``)."""

    def __init__(self, session: Session) -> None:
        self.s = session

    def get(self, key: str) -> dict[str, Any] | None:
        row = self.s.get(KeyValueRow, key)
        return dict(row.value) if row else None

    def put(self, key: str, value: dict[str, Any] | None) -> None:
        row = self.s.get(KeyValueRow, key)
        if value is None:
            if row:
                self.s.delete(row)
            return
        if row:
            row.value = value
        else:
            self.s.add(KeyValueRow(key=key, value=value))
