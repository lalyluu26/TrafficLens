"""Relational schema (PostgreSQL in docker-compose, SQLite in unit tests)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator


class UtcDateTime(TypeDecorator):
    """Timezone-aware UTC datetimes on every backend (SQLite drops the offset, PostgreSQL keeps it)."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


class Base(DeclarativeBase):
    type_annotation_map = {dict[str, Any]: JSON, list[Any]: JSON, list[str]: JSON}


class SourceRow(Base):
    __tablename__ = "sources"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(255))
    duration: Mapped[int] = mapped_column(Integer)
    size: Mapped[int] = mapped_column(BigInteger)
    scene: Mapped[int] = mapped_column(Integer, default=0)
    tags: Mapped[list[str]] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime())
    object_key: Mapped[str] = mapped_column(String(512))
    content_type: Mapped[str] = mapped_column(String(64), default="video/mp4")
    recorded_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), nullable=True)
    video_fps: Mapped[float] = mapped_column(Float, default=0.0)
    width: Mapped[int] = mapped_column(Integer, default=0)
    height: Mapped[int] = mapped_column(Integer, default=0)
    seq: Mapped[int] = mapped_column(Integer, default=0, index=True)


class CameraRow(Base):
    __tablename__ = "cameras"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    location: Mapped[str] = mapped_column(String(200), default="")
    fps: Mapped[int] = mapped_column(Integer, default=2)
    state: Mapped[str] = mapped_column(String(16), default="ready")
    seq: Mapped[int] = mapped_column(Integer, default=0, index=True)

    runs: Mapped[list["RunRow"]] = relationship(
        back_populates="camera", order_by="RunRow.seq", cascade="all, delete-orphan"
    )


class RunRow(Base):
    __tablename__ = "runs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    camera_id: Mapped[str] = mapped_column(ForeignKey("cameras.id"), index=True)
    source_id: Mapped[str] = mapped_column(ForeignKey("sources.id"), index=True)
    mode: Mapped[str] = mapped_column(String(16))
    status: Mapped[str] = mapped_column(String(16))
    elapsed: Mapped[int] = mapped_column(Integer, default=0)
    indexed: Mapped[int] = mapped_column(Integer, default=0)
    kafka: Mapped[int | None] = mapped_column(Integer, nullable=True)
    spark: Mapped[int | None] = mapped_column(Integer, nullable=True)
    ai: Mapped[int | None] = mapped_column(Integer, nullable=True)
    start_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(UtcDateTime(), nullable=True)
    seq: Mapped[int] = mapped_column(Integer, default=0)

    camera: Mapped[CameraRow] = relationship(back_populates="runs")


class SavedRow(Base):
    __tablename__ = "saved_results"

    id: Mapped[str] = mapped_column(String(160), primary_key=True)
    collection_ids: Mapped[list[str]] = mapped_column(JSON, default=list)
    note: Mapped[str] = mapped_column(Text, default="")
    saved_at: Mapped[datetime] = mapped_column(UtcDateTime())
    seq: Mapped[int] = mapped_column(Integer, default=0, index=True)


class CollectionRow(Base):
    __tablename__ = "collections"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    description: Mapped[str] = mapped_column(Text, default="")
    seq: Mapped[int] = mapped_column(Integer, default=0, index=True)


class HistoryRow(Base):
    __tablename__ = "search_history"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)
    time: Mapped[datetime] = mapped_column(UtcDateTime())
    seq: Mapped[int] = mapped_column(Integer, default=0, index=True)


class KeyValueRow(Base):
    """Single-user UI documents: ``ui``, ``search`` and ``trace`` (the frontend keeps them in AppState)."""

    __tablename__ = "kv_store"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[dict[str, Any]] = mapped_column(JSON)


class TrackRow(Base):
    """One object trajectory (vehicle or person) inside one run: the unit of metadata storage (thesis section 2.4)."""

    __tablename__ = "tracks"

    id: Mapped[str] = mapped_column(String(160), primary_key=True)
    run_id: Mapped[str] = mapped_column(String(64), index=True)
    camera_id: Mapped[str] = mapped_column(String(32), index=True)
    source_id: Mapped[str] = mapped_column(String(64), index=True)
    track_no: Mapped[int] = mapped_column(Integer)
    vehicle_type: Mapped[str] = mapped_column(String(32), index=True)
    vehicle_conf: Mapped[float] = mapped_column(Float, default=0.0)
    color: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    color_conf: Mapped[float] = mapped_column(Float, default=0.0)
    plate: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    plate_conf: Mapped[float] = mapped_column(Float, default=0.0)
    first_offset_ms: Mapped[int] = mapped_column(Integer)
    last_offset_ms: Mapped[int] = mapped_column(Integer)
    best_offset_ms: Mapped[int] = mapped_column(Integer)
    first_time: Mapped[datetime] = mapped_column(UtcDateTime(), index=True)
    last_time: Mapped[datetime] = mapped_column(UtcDateTime(), index=True)
    best_time: Mapped[datetime] = mapped_column(UtcDateTime(), index=True)
    frames: Mapped[int] = mapped_column(Integer, default=0)
    quality: Mapped[float] = mapped_column(Float, default=0.0)
    direction: Mapped[str | None] = mapped_column(String(16), nullable=True)
    # Added after the first release: nullable, created on existing databases by Database.create_schema.
    motion: Mapped[str | None] = mapped_column(String(16), nullable=True, index=True)
    stop_seconds: Mapped[float | None] = mapped_column(Float, nullable=True, default=0.0)
    activity: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    thumbnail_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    global_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    link_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    path: Mapped[list[Any]] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime())


# Columns added to existing tables after the first release. ``create_all`` never alters a table that
# already exists, so Database.create_schema adds them (nullable, no data rewrite) on older databases.
ADDED_COLUMNS: dict[str, tuple[str, ...]] = {"tracks": ("motion", "stop_seconds", "activity")}


class EventLogRow(Base):
    __tablename__ = "event_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    time: Mapped[datetime] = mapped_column(UtcDateTime(), index=True)
    component: Mapped[str] = mapped_column(String(64))
    level: Mapped[str] = mapped_column(String(16))
    message: Mapped[str] = mapped_column(Text)
