"""Engine / session factory. Every process builds its own ``Database`` from settings."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import DBAPIError, OperationalError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from .models import ADDED_COLUMNS, Base

logger = logging.getLogger(__name__)


class Database:
    def __init__(self, url: str) -> None:
        kwargs: dict = {"future": True, "pool_pre_ping": True}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
            if ":memory:" in url or url.endswith("sqlite://"):
                kwargs["poolclass"] = StaticPool
        self.engine: Engine = create_engine(url, **kwargs)
        if url.startswith("sqlite"):
            event.listen(self.engine, "connect", _sqlite_pragmas)
        self._factory = sessionmaker(bind=self.engine, expire_on_commit=False, future=True)

    def create_schema(self, retries: int = 30, delay: float = 2.0) -> None:
        """Create tables, waiting for PostgreSQL to accept connections when started by compose."""
        for attempt in range(1, retries + 1):
            try:
                with self.engine.connect() as guard:
                    postgres = self.engine.dialect.name == "postgresql"
                    if postgres:
                        guard.execute(text("SELECT pg_advisory_lock(74819202)"))
                    try:
                        Base.metadata.create_all(self.engine)
                        self._add_missing_columns()
                        self._ensure_run_fences()
                        # Legacy duplicates require an explicit operator decision; preserve all data.
                        for index in Base.metadata.tables["runs"].indexes:
                            if index.name == "uq_runs_source_assignment":
                                index.create(self.engine, checkfirst=True)
                    finally:
                        if postgres:
                            guard.execute(text("SELECT pg_advisory_unlock(74819202)"))
                return
            except OperationalError as exc:
                if attempt == retries:
                    raise
                logger.warning("Database not ready (%s/%s): %s", attempt, retries, exc.orig)
                time.sleep(delay)

    def _ensure_run_fences(self) -> None:
        if self.engine.dialect.name != "postgresql":
            return
        # NOT VALID preserves legacy data while enforcing every new write and cascading deletions.
        with self.engine.begin() as conn:
            for table in ("tracks", "pipeline_states"):
                constraint = f"{table}_run_fence"
                conn.execute(text(f"""
                    DO $fence$ BEGIN
                        IF NOT EXISTS (SELECT 1 FROM pg_constraint
                                       WHERE conname = '{constraint}' AND conrelid = '{table}'::regclass) THEN
                            ALTER TABLE {table} ADD CONSTRAINT {constraint}
                                FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE NOT VALID;
                        END IF;
                    END $fence$;
                """))

    def _add_missing_columns(self) -> None:
        """Additive upgrade of databases created by an older release (API, Spark and tests all call it;
        concurrent callers are harmless: PostgreSQL uses IF NOT EXISTS, a lost race is only logged)."""
        inspector = inspect(self.engine)
        postgres = self.engine.dialect.name == "postgresql"
        for table_name, columns in ADDED_COLUMNS.items():
            if not inspector.has_table(table_name):
                continue
            existing = {c["name"] for c in inspector.get_columns(table_name)}
            table = Base.metadata.tables[table_name]
            for name in columns:
                if name in existing:
                    continue
                ddl_type = table.c[name].type.compile(dialect=self.engine.dialect)
                guard = "IF NOT EXISTS " if postgres else ""
                try:
                    with self.engine.begin() as conn:
                        conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {guard}{name} {ddl_type}"))
                    logger.info("Schema upgrade: added %s.%s", table_name, name)
                except DBAPIError as exc:
                    logger.error("Schema upgrade of %s.%s failed: %s", table_name, name, exc.orig)
                    raise
            for index in table.indexes:
                if any(col.name in columns for col in index.columns):
                    try:
                        index.create(self.engine, checkfirst=True)
                    except DBAPIError as exc:
                        logger.error("Index %s not created: %s", index.name, exc.orig)
                        raise

    @contextmanager
    def session(self) -> Iterator[Session]:
        """Transactional scope: commit on success, rollback on any exception."""
        session = self._factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()


def _sqlite_pragmas(dbapi_connection, _record) -> None:  # pragma: no cover - driver hook
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()
