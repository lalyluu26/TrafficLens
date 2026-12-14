"""Cross-process fence: mutations exclude workers; workers of different runs can overlap."""
from sqlalchemy import text

LOCK_ID = 74819201


def pipeline_lock(session, *, shared=False):
    if session.bind.dialect.name == "postgresql":
        name = "pg_advisory_xact_lock_shared" if shared else "pg_advisory_xact_lock"
        session.execute(text(f"SELECT {name}(:key)"), {"key": LOCK_ID})
