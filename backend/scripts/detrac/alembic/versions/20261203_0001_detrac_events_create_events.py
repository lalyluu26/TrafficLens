"""create events (PostGIS) for the UA-DETRAC overlay

Revision ID: 0001_detrac_events
Revises:
Create Date: 2026-12-03

Columns, as specified for the integration (no other column):
  id, type, severity, geom POINT/4326, road_segment_id, start_time, end_time, source, confidence, status,
  created_at, updated_at
Indexes, exactly three besides the primary key:
  ix_events_geom               GiST   (geom)                 bbox queries: geom && ST_MakeEnvelope(...)
  ix_events_type_start_time    B-tree (type, start_time)     "events of a type in a time range"
  ix_events_status_start_time  B-tree (status, start_time)   "active events since ..."
Values written by scripts/detrac/ingest_detrac_events.py: type traffic_density | stopped_vehicle |
heavy_vehicle, severity low | medium | high, status active | resolved, source ua-detrac/<SEQ>.
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from geoalchemy2 import Geometry

# revision identifiers, used by Alembic.
revision: str = "0001_detrac_events"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    # Present already in the postgis/postgis image; required when the database is a plain one with PostGIS
    # installed (the trafficlens user is the database owner/superuser in docker-compose).
    op.execute("CREATE EXTENSION IF NOT EXISTS postgis")
    op.create_table(
        "events",
        sa.Column("id", sa.Uuid(), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("type", sa.String(32), nullable=False),
        sa.Column("severity", sa.String(16), nullable=False),
        # spatial_index=False: GeoAlchemy2 would add its own GiST index; the one below is the only one, named.
        sa.Column("geom", Geometry(geometry_type="POINT", srid=4326, spatial_index=False), nullable=False),
        sa.Column("road_segment_id", sa.String(64), nullable=True),
        sa.Column("start_time", sa.DateTime(timezone=True), nullable=False),
        sa.Column("end_time", sa.DateTime(timezone=True), nullable=True),
        sa.Column("source", sa.String(64), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("status", sa.String(16), nullable=False, server_default="active"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_events_geom", "events", ["geom"], postgresql_using="gist")
    op.create_index("ix_events_type_start_time", "events", ["type", "start_time"])
    op.create_index("ix_events_status_start_time", "events", ["status", "start_time"])


def downgrade() -> None:
    """Downgrade schema (the postgis extension is kept: other objects may use it)."""
    op.drop_index("ix_events_status_start_time", table_name="events")
    op.drop_index("ix_events_type_start_time", table_name="events")
    op.drop_index("ix_events_geom", table_name="events")
    op.drop_table("events")
