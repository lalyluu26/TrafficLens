"""GET {api_prefix}/events: rows of the PostGIS table ``events`` as a GeoJSON FeatureCollection.

Query parameters, all optional:
  bbox        minLng,minLat,maxLng,maxLat in WGS84 (EPSG:4326), e.g. 116.30,39.85,116.50,39.95
  time_range  <start>/<end> in ISO 8601, ".." for an open end, e.g. 2026-11-30T00:00:00Z/2026-12-01T00:00:00Z.
              An event matches when [start_time, end_time] overlaps the range (no end_time = still going on).
              In a URL write UTC as "Z", or encode the "+" of an offset as %2B.
  type, status, source   exact filters;   limit 1..5000 (default 1000)
Indexes: bbox → ix_events_geom (GiST, geom && envelope); type/status + time → the two B-tree indexes.
Errors: 400 for an invalid bbox/time_range, 422 for an invalid limit, 503 while the table does not exist yet.
"""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import ProgrammingError

from trafficlens.core.errors import DomainError, ServiceUnavailableError
from trafficlens.core.util import iso, utcnow

router = APIRouter(tags=["events (UA-DETRAC overlay)"])
MAX_LIMIT = 5000
SELECT = (
    "SELECT id::text AS id, type, severity, ST_AsGeoJSON(geom, 7)::json AS geometry, road_segment_id, "
    "start_time, end_time, source, confidence, status, created_at, updated_at, COUNT(*) OVER () AS matched "
    "FROM events"
)


def parse_bbox(value: str) -> tuple[float, float, float, float]:
    parts = value.split(",")
    try:
        if len(parts) != 4:
            raise ValueError
        min_x, min_y, max_x, max_y = (float(p) for p in parts)
    except ValueError:
        raise DomainError("bbox phải là 4 số: minLng,minLat,maxLng,maxLat (WGS84).") from None
    if not (-180 <= min_x < max_x <= 180 and -90 <= min_y < max_y <= 90):
        raise DomainError("bbox ngoài phạm vi WGS84 hoặc min ≥ max.")
    return min_x, min_y, max_x, max_y


def _instant(value: str) -> datetime | None:
    value = value.strip().replace(" ", "+")  # an unencoded "+" of an offset arrives as a space
    if value in ("", ".."):
        return None
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00").replace("z", "+00:00"))
    except ValueError:
        raise DomainError(f"time_range: '{value}' không phải thời điểm ISO 8601.") from None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def parse_time_range(value: str) -> tuple[datetime | None, datetime | None]:
    parts = value.split("/") if "/" in value else value.split(",")
    if len(parts) != 2:
        raise DomainError("time_range phải có dạng <bắt đầu>/<kết thúc> (ISO 8601, '..' = không giới hạn).")
    start, end = _instant(parts[0]), _instant(parts[1])
    if start and end and start > end:
        raise DomainError("time_range: thời điểm bắt đầu sau thời điểm kết thúc.")
    return start, end


@router.get("/events")
def list_events(
    request: Request,
    bbox: str | None = Query(None, description="minLng,minLat,maxLng,maxLat (WGS84)"),
    time_range: str | None = Query(None, description="<start>/<end> ISO 8601, '..' = open"),
    event_type: str | None = Query(None, alias="type"),
    status: str | None = None,
    source: str | None = None,
    limit: int = Query(1000, ge=1, le=MAX_LIMIT),
) -> JSONResponse:
    clauses: list[str] = []
    params: dict = {"limit": limit}
    box = parse_bbox(bbox) if bbox else None
    start, end = parse_time_range(time_range) if time_range else (None, None)
    if box:
        clauses.append("geom && ST_MakeEnvelope(:min_x, :min_y, :max_x, :max_y, 4326)")
        params.update(min_x=box[0], min_y=box[1], max_x=box[2], max_y=box[3])
    if end:
        clauses.append("start_time <= :t_end")
        params["t_end"] = end
    if start:
        clauses.append("(end_time IS NULL OR end_time >= :t_start)")
        params["t_start"] = start
    for column, value in (("type", event_type), ("status", status), ("source", source)):
        if value:
            clauses.append(f"{column} = :{column}")
            params[column] = value
    sql = text(f"{SELECT} WHERE {' AND '.join(clauses) or 'TRUE'} ORDER BY start_time, id LIMIT :limit")
    try:
        with request.app.state.container.ctx.db.session() as session:
            rows = session.execute(sql, params).mappings().all()
    except ProgrammingError as exc:
        if getattr(exc.orig, "sqlstate", None) == "42P01":  # undefined_table: migration not applied
            raise ServiceUnavailableError(
                "Chưa có bảng events (PostGIS): chạy python -m alembic -c scripts/detrac/alembic.ini upgrade head."
            ) from exc
        raise
    features = [
        {
            "type": "Feature",
            "id": row["id"],
            "geometry": row["geometry"],
            "properties": {
                "type": row["type"],
                "severity": row["severity"],
                "road_segment_id": row["road_segment_id"],
                "start_time": iso(row["start_time"]),
                "end_time": iso(row["end_time"]),
                "source": row["source"],
                "confidence": row["confidence"],
                "status": row["status"],
                "created_at": iso(row["created_at"]),
                "updated_at": iso(row["updated_at"]),
            },
        }
        for row in rows
    ]
    return JSONResponse(
        {
            "type": "FeatureCollection",
            "numberMatched": rows[0]["matched"] if rows else 0,
            "numberReturned": len(features),
            "timeStamp": iso(utcnow()),
            "query": {"bbox": list(box) if box else None, "time_range": [iso(start), iso(end)],
                      "type": event_type, "status": status, "source": source, "limit": limit},
            "features": features,
        },
        media_type="application/geo+json",
    )
