"""Media delivery: original videos with HTTP Range (seekable ``<video>``) and evidence thumbnails."""

from __future__ import annotations

import re

from fastapi import APIRouter, Request, Response
from fastapi.responses import StreamingResponse

from ...core.errors import NotFoundError
from ...db.models import SourceRow, TrackRow
from ...services.results import ResultMapper
from ...services.playback import parked_thumbnail, parked_views
from ..deps import container_of

router = APIRouter(tags=["media"])
RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")


@router.get("/media/tracks/{track_id}/boxes")
def track_boxes(track_id: str, request: Request) -> dict[str, list[list[float]]]:
    container = container_of(request)
    with container.ctx.db.session() as session:
        track = session.get(TrackRow, track_id)
        if track is None:
            raise NotFoundError("Không tìm thấy đối tượng.")
        return {"samples": ResultMapper(container.ctx).boxes(session, track)}


@router.get("/media/tracks/{track_id}/color-views")
def color_views(track_id: str, request: Request) -> dict:
    """Fetch actual inference inputs only when viewing a single result."""
    with container_of(request).ctx.db.session() as session:
        track = session.get(TrackRow, track_id)
        if track is None:
            raise NotFoundError("Không tìm thấy đối tượng.")
        return {"views": (track.color_evidence or {}).get("views", [])}


@router.get("/media/videos/{source_id}")
def stream_video(source_id: str, request: Request) -> Response:
    container = container_of(request)
    with container.ctx.db.session() as session:
        source = session.get(SourceRow, source_id)
        if source is None:
            raise NotFoundError("Không tìm thấy video nguồn.")
        key, content_type = source.object_key, source.content_type
    store = container.ctx.store
    size = store.size(key)
    header = request.headers.get("range")
    start, end = 0, size - 1
    status = 200
    if header and (match := RANGE_RE.fullmatch(header.strip())):
        first, last = match.groups()
        if first:
            start = int(first)
            end = min(int(last), size - 1) if last else size - 1
        elif last:  # suffix range: last N bytes
            start = max(0, size - int(last))
        if start > end or start >= size:
            return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
        status = 206
    headers = {
        "Accept-Ranges": "bytes",
        "Content-Length": str(end - start + 1),
        "Cache-Control": "private, max-age=3600",
    }
    if status == 206:
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    return StreamingResponse(store.iter_range(key, start, end), status_code=status, media_type=content_type, headers=headers)


@router.get("/media/thumbnails/{track_id}")
def thumbnail(track_id: str, request: Request) -> Response:
    container = container_of(request)
    with container.ctx.db.session() as session:
        track = session.get(TrackRow, track_id)
        if track is None or not track.thumbnail_key:
            raise NotFoundError("Không tìm thấy ảnh minh chứng.")
        key = track.thumbnail_key
        views = parked_views(track)
        source = session.get(SourceRow, track.source_id) if views else None
    data = parked_thumbnail(container.ctx, source, views[len(views)//2]) if source else None
    if not data:
        data = container.ctx.store.read_bytes(key)
    return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})
