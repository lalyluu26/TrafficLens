"""Read-only search endpoints. The existing UI still uses /commands and /state."""
from __future__ import annotations

import threading
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from ...core.errors import DomainError, ServiceUnavailableError
from sqlalchemy import func, select
from starlette.concurrency import run_in_threadpool

from ...db.models import KeyframeRow, RetrievalCursor
from ...retrieval.media import MAX_CLIP_BYTES, MAX_IMAGE_BYTES
from ...retrieval.search import Filters, TextQuery
from ..deps import container_of

router = APIRouter(tags=["retrieval"])
_media_lock = threading.Lock()


def flat_hits(hits):
    return [{**h["entity"], "id": h["id"], "score": h["score"], "distance": h["distance"],
             **{k: h[k] for k in ("temporal", "video_score", "source_scores", "alignment", "pixel_mse", "collection_source") if k in h}}
            for h in hits]


@router.get("/search/capabilities")
def capabilities(request: Request):
    frames = container_of(request).search.frames
    s = frames.ctx.settings
    with frames.ctx.db.session() as session:
        count = session.scalar(select(func.count()).select_from(KeyframeRow))
        cursors = list(session.scalars(select(RetrievalCursor)))
    return {
        "enabled": s.retrieval_enabled, "interval_ms": s.retrieval_interval_ms, "frames": count,
        "default_model": frames.model().name if s.retrieval_enabled else None,
        "models": {name: {"model": m.model, "dimension": m.dim,
                          "runs": sum(c.collection == m.suffix for c in cursors),
                          "finished": sum(c.collection == m.suffix and c.finished for c in cursors)}
                   for name, m in frames.models.items()},
        "errors": [{"run_id": k[0], "collection": k[1], "type": v} for k, v in frames.errors.copy().items()],
        "translation_configured": s.retrieval_translation,
        "collections": ["baseline", *frames.routes["collections"]],
        "secondary_models": list(frames.routes["models"]),
        "catalog_configured": bool(s.retrieval_catalog and s.retrieval_catalog.is_file()),
        "expansion_configured": bool(s.retrieval_expand and s.llm_base_url and s.llm_model and s.llm_api_key),
    }


@router.post("/search")
@router.post("/TextQuery", include_in_schema=False)
def search(body: TextQuery, request: Request):
    hits, info = container_of(request).search.frames.text_search(body)
    return {"request_id": body.request_id, "kq": hits, "total_results": len(hits),
            "fquery": body.query, "nquery": body.next_query, "metadata": info,
            "results": flat_hits(hits), "count": len(hits)}


@router.post("/search/media")
async def media(request: Request, kind: Literal["image", "video"] = "image",
                top_k: int = Query(50, ge=1, le=100), model: str = "clip",
                camera: str | None = None, video_id: str | None = None, verify: bool = False, pixel: bool = False):
    frames = container_of(request).search.frames
    frames.model(model)
    if verify and kind != "video":
        raise HTTPException(422, "Chỉ có thể đối chiếu chuỗi hình ảnh với clip.")
    limit = MAX_IMAGE_BYTES if kind == "image" else MAX_CLIP_BYTES
    if not _media_lock.acquire(blocking=False):
        raise HTTPException(429, "Đang xử lý ảnh hoặc clip khác.")
    try:
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > limit:
                raise HTTPException(413, "Ảnh tối đa 10 MB, clip tối đa 50 MB.")
            data.extend(chunk)
        if not data:
            raise HTTPException(422, "Chưa có ảnh hoặc clip.")
        filters = Filters(cameras=[camera] if camera else [], videos=[video_id] if video_id else [])

        def retrieve():
            hits, info = frames.media_search(bytes(data), kind, top_k, filters=filters, verify=verify, pixel=pixel)
            return {"results": flat_hits(hits), "kq": hits, "count": len(hits), "query": info}

        return await run_in_threadpool(retrieve)
    finally:
        _media_lock.release()


@router.post("/commands/media", status_code=204)
async def execute_media(request: Request, history: bool = True):
    from fastapi import Response
    from ...schemas.commands import SearchExecute

    if not _media_lock.acquire(blocking=False):
        raise HTTPException(429, "Đang xử lý ảnh hoặc clip khác.")
    try:
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > MAX_CLIP_BYTES:
                raise HTTPException(413, "Clip tối đa 50 MB.")
            data.extend(chunk)
        command = SearchExecute(type="search.execute", history=history)
        await run_in_threadpool(container_of(request).commands.execute, command, media=bytes(data))
        return Response(status_code=204)
    finally:
        _media_lock.release()


@router.websocket("/ws")
async def websocket(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            request_id = None
            try:
                payload = await ws.receive_json()
                if not isinstance(payload, dict):
                    raise DomainError("Expected a search request")
                request_id = payload.get("request_id")
                kind = payload.pop("type", "")
                if kind not in ("text_query", "temporal_query"):
                    raise DomainError("Unsupported query type")
                payload["mode"] = "temporal" if kind == "temporal_query" else "text"
                payload["First_query"] = payload.pop("firstQuery", None)
                payload["Next_query"] = payload.pop("secondQuery", "")
                body = TextQuery.model_validate(payload)
                await ws.send_json(await run_in_threadpool(search, body, ws))
            except (ValueError, DomainError, ServiceUnavailableError) as exc:
                await ws.send_json({"error": {"code": "search_error", "message": str(exc)},
                                    "status": 503 if isinstance(exc, ServiceUnavailableError) else 422,
                                    "request_id": request_id})
    except WebSocketDisconnect:
        return
