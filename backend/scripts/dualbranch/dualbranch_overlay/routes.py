"""Additional routes of the API, under /api/dual."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Request, Response
from pydantic import Field

from trafficlens.api.deps import container_of
from trafficlens.core.errors import DomainError
from trafficlens.repositories.catalog import CameraRepository
from trafficlens.repositories.library import DocumentRepository
from trafficlens.schemas.base import ApiModel
from trafficlens.schemas.state import SearchState

from .services import DOCUMENT, payload, scope_of

router = APIRouter(prefix="/dual", tags=["dual"])


class PairQuestion(ApiModel):
    query: str = Field(min_length=1, max_length=500)
    camera: str = "all"
    date: str = ""  # YYYY-MM-DD, as in the search form
    start: str = ""  # HH:MM
    end: str = ""
    limit: int = Field(default=60, ge=1, le=1000)


@router.post("/search")
def search(body: PairQuestion, request: Request) -> dict[str, Any]:
    """One question about two objects, without touching the state of the UI."""
    service = container_of(request).search
    q = SearchState(query=body.query, camera=body.camera, date=body.date, start=body.start, end=body.end)
    service._validate(q)
    with service.ctx.db.session() as session:
        names, runs = CameraRepository(session).names(), service._searchable_runs(session)
    parsed = service.understanding.parse(q.query, datetime.now(service.tz), names)
    if getattr(parsed, "_relation", None) is None:
        raise DomainError("Câu hỏi cần hai đối tượng và một quan hệ (cạnh, gần, trước, sau), ví dụ “xe máy đỏ cạnh ô tô xanh”.")
    answer = service.dual.run(parsed._relation, scope_of(service, q, parsed, runs))
    out = payload(service.dual, answer, body.limit)
    return {"query": q.query, "intent": parsed.intent, "cameras": parsed.filters.cameras, "timeRange": parsed.filters.time_range,
            **out, "notes": [*parsed.notes, *answer.notes]}


@router.get("/pairs")
def pairs(request: Request) -> dict[str, Any]:
    """The pairs behind the results that the UI is showing; ``results`` is empty after a question about one object."""
    with container_of(request).ctx.db.session() as session:
        docs = DocumentRepository(session)
        found = docs.get(DOCUMENT)
        shown = set((docs.get("search") or {}).get("snapshotIds", []))
    if not found:
        return {"relation": None, "noAnchor": False, "total": 0, "latencyMs": None, "notes": [], "results": []}
    return {**found, "results": [p for p in found["results"] if p["subject"]["trackId"] in shown]}  # a run may have been deleted


@router.get("/evidence/{subject_id}/{anchor_id}")
def evidence(subject_id: str, anchor_id: str, t: int, u: int, request: Request) -> Response:
    data = container_of(request).evidence.image(subject_id, anchor_id, t, u)
    return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})
