from __future__ import annotations

from fastapi import APIRouter, Request

from ..deps import container_of

router = APIRouter(tags=["state"])


@router.get("/state")
def get_state(request: Request) -> dict:
    """Full ``AppState`` (camelCase JSON matching ``src/types/index.ts``)."""
    return container_of(request).state.build().to_json_dict()
