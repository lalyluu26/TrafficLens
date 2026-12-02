from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, Request, Response
from pydantic import ValidationError

from ...core.errors import DomainError
from ...schemas.commands import command_adapter
from ..deps import container_of

router = APIRouter(tags=["commands"])


@router.post("/commands", status_code=204)
def post_command(request: Request, payload: dict[str, Any] = Body(...)) -> Response:
    """Apply one ``DomainCommand`` (discriminated by ``type``)."""
    try:
        command = command_adapter.validate_python(payload)
    except ValidationError as exc:
        raise DomainError(f"Lệnh không hợp lệ: {exc.errors()[0].get('msg', 'sai định dạng')}") from exc
    container_of(request).commands.execute(command)
    return Response(status_code=204)
