"""HTTP client for the AI inference service (``trafficlens.ai.main``)."""

from __future__ import annotations

import logging
from typing import Any, Protocol

import httpx

from ..core.errors import DomainError, ServiceUnavailableError
from ..core.performance import current_context, enabled

logger = logging.getLogger(__name__)


class AiBackend(Protocol):
    def process_pipeline(self, frames: list[dict[str, Any]]) -> dict[str, Any]: ...
    def detect(self, frames: list[dict[str, Any]]) -> list[dict[str, Any]]: ...
    def embed_text(self, texts: list[str]) -> list[list[float]]: ...
    def embed_image(self, image_b64: str) -> list[float]: ...
    def describe_image(self, image_b64: str, target: str | None = None) -> dict[str, Any]: ...
    def release_run(self, run_id: str) -> None: ...
    def health(self) -> bool: ...


class HttpAiClient:
    def __init__(self, base_url: str, timeout: float) -> None:
        self._client = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout)

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        try:
            request_id = current_context().get("request_id") if enabled() else None
            if isinstance(request_id, str) and request_id:
                response = self._client.post(path, json=body, headers={"X-TL-Performance-Request": request_id[:128]})
            else:
                response = self._client.post(path, json=body)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as exc:
            raise ServiceUnavailableError(f"AI service không phản hồi ({path}): {exc}") from exc

    def detect(self, frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Frames of ONE run in offset order → per-frame detections with tracker ids."""
        return self._post("/v1/detect", {"frames": frames})["frames"]

    def process_pipeline(self, frames: list[dict[str, Any]]) -> dict[str, Any]:
        """Direct Offline batches use the same durable actor and output stores as Streaming."""
        return self._post("/v1/pipeline", {"frames": frames})

    def embed_text(self, texts: list[str]) -> list[list[float]]:
        return self._post("/v1/embed/text", {"texts": texts})["vectors"]

    def embed_image(self, image_b64: str) -> list[float]:
        try:
            return self._post("/v1/embed/image", {"imageB64": image_b64})["vector"]
        except ServiceUnavailableError as exc:
            if isinstance(exc.__cause__, httpx.HTTPStatusError) and exc.__cause__.response.status_code == 400:
                raise DomainError("Ảnh tải lên không hợp lệ hoặc không đọc được.") from exc
            raise

    def describe_image(self, image_b64: str, target: str | None = None) -> dict[str, Any]:
        try:
            payload = {"imageB64": image_b64}
            if target:
                payload["imageTarget"] = target
            return self._post("/v1/search/image", payload)
        except ServiceUnavailableError as exc:
            if isinstance(exc.__cause__, httpx.HTTPStatusError) and exc.__cause__.response.status_code == 400:
                detail = exc.__cause__.response.json().get("detail")
                raise DomainError(detail if isinstance(detail, str) else "Không nhận diện được ảnh mẫu.") from exc
            raise

    def release_run(self, run_id: str) -> None:
        self._post("/v1/runs/release", {"runId": run_id})

    def health(self) -> bool:
        try:
            return self._client.get("/health", timeout=3).status_code == 200
        except httpx.HTTPError:
            return False
