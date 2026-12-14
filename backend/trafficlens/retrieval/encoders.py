"""Each model owns one cosine collection. Never compare vectors across models."""
from __future__ import annotations

import threading

import httpx

from ..core.errors import ServiceUnavailableError
from ..services.context import AppContext

from .identity import CHECKPOINT, DIMENSION, EXPECTED_SHA256, MODEL, validate_vector
from uuid import uuid4


class OpenClipClient:
    """Wire protocol of retrievalBaseline/backend/encoder_service.py."""

    def __init__(self, url: str, timeout: float):
        self.http = httpx.Client(base_url=url.rstrip("/") + "/", timeout=timeout, trust_env=False)
        self.lock = threading.Lock()

    def _encode(self, path: str, body: dict) -> list[float]:
        request_id = str(uuid4())
        try:
            with self.lock:
                response = self.http.post(path, json={**body, "request_id": request_id})
                response.raise_for_status()
            data = response.json()
            if (data["model"], data["checkpoint"], data["dimension"]) != (MODEL, CHECKPOINT, DIMENSION):
                raise ValueError("Unexpected model")
            if data.get("checkpoint_sha256", EXPECTED_SHA256) != EXPECTED_SHA256:
                raise ValueError("Unexpected checkpoint")
            if data.get("request_id") != request_id or data["normalized"] is not True:
                raise ValueError("Missing normalization")
            return validate_vector(data["embedding"], DIMENSION)
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise ServiceUnavailableError("OpenCLIP DFN5B chưa sẵn sàng hoặc sai cấu hình.") from exc

    def embed_text(self, texts: list[str]) -> list[list[float]]:
        return [self._encode("encode/text", {"text": value}) for value in texts]

    def embed_image(self, image_b64: str) -> list[float]:
        return self._encode("encode/images", {"images": [image_b64]})


class FrameModel:
    def __init__(self, ctx: AppContext, name: str):
        self.ctx = ctx
        s = ctx.settings
        self.name = name
        if name != "dfn5b" or ctx.vectors.dim != DIMENSION:
            raise ServiceUnavailableError("Chỉ mục cần DFN5B 1024 chiều.")
        self.encoder = OpenClipClient(s.retrieval_encoder_url, s.ai_timeout_seconds)
        self.dim = DIMENSION
        self.model = MODEL
        self.suffix = ctx.vectors.collection
        self.index = ctx.vectors

    def image(self, value: str) -> list[float]:
        return validate_vector(self.encoder.embed_image(value), self.dim)

    def text(self, value: str) -> list[float]:
        return validate_vector(self.encoder.embed_text([value])[0], self.dim)
