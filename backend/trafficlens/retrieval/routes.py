"""Read-only sources from trusted server configuration, never client-provided URLs."""
from pathlib import Path
import json
import uuid

import httpx
from qdrant_client import models

from ..core.errors import ServiceUnavailableError
from ..infra.vectors import VectorIndex
from .identity import DIMENSION, MODEL, CHECKPOINT, EXPECTED_SHA256, validate_vector


class RemoteSource:
    def __init__(self, ctx, name, cfg, same_space=False):
        self.name = name
        self.cfg = cfg
        self.dim = cfg["dimension"]
        self.model = cfg["model"]
        self.suffix = cfg["collection"]
        proof = json.loads(Path(cfg["provenance_path"]).read_text(encoding="utf-8"))
        for key in ("model", "checkpoint", "dimension", "collection"):
            if not cfg.get(key) or proof.get(key) != cfg[key]:
                raise ValueError("Source proof mismatch")
        if (not proof.get("source_manifest_sha256") or proof.get("normalized") is not True
                or proof.get("metric") != "COSINE" or not isinstance(self.dim, int) or self.dim <= 0):
            raise ValueError("Missing normalized COSINE proof")
        if same_space and ((self.model, cfg["checkpoint"], self.dim) != (MODEL, CHECKPOINT, DIMENSION)
                           or proof.get("checkpoint_sha256") != EXPECTED_SHA256
                           or not proof.get("preprocess_sha256")):
            raise ValueError("Incompatible DFN5B route")
        if not same_space and (not cfg.get("encoder_url") or self.suffix == ctx.vectors.collection):
            raise ValueError("A secondary encoder needs an independent provenanced index")
        self.index = VectorIndex(ctx.vectors.client, self.suffix, self.dim)
        self.timeout = ctx.settings.ai_timeout_seconds

    def validate(self):
        try:
            params = self.index.client.get_collection(self.suffix).config.params.vectors
            if not isinstance(params, models.VectorParams) or params.size != self.dim or params.distance != models.Distance.COSINE:
                raise ValueError("Invalid schema")
        except Exception as exc:
            raise ServiceUnavailableError("Chỉ mục phụ chưa sẵn sàng.") from exc

    def text(self, value):
        self.validate()
        request_id = str(uuid.uuid4())
        try:
            response = httpx.post(self.cfg["encoder_url"].rstrip("/") + "/encode/text",
                                  json={"text": value, "request_id": request_id},
                                  timeout=self.timeout, follow_redirects=False, trust_env=False)
            data = response.raise_for_status().json()
            if (data["request_id"] != request_id or data["normalized"] is not True or
                    any(data[k] != self.cfg[k] for k in ("model", "checkpoint", "dimension"))):
                raise ValueError("Encoder identity mismatch")
            return validate_vector(data["embedding"], self.dim)
        except Exception as exc:
            raise ServiceUnavailableError("Không xác minh được encoder phụ.") from exc


def sources(ctx):
    path = ctx.settings.retrieval_sources
    result = {"models": {}, "collections": {}}
    if path:
        config = json.loads(path.read_text(encoding="utf-8"))
        used = {ctx.vectors.collection}
        for kind, limit in (("models", 3), ("collections", 7)):
            entries = config.get(kind, {})
            if len(entries) > limit or set(entries) & {"clip", "dfn5b", "baseline"}:
                raise ValueError("Invalid source names or count")
            for name, cfg in entries.items():
                if not cfg.get("enabled"):
                    continue
                remote = RemoteSource(ctx, name, cfg, same_space=kind == "collections")
                if remote.suffix in used:
                    raise ValueError("Do not alias an existing index")
                used.add(remote.suffix)
                result[kind][name] = remote
    return result
