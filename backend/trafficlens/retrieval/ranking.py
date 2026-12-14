"""Ranking from retrievalBaseline/search_modules and vr_dres_bridge/visual_search."""
from __future__ import annotations

from .source_search import normalized_fusion, temporal_join as join, RetrievalError
from .source_visual import fuse_clip_hits as clip_rank

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..core.errors import DomainError, ServiceUnavailableError


class TemporalWindow(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    min_gap_seconds: float = Field(default=0.001, ge=0)
    max_gap_seconds: float = Field(default=60, le=3600)
    neighborhood_seconds: float = Field(default=2, ge=0)
    neighborhood_weight: float = Field(default=0, ge=0, le=1)

    @model_validator(mode="after")
    def order(self):
        if self.min_gap_seconds > self.max_gap_seconds:
            raise ValueError("Invalid temporal window")
        return self


def fuse(sources: dict[str, list], weights: dict[str, float], limit: int) -> list:
    try:
        result = normalized_fusion(sources, weights, limit)
    except RetrievalError as exc:
        raise DomainError(str(exc)) from exc
    if len(sources) == 1:
        return next(iter(sources.values()))[:limit]
    return [{**hit, "normalized_score": hit["score"], "score": 2*hit["score"]-1,
             "distance": 2*hit["score"]-1} for hit in result]


def temporal_join(first, second, window, limit):
    # Source assignment is unique in TrafficLens. Also fence reset/replay runs.
    runs = {h["entity"]["video_id"]: h["entity"]["run_id"] for h in first if "run_id" in h["entity"]}
    second = [h for h in second if h["entity"].get("run_id") == runs.get(h["entity"]["video_id"])]
    try:
        hits, _ = join(first, second, window.model_dump(), limit)
    except RetrievalError as exc:
        raise ServiceUnavailableError(str(exc)) from exc
    return [{**h, "distance": h["score"]} for h in hits]


def fuse_clip_hits(results: list[list], limit: int) -> list:
    return clip_rank([[{**h, "distance": h["score"]} for h in hits] for hits in results], limit)
