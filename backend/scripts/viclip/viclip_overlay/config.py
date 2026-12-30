"""Settings of the ViCLIP-OT overlay: environment variables ``TL_VICLIP_*``.

The ``TL_*`` settings of trafficlens.core.config are read as they are (vector_dim, qdrant_collection,
semantic_min_score, link/trace thresholds...).
"""

from __future__ import annotations

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class ViclipSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TL_VICLIP_", env_file=".env", extra="ignore")

    model: str = "minhnguyent546/ViCLIP-OT"
    # Pinned Hub commit: the remote code (trust_remote_code) of this revision was read before use.
    revision: str = "5a4b59089007fc4943811c368dd44c12cf780988"
    mode: Literal["replace", "rerank"] = "replace"
    color: Literal["clip", "viclip"] = "clip"  # replace mode only: who classifies the colour
    batch_size: int = 16
    # rerank mode
    side_collection: str = "tracks_viclip_rr"
    rerank_top_n: int = 50
    rrf_k: int = 60
    timeout_seconds: float = 60.0
