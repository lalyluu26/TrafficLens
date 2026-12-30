"""Settings of the two-branch overlay: environment variables ``TL_DUAL_*``."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from .branches import CAR, MOTO, RIDER_ENLARGE, RIDER_IOU, RIDER_SCORE
from .pairing import BEHIND, BESIDE, FRONT, NEAR, SpatialRule, Weights


class DualSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TL_DUAL_", env_file=".env", extra="ignore")

    ai_base: str = "aifix_overlay.ai"
    api_base: str = "aifix_overlay.app"

    # --- encoders: car_encoder.pt and moto_encoder.pt (../training). A missing file is not an error: CLIP is used.
    encoder_dir: Path = Path("/encoders")
    encoder_dim: int = 512  # of the vectors "joint" and "reid"; the training scripts use the same default
    car_collection: str = "car_vecs"
    moto_collection: str = "moto_vecs"

    # --- ingestion
    rider_score: float = RIDER_SCORE
    rider_iou: float = RIDER_IOU
    rider_enlarge: float = RIDER_ENLARGE
    rear_plate_only: bool = True  # a motorbike that drives towards the camera shows no plate: drop what OCR read
    turn_angle: float = 25.0  # smaller angles are "straight" (motion.ROAD_STRAIGHT_RANGE)

    # --- Re-ID voting between cameras (KSE 2025, Algorithm 1); only runs on vectors of a trained encoder
    vote: bool = True
    vote_window: int = 6  # W, not given in the paper
    vote_count: int = 4  # P: "same ID in 4 consecutive frames"
    vote_tau: float | None = None  # τ, not given in the paper; None = the value measured by the training script

    # --- pair search
    max_dt_ms: int = 1500  # Δt
    beside_gap: float = 0.8  # largest gap between two objects "cạnh nhau", in object sizes
    near_gap: float = 2.5
    lane_gap: float = 2.5  # "trước" / "sau"
    weight_subject: float = 0.3  # w1 … w4 of S(m, c)
    weight_anchor: float = 0.2
    weight_attributes: float = 0.2
    weight_spatial: float = 0.3
    mcs_penalty: float = 0.0  # th of MVR's Match Control; 0 = off (several motorbikes may stand next to one car)
    candidates: int = 5000  # rows read from PostgreSQL per role
    top_subjects: int = 200  # K1
    top_anchors: int = 1000  # K2
    clip_low: float = 0.18  # CLIP text–image cosine that counts as 0 …
    clip_high: float = 0.32  # … and as 1

    @property
    def collections(self) -> dict[str, str]:
        return {CAR: self.car_collection, MOTO: self.moto_collection}

    @property
    def rule(self) -> SpatialRule:
        return SpatialRule(self.max_dt_ms, {BESIDE: self.beside_gap, NEAR: self.near_gap, FRONT: self.lane_gap, BEHIND: self.lane_gap})

    @property
    def weights(self) -> Weights:
        return Weights(self.weight_subject, self.weight_anchor, self.weight_attributes, self.weight_spatial)
