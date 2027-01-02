"""Settings of the overlay: environment variables ``TL_NLSEARCH_*``. The ``TL_*`` settings are read as they are."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class NlsearchSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TL_NLSEARCH_", env_file=".env", extra="ignore")

    # YOLOv8n next to TL_DETECTOR_WEIGHTS, for the cars, trucks and buses that one misses (detector.py)
    second_detector: bool = True
    second_weights: str = "/models/yolov8n.pt"
    second_confidence: float = Field(default=0.25, ge=0.0, le=1.0)
    same_iou: float = Field(default=0.5, gt=0.0, le=1.0)  # above this, two boxes are the same vehicle
    clip_types: bool = True  # car / truck / bus of a track decided by CLIP (vehicle_type.py, sure_types.py)
    # CLIP collection for the free part of a question. Its size is fixed by CLIP ViT-B/32.
    text_index: bool = True
    text_collection: str = "tracks_text"
    text_dim: int = 512
    # "xe container", "xe bồn" … also rank by the word itself, not only by the class truck.
    truck_words: bool = True
    fast_reid: bool = True
    # Layers trained by ../training (trained.py). Each falls back to the untrained behaviour without its file.
    trained_types: bool = False  # finds more trucks but fewer buses: see training/README.md
    trained_text: bool = True

    # Only docker-compose.offline-types.yml (offline_ai.py, sure_types.py)
    ai_base: str = "dualbranch_overlay.ai"
    type_min_score: float = Field(default=0.6, ge=0.0, le=1.0)  # CLIP overrules YOLO from this mean score on
    same_box_iou: float = Field(default=0.85, gt=0.0, le=1.0)  # two four-wheeled boxes this alike are one vehicle; 1 = off
