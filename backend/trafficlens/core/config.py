"""Runtime configuration shared by every TrafficLens process (API, simulator, Spark driver, AI service).

All values come from environment variables prefixed with ``TL_`` so the same image can be reused
by several docker-compose services.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TL_", env_file=".env", extra="ignore")

    # Optional host-persisted performance events. No business operation depends on this writer.
    perf_enabled: bool = False
    experiment_id: str = ""
    perf_dir: Path = Path("performance_logs")
    perf_service: str = "local"

    # --- API -------------------------------------------------------------------------------
    api_prefix: str = "/api"
    public_api_url: str = "http://localhost:8000/api"
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )
    timezone: str = "Asia/Ho_Chi_Minh"
    seed_cameras: bool = True
    max_upload_mb: int = 0  # 0 = unlimited (no per-file upload size limit)

    # --- Storage -----------------------------------------------------------------------------
    database_url: str = "postgresql+psycopg://trafficlens:trafficlens@localhost:5432/trafficlens"
    storage_backend: str = "s3"  # "s3" (MinIO) or "local"
    local_storage_dir: Path = Path("./data/objects")
    cache_dir: Path = Path("./data/cache")
    s3_endpoint: str = "http://localhost:9000"
    s3_access_key: str = "trafficlens"
    s3_secret_key: str = "trafficlens-secret"
    s3_bucket: str = "trafficlens"
    s3_region: str = "us-east-1"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "tracks"
    vector_dim: int = 512

    # --- Streaming -----------------------------------------------------------------------------
    streaming_enabled: bool = True
    offline_backend: Literal["direct", "spark"] = "direct"
    bus_backend: str = "kafka"  # "kafka" or "memory" (tests / single-process)
    kafka_bootstrap: str = "localhost:9092"
    consumer_group_prefix: str = "trafficlens"
    topic_control: str = "tl.control"
    topic_frames: str = "tl.frames"
    topic_progress: str = "tl.progress"
    topic_events: str = "tl.events"
    sample_fps: int = 2
    offline_speed: float = 8.0  # Offline decode speed vs real time (0 = unlimited)
    frame_max_width: int = 960
    frame_jpeg_quality: int = 80
    # Small micro-batches keep each AI call short on CPU (Offline produces ~16 frames/s per camera).
    spark_max_offsets_per_trigger: int = 32
    spark_trigger_seconds: float = 1.0
    spark_checkpoint_dir: str = "/tmp/trafficlens-checkpoints/frames"
    spark_run_partitions: int = Field(default=4, ge=1)

    # --- AI ----------------------------------------------------------------------------------
    ai_service_url: str = "http://localhost:8100"
    ai_worker_urls: list[str] = Field(default_factory=list)
    airflow_enabled: bool = False
    ai_timeout_seconds: float = 180.0
    ai_batch_size: int = 16  # frames per AI request
    ai_retries: int = 3  # attempts per request before the chunk is reported as failed
    ai_retry_backoff_seconds: float = 2.0
    detector_weights: str = "yolov8n.pt"
    detector_confidence: float = 0.35
    image_embed_model: str = "clip-ViT-B-32"
    foreground_color: bool = True
    trained_colors: bool = True
    rider_attributes: bool = True
    color_min_conf: float = Field(default=0.4, ge=0.0, le=1.0)
    text_embed_model: str = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
    enable_ocr: bool = False
    device: str = "cpu"

    # --- Tracks, linking and trace -----------------------------------------------------------
    track_timeout_seconds: float = 3.0
    track_min_frames: int = 2
    # Motion state: below this speed (object sizes / second) the object stands still; standing still
    # this long counts as a stop (bus at the stop, person waiting, car at a red light).
    motion_still_speed: float = 0.25
    motion_min_stop_seconds: float = 3.0
    link_threshold: float = 0.72
    trace_threshold: float = 0.62
    plate_confidence: float = 0.8
    default_min_travel_seconds: float = 0.0
    default_max_travel_seconds: float = 600.0
    link_weight_appearance: float = 0.6
    link_weight_spatiotemporal: float = 0.2
    link_weight_plate: float = 0.2
    trace_max_steps: int = 12

    # --- Natural language queries ------------------------------------------------------------
    dataset_config: Path = Path("config/dataset.yaml")
    dataset_root: Path = Path("/dataset")
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_timeout_seconds: float = 20.0
    search_limit: int = 120
    image_candidate_limit: int = Field(default=100, ge=1, le=1000)
    image_detail_weight: float = Field(default=0.15, ge=0.0, le=1.0)
    image_color_weight: float = Field(default=0.03, ge=0.0, le=0.2)
    image_reid_weight: float = Field(default=0.7, ge=0.0, le=1.0)
    image_min_score: float | None = Field(default=None, ge=-1.0, le=1.0)
    semantic_min_score: float = 0.18

    @field_validator("image_min_score", mode="before")
    @classmethod
    def optional_image_threshold(cls, value):
        return None if value == "" else value


@lru_cache
def get_settings() -> Settings:
    return Settings()
