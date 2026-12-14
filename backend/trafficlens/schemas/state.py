"""DTOs mirroring ``src/types/index.ts`` 1:1.

Fields marked *additive* are optional extensions (option B) that the frontend reads only when present;
the mock mode never produces them.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from .base import ApiModel, optional

CameraStatus = Literal["ready", "playing", "pausing", "paused", "finished"]
RunStatus = Literal["waiting", "playing", "pausing", "paused", "processing", "played"]
ProcessingMode = Literal["offline", "streaming"]
SearchMode = Literal["text", "image", "video"]
SortMode = Literal["relevance", "newest", "oldest"]
Intent = Literal["search", "count", "trace"]
MotionFilter = Literal["moving", "stopped"]


class SourceVideo(ApiModel):
    id: str
    name: str
    duration: int
    size: int
    scene: int
    tags: list[str] = Field(default_factory=list)
    created_at: str
    local: bool
    available: bool
    object_url: str | None = optional()
    # additive
    recorded_at: str | None = optional()


class PlaybackRun(ApiModel):
    id: str
    source_id: str
    mode: ProcessingMode
    status: RunStatus
    elapsed: int
    indexed: int
    start_at: str | None
    completed_at: str | None = optional()
    kafka: int | None = optional()
    spark: int | None = optional()
    ai: int | None = optional()
    progress: dict = Field(default_factory=dict)
    database: dict | None = optional()
    frame_statistics: dict | None = optional()


class Camera(ApiModel):
    id: str
    name: str
    location: str
    fps: float
    state: CameraStatus
    playlist: list[PlaybackRun] = Field(default_factory=list)


class SearchResult(ApiModel):
    id: str
    playlist_id: str
    source_id: str
    camera_id: str
    title: str
    offset: float
    next_offset: float | None = optional()
    video_score: float | None = optional()
    pixel_mse: float | None = optional()
    alignment_start: float | None = optional()
    alignment_error: float | None = optional()
    available_until: int
    indexed_until: int
    time: str
    scene: int
    score: float
    match: float | None = optional()
    # additive: real AI metadata
    thumbnail_url: str | None = optional()
    vehicle_type: str | None = optional()
    color: str | None = optional()
    plate: str | None = optional()
    track_id: str | None = optional()
    global_id: str | None = optional()
    confidence: float | None = optional()
    first_offset: int | None = optional()
    last_offset: int | None = optional()
    motion: str | None = optional()  # moving / stopped / stop_go
    activity: str | None = optional()  # bus_stop / walking / standing / waiting_bus
    stop_seconds: float | None = optional()


class SavedResult(ApiModel):
    id: str
    collection_ids: list[str] = Field(default_factory=list)
    note: str = ""
    saved_at: str


class Collection(ApiModel):
    id: str
    name: str
    description: str = ""


class QueryFilters(ApiModel):
    vehicle_type: list[str] = Field(default_factory=list)
    color: list[str] = Field(default_factory=list)
    plate: str | None = optional()
    cameras: list[str] = Field(default_factory=list)
    time_range: list[str] | None = optional()
    direction: str | None = optional()
    # additive: "đang chuyển động" / "đang dừng", and activities that need context ("waiting_bus")
    motion: MotionFilter | None = optional()
    activity: str | None = optional()


class ParsedQuery(ApiModel):
    """Intermediate representation of a natural-language question (thesis section 2.5.3)."""

    intent: Intent = "search"
    filters: QueryFilters = Field(default_factory=QueryFilters)
    semantic_text: str | None = None
    limit: int = 60
    parser: Literal["rules", "llm", "dfn5b"] = "rules"
    notes: list[str] = Field(default_factory=list)


class SearchStats(ApiModel):
    total: int
    by_camera: dict[str, int] = Field(default_factory=dict)
    by_vehicle_type: dict[str, int] = Field(default_factory=dict)
    by_color: dict[str, int] = Field(default_factory=dict)


class RetrievalOptions(ApiModel):
    next_query: str = Field(default="", max_length=4096)
    min_gap: float = Field(default=0.001, ge=0, le=3600)
    max_gap: float = Field(default=60, ge=0, le=3600)
    radius: float = Field(default=2, ge=0)
    weight: float = Field(default=0, ge=0, le=1)
    top_k: int = Field(default=50, ge=1, le=100)
    ocr: str = Field(default="", max_length=1000)
    asr: str = Field(default="", max_length=1000)
    objects: dict[str, int] = Field(default_factory=dict)
    expand: bool = False
    translate_vi: bool = False
    pixel: bool = False
    verify: bool = False
    video_id: str = ""
    models: list[str] | None = None
    weights: dict[str, float] | None = None
    collections: list[str] | None = None


class SearchState(ApiModel):
    options: RetrievalOptions = Field(default_factory=RetrievalOptions)
    mode: SearchMode = "text"
    query: str = ""
    camera: str = "all"
    date: str = ""
    start: str = ""
    end: str = ""
    sort: SortMode = "relevance"
    group: bool = False
    image_name: str = ""
    reference_id: str | None = None
    executed: bool = False
    snapshot_ids: list[str] = Field(default_factory=list)
    page: int = 1
    last_searched: str | None = optional()
    # additive
    parsed: ParsedQuery | None = optional()
    stats: SearchStats | None = optional()
    has_new_results: bool | None = optional()
    latency_ms: int | None = optional()


class SearchHistory(ApiModel):
    options: RetrievalOptions = Field(default_factory=RetrievalOptions)
    id: str
    mode: SearchMode
    query: str
    camera: str
    date: str
    start: str
    end: str
    time: str
    image_name: str | None = optional()
    reference_id: str | None = optional()


class UiState(ApiModel):
    manage_tab: str = "videos"
    source_filter: str = ""
    camera_filter: str = ""
    playlist_tab: str = "all"
    collection: str = "all"
    saved_filter: str = ""
    guide_section: str = "overview"


class TraceStep(ApiModel):
    result_id: str
    camera_id: str
    camera_name: str
    time: str
    offset: int
    score: float
    method: Literal["seed", "global_id", "plate", "reid"]
    thumbnail_url: str | None = optional()


class TraceState(ApiModel):
    seed_id: str
    status: Literal["done", "empty"]
    method: Literal["global_id", "expansion", "none"]
    steps: list[TraceStep] = Field(default_factory=list)
    created_at: str
    note: str = ""
    query: str | None = optional()


class MonitorNode(ApiModel):
    name: str
    description: str
    status: Literal["ok", "idle", "down"]
    detail: str = ""


class MonitorLog(ApiModel):
    time: str
    component: str
    level: Literal["info", "error"]
    message: str


class MonitorState(ApiModel):
    kafka_lag: list[dict] = Field(default_factory=list)
    workers: list[dict] = Field(default_factory=list)
    nodes: list[MonitorNode] = Field(default_factory=list)
    logs: list[MonitorLog] = Field(default_factory=list)
    rate_labels: list[str] = Field(default_factory=list)
    ingest_rate: list[float] = Field(default_factory=list)
    process_rate: list[float] = Field(default_factory=list)
    batch_frame_ack_latency_seconds: float | None = None
    batch_frame_ack_latency_samples: int = 0
    search_latency_ms: int | None = None
    tracks_indexed: int = 0


class AppState(ApiModel):
    version: Literal[3] = 3
    sources: list[SourceVideo]
    cameras: list[Camera]
    search: SearchState
    history: list[SearchHistory]
    saved: list[SavedResult]
    collections: list[Collection]
    ui: UiState
    updated_at: str
    # additive
    results: list[SearchResult] | None = optional()
    trace: TraceState | None = optional()
    monitor: MonitorState | None = optional()
