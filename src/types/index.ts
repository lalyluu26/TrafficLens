export type CameraStatus =
  "ready" | "playing" | "pausing" | "paused" | "finished";
export type RunStatus =
  "waiting" | "playing" | "pausing" | "paused" | "processing" | "played";
export type ProcessingMode = "offline" | "streaming";
export interface SourceVideo {
  id: string;
  name: string;
  duration: number;
  size: number;
  scene: number;
  tags: string[];
  createdAt: string;
  local: boolean;
  available: boolean;
  objectUrl?: string;
  /** Backend only: original recording time declared in the dataset manifest. */
  recordedAt?: string;
}
export interface PlaybackRun {
  id: string;
  sourceId: string;
  mode: ProcessingMode;
  execution?: "direct" | "spark";
  status: RunStatus;
  elapsed: number;
  indexed: number;
  startAt: string | null;
  completedAt?: string;
  kafka?: number;
  spark?: number;
  ai?: number;
  progress?: Partial<
    Record<
      "camera" | "kafka" | "spark" | "ai" | "indexed" | "committed",
      {
        frames?: number;
        value?: number;
        finished?: boolean;
        error?: string | null;
      }
    >
  >;
  frameStatistics?: {
    generated: number;
    acknowledged: number;
    sendAttempts: number;
    sent: number;
    unique: number;
    duplicates: number;
    replayed: number;
    unconfirmed: number;
    spark: { received: number; unique: number; duplicates: number };
  };
  database?: {
    saved: number;
    aggregating: number;
    pending: number;
    failed: number;
    error?: string | null;
  };
}
export interface Camera {
  id: string;
  name: string;
  location: string;
  fps: number;
  state: CameraStatus;
  playlist: PlaybackRun[];
}
export interface SearchResult {
  direction?: string;
  riderStatus?: "known" | "unknown" | "not_applicable";
  riderCount?: number;
  riderCountConf?: number;
  riderEvidence?: {
    frames?: number;
    countReason?: string;
    countEvidence?: {
      totalFrames: number;
      usableFrames: number;
      frameStates: Record<string, number>;
      coverage: number;
      agreeingFrames?: number;
      supportFraction?: number;
    };
  };
  attributeVersion?: string;
  riders?: {
    riderIndex?: number;
    role: string;
    roleConf?: number;
    observations: number;
    associationConf?: number;
    shirtColor?: string;
    shirtColorConf?: number;
    helmetStatus: string;
    helmetStatusConf?: number;
    helmetColor?: string;
    helmetColorConf?: number;
  }[];
  id: string;
  playlistId: string;
  sourceId: string;
  cameraId: string;
  title: string;
  offset: number;
  availableUntil: number;
  indexedUntil: number;
  time: string;
  scene: number;
  score: number;
  match?: number;
  /** Backend only (real AI metadata). Absent in the mock, which keeps its illustrative scenes. */
  thumbnailUrl?: string;
  boxesUrl?: string;
  vehicleType?: string;
  color?: string;
  plate?: string;
  trackId?: string;
  globalId?: string;
  confidence?: number;
  colorConfidence?: number;
  colorEvidence?: {
    method?: string;
    reason?: string | null;
    region?: string;
    samples?: number;
    acceptedSamples?: number;
    topColors?: { color: string; score: number }[];
  };
  firstOffset?: number;
  lastOffset?: number;
  /** Backend only: motion state of the track (moving / stopped / stop_go) and derived activity. */
  motion?: string;
  activity?: string;
  stopSeconds?: number;
}
export interface SavedResult {
  id: string;
  collectionIds: string[];
  note: string;
  savedAt: string;
}
export interface Collection {
  id: string;
  name: string;
  description: string;
}
export interface SearchFilters {
  imageTarget?: "car" | "motorcycle" | "bicycle" | "truck" | "bus" | "person" | null;
  mode: "text" | "image";
  query: string;
  camera: string;
  date: string;
  start: string;
  end: string;
  sort: "relevance" | "newest" | "oldest";
  group: boolean;
  imageName: string;
  referenceId: string | null;
}
export interface ParsedQuery {
  intent: "search" | "count" | "trace";
  filters: {
    riderCount?: number | "unknown";
    riders?: {
      role?: string;
      riderIndex?: number;
      shirtColor: string[];
      helmetStatus?: string;
      helmetColor: string[];
    }[];
    vehicleType: string[];
    color: string[];
    plate?: string;
    cameras: string[];
    timeRange?: [string, string];
    direction?: string;
    motion?: "moving" | "stopped";
    activity?: string;
  };
  semanticText: string | null;
  limit: number;
  parser: "rules" | "llm";
  notes: string[];
}
export interface SearchStats {
  total: number;
  byCamera: Record<string, number>;
  byVehicleType: Record<string, number>;
  byColor: Record<string, number>;
}
export interface SearchState extends SearchFilters {
  executed: boolean;
  snapshotIds: string[];
  page: number;
  lastSearched?: string;
  /** Backend only: how the natural-language question was understood. */
  parsed?: ParsedQuery;
  stats?: SearchStats;
  hasNewResults?: boolean;
  latencyMs?: number;
}
export interface SearchHistory {
  imageTarget?: SearchFilters["imageTarget"];
  id: string;
  mode: "text" | "image";
  query: string;
  camera: string;
  date: string;
  start: string;
  end: string;
  time: string;
  imageName?: string;
  referenceId?: string | null;
}
export interface TraceStep {
  resultId: string;
  cameraId: string;
  cameraName: string;
  time: string;
  offset: number;
  score: number;
  method: "seed" | "global_id" | "plate" | "reid";
  thumbnailUrl?: string;
}
export interface TraceState {
  seedId: string;
  status: "done" | "empty";
  method: "global_id" | "expansion" | "none";
  steps: TraceStep[];
  createdAt: string;
  note: string;
  query?: string;
}
export interface MonitorState {
  kafkaLag?: {
    partition: number;
    processedOffset: number;
    endOffset: number;
    lag: number;
    dataLoss: boolean;
  }[];
  workers?: {
    url: string;
    healthy: boolean;
    worker_id?: string;
    active_run?: string | null;
    last_error?: string | null;
  }[];
  nodes: {
    name: string;
    description: string;
    status: "ok" | "idle" | "down";
    detail: string;
  }[];
  logs: {
    time: string;
    component: string;
    level: "info" | "error";
    message: string;
  }[];
  rateLabels: string[];
  ingestRate: number[];
  processRate: number[];
  batchFrameAckLatencySeconds?: number | null;
  batchFrameAckLatencySamples?: number;
  searchLatencyMs: number | null;
  tracksIndexed: number;
}
export interface AppState {
  version: 3;
  streamingEnabled?: boolean;
  sources: SourceVideo[];
  cameras: Camera[];
  search: SearchState;
  history: SearchHistory[];
  saved: SavedResult[];
  collections: Collection[];
  ui: {
    manageTab: string;
    sourceFilter: string;
    cameraFilter: string;
    playlistTab: string;
    collection: string;
    savedFilter: string;
    guideSection: string;
  };
  updatedAt: string;
  /** Backend only: results referenced by the snapshot, saved items and trace. */
  results?: SearchResult[];
  trace?: TraceState;
  monitor?: MonitorState;
}
export interface CameraInput {
  name: string;
  location: string;
}
export type DomainCommand =
  | { type: "ui.update"; patch: Partial<AppState["ui"]> }
  | { type: "camera.create"; input: CameraInput }
  | { type: "camera.update"; id: string; input: CameraInput }
  | { type: "camera.delete"; id: string }
  | { type: "camera.control"; id: string }
  | { type: "video.delete"; id: string }
  | { type: "video.reselect"; id: string; file: File }
  | { type: "queue.add"; cameraId: string; sourceIds: string[] }
  | {
      type: "queue.reorder";
      cameraId: string;
      runId: string;
      direction: -1 | 1;
    }
  | { type: "queue.remove"; cameraId: string; runId: string }
  | { type: "offline.process"; cameraId: string; sourceId: string }
  | { type: "offline.reprocess"; cameraId: string; runId: string }
  | { type: "stream.reset"; cameraId: string; runId: string }
  | { type: "search.update"; patch: Partial<SearchState> }
  | { type: "search.execute"; history: boolean }
  | { type: "history.delete"; id?: string }
  | { type: "saved.add"; id: string }
  | { type: "saved.remove"; id: string }
  | { type: "saved.note"; id: string; note: string }
  | { type: "saved.collections"; id: string; collectionIds: string[] }
  | { type: "collection.save"; id?: string; name: string; description: string }
  | { type: "collection.delete"; id: string }
  | { type: "trace.start"; resultId: string }
  | { type: "trace.clear" };
