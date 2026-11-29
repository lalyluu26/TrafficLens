export type CameraStatus = "ready" | "playing" | "paused" | "finished";
export type RunStatus =
  "waiting" | "playing" | "paused" | "processing" | "played";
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
}
export interface PlaybackRun {
  id: string;
  sourceId: string;
  mode: ProcessingMode;
  status: RunStatus;
  elapsed: number;
  indexed: number;
  startAt: string | null;
  completedAt?: string;
  kafka?: number;
  spark?: number;
  ai?: number;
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
export interface SearchState extends SearchFilters {
  executed: boolean;
  snapshotIds: string[];
  page: number;
  lastSearched?: string;
}
export interface SearchHistory {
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
export interface AppState {
  version: 3;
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
  | { type: "stream.reset"; cameraId: string; runId: string }
  | { type: "search.update"; patch: Partial<SearchState> }
  | { type: "search.execute"; history: boolean }
  | { type: "history.delete"; id?: string }
  | { type: "saved.add"; id: string }
  | { type: "saved.remove"; id: string }
  | { type: "saved.note"; id: string; note: string }
  | { type: "saved.collections"; id: string; collectionIds: string[] }
  | { type: "collection.save"; id?: string; name: string; description: string }
  | { type: "collection.delete"; id: string };
