import type { AppState, DomainCommand } from "../types";
/** A single replaceable boundary. FastAPI returns the same DTOs in server mode. */
export interface TrafficLensService {
  getSnapshot: () => AppState;
  subscribe: (listener: () => void) => () => void;
  command: (command: DomainCommand) => Promise<void>;
  upload: (files: File[]) => Promise<void>;
  start: () => () => void;
}
