import type { TrafficLensService } from "./contracts";
import type { AppState, DomainCommand } from "../types";
import { createSeed } from "../data/seed";
import { request } from "./http";
import { imageQueryBase64 } from "./imageQuery";
/** Integration contract, not a bundled backend. Implement the documented endpoints in FastAPI. */
export class FastApiTrafficLensService implements TrafficLensService {
  private state: AppState = createSeed();
  private listeners = new Set<() => void>();
  private timer?: ReturnType<typeof setInterval>;
  private searchCommands: Promise<void> = Promise.resolve();
  private refreshId = 0;
  private appliedRefreshId = 0;
  constructor(private base: string) {}
  getSnapshot = () => this.state;
  subscribe = (fn: () => void) => {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  };
  private refresh = async () => {
    const id = ++this.refreshId;
    const state = await request<AppState>(this.base, "/state");
    // A poll started before an update can finish after the update's own refresh.
    if (id < this.appliedRefreshId) return;
    this.appliedRefreshId = id;
    this.state = state;
    this.listeners.forEach((fn) => fn());
  };
  command = (command: DomainCommand): Promise<void> => {
    if (!command.type.startsWith("search.")) return this.sendCommand(command);
    // Search execution reads server state: finish pending selection/filter updates first.
    const pending = this.searchCommands.then(() => this.sendCommand(command));
    this.searchCommands = pending.catch(() => undefined);
    return pending;
  };
  private sendCommand = async (command: DomainCommand) => {
    if (command.type === "video.reselect")
      throw new Error(
        "FastAPI dùng URL video từ server; không cần chọn lại file.",
      );
    const search = this.state.search;
    const payload =
      command.type === "search.execute" &&
      search.mode === "image" &&
      !search.referenceId
        ? { ...command, imageB64: await imageQueryBase64(search.imageName) }
        : command;
    await request(this.base, "/commands", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    await this.refresh();
  };
  upload = async (files: File[]) => {
    const body = new FormData();
    files.forEach((file) => body.append("files", file));
    await request(this.base, "/videos", { method: "POST", body });
    await this.refresh();
  };
  start = () => {
    const poll = () => {
      void this.refresh().catch((error) =>
        window.dispatchEvent(
          new CustomEvent("trafficlens:service-error", {
            detail: (error as Error).message,
          }),
        ),
      );
    };
    poll();
    this.timer = setInterval(poll, 1000);
    return () => {
      clearInterval(this.timer);
      this.timer = undefined;
    };
  };
}
