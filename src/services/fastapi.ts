import type { TrafficLensService } from "./contracts";
import type { AppState, DomainCommand } from "../types";
import { createSeed } from "../data/seed";
import { request } from "./http";
import { getImageQuery, imageQueryBase64 } from "./imageQuery";
/** Integration contract, not a bundled backend. Implement the documented endpoints in FastAPI. */
export class FastApiTrafficLensService implements TrafficLensService {
  private state: AppState = createSeed();
  private listeners = new Set<() => void>();
  private timer?: ReturnType<typeof setInterval>;
  constructor(private base: string) {}
  getSnapshot = () => this.state;
  subscribe = (fn: () => void) => {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  };
  private refresh = async () => {
    this.state = await request<AppState>(this.base, "/state");
    this.listeners.forEach((fn) => fn());
  };
  command = async (command: DomainCommand) => {
    if (command.type === "video.reselect")
      throw new Error(
        "FastAPI dùng URL video từ server; không cần chọn lại file.",
      );
    const search = this.state.search;
    if (command.type === "search.execute" && search.mode === "video") {
      const clip = getImageQuery();
      if (
        !clip ||
        clip.name !== search.imageName ||
        !clip.file.type.startsWith("video/")
      )
        throw new Error("Chọn lại clip từ máy để tìm kiếm.");
      if (clip.file.size > 50 * 1024 * 1024)
        throw new Error("Clip tối đa 50 MB.");
      await request(
        this.base,
        "/commands/media?history=" + (command.history ?? true),
        {
          method: "POST",
          body: clip.file,
          headers: { "Content-Type": clip.file.type },
        },
      );
      await this.refresh();
      return;
    }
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
