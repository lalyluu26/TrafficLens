import type {
  AppState,
  DomainCommand,
  PlaybackRun,
  SourceVideo,
} from "../../types";
import type { TrafficLensService } from "../contracts";
import { createSeed } from "../../data/seed";
import { candidates, reprocessReason, resetReason } from "../selectors";
import { norm, uid } from "../../utils/format";
import { activeRun, queue } from "../selectors";
import { advancePipeline, begin } from "./pipeline";
const KEY = "trafficlens_ui_v3";
export class MockTrafficLensService implements TrafficLensService {
  private state: AppState;
  private listeners = new Set<() => void>();
  private timer?: ReturnType<typeof setInterval>;
  constructor(initial?: AppState) {
    let saved: AppState | undefined;
    try {
      const raw = localStorage.getItem(KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as AppState;
        if (parsed.version === 3 && Array.isArray(parsed.cameras))
          saved = parsed;
      }
    } catch {
      /* New local demo */
    }
    this.state = initial ? structuredClone(initial) : saved || createSeed();
    this.state.sources.forEach((v) => {
      if (v.local) {
        v.available = false;
        delete v.objectUrl;
      }
    });
    this.state.cameras.forEach((c) => {
      if (c.state === "playing") c.state = "paused";
      c.playlist.forEach((p) => {
        p.mode ||= "streaming";
        if (p.status === "playing") p.status = "paused";
      });
    });
  }
  getSnapshot = () => this.state;
  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };
  private commit(s: AppState) {
    s.updatedAt = new Date().toISOString();
    this.state = s;
    try {
      const copy = structuredClone(s);
      copy.sources.forEach((v) => delete v.objectUrl);
      localStorage.setItem(KEY, JSON.stringify(copy));
    } catch {
      /* Remain usable when storage is unavailable. */
    }
    this.listeners.forEach((l) => l());
  }
  start = () => {
    this.timer ??= setInterval(() => {
      const s = structuredClone(this.state);
      if (advancePipeline(s)) this.commit(s);
    }, 1000);
    return () => {
      clearInterval(this.timer);
      this.timer = undefined;
    };
  };
  command = async (cmd: DomainCommand) => {
    const s = structuredClone(this.state),
      cam =
        "cameraId" in cmd
          ? s.cameras.find((c) => c.id === cmd.cameraId)
          : undefined;
    const run =
      cam && "runId" in cmd
        ? cam.playlist.find((p) => p.id === cmd.runId)
        : undefined;
    const add = (sourceId: string): PlaybackRun => ({
      id: uid("play"),
      sourceId,
      mode: "streaming",
      status: "waiting",
      elapsed: 0,
      indexed: 0,
      startAt: null,
    });
    switch (cmd.type) {
      case "ui.update":
        Object.assign(s.ui, cmd.patch);
        break;
      case "camera.create": {
        if (!cmd.input.name.trim()) throw new Error("Nhập tên camera.");
        const n =
          Math.max(
            0,
            ...s.cameras.map((c) => Number(c.id.match(/\d+$/)?.[0] || 0)),
          ) + 1;
        s.cameras.push({
          id: `CAM-${String(n).padStart(2, "0")}`,
          name: cmd.input.name.trim(),
          location: cmd.input.location.trim(),
          fps: 1,
          state: "ready",
          playlist: [],
        });
        break;
      }
      case "camera.update": {
        const c = s.cameras.find((c) => c.id === cmd.id);
        if (!c || !cmd.input.name.trim())
          throw new Error("Tên camera không hợp lệ.");
        Object.assign(c, {
          name: cmd.input.name.trim(),
          location: cmd.input.location.trim(),
        });
        break;
      }
      case "camera.delete": {
        const c = s.cameras.find((c) => c.id === cmd.id);
        if (!c || c.playlist.length) throw new Error("Chỉ xóa camera trống.");
        s.cameras = s.cameras.filter((c) => c.id !== cmd.id);
        break;
      }
      case "camera.control": {
        const c = s.cameras.find((c) => c.id === cmd.id);
        if (!c) throw new Error("Không tìm thấy camera.");
        let p = activeRun(c);
        if (c.state === "playing") {
          c.state = "paused";
          if (p) p.status = "paused";
        } else {
          p ||= queue(c)[0];
          if (!p) throw new Error("Thêm video vào hàng chờ trước.");
          begin(s, c, p);
        }
        break;
      }
      case "queue.add": {
        if (!cam) throw new Error("Camera không tồn tại.");
        for (const id of new Set(cmd.sourceIds)) {
          if (!s.sources.find((v) => v.id === id)?.available)
            throw new Error("Nguồn video chưa sẵn sàng.");
          if (
            s.cameras.some((c) => c.playlist.some((p) => p.sourceId === id))
          )
            throw new Error(
              "Video đã được gán cho camera và chế độ. Gỡ video trước khi dùng lại.",
            );
          cam.playlist.push(add(id));
        }
        if (cam.state === "finished") cam.state = "ready";
        break;
      }
      case "queue.reorder": {
        if (!cam || run?.status !== "waiting")
          throw new Error("Chỉ sắp xếp video chờ phát.");
        const list = queue(cam),
          i = list.indexOf(run),
          next = list[i + cmd.direction];
        if (next) {
          const a = cam.playlist.indexOf(run),
            b = cam.playlist.indexOf(next);
          [cam.playlist[a], cam.playlist[b]] = [
            cam.playlist[b],
            cam.playlist[a],
          ];
        }
        break;
      }
      case "queue.remove": {
        if (!cam || !run)
          throw new Error("Chỉ bỏ video chờ phát.");
        const prefix = `r_${run.id}_`;
        s.saved = s.saved.filter((r) => !r.id.startsWith(prefix));
        s.search.snapshotIds = s.search.snapshotIds.filter((id) => !id.startsWith(prefix));
        if (s.search.referenceId?.startsWith(prefix)) s.search.referenceId = null;
        cam.playlist = cam.playlist.filter((p) => p.id !== run.id);
        if (["playing", "paused"].includes(run.status)) cam.state = "ready";
        break;
      }
      case "offline.process": {
        if (!cam || !s.sources.find((v) => v.id === cmd.sourceId)?.available)
          throw new Error("Nguồn video hoặc camera không hợp lệ.");
        if (
          s.cameras.some((c) => c.playlist.some((p) => p.sourceId === cmd.sourceId))
        )
          throw new Error(
            "Video đã có dữ liệu Offline. Muốn AI chạy lại, dùng Xử lý lại trong Dữ liệu lịch sử của camera.",
          );
        cam.playlist.push({
          ...add(cmd.sourceId),
          id: uid("offline"),
          mode: "offline",
          status: s.cameras.some((c) => !!activeRun(c)) ? "waiting" : "processing",
          startAt: new Date().toISOString(),
        });
        break;
      }
      case "offline.reprocess": {
        if (!cam || !run) throw new Error("Không tìm thấy lượt Offline.");
        const reason = reprocessReason(s, run);
        if (reason) throw new Error(reason);
        const prefix = `r_${run.id}_`;
        s.search.snapshotIds = s.search.snapshotIds.filter(
          (id) => !id.startsWith(prefix),
        );
        if (s.search.referenceId?.startsWith(prefix)) {
          s.search.referenceId = null;
          s.search.imageName = "";
          s.search.executed = false;
        }
        // New id (old results disappear), same place in the history, AI starts again from 0.
        cam.playlist[cam.playlist.indexOf(run)] = {
          ...add(run.sourceId),
          id: uid("offline"),
          mode: "offline",
          status: s.cameras.some((c) => !!activeRun(c)) ? "waiting" : "processing",
          startAt: new Date().toISOString(),
        };
        break;
      }
      case "stream.reset": {
        if (!cam || !run) throw new Error("Không tìm thấy lượt Streaming.");
        const reason = resetReason(s, run);
        if (reason) throw new Error(reason);
        const prefix = `r_${run.id}_`;
        s.search.snapshotIds = s.search.snapshotIds.filter(
          (id) => !id.startsWith(prefix),
        );
        if (s.search.referenceId?.startsWith(prefix)) {
          s.search.referenceId = null;
          s.search.imageName = "";
          s.search.executed = false;
        }
        cam.playlist = cam.playlist.filter((p) => p.id !== run.id);
        cam.playlist.push(add(run.sourceId));
        if (cam.state === "finished") cam.state = "ready";
        break;
      }
      case "video.delete": {
        if (
          s.cameras.some((c) => c.playlist.some((p) => p.sourceId === cmd.id))
        )
          throw new Error("Video còn được tham chiếu.");
        const v = s.sources.find((v) => v.id === cmd.id);
        if (v?.objectUrl) URL.revokeObjectURL(v.objectUrl);
        s.sources = s.sources.filter((v) => v.id !== cmd.id);
        break;
      }
      case "video.reselect": {
        const v = s.sources.find((v) => v.id === cmd.id);
        if (!v || v.name !== cmd.file.name || v.size !== cmd.file.size)
          throw new Error("Chọn đúng tên và dung lượng file gốc.");
        if (v.objectUrl) URL.revokeObjectURL(v.objectUrl);
        v.objectUrl = URL.createObjectURL(cmd.file);
        v.available = true;
        break;
      }
      case "search.update":
        Object.assign(s.search, cmd.patch);
        break;
      case "search.execute": {
        const q = s.search;
        if (q.mode === "text" && !q.query.trim())
          throw new Error("Nhập mô tả cần tìm.");
        if (q.mode === "image" && !q.imageName && !q.referenceId)
          throw new Error("Chọn ảnh tham chiếu.");
        if (q.start && q.end && q.start > q.end)
          throw new Error("Giờ bắt đầu phải trước hoặc bằng giờ kết thúc.");
        q.snapshotIds = candidates(s).map((r) => r.id);
        q.executed = true;
        q.page = 1;
        q.lastSearched = new Date().toISOString();
        if (cmd.history)
          s.history = [
            { ...q, id: uid("h"), time: q.lastSearched },
            ...s.history,
          ].slice(0, 30);
        break;
      }
      case "history.delete":
        s.history = cmd.id ? s.history.filter((h) => h.id !== cmd.id) : [];
        break;
      case "saved.add":
        if (!s.saved.some((m) => m.id === cmd.id))
          s.saved.unshift({
            id: cmd.id,
            collectionIds: [],
            note: "",
            savedAt: new Date().toISOString(),
          });
        break;
      case "saved.remove":
        s.saved = s.saved.filter((m) => m.id !== cmd.id);
        break;
      case "saved.note": {
        const m = s.saved.find((m) => m.id === cmd.id);
        if (m) m.note = cmd.note.trim();
        break;
      }
      case "saved.collections": {
        const m = s.saved.find((m) => m.id === cmd.id);
        if (m)
          m.collectionIds = cmd.collectionIds.filter((id) =>
            s.collections.some((c) => c.id === id),
          );
        break;
      }
      case "collection.save": {
        const name = cmd.name.trim();
        if (!name) throw new Error("Nhập tên bộ sưu tập.");
        if (
          s.collections.some(
            (c) => norm(c.name) === norm(name) && c.id !== cmd.id,
          )
        )
          throw new Error("Tên bộ sưu tập đã tồn tại.");
        const c = s.collections.find((c) => c.id === cmd.id);
        if (c) Object.assign(c, { name, description: cmd.description.trim() });
        else
          s.collections.push({
            id: uid("col"),
            name,
            description: cmd.description.trim(),
          });
        break;
      }
      case "collection.delete":
        s.collections = s.collections.filter((c) => c.id !== cmd.id);
        s.saved.forEach(
          (m) =>
            (m.collectionIds = m.collectionIds.filter((id) => id !== cmd.id)),
        );
        break;
    }
    this.commit(s);
  };
  upload = async (files: File[]) => {
    if (!files.length) throw new Error("Chọn ít nhất một video MP4.");
    const prepared: SourceVideo[] = [];
    try {
      for (const file of files) {
        if (!/\.mp4$/i.test(file.name))
          throw new Error("Bản mẫu hỗ trợ video MP4.");
        const url = URL.createObjectURL(file),
          video = document.createElement("video");
        video.preload = "metadata";
        try {
          const duration = await new Promise<number>((resolve, reject) => {
            const timer = setTimeout(
              () => reject(new Error(`Không đọc được ${file.name}`)),
              7000,
            );
            video.onloadedmetadata = () => {
              clearTimeout(timer);
              Number.isFinite(video.duration) && video.duration > 0
                ? resolve(video.duration)
                : reject(new Error("Thời lượng không hợp lệ."));
            };
            video.onerror = () => {
              clearTimeout(timer);
              reject(
                new Error(
                  "Trình duyệt không đọc được video. Hãy chọn MP4 H.264.",
                ),
              );
            };
            video.src = url;
          });
          prepared.push({
            id: uid("src"),
            name: file.name,
            duration: Math.max(1, Math.ceil(duration)),
            size: file.size,
            scene: prepared.length % 3,
            createdAt: new Date().toISOString(),
            local: true,
            available: true,
            objectUrl: url,
            tags: [],
          });
        } catch (e) {
          URL.revokeObjectURL(url);
          throw e;
        } finally {
          video.removeAttribute("src");
          video.load();
        }
      }
      this.commit({
        ...this.state,
        sources: [...this.state.sources, ...prepared],
      });
    } catch (e) {
      prepared.forEach((v) => v.objectUrl && URL.revokeObjectURL(v.objectUrl));
      throw e;
    }
  };
}
