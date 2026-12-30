import type {
  AppState,
  Camera,
  PlaybackRun,
  SearchFilters,
  SearchResult,
} from "../types";
import { norm } from "../utils/format";
export const activeRun = (c: Camera) =>
  c.playlist.find(
    (p) => p.mode !== "offline" && ["playing", "pausing", "paused"].includes(p.status),
  );
export const queue = (c: Camera) =>
  c.playlist.filter((p) => p.status === "waiting" && p.mode !== "offline");
export const isComplete = (s: AppState, p: PlaybackRun) =>
  p.status === "played" &&
  (!p.progress?.committed || p.progress.committed.finished === true) &&
  !Object.values(p.progress || {}).some((stage) => stage.error) &&
  !p.database?.failed && !p.database?.error && !p.database?.pending && !p.database?.aggregating &&
  p.indexed >=
    (s.sources.find((v) => v.id === p.sourceId)?.duration || Infinity);
export const historyRuns = (s: AppState, c: Camera) =>
  c.playlist.filter((p) => p.mode === "offline" || isComplete(s, p));
/** The Streaming run that finished last on this camera (shown when nothing is playing or waiting). */
export const lastStreamingRun = (c: Camera) =>
  [...c.playlist].reverse().find((p) => p.mode === "streaming" && p.status === "played");
/** Frames confirmed by the database: every camera, or only `cameraId`. */
export const databaseFrames = (s: AppState, cameraId?: string) =>
  s.cameras.filter((c) => !cameraId || c.id === cameraId).reduce(
    (n, c) =>
      n + c.playlist.reduce((m, p) => m + (stageFrames(p, "indexed", c.fps) ?? 0), 0),
    0,
  );
export function stageFrames(p: PlaybackRun | undefined, stage: "camera" | "kafka" | "spark" | "ai" | "indexed", fps: number): number | undefined {
  if (!p) return 0;
  const seconds = stage === "camera" ? p.elapsed : p[stage] ?? 0;
  if (p.progress) return p.progress[stage]?.frames ?? (seconds === 0 ? 0 : undefined);
  return Math.floor(seconds * fps); // Local simulation only.
}

export function pipelineStatus(p: PlaybackRun | undefined): string {
  if (p?.execution === "direct") {
    const error = Object.values(p.progress || {}).find(s => s.error)?.error || p.database?.error;
    if (error) return `Cần xử lý lỗi: ${error}`;
    if (p.status === "waiting") return "Đang chờ phân tích video";
    if (p.status === "played") return "Đã phân tích và lưu toàn bộ video";
    if (!p.progress?.camera?.finished) return "Đang đọc video và phân tích AI";
    if (!p.progress.ai?.finished) return "Đang phân tích những khung hình cuối";
    return "Đang lưu và kiểm tra kết quả";
  }
  if (!p || p.status === "waiting") return "Chưa bắt đầu phát";
  const error = Object.values(p.progress || {}).find(s => s.error)?.error || p.database?.error;
  if (error) return `Cần xử lý lỗi: ${error}`;
  if (p.status === "pausing") return "Đang tạm dừng — chờ Simulator xác nhận";
  if (p.status === "paused") return "Đã tạm dừng nguồn phát; pipeline vẫn xử lý dữ liệu tồn đọng";
  if (!p.progress?.committed) return p.status === "played" ? "Lượt cũ đã hoàn tất; chưa có thống kê checkpoint mới" : "Đang xử lý";
  if (!p.progress.camera?.finished) return p.mode === "offline" ? "Đang lấy frame video Offline" : "Đang phát video";
  if (!p.progress.kafka?.finished) return "Video đã hết; chờ Kafka xác nhận";
  if (!p.progress.spark?.finished) return "Video đã hết; chờ Spark tiếp nhận";
  if (!p.progress.ai?.finished) return "Video đã hết; AI đang xử lý dữ liệu tồn đọng";
  if (!p.progress.indexed?.finished || p.database?.pending || p.database?.failed || p.database?.aggregating)
    return "AI đã xong; đang lưu kết quả";
  if (!p.progress.committed.finished) return "Kết quả đã lưu; chờ Spark ghi offset/checkpoint";
  return p.status === "played" ? "Toàn bộ pipeline đã hoàn tất" : "Đã xác nhận checkpoint; đang xác nhận hoàn tất";
}
export function resetReason(s: AppState, p: PlaybackRun): string {
  if (p.mode === "offline") return "Chỉ áp dụng cho lượt Streaming.";
  if (!isComplete(s, p)) return "Chỉ Reset khi đã phát và xử lý AI hoàn tất.";
  if (s.saved.some((mark) => mark.id.startsWith(`r_${p.id}_`)))
    return "Đã có kết quả tham chiếu trong Kho cá nhân hoặc Bộ sưu tập. Không thể Reset; kết quả đã lưu được giữ nguyên.";
  if (!s.sources.find((v) => v.id === p.sourceId)?.available)
    return "Chọn lại file nguồn trước khi Reset và phát lại.";
  return "";
}
/** Why an Offline run cannot be processed again ("" = allowed). A run still processing may be restarted. */
export function reprocessReason(s: AppState, p: PlaybackRun): string {
  if (p.mode !== "offline")
    return "Chỉ áp dụng cho lượt Offline. Với Streaming, dùng Reset và phát lại.";
  if (s.saved.some((mark) => mark.id.startsWith(`r_${p.id}_`)))
    return "Đã có kết quả tham chiếu trong Kho cá nhân hoặc Bộ sưu tập. Không thể xử lý lại; kết quả đã lưu được giữ nguyên.";
  if (!s.sources.find((v) => v.id === p.sourceId)?.available)
    return "Chọn lại file nguồn trước khi xử lý lại.";
  return "";
}
export function getResults(s: AppState): SearchResult[] {
  // Backend mode: real AI results. Mock mode: illustrative results generated below.
  if (s.results) return s.results;
  const out: SearchResult[] = [];
  for (const c of s.cameras)
    for (const p of c.playlist) {
      const src = s.sources.find((v) => v.id === p.sourceId);
      if (
        !src ||
        !p.startAt ||
        p.indexed < 1 ||
        p.status === "waiting" ||
        (p.mode === "offline" && !isComplete(s, p))
      )
        continue;
      for (
        let n = src.duration < 6 ? 1 : 6, j = 0;
        n <= Math.min(p.indexed, src.duration);
        n += 8, j++
      ) {
        const title = src.local
          ? `Khung hình mô phỏng · ${src.name}`
          : src.tags[Math.floor(j / 2) % src.tags.length] ||
            "Cảnh giao thông mẫu";
        out.push({
          id: `r_${p.id}_${n}`,
          playlistId: p.id,
          sourceId: src.id,
          cameraId: c.id,
          title: title.charAt(0).toUpperCase() + title.slice(1),
          offset: n,
          availableUntil: p.elapsed,
          indexedUntil: p.indexed,
          time: new Date(
            new Date(p.startAt).getTime() + n * 1000,
          ).toISOString(),
          scene: src.scene,
          score: Math.round((0.95 - (j % 6) * 0.025) * 100) / 100,
        });
      }
    }
  return out;
}
export function candidates(
  s: AppState,
  q: SearchFilters = s.search,
): SearchResult[] {
  let list = getResults(s);
  if (q.camera !== "all") list = list.filter((r) => r.cameraId === q.camera);
  const fmt = (
    r: SearchResult,
    options: Intl.DateTimeFormatOptions,
    locale = "en-GB",
  ) =>
    new Intl.DateTimeFormat(locale, {
      timeZone: "Asia/Ho_Chi_Minh",
      ...options,
    }).format(new Date(r.time));
  if (q.date)
    list = list.filter(
      (r) =>
        fmt(
          r,
          { year: "numeric", month: "2-digit", day: "2-digit" },
          "en-CA",
        ) === q.date,
    );
  const hm = (r: SearchResult) =>
    fmt(r, { hour: "2-digit", minute: "2-digit", hour12: false });
  if (q.start) list = list.filter((r) => hm(r) >= q.start);
  if (q.end) list = list.filter((r) => hm(r) <= q.end);
  if (q.mode === "text") {
    const words = norm(q.query)
      .replace(/[^a-z0-9\s]/g, " ")
      .split(/\s+/)
      .filter(
        (w) =>
          w.length > 1 &&
          ![
            "tim",
            "cac",
            "nhung",
            "doan",
            "video",
            "canh",
            "co",
            "mau",
          ].includes(w),
      );
    if (words.length)
      list = list
        .map((r) => ({
          ...r,
          match:
            words.filter((w) => norm(r.title).includes(w)).length /
            words.length,
        }))
        .filter((r) => r.match >= 0.5)
        .sort((a, b) => (b.match || 0) - (a.match || 0) || b.score - a.score);
  } else if (q.referenceId) {
    const ref = getResults(s).find((r) => r.id === q.referenceId);
    if (ref)
      list.sort(
        (a, b) =>
          Number(b.scene === ref.scene) - Number(a.scene === ref.scene) ||
          b.score - a.score,
      );
  }
  if (q.group) {
    const seen = new Set<string>();
    list = list.filter((r) => {
      const key = `${r.playlistId}-${norm(r.title)}-${Math.floor(r.offset / 24)}`;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });
  }
  return list.sort(
    q.sort === "newest"
      ? (a, b) => Date.parse(b.time) - Date.parse(a.time)
      : q.sort === "oldest"
        ? (a, b) => Date.parse(a.time) - Date.parse(b.time)
        : () => 0,
  );
}
