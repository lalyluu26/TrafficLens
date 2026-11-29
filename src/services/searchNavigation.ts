import type { PlaybackRun } from "../types";
import { service } from "./index";
export async function searchCamera(cameraId: string) {
  await service.command({
    type: "search.update",
    patch: { camera: cameraId, date: "", start: "", end: "", executed: false },
  });
}
export async function searchRun(cameraId: string, p: PlaybackRun) {
  const s = service.getSnapshot(),
    v = s.sources.find((v) => v.id === p.sourceId);
  if (!v || !p.startAt) return;
  const start = new Date(p.startAt),
    end = new Date(start.getTime() + v.duration * 1000);
  const fmt = (d: Date) =>
    new Intl.DateTimeFormat("en-GB", {
      timeZone: "Asia/Ho_Chi_Minh",
      hour: "2-digit",
      minute: "2-digit",
      hour12: false,
    }).format(d);
  const day = new Intl.DateTimeFormat("en-CA", {
    timeZone: "Asia/Ho_Chi_Minh",
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
  }).format(start);
  await service.command({
    type: "search.update",
    patch: {
      camera: cameraId,
      date: day,
      start: fmt(start),
      end: fmt(end) >= fmt(start) ? fmt(end) : "",
      mode: "text",
      query: v.local ? v.name : s.search.query || "xe",
      executed: false,
    },
  });
  await service.command({ type: "search.execute", history: true });
}
