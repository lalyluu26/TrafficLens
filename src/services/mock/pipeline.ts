import type { AppState, Camera, PlaybackRun } from "../../types";
import { activeRun, queue } from "../selectors";
export function begin(s: AppState, c: Camera, p: PlaybackRun) {
  if (s.cameras.some((camera) => camera.playlist.some((run) => run.mode === "offline" && run.status === "processing")))
    throw new Error("Offline đang xử lý; hãy chờ hoàn tất.");
  if (!s.sources.find((v) => v.id === p.sourceId)?.available)
    throw new Error("Chọn lại video nguồn để phát.");
  p.mode = "streaming";
  p.status = "playing";
  p.startAt ||= new Date(Date.now() - p.elapsed * 1000).toISOString();
  p.kafka ??= p.indexed;
  p.spark ??= p.indexed;
  p.ai ??= p.indexed;
  c.state = "playing";
}
/** One call = one simulated second. Ordered stages cannot index future frames. */
export function advancePipeline(s: AppState): boolean {
  let changed = false;
  const streaming = s.cameras.some((c) => !!activeRun(c));
  for (const c of s.cameras) {
    for (const p of c.playlist) {
      if (!streaming && p.mode === "offline" && p.status === "waiting") {
        p.status = "processing";
        changed = true;
      }
      const v = s.sources.find((v) => v.id === p.sourceId);
      if (v && p.mode === "offline" && p.status === "processing") {
        p.indexed = Math.min(
          v.duration,
          p.indexed + Math.max(1, Math.ceil(v.duration / 12)),
        );
        p.elapsed = p.indexed;
        changed = true;
        if (p.indexed === v.duration) {
          p.status = "played";
          p.completedAt = new Date().toISOString();
        }
      }
    }
    const p = activeRun(c),
      v = p && s.sources.find((v) => v.id === p.sourceId);
    if (!p || !v) continue;
    if (c.state === "playing" && p.elapsed < v.duration) {
      p.elapsed = Math.min(v.duration, p.elapsed + 1);
      changed = true;
    }
    const before = JSON.stringify([p.indexed, p.ai, p.spark, p.kafka]);
    const k = p.kafka ?? p.indexed,
      sp = p.spark ?? p.indexed,
      ai = p.ai ?? p.indexed;
    p.indexed = Math.min(p.elapsed, Math.max(p.indexed, ai));
    p.ai = Math.min(p.elapsed, Math.max(ai, sp));
    p.spark = Math.min(p.elapsed, Math.max(sp, k));
    p.kafka = p.elapsed;
    changed =
      changed || before !== JSON.stringify([p.indexed, p.ai, p.spark, p.kafka]);
    if (p.elapsed >= v.duration && p.indexed >= v.duration) {
      p.status = "played";
      p.completedAt = new Date().toISOString();
      const next = queue(c)[0];
      if (next && c.state === "playing") {
        try {
          begin(s, c, next);
        } catch {
          c.state = "ready";
        }
      } else c.state = next ? "ready" : "finished";
      changed = true;
    }
  }
  // Preserve incomplete runs written by the original prototype and finish their received data.
  for (const c of s.cameras)
    for (const p of c.playlist)
      if (
        p.mode === "streaming" &&
        p.status === "played" &&
        p.indexed < p.elapsed
      ) {
        p.indexed = Math.min(p.elapsed, p.indexed + 1);
        changed = true;
      }
  return changed;
}
