import { describe, expect, it } from "vitest";
import { isComplete, stageFrames, pipelineStatus, activeRun, databaseFrames, lastStreamingRun } from "./selectors";

describe("direct Offline progress", () => {
  it("reports reading, AI and storage without waiting for streaming checkpoints", () => {
    const direct = { id: "direct", mode: "offline", execution: "direct", status: "processing",
      elapsed: 3, indexed: 2, sourceId: "s", startAt: null,
      progress: { camera: { frames: 6 }, ai: { frames: 4 }, indexed: { frames: 4 } },
    } as PlaybackRun;
    expect(pipelineStatus({ ...direct, status: "waiting" })).toContain("chờ phân tích");
    expect(pipelineStatus(direct)).toBe("Đang đọc video và phân tích AI");
    const eof = { ...direct, progress: { ...direct.progress, camera: { frames: 6, finished: true } } };
    expect(pipelineStatus(eof)).toContain("khung hình cuối");
    expect(pipelineStatus({ ...eof, progress: { ...eof.progress, ai: { finished: true } } })).toContain("kiểm tra kết quả");
    expect(pipelineStatus({ ...eof, status: "played" })).toBe("Đã phân tích và lưu toàn bộ video");
    expect(pipelineStatus({ ...eof, progress: { ...eof.progress, indexed: { error: "storage failed" } } })).toContain("storage failed");
  });
});
import { today } from "../utils/format";
import type { AppState, PlaybackRun, Camera } from "../types";

const run: PlaybackRun = {
  id: "r", sourceId: "s", mode: "offline", status: "played", elapsed: 4, indexed: 4,
  startAt: null, progress: { ai: { frames: 7, finished: true } },
};
const state = { sources: [{ id: "s", duration: 4 }] } as AppState;

describe("successful pipeline progress", () => {
  it("uses acknowledged counts even at the end of a video", () => {
    expect(stageFrames(run, "ai", 2)).toBe(7);
    expect(stageFrames(run, "indexed", 2)).toBeUndefined();
  });
  it("keeps the local simulation fallback", () => {
    expect(stageFrames({ ...run, progress: undefined }, "indexed", 2)).toBe(8);
  });
  it("does not show completion while an error remains", () => {
    expect(isComplete(state, { ...run, progress: { indexed: { error: "failed" } } })).toBe(false);
    expect(isComplete(state, { ...run, database: { saved: 1, aggregating: 0, pending: 0, failed: 1, error: "failed" } })).toBe(false);
  });
});

describe("camera page after the last video", () => {
  const played = (id: string, frames: number, mode: PlaybackRun["mode"] = "streaming") =>
    ({ ...run, id, mode, progress: { indexed: { frames, finished: true } } }) as PlaybackRun;
  const a = { id: "CAM-01", fps: 2, playlist: [played("a1", 24), played("a2", 25), played("a3", 5, "offline")] } as Camera;
  const b = { id: "CAM-02", fps: 2, playlist: [played("b1", 44)] } as Camera;
  it("counts the frames of the camera being viewed, or of every camera", () => {
    const s = { cameras: [a, b] } as AppState;
    expect(databaseFrames(s, "CAM-01")).toBe(54);
    expect(databaseFrames(s, "CAM-02")).toBe(44);
    expect(databaseFrames(s)).toBe(98);
  });
  it("falls back to the last finished Streaming run, never to an Offline or waiting one", () => {
    expect(lastStreamingRun(a)?.id).toBe("a2");
    const waiting = { ...played("a4", 0), status: "waiting" as const };
    expect(lastStreamingRun({ ...a, playlist: [...a.playlist, waiting] })?.id).toBe("a2");
    expect(lastStreamingRun({ ...a, playlist: [waiting] })).toBeUndefined();
  });
  it("shows today's date in Vietnam time", () => {
    expect(today(new Date("2026-12-20T18:00:00Z"))).toBe("21 tháng 12, 2026");
  });
});

describe("streaming lifecycle confirmations", () => {
  const complete = { frames: 8, value: 4, finished: true };
  const pending: PlaybackRun = {
    ...run, mode: "streaming", status: "playing", progress: {
      camera: complete, kafka: complete, spark: complete, ai: complete, indexed: complete,
      committed: { frames: 0, finished: false },
    }, database: { saved: 1, pending: 0, failed: 0, aggregating: 0 },
  };
  it("keeps a pausing run active and distinguishes the simulator acknowledgement", () => {
    const pausing = { ...pending, status: "pausing" as const };
    expect(activeRun({ playlist: [pausing] } as Camera)).toBe(pausing);
    expect(pipelineStatus(pausing)).toContain("chờ Simulator");
    expect(pipelineStatus({ ...pending, status: "paused" })).toContain("Đã tạm dừng");
  });
  it("does not call stored results complete before Spark checkpoint acknowledgement", () => {
    expect(pipelineStatus(pending)).toContain("chờ Spark ghi offset/checkpoint");
    expect(isComplete(state, { ...pending, status: "played" })).toBe(false);
    const done = { ...pending, status: "played" as const, progress: { ...pending.progress, committed: complete } };
    expect(isComplete(state, done)).toBe(true);
    expect(pipelineStatus(done)).toBe("Toàn bộ pipeline đã hoàn tất");
  });
  it("distinguishes source EOF, AI backlog and pending writes", () => {
    expect(pipelineStatus({ ...pending, progress: { ...pending.progress, ai: { finished: false } } })).toContain("AI đang xử lý");
    expect(pipelineStatus({ ...pending, database: { ...pending.database!, pending: 1 } })).toContain("đang lưu");
  });
  it("does not invent new counters for historical runs", () => {
    expect(pipelineStatus(run)).toContain("Lượt cũ");
    expect(run.frameStatistics).toBeUndefined();
  });
});
