import { describe, expect, it } from "vitest";
import { isComplete, stageFrames, pipelineStatus, activeRun } from "./selectors";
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
