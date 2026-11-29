import { describe, expect, it, vi } from "vitest";
import { createSeed } from "../data/seed";
import type { PlaybackRun } from "../types";
import { MockTrafficLensService } from "./mock/service";
import { reorderQueue } from "./reorderQueue";
import { queue } from "./selectors";

function fixture() {
  const state = createSeed();
  const run = (id: string, status: PlaybackRun["status"]): PlaybackRun => ({
    id,
    sourceId: "s1",
    mode: "streaming",
    status,
    elapsed: 0,
    indexed: 0,
    startAt: null,
  });
  state.cameras[0].state = "paused";
  state.cameras[0].playlist = [
    run("active", "paused"),
    run("a", "waiting"),
    { ...run("offline", "processing"), mode: "offline" },
    run("b", "waiting"),
    run("finished", "played"),
    run("c", "waiting"),
    run("d", "waiting"),
  ];
  return new MockTrafficLensService(state);
}

describe("dragging queued videos", () => {
  it.each([
    ["a", "d", "before", ["b", "c", "a", "d"]],
    ["a", "d", "after", ["b", "c", "d", "a"]],
    ["d", "a", "before", ["d", "a", "b", "c"]],
    ["d", "a", "after", ["a", "d", "b", "c"]],
  ] as const)(
    "moves %s %s %s across multiple rows",
    async (id, target, position, expected) => {
      const service = fixture(),
        before = service.getSnapshot();
      await reorderQueue(service, "CAM-01", id, target, position);
      const after = service.getSnapshot(),
        camera = after.cameras[0];
      expect(queue(camera).map((p) => p.id)).toEqual(expected);
      for (const index of [0, 2, 4])
        expect(camera.playlist[index]).toEqual(
          before.cameras[0].playlist[index],
        );
      expect(camera.state).toBe("paused");
      expect(after.sources).toEqual(before.sources);
      expect(after.cameras.slice(1)).toEqual(before.cameras.slice(1));
    },
  );

  it("leaves the queue untouched when dropped in its existing position", async () => {
    const service = fixture(),
      command = vi.spyOn(service, "command");
    await reorderQueue(service, "CAM-01", "a", "a", "after");
    await reorderQueue(service, "CAM-01", "b", "c", "before");
    await reorderQueue(service, "CAM-01", "c", "b", "after");
    expect(command).not.toHaveBeenCalled();
  });

  it("rejects dragging a video that is no longer waiting", async () => {
    const service = fixture(),
      before = service.getSnapshot();
    await expect(
      reorderQueue(service, "CAM-01", "active", "a", "before"),
    ).rejects.toThrow("Hàng chờ đã thay đổi");
    expect(service.getSnapshot()).toBe(before);
  });

  it("stops if the drop target disappears while saving", async () => {
    const service = fixture(),
      originalCommand = service.command;
    const command = vi
      .spyOn(service, "command")
      .mockImplementation(async (cmd) => {
        await originalCommand(cmd);
        await originalCommand({
          type: "queue.remove",
          cameraId: "CAM-01",
          runId: "a",
        });
      });
    await expect(
      reorderQueue(service, "CAM-01", "d", "a", "before"),
    ).rejects.toThrow("Hàng chờ đã thay đổi");
    expect(command).toHaveBeenCalledTimes(1);
    expect(queue(service.getSnapshot().cameras[0]).map((p) => p.id)).toEqual([
      "b",
      "d",
      "c",
    ]);
  });
});
