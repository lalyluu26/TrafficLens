import { describe, it, expect, vi, afterEach } from "vitest";
import { createSeed } from "../../data/seed";
import { MockTrafficLensService } from "./service";
import {
  databaseFrames,
  getResults,
  reprocessReason,
  resetReason,
} from "../selectors";
function fixture() {
  const s = createSeed();
  s.cameras = s.cameras
    .slice(0, 2)
    .map((c) => ({ ...c, state: "ready", playlist: [] }));
  s.sources = s.sources
    .slice(0, 2)
    .map((v, i) => ({ ...v, duration: i ? 5 : 8 }));
  s.saved = [];
  s.history = [];
  s.search.snapshotIds = [];
  return s;
}
async function add(
  service: MockTrafficLensService,
  sourceIds = ["s1"],
  cameraId = "CAM-01",
) {
  await service.command({ type: "queue.add", cameraId, sourceIds });
  return service
    .getSnapshot()
    .cameras.find((c) => c.id === cameraId)!
    .playlist.at(-1)!;
}
async function play(service: MockTrafficLensService, id = "CAM-01") {
  await service.command({ type: "camera.control", id });
}
afterEach(() => vi.useRealTimers());
describe("TrafficLens domain contract", () => {
  it("enqueues references without copying the source, autoplay or indexing", async () => {
    vi.useFakeTimers();
    const service = new MockTrafficLensService(fixture()),
      stop = service.start();
    await add(service);
    vi.advanceTimersByTime(10000);
    const s = service.getSnapshot();
    expect(s.sources).toHaveLength(2);
    expect(s.cameras[0].state).toBe("ready");
    expect(databaseFrames(s)).toBe(0);
    expect(getResults(s)).toHaveLength(0);
    stop();
  });
  it("finishes Offline without streaming and gates search until completion", async () => {
    vi.useFakeTimers();
    const service = new MockTrafficLensService(fixture()),
      stop = service.start();
    await service.command({
      type: "offline.process",
      cameraId: "CAM-01",
      sourceId: "s1",
    });
    vi.advanceTimersByTime(1000);
    expect(getResults(service.getSnapshot())).toHaveLength(0);
    vi.advanceTimersByTime(7000);
    expect(getResults(service.getSnapshot()).length).toBeGreaterThan(0);
    expect(service.getSnapshot().cameras[0].state).toBe("ready");
    stop();
  });
  it("waits for AI before history and next run; then finishes the queue", async () => {
    vi.useFakeTimers();
    const service = new MockTrafficLensService(fixture()),
      stop = service.start();
    await add(service, ["s1", "s2"]);
    await play(service);
    vi.advanceTimersByTime(8000);
    expect(
      service.getSnapshot().cameras[0].playlist.map((p) => p.status),
    ).toEqual(["playing", "waiting"]);
    vi.advanceTimersByTime(3000);
    expect(
      service.getSnapshot().cameras[0].playlist.map((p) => p.status),
    ).toEqual(["played", "playing"]);
    vi.advanceTimersByTime(8000);
    expect(service.getSnapshot().cameras[0].state).toBe("finished");
    stop();
  });
  it("pauses input, drains received frames and resumes at the same position", async () => {
    vi.useFakeTimers();
    const service = new MockTrafficLensService(fixture()),
      stop = service.start();
    await add(service);
    await play(service);
    vi.advanceTimersByTime(3000);
    await play(service);
    vi.advanceTimersByTime(5000);
    let p = service.getSnapshot().cameras[0].playlist[0];
    expect([p.elapsed, p.indexed]).toEqual([3, 3]);
    await play(service);
    vi.advanceTimersByTime(1000);
    p = service.getSnapshot().cameras[0].playlist[0];
    expect(p.elapsed).toBe(4);
    stop();
  });
  it("runs cameras independently and never returns an unindexed offset", async () => {
    vi.useFakeTimers();
    const service = new MockTrafficLensService(fixture()),
      stop = service.start();
    await add(service);
    await add(service, ["s2"], "CAM-02");
    await play(service);
    await play(service, "CAM-02");
    vi.advanceTimersByTime(5000);
    expect(
      service.getSnapshot().cameras.every((c) => c.playlist[0].elapsed === 5),
    ).toBe(true);
    expect(
      getResults(service.getSnapshot()).every(
        (r) => r.offset <= r.indexedUntil,
      ),
    ).toBe(true);
    stop();
  });
  it("resets only one completed stream, preserves Offline and appends at the end", async () => {
    vi.useFakeTimers();
    const service = new MockTrafficLensService(fixture()),
      stop = service.start();
    await service.command({
      type: "offline.process",
      cameraId: "CAM-01",
      sourceId: "s2",
    });
    const run = await add(service);
    await expect(play(service)).rejects.toThrow("Offline");
    vi.advanceTimersByTime(5000);
    await play(service);
    vi.advanceTimersByTime(11000);
    expect(databaseFrames(service.getSnapshot())).toBe(13);
    await service.command({
      type: "stream.reset",
      cameraId: "CAM-01",
      runId: run.id,
    });
    const s = service.getSnapshot();
    expect(databaseFrames(s)).toBe(5);
    expect(s.cameras[0].playlist[0].mode).toBe("offline");
    expect(s.cameras[0].playlist.at(-1)?.sourceId).toBe("s1");
    expect(s.cameras[0].state).toBe("ready");
    expect(getResults(s).some((r) => r.playlistId === run.id)).toBe(false);
    expect(s.sources).toHaveLength(2);
    stop();
  });
  it("rechecks saved/collection references and refuses reset", async () => {
    vi.useFakeTimers();
    const service = new MockTrafficLensService(fixture()),
      stop = service.start();
    const run = await add(service);
    await play(service);
    vi.advanceTimersByTime(11000);
    await service.command({ type: "saved.add", id: `r_${run.id}_6` });
    await service.command({
      type: "saved.collections",
      id: `r_${run.id}_6`,
      collectionIds: ["c1"],
    });
    expect(
      resetReason(
        service.getSnapshot(),
        service.getSnapshot().cameras[0].playlist[0],
      ),
    ).toContain("Kho cá nhân");
    await expect(
      service.command({
        type: "stream.reset",
        cameraId: "CAM-01",
        runId: run.id,
      }),
    ).rejects.toThrow();
    expect(databaseFrames(service.getSnapshot())).toBe(8);
    expect(service.getSnapshot().saved).toHaveLength(1);
    stop();
  });
  it("refuses reset of waiting or Offline runs", async () => {
    const service = new MockTrafficLensService(fixture()),
      run = await add(service);
    await expect(
      service.command({
        type: "stream.reset",
        cameraId: "CAM-01",
        runId: run.id,
      }),
    ).rejects.toThrow();
    await service.command({
      type: "offline.process",
      cameraId: "CAM-01",
      sourceId: "s2",
    });
    const offline = service.getSnapshot().cameras[0].playlist.at(-1)!;
    expect(resetReason(service.getSnapshot(), offline)).toContain(
      "Chỉ áp dụng",
    );
  });
  it("reprocesses an Offline run from zero in place, removing its old results", async () => {
    vi.useFakeTimers();
    const service = new MockTrafficLensService(fixture()),
      stop = service.start();
    await service.command({
      type: "offline.process",
      cameraId: "CAM-01",
      sourceId: "s1",
    });
    vi.advanceTimersByTime(8000);
    const done = service.getSnapshot().cameras[0].playlist[0];
    expect(done.status).toBe("played");
    expect(getResults(service.getSnapshot()).length).toBeGreaterThan(0);
    await add(service, ["s2"]); // a later Streaming run keeps its place
    await expect(
      service.command({
        type: "offline.process",
        cameraId: "CAM-01",
        sourceId: "s1",
      }),
    ).rejects.toThrow("Xử lý lại");
    await service.command({
      type: "offline.reprocess",
      cameraId: "CAM-01",
      runId: done.id,
    });
    let [offline, stream] = service.getSnapshot().cameras[0].playlist;
    expect(offline.id).not.toBe(done.id);
    expect([offline.mode, offline.status, offline.indexed]).toEqual([
      "offline",
      "processing",
      0,
    ]);
    expect(stream.mode).toBe("streaming");
    expect(getResults(service.getSnapshot())).toHaveLength(0); // searchable again once complete
    vi.advanceTimersByTime(8000);
    [offline] = service.getSnapshot().cameras[0].playlist;
    expect(offline.status).toBe("played");
    expect(
      getResults(service.getSnapshot()).every((r) =>
        r.id.startsWith(`r_${offline.id}_`),
      ),
    ).toBe(true);
    stop();
  });
  it("refuses to reprocess Streaming runs or runs with saved results", async () => {
    vi.useFakeTimers();
    const service = new MockTrafficLensService(fixture()),
      stop = service.start();
    const stream = await add(service);
    expect(reprocessReason(service.getSnapshot(), stream)).toContain(
      "Chỉ áp dụng cho lượt Offline",
    );
    await service.command({
      type: "offline.process",
      cameraId: "CAM-02",
      sourceId: "s2",
    });
    vi.advanceTimersByTime(6000);
    const offline = service.getSnapshot().cameras[1].playlist[0];
    await service.command({ type: "saved.add", id: `r_${offline.id}_1` });
    await expect(
      service.command({
        type: "offline.reprocess",
        cameraId: "CAM-02",
        runId: offline.id,
      }),
    ).rejects.toThrow("Kho cá nhân");
    expect(service.getSnapshot().cameras[1].playlist[0].id).toBe(offline.id);
    stop();
  });
  it("reorders and removes queued references without deleting the file", async () => {
    const service = new MockTrafficLensService(fixture());
    await add(service, ["s1", "s2"]);
    const p = service.getSnapshot().cameras[0].playlist[1];
    await service.command({
      type: "queue.reorder",
      cameraId: "CAM-01",
      runId: p.id,
      direction: -1,
    });
    expect(service.getSnapshot().cameras[0].playlist[0].id).toBe(p.id);
    await service.command({
      type: "queue.remove",
      cameraId: "CAM-01",
      runId: p.id,
    });
    expect(service.getSnapshot().sources).toHaveLength(2);
  });
  it("deleting a collection keeps saved results and notes", async () => {
    const service = new MockTrafficLensService(fixture());
    await service.command({ type: "saved.add", id: "r_demo_6" });
    await service.command({
      type: "saved.note",
      id: "r_demo_6",
      note: "Ghi chú",
    });
    await service.command({
      type: "saved.collections",
      id: "r_demo_6",
      collectionIds: ["c1"],
    });
    await service.command({ type: "collection.delete", id: "c1" });
    expect(service.getSnapshot().saved[0]).toMatchObject({
      note: "Ghi chú",
      collectionIds: [],
    });
  });
  it("takes a search snapshot and stores history without duplicating on refresh", async () => {
    vi.useFakeTimers();
    const service = new MockTrafficLensService(fixture()),
      stop = service.start();
    await add(service);
    await play(service);
    vi.advanceTimersByTime(11000);
    await service.command({ type: "search.execute", history: true });
    const ids = service.getSnapshot().search.snapshotIds;
    expect(ids.length).toBeGreaterThan(0);
    await service.command({ type: "search.execute", history: false });
    expect(service.getSnapshot().history).toHaveLength(1);
    stop();
  });
  it("blocks source deletion while referenced and duplicate completed streams", async () => {
    vi.useFakeTimers();
    const service = new MockTrafficLensService(fixture()),
      stop = service.start();
    await add(service);
    await expect(
      service.command({ type: "video.delete", id: "s1" }),
    ).rejects.toThrow();
    await play(service);
    vi.advanceTimersByTime(11000);
    await expect(add(service)).rejects.toThrow();
    stop();
  });
});
