import { afterEach, describe, expect, it, vi } from "vitest";
import { createSeed } from "../data/seed";
import { FastApiTrafficLensService } from "./fastapi";
import { request } from "./http";
import { setImageQuery } from "./imageQuery";

vi.mock("./http", () => ({ request: vi.fn() }));

afterEach(() => {
  setImageQuery();
  vi.unstubAllGlobals();
  vi.resetAllMocks();
});

async function fixture(referenceId: string | null = null) {
  const state = createSeed();
  state.search = {
    ...state.search,
    mode: "image",
    imageName: "query.png",
    referenceId,
  };
  vi.mocked(request).mockImplementation(async (_base, path) =>
    path === "/state" ? state : undefined,
  );
  const service = new FastApiTrafficLensService("/api");
  await service.command({ type: "search.update", patch: state.search });
  vi.mocked(request).mockClear();
  return service;
}

describe("image search transport", () => {
  it.each(["text", "image"] as const)(
    "waits for image selection before executing from %s mode",
    async (mode) => {
      const service = await fixture();
      const state = service.getSnapshot();
      state.search.mode = mode;
      const file = new File(["pasted pixels"], "pasted.png", {
        type: "image/png",
      });
      setImageQuery(file);
      vi.stubGlobal(
        "FileReader",
        class {
          result = "data:image/png;base64,cGFzdGVkIHBpeGVscw==";
          onload?: () => void;
          readAsDataURL(input: File) {
            expect(input).toBe(file);
            this.onload?.();
          }
        },
      );
      let releaseUpdate!: () => void;
      const updateGate = new Promise<void>((resolve) => {
        releaseUpdate = resolve;
      });
      let updateStarted!: () => void;
      const started = new Promise<void>((resolve) => {
        updateStarted = resolve;
      });
      vi.mocked(request).mockImplementation(async (_base, path, options) => {
        if (path === "/state") return structuredClone(state);
        const command = JSON.parse(String(options?.body));
        if (command.type === "search.update") {
          updateStarted();
          await updateGate;
          Object.assign(state.search, command.patch);
        }
      });
      const selection = service.command({
        type: "search.update",
        patch: { mode: "image", imageName: file.name, referenceId: null },
      });
      await started;
      const execution = service
        .command({ type: "search.execute", history: true })
        .then(
          () => undefined,
          (error: unknown) => error,
        );
      releaseUpdate();
      await selection;
      expect(await execution).toBeUndefined();
      const executeCall = vi
        .mocked(request)
        .mock.calls.find(([, , options]) =>
          String(options?.body).includes('"search.execute"'),
        );
      expect(JSON.parse(String(executeCall?.[2]?.body))).toEqual({
        type: "search.execute",
        history: true,
        imageB64: "cGFzdGVkIHBpeGVscw==",
      });
    },
  );

  it("sends the selected image bytes with execute and keeps them out of state", async () => {
    const service = await fixture();
    const file = new File(["image pixels"], "query.png", { type: "image/png" });
    setImageQuery(file);
    vi.stubGlobal(
      "FileReader",
      class {
        result = "data:image/png;base64,aW1hZ2UgcGl4ZWxz";
        onload?: () => void;
        readAsDataURL(input: File) {
          expect(input).toBe(file);
          this.onload?.();
        }
      },
    );
    await service.command({ type: "search.execute", history: true });
    expect(
      JSON.parse(String(vi.mocked(request).mock.calls[0][2]?.body)),
    ).toEqual({
      type: "search.execute",
      history: true,
      imageB64: "aW1hZ2UgcGl4ZWxz",
    });
    expect(service.getSnapshot().search).not.toHaveProperty("imageB64");
  });

  it("keeps a late poll from overwriting the newly selected image", async () => {
    const service = await fixture();
    const oldState = structuredClone(service.getSnapshot());
    const state = structuredClone(oldState);
    let releasePoll!: (value: typeof state) => void;
    const oldPoll = new Promise<typeof state>((resolve) => {
      releasePoll = resolve;
    });
    let firstRefresh = true;
    vi.mocked(request).mockImplementation(async (_base, path, options) => {
      if (path === "/state") {
        if (firstRefresh) {
          firstRefresh = false;
          return oldPoll;
        }
        return structuredClone(state);
      }
      const command = JSON.parse(String(options?.body));
      if (command.type === "search.update")
        Object.assign(state.search, command.patch);
    });
    const stop = service.start();
    stop();
    await service.command({
      type: "search.update",
      patch: { imageName: "pasted.png", referenceId: null },
    });
    releasePoll(oldState);
    await new Promise<void>((resolve) => setTimeout(resolve, 0));
    expect(service.getSnapshot().search.imageName).toBe("pasted.png");
  });

  it("allows selecting another image after a failed search", async () => {
    const service = await fixture();
    await expect(
      service.command({ type: "search.execute", history: false }),
    ).rejects.toThrow("Chọn lại ảnh");
    await expect(
      service.command({
        type: "search.update",
        patch: { imageName: "replacement.png", referenceId: null },
      }),
    ).resolves.toBeUndefined();
    expect(request).toHaveBeenCalled();
  });

  it("asks for reselection when the session no longer has the file", async () => {
    const service = await fixture();
    await expect(
      service.command({ type: "search.execute", history: false }),
    ).rejects.toThrow("Chọn lại ảnh");
    expect(request).not.toHaveBeenCalled();
  });

  it("preserves search from an indexed result without requiring a local file", async () => {
    const service = await fixture("existing-track");
    await service.command({ type: "search.execute", history: false });
    expect(
      JSON.parse(String(vi.mocked(request).mock.calls[0][2]?.body)),
    ).toEqual({
      type: "search.execute",
      history: false,
    });
  });
});
