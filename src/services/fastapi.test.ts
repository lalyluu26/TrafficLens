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
