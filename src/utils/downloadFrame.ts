import type { SearchResult } from "../types";
import { sceneSvg } from "./sceneSvg";
import { time } from "./format";
export async function downloadFrame(result: SearchResult): Promise<void> {
  const svg = sceneSvg(result.scene, result.offset),
    url = URL.createObjectURL(new Blob([svg], { type: "image/svg+xml" })),
    img = new Image();
  try {
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error("Chưa tải được ảnh minh họa."));
      img.src = url;
    });
    const canvas = document.createElement("canvas");
    canvas.width = 1280;
    canvas.height = 720;
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("Trình duyệt không hỗ trợ canvas.");
    ctx.drawImage(img, 0, 0, 1280, 720);
    ctx.fillStyle = "#102d30";
    ctx.fillRect(0, 666, 1280, 54);
    ctx.fillStyle = "#ffffff";
    ctx.font = "20px sans-serif";
    ctx.fillText(
      `TrafficLens · Ảnh minh họa · ${result.cameraId} · ${time(result.offset)}`,
      24,
      700,
    );
    const blob = await new Promise<Blob>((resolve, reject) =>
      canvas.toBlob(
        (b) => (b ? resolve(b) : reject(new Error("Không xuất được ảnh."))),
        "image/png",
      ),
    );
    const output = URL.createObjectURL(blob),
      a = document.createElement("a");
    a.href = output;
    a.download = `TrafficLens_minh_hoa_${result.cameraId}_${result.offset}s.png`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(output), 1000);
  } finally {
    URL.revokeObjectURL(url);
  }
}
