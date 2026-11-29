import type { TrafficLensService } from "./contracts";
import { queue } from "./selectors";

export type QueueDropPosition = "before" | "after";

// Keep the existing API contract: move through adjacent waiting videos only.
export async function reorderQueue(
  service: TrafficLensService,
  cameraId: string,
  runId: string,
  targetId: string,
  position: QueueDropPosition,
) {
  const readQueue = () => {
    const camera = service.getSnapshot().cameras.find((c) => c.id === cameraId);
    if (!camera) throw new Error("Camera không tồn tại.");
    return queue(camera);
  };
  const maxMoves = readQueue().length;
  for (let step = 0; step <= maxMoves; step++) {
    const list = readQueue(),
      from = list.findIndex((p) => p.id === runId),
      target = list.findIndex((p) => p.id === targetId);
    if (from < 0 || target < 0)
      throw new Error("Hàng chờ đã thay đổi. Vui lòng chọn lại vị trí video.");
    if (runId === targetId) return;
    const to =
      target + (position === "after" ? 1 : 0) - (from < target ? 1 : 0);
    if (from === to) return;
    if (step === maxMoves)
      throw new Error("Chưa thể cập nhật thứ tự video. Vui lòng thử lại.");
    await service.command({
      type: "queue.reorder",
      cameraId,
      runId,
      direction: from < to ? 1 : -1,
    });
  }
}
