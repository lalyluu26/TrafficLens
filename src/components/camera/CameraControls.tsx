import type { Camera } from "../../types";
import { activeRun, queue, pipelineStatus } from "../../services/selectors";
import { useTrafficLens } from "../../hooks/useTrafficLens";
import { service } from "../../services";
import { useFeedback } from "../../app/Feedback";
import { Button, Tag } from "../ui/primitives";
import { cameraStatus } from "../../utils/format";
export function CameraBadge({ camera }: { camera: Camera }) {
  return (
    <Tag
      tone={
        camera.state === "playing"
          ? "green"
          : camera.state === "paused" || camera.state === "pausing"
            ? "amber"
            : camera.state === "finished"
              ? "blue"
              : "gray"
      }
    >
      {activeRun(camera)?.progress?.camera?.finished ? pipelineStatus(activeRun(camera)) : cameraStatus[camera.state]}
    </Tag>
  );
}
export function CameraControl({ camera }: { camera: Camera }) {
  const s = useTrafficLens(),
    ui = useFeedback(),
    p = activeRun(camera) || queue(camera)[0],
    video = p && s.sources.find((v) => v.id === p.sourceId);
  const offlineBusy = s.cameras.some((c) => c.playlist.some((r) => r.mode === "offline" && r.status === "processing"));
  if (s.streamingEnabled === false) return null;
  const reason = camera.state === "pausing"
    ? "Đang chờ Simulator xác nhận tạm dừng."
    : p?.progress?.camera?.finished
    ? "Video đã phát hết; pipeline đang xử lý dữ liệu tồn đọng."
    : offlineBusy && camera.state !== "playing"
    ? "Offline đang xử lý; hãy chờ hoàn tất."
    : !p
    ? "Thêm ít nhất một video vào hàng chờ."
    : !video?.available && camera.state !== "playing"
      ? "Chọn lại file nguồn."
      : "";
  return (
    <Button
      variant="primary"
      disabled={!!reason}
      title={reason}
      onClick={() =>
        void ui.attempt(
          () => service.command({ type: "camera.control", id: camera.id }),
          undefined,
          false,
        )
      }
    >
      {camera.state === "pausing" ? "Đang tạm dừng…" : camera.state === "playing"
        ? "Tạm dừng"
        : camera.state === "paused"
          ? "Tiếp tục"
          : "Bắt đầu"}
    </Button>
  );
}
