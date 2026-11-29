import type { Camera } from "../../types";
import { activeRun, queue } from "../../services/selectors";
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
          : camera.state === "paused"
            ? "amber"
            : camera.state === "finished"
              ? "blue"
              : "gray"
      }
    >
      {cameraStatus[camera.state]}
    </Tag>
  );
}
export function CameraControl({ camera }: { camera: Camera }) {
  const s = useTrafficLens(),
    ui = useFeedback(),
    p = activeRun(camera) || queue(camera)[0],
    video = p && s.sources.find((v) => v.id === p.sourceId);
  const reason = !p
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
      {camera.state === "playing"
        ? "Tạm dừng"
        : camera.state === "paused"
          ? "Tiếp tục"
          : "Bắt đầu"}
    </Button>
  );
}
