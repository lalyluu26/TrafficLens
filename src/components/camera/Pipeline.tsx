import type { Camera } from "../../types";
import { activeRun } from "../../services/selectors";
export function Pipeline({ camera }: { camera: Camera }) {
  const p = activeRun(camera);
  return (
    <div className="camera-pipeline-stages">
      {[
        ["Camera", p?.elapsed],
        ["Kafka", p?.kafka],
        ["Spark", p?.spark],
        ["AI", p?.ai],
        ["DB", p?.indexed],
      ].map(([name, value]) => (
        <div className="camera-pipeline-stage" key={name}>
          <span>{name}</span>
          <strong>
            {Math.floor(Number(value || 0) * camera.fps).toLocaleString(
              "vi-VN",
            )}
          </strong>
          <small>khung hình mô phỏng</small>
        </div>
      ))}
    </div>
  );
}
