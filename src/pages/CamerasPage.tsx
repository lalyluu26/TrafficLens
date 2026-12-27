import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { useTrafficLens } from "../hooks/useTrafficLens";
import {
  activeRun,
  historyRuns,
  isComplete,
  queue,
} from "../services/selectors";
import { norm } from "../utils/format";
import { useCameraDialogs } from "../components/camera/CameraDialogs";
import {
  CameraBadge,
  CameraControl,
} from "../components/camera/CameraControls";
import { Button, Empty, Icon } from "../components/ui/primitives";
import { Scene } from "../components/Scene";
export default function CamerasPage() {
  const s = useTrafficLens(),
    d = useCameraDialogs(),
    navigate = useNavigate(),
    [filter, setFilter] = useState(""),
    list = s.cameras.filter((c) =>
      norm(c.name + " " + c.id + " " + c.location).includes(norm(filter)),
    );
  return (
    <>
      <div className="panel cameras-toolbar">
        <div className="panel-head">
          <div>
            <h2>Camera giả lập</h2>
            <p className="muted">
              {s.streamingEnabled === false ? "Quản lý video và kết quả phân tích theo từng camera." :
                "Mỗi camera phát lần lượt các video trong danh sách riêng."}
            </p>
          </div>
          <Button variant="primary" onClick={() => d.camera()}>
            Tạo camera
          </Button>
        </div>
        <div className="toolbar">
          <label className="search-input">
            <Icon name="search" />
            <input
              type="search"
              aria-label="Tìm camera"
              placeholder="Tìm tên, mã hoặc vị trí camera"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
            />
          </label>
          <span className="small muted">{list.length} camera</span>
        </div>
      </div>
      {list.length ? (
        <div className="grid cards-3 camera-grid">
          {list.map((c) => {
            const active = activeRun(c),
              p = active || c.playlist[0],
              v = p && s.sources.find((v) => v.id === p.sourceId);
            return (
              <article className="panel camera-card" key={c.id}>
                <div className="camera-card-head">
                  <span className="camera-id">{c.id}</span>
                  <CameraBadge camera={c} />
                </div>
                <div className="camera-card-preview">
                  {v ? (
                    <Scene scene={v.scene} />
                  ) : (
                    <div className="media empty-media">
                      <Icon name="camera" />
                      <span>Chưa có video</span>
                    </div>
                  )}
                </div>
                <div className="camera-card-body">
                  <h3>{c.name}</h3>
                  <p className="muted">
                    {c.location || "Chưa đặt vị trí mô phỏng"}
                  </p>
                  <div className="stat-inline">
                    <span>
                      {historyRuns(s, c).filter((p) => isComplete(s, p)).length}{" "}
                      video lịch sử
                    </span>
                    {s.streamingEnabled !== false && <span>{queue(c).length} chờ phát</span>}
                    <span>AI {c.fps} ảnh/giây</span>
                  </div>
                  {s.streamingEnabled !== false && <p className="small muted camera-now">
                    Đang phát:{" "}
                    {active
                      ? s.sources.find((v) => v.id === active.sourceId)?.name
                      : "Chưa có"}
                  </p>}
                  <div className="actions">
                    <Button onClick={() => navigate(`/camera/${c.id}`)}>
                      Xem camera
                    </Button>
                    <CameraControl camera={c} />
                  </div>
                  <div className="camera-card-footer">
                    <Button variant="ghost" onClick={() => d.camera(c)}>
                      Sửa thông tin
                    </Button>
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      ) : (
        <section className="panel">
          <Empty title="Không tìm thấy camera">
            <Button variant="primary" onClick={() => d.camera()}>
              Tạo camera
            </Button>
          </Empty>
        </section>
      )}
    </>
  );
}
