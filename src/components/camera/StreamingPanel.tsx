import { useTrafficLens } from "../../hooks/useTrafficLens";
import type { Camera } from "../../types";
import { activeRun, databaseFrames, lastStreamingRun, queue, stageFrames } from "../../services/selectors";
import { date, time } from "../../utils/format";
import { Button, Icon, Tag, Progress } from "../ui/primitives";
import { CameraBadge, CameraControl } from "./CameraControls";
import { CameraVideo } from "./VideoPlayer";
import { Pipeline } from "./Pipeline";
import { useFeedback } from "../../app/Feedback";
import { service } from "../../services";
import { useCameraDialogs } from "./CameraDialogs";
function Expanded({ cameraId }: { cameraId: string }) {
  const s = useTrafficLens(),
    c = s.cameras.find((c) => c.id === cameraId);
  if (!c) return null;
  const p = activeRun(c),
    v = p && s.sources.find((v) => v.id === p.sourceId);
  return (
    <>
      <div className="preview-frame expanded-camera">
        {p ? (
          <CameraVideo camera={c} source={v} />
        ) : (
          <div className="media empty-media">
            <span>
              {c.state === "finished" ? "Đã phát hết" : "Chưa bắt đầu phát"}
            </span>
          </div>
        )}
      </div>
      <p>
        <strong>{v?.name || "Đã phát hết"}</strong>
      </p>
      <p className="small muted">
        Xem phóng to cùng luồng đang phát. Không tạo lượt phát hoặc dữ liệu mới.
      </p>
      <CameraControl camera={c} />
      <Pipeline camera={c} />
    </>
  );
}
export function StreamingPanel({ camera: c }: { camera: Camera }) {
  const dialogs = useCameraDialogs();
  const s = useTrafficLens(),
    ui = useFeedback(),
    p = activeRun(c),
    display = p || queue(c)[0],
    v = display && s.sources.find((v) => v.id === display.sourceId),
    previous = display ? undefined : lastStreamingRun(c),
    run = p || previous,
    duration =
      (previous ? s.sources.find((x) => x.id === previous.sourceId) : v)
        ?.duration || 0;
  return (
    <>
      <div className="camera-detail-grid">
        <section className="panel">
          <div className="panel-head">
            <div>
              <h2>Đang phát (Streaming)</h2>
              <p className="muted">Một camera · Một video tại một thời điểm</p>
            </div>
            <CameraBadge camera={c} />
          </div>
          <div className="preview-frame">
            {v ? (
              <CameraVideo camera={c} source={v} />
            ) : (
              <div className="media empty-media">
                <Icon name="camera" />
                <span>
                  {c.state === "finished"
                    ? "Đã phát hết"
                    : "Thêm video để bắt đầu"}
                </span>
              </div>
            )}
          </div>
          <div className="panel-body">
            <div className="camera-preview-title">
              <strong>
                {p
                  ? v?.name
                  : c.state === "finished"
                    ? "Đã phát hết"
                    : "Chưa bắt đầu streaming"}
              </strong>
              <Tag>Mô phỏng</Tag>
            </div>
            <div className="actions camera-playback-controls">
              <CameraControl camera={c} />
              {p && <Button variant="ghost danger-text" onClick={() => dialogs.confirm(
                "Gỡ video khỏi camera",
                <p>Dừng tác vụ và xóa toàn bộ kết quả phân tích. Giữ video nguồn để dùng lại.</p>,
                () => service.command({ type: "queue.remove", cameraId: c.id, runId: p.id }),
                "Gỡ video",
              )}>Gỡ video</Button>}
              <Button
                disabled={!p}
                onClick={() =>
                  ui.open({
                    title: `Streaming · ${c.name}`,
                    wide: true,
                    body: <Expanded cameraId={c.id} />,
                    footer: <Button onClick={ui.close}>Đóng</Button>,
                  })
                }
              >
                Phóng to video
              </Button>
            </div>
            <p className="small muted">
              {!p && v
                ? `Tiếp theo: ${v.name}. Bấm Bắt đầu khi sẵn sàng.`
                : "Tự chuyển video tiếp theo sau khi phát và xử lý AI hoàn tất."}
            </p>
          </div>
        </section>
        <aside className="panel camera-progress-panel">
          <div className="panel-head">
            <h2>Tiến độ Streaming</h2>
            {previous && <Tag>Lượt trước</Tag>}
          </div>
          <div className="panel-body">
            <div className="camera-progress-grid">
              {[
                ["Tiến độ phát video", run?.elapsed || 0],
                ["Tiến độ xử lý AI", run?.ai ?? run?.indexed ?? 0],
              ].map(([label, value]) => (
                <div key={label}>
                  <div className="small muted">{label}</div>
                  <div className="progress-number">
                    <strong>{time(Number(value))}</strong>
                    <span className="small muted"> / {time(duration)}</span>
                  </div>
                  <Progress
                    value={duration ? (Number(value) / duration) * 100 : 0}
                  />
                </div>
              ))}
            </div>
            <dl className="camera-facts">
              <div>
                <dt>Khung hình đã xử lý</dt>
                <dd>
                  {stageFrames(run, "ai", c.fps)?.toLocaleString("vi-VN") ?? "—"}
                </dd>
              </div>
              <div>
                <dt>Bắt đầu streaming</dt>
                <dd>{run?.startAt ? date(run.startAt, true) : "Chưa bắt đầu"}</dd>
              </div>
              <div>
                <dt>Khung hình đã xác nhận xử lý (mọi lượt của camera)</dt>
                <dd>{databaseFrames(s, c.id).toLocaleString("vi-VN")}</dd>
              </div>
              <div>
                <dt>Lấy mẫu cho AI</dt>
                <dd>{c.fps} ảnh/giây</dd>
              </div>
            </dl>
            <p className="section-note small">
              Chỉ khung hình đã xử lý và lập chỉ mục mới tham gia tra cứu. Video
              chờ phát chưa tạo dữ liệu.
            </p>
          </div>
        </aside>
      </div>
      <div className="panel camera-pipeline section-gap">
        <div className="panel-body">
          <div className="row space-between">
            <strong>Pipeline Streaming mô phỏng</strong>
            <span className="small muted">
              {s.monitor
                ? "Cập nhật mỗi giây từ Kafka, Spark, AI và Vector DB"
                : "Cập nhật mỗi giây · Chưa kết nối dịch vụ thật"}
            </span>
          </div>
          <Pipeline camera={c} />
        </div>
      </div>
    </>
  );
}
