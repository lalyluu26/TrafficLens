import type { Camera, PlaybackRun } from "../../types";
import { activeRun, stageFrames, pipelineStatus, queue } from "../../services/selectors";
export function DatabaseProgress({ run }: { run: PlaybackRun }) {
  const db = run.database;
  if (!db) return <small>Chưa có thống kê track</small>;
  return <>
    <strong>{db.saved.toLocaleString("vi-VN")} track đã lưu</strong>
    <small>{db.aggregating} đang tổng hợp · {db.pending} chờ lưu · {db.failed} lưu thất bại</small>
    {db.error && <small className="danger-text">{db.error}</small>}
  </>;
}
export function Pipeline({ camera }: { camera: Camera }) {
  const p = activeRun(camera) || queue(camera)[0] || [...camera.playlist].reverse().find((run) => run.mode === "streaming" && run.status === "played");
  const counters = p?.frameStatistics;
  return <>
    <p role="status">{pipelineStatus(p)}</p>
    {counters ? <dl className="camera-facts">
      <div><dt>Frame duy nhất Kafka xác nhận</dt><dd>{counters.unique}</dd></div>
      <div><dt>Bản tin ảnh Kafka xác nhận</dt><dd>{counters.sent}</dd></div>
      <div><dt>Frame gửi trùng đã xác nhận</dt><dd>{counters.duplicates}</dd></div>
      <div><dt>Bản tin replay phục hồi đã xác nhận</dt><dd>{counters.replayed}</dd></div>
      <div><dt>Lần gửi ảnh / chưa xác nhận</dt><dd>{counters.sendAttempts} / {counters.unconfirmed}</dd></div>
      <div><dt>Spark nhận: bản tin / frame duy nhất / trùng</dt><dd>{counters.spark.received} / {counters.spark.unique} / {counters.spark.duplicates}</dd></div>
    </dl> : <p className="small muted">{p?.status === "waiting" ? "Chưa gửi ảnh; các bộ đếm sẽ có sau khi Play." : "Lượt cũ chưa có số liệu bản tin gửi/trùng/replay; không suy ra bằng 0."}</p>}
    <small>Không tính bản tin kết thúc vào số ảnh. Replay có thể trùng hoặc là gửi lại một lần gửi trước chưa được xác nhận.</small>
    <div className="camera-pipeline-stages">
      {(["camera", "kafka", "spark", "ai"] as const).map((stage) => {
        const frames = stageFrames(p, stage, camera.fps);
        const error = p?.progress?.[stage]?.error;
        return <div className="camera-pipeline-stage" key={stage}>
          <span>{{ camera: "Camera", kafka: "Kafka", spark: "Spark", ai: "AI" }[stage]}</span>
          <strong>{frames?.toLocaleString("vi-VN") ?? "—"}</strong>
          <small>{p?.progress ? (stage === "spark" ? "frame đã tiếp nhận" : "frame duy nhất thành công") : "khung hình mô phỏng"}</small>
          {error && <small className="danger-text">{error}</small>}
        </div>;
      })}
      <div className="camera-pipeline-stage">
        <span>Database</span>
        {p?.progress ? <>
          <DatabaseProgress run={p} />
          {p.progress.indexed?.error && !p.database?.error && <small className="danger-text">{p.progress.indexed.error}</small>}
        </> : <>
          <strong>{stageFrames(p, "indexed", camera.fps)?.toLocaleString("vi-VN") ?? "—"}</strong>
          <small>khung hình mô phỏng</small>
        </>}
      </div>
    </div>
    <small>Spark checkpoint: {p?.progress?.committed ? (p.progress.committed.error || (p.progress.committed.finished ? "Đã xác nhận" : "Chưa xác nhận hoàn tất")) : "Chưa có số liệu cho lượt cũ"}</small>
  </>;
}
