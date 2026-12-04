import { useState } from "react";
import { useTrafficLens } from "../hooks/useTrafficLens";
import { useFeedback } from "../app/Feedback";
import { pipelineNodes, demoLogs } from "../data/monitor";
import { PipelineChart } from "../components/PipelineChart";
import { LiveRateChart } from "../components/LiveRateChart";
import {
  Button,
  Icon,
  PageHead,
  Panel,
  Tag,
} from "../components/ui/primitives";
const nodeTag = {
  ok: ["green", "Đang hoạt động"],
  idle: ["blue", "Sẵn sàng"],
  down: ["red", "Mất kết nối"],
} as const;
export default function MonitorPage() {
  const s = useTrafficLens(),
    live = s.monitor,
    ui = useFeedback(),
    [level, setLevel] = useState("all"),
    playing = s.cameras.filter((c) => c.state === "playing").length,
    lag = s.cameras.reduce(
      (n, c) =>
        n +
        c.playlist
          .filter((p) => p.mode !== "offline")
          .reduce((m, p) => m + Math.floor((p.elapsed - p.indexed) * c.fps), 0),
      0,
    );
  return (
    <>
      <PageHead
        title="Theo dõi pipeline xử lý."
        subtitle={
          live
            ? "Màn hình kỹ thuật dành cho phần đánh giá đồ án. Chỉ số đo trực tiếp từ pipeline."
            : "Màn hình kỹ thuật dành cho phần đánh giá đồ án. Các chỉ số hiện tại là dữ liệu mô phỏng."
        }
        eyebrow="GIÁM SÁT HỆ THỐNG"
        actions={
          <Button
            onClick={() =>
              ui.toast(
                live
                  ? "Chỉ số được cập nhật tự động mỗi giây từ backend."
                  : "Đã cập nhật chỉ số mô phỏng trong phiên.",
              )
            }
          >
            <Icon name="refresh" />
            Làm mới chỉ số
          </Button>
        }
      />
      <div className="notice">
        <Icon name="info" />
        <span>
          {live
            ? `Đã lập chỉ mục ${live.tracksIndexed.toLocaleString("vi-VN")} phương tiện. Tốc độ tính theo khung hình/giây trong từng 10 giây.`
            : "Bản mẫu chưa gọi các dịch vụ thật. Biểu đồ và độ trễ phía dưới là mẫu giao diện; không phải kết quả đo thực nghiệm."}
        </span>
      </div>
      <div className="stats-grid section-gap">
        {[
          ["Nguồn đang phát", playing, "Camera mô phỏng"],
          ["Khung hình chờ xử lý", lag, "Tiến độ mẫu trong phiên"],
          live
            ? [
                "Độ trễ lập chỉ mục",
                live.indexLatencySeconds === null
                  ? "—"
                  : `${live.indexLatencySeconds.toLocaleString("vi-VN")} giây`,
                "Trung bình đo được",
              ]
            : ["Độ trễ lập chỉ mục", "3 giây", "Giá trị mô phỏng"],
          live
            ? [
                "Độ trễ tìm kiếm",
                live.searchLatencyMs === null
                  ? "—"
                  : `${live.searchLatencyMs.toLocaleString("vi-VN")} ms`,
                "Trung bình đo được",
              ]
            : ["Độ trễ tìm kiếm", "1,2 giây", "Giá trị minh họa"],
        ].map(([label, value, meta]) => (
          <div className="stat-card" key={label}>
            <span className="stat-label">{label}</span>
            <div className="stat-number">{value}</div>
            <span className="stat-meta">{meta}</span>
          </div>
        ))}
      </div>
      <Panel title="Các thành phần của pipeline">
        <div className="pipeline-grid">
          {live
            ? live.nodes.map((node) => (
                <div className="pipeline-node" key={node.name}>
                  <Icon name="activity" />
                  <strong>{node.name}</strong>
                  <span>{node.description}</span>
                  <Tag tone={nodeTag[node.status][0]}>
                    {nodeTag[node.status][1]}
                  </Tag>
                </div>
              ))
            : pipelineNodes.map(([name, description]) => (
                <div className="pipeline-node" key={name}>
                  <Icon name="activity" />
                  <strong>{name}</strong>
                  <span>{description}</span>
                  <Tag>Chưa kết nối</Tag>
                </div>
              ))}
        </div>
      </Panel>
      <div className="grid dashboard-grid section-gap">
        <Panel title="Tốc độ tiếp nhận và xử lý">
          <div className="chart-legend">
            <span>
              <i />
              Tiếp nhận
            </span>
            <span>
              <i className="secondary" />
              Đã xử lý
            </span>
            <small>
              Khung hình/giây · {live ? "Đo trực tiếp" : "Minh họa"}
            </small>
          </div>
          {live ? (
            <LiveRateChart
              labels={live.rateLabels}
              ingest={live.ingestRate}
              processed={live.processRate}
            />
          ) : (
            <PipelineChart />
          )}
        </Panel>
        <Panel title="Hiểu các chỉ số">
          <dl className="metric-explanation">
            {[
              [
                "Độ trễ lập chỉ mục",
                "Từ khi camera gửi dữ liệu đến khi phần dữ liệu đó tìm kiếm được.",
              ],
              [
                "Khung hình chờ xử lý",
                "Phần đã gửi vào pipeline nhưng chưa hoàn tất xử lý.",
              ],
              [
                "Độ trễ tìm kiếm",
                "Từ lúc bấm Tìm kiếm đến lúc nhận danh sách kết quả.",
              ],
            ].map(([label, text]) => (
              <div key={label}>
                <dt>{label}</dt>
                <dd>{text}</dd>
              </div>
            ))}
          </dl>
        </Panel>
      </div>
      <div className="section-gap">
        <Panel title="Nhật ký xử lý">
          <div className="toolbar">
            <label className="field inline-field">
              <span>Mức độ</span>
              <select value={level} onChange={(e) => setLevel(e.target.value)}>
                <option value="all">Tất cả</option>
                <option value="info">Thông tin</option>
                <option value="error">Lỗi</option>
              </select>
            </label>
            <span className="muted small">
              {live
                ? "Nhật ký mới nhất từ các thành phần pipeline."
                : "Các dòng mẫu để thiết kế giao diện."}
            </span>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  {["Thời gian", "Thành phần", "Mức độ", "Nội dung mẫu"].map(
                    (x) => (
                      <th key={x}>{x}</th>
                    ),
                  )}
                </tr>
              </thead>
              <tbody>
                {(live ? live.logs : demoLogs)
                  .filter((l) => level === "all" || l.level === level)
                  .map((l, i) => (
                    <tr key={`${l.time}-${i}`}>
                      <td>{l.time}</td>
                      <td>{l.component}</td>
                      <td>
                        <Tag tone={l.level === "info" ? "blue" : "red"}>
                          {l.level === "info" ? "Thông tin" : "Lỗi"}
                        </Tag>
                      </td>
                      <td>{l.message}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        </Panel>
      </div>
    </>
  );
}
