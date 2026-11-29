import { useState } from "react";
import { useTrafficLens } from "../hooks/useTrafficLens";
import { useFeedback } from "../app/Feedback";
import { pipelineNodes, demoLogs } from "../data/monitor";
import { PipelineChart } from "../components/PipelineChart";
import {
  Button,
  Icon,
  PageHead,
  Panel,
  Tag,
} from "../components/ui/primitives";
export default function MonitorPage() {
  const s = useTrafficLens(),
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
        subtitle="Màn hình kỹ thuật dành cho phần đánh giá đồ án. Các chỉ số hiện tại là dữ liệu mô phỏng."
        eyebrow="GIÁM SÁT HỆ THỐNG"
        actions={
          <Button
            onClick={() => ui.toast("Đã cập nhật chỉ số mô phỏng trong phiên.")}
          >
            <Icon name="refresh" />
            Làm mới chỉ số
          </Button>
        }
      />
      <div className="notice">
        <Icon name="info" />
        <span>
          Bản mẫu chưa gọi các dịch vụ thật. Biểu đồ và độ trễ phía dưới là mẫu
          giao diện; không phải kết quả đo thực nghiệm.
        </span>
      </div>
      <div className="stats-grid section-gap">
        {[
          ["Nguồn đang phát", playing, "Camera mô phỏng"],
          ["Khung hình chờ xử lý", lag, "Tiến độ mẫu trong phiên"],
          ["Độ trễ lập chỉ mục", "3 giây", "Giá trị mô phỏng"],
          ["Độ trễ tìm kiếm", "1,2 giây", "Giá trị minh họa"],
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
          {pipelineNodes.map(([name, description]) => (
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
            <small>Khung hình/giây · Minh họa</small>
          </div>
          <PipelineChart />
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
              Các dòng mẫu để thiết kế giao diện.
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
                {demoLogs
                  .filter((l) => level === "all" || l.level === level)
                  .map((l) => (
                    <tr key={l.time}>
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
