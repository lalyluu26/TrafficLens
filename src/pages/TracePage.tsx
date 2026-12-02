import { useNavigate } from "react-router-dom";
import { useTrafficLens } from "../hooks/useTrafficLens";
import { service } from "../services";
import { getResults } from "../services/selectors";
import { useFeedback } from "../app/Feedback";
import { date, time } from "../utils/format";
import { traceMethodLabels } from "../data/labels";
import { ResultMedia } from "../components/search/ResultMedia";
import {
  Button,
  Empty,
  Icon,
  PageHead,
  Tag,
} from "../components/ui/primitives";
/** Cross-camera journey of one vehicle (backend mode). */
export default function TracePage() {
  const s = useTrafficLens(),
    navigate = useNavigate(),
    ui = useFeedback(),
    trace = s.trace,
    results = getResults(s);
  if (!trace)
    return (
      <>
        <PageHead
          title="Truy vết phương tiện qua nhiều camera."
          eyebrow="TRUY VẾT"
          subtitle="Chọn một kết quả rồi bấm Truy vết, hoặc hỏi dạng “… rồi đi đâu?” ở Tra cứu."
        />
        <section className="panel">
          <Empty title="Chưa có lộ trình">
            <p>
              Truy vết cần backend TrafficLens (VITE_SERVICE_MODE=api) và dữ
              liệu đã lập chỉ mục.
            </p>
            <Button variant="primary" onClick={() => navigate("/search")}>
              Mở Tra cứu
            </Button>
          </Empty>
        </section>
      </>
    );
  const seed = results.find((r) => r.id === trace.seedId);
  return (
    <>
      <PageHead
        title={seed ? `Lộ trình: ${seed.title}` : "Lộ trình phương tiện"}
        eyebrow="TRUY VẾT"
        subtitle={trace.query || trace.note}
        actions={
          <Button
            onClick={() =>
              void ui.attempt(
                () => service.command({ type: "trace.clear" }),
                "Đã xóa lộ trình.",
                false,
              )
            }
          >
            <Icon name="x" />
            Xóa lộ trình
          </Button>
        }
      />
      <div className="notice">
        <Icon name="info" />
        <span>
          {trace.note} Kết quả kèm điểm tin cậy để người dùng tự thẩm định; hệ
          thống chỉ hỗ trợ tra cứu.
        </span>
      </div>
      <div className="row section-gap">
        <Tag tone={trace.status === "done" ? "green" : "amber"}>
          {trace.steps.length} lần xuất hiện ·{" "}
          {new Set(trace.steps.map((step) => step.cameraId)).size} camera
        </Tag>
      </div>
      <div className="grid cards-3 results-grid section-gap">
        {trace.steps.map((step, index) => {
          const r = results.find((x) => x.id === step.resultId);
          return (
            <article className="result-card" key={step.resultId}>
              <button
                className="result-image"
                onClick={() =>
                  navigate(`/result/${step.resultId}`, {
                    state: { returnTo: "/trace" },
                  })
                }
                aria-label={`Xem lần xuất hiện ${index + 1} tại ${step.cameraId}`}
              >
                <ResultMedia
                  result={{
                    thumbnailUrl: step.thumbnailUrl,
                    title: r?.title || step.cameraName,
                  }}
                />
                <span className="camera-chip">
                  <Icon name="camera" />
                  {step.cameraId}
                </span>
                <span className="time-chip">{time(step.offset)}</span>
              </button>
              <div className="result-body">
                <div className="result-meta">
                  <span>
                    #{index + 1} · {date(step.time, true)}
                  </span>
                  <span
                    className="score"
                    title="Điểm liên kết, không phải xác suất"
                  >
                    {step.score.toFixed(2)}
                  </span>
                </div>
                <h3>{step.cameraName}</h3>
                <p className="muted small">
                  {traceMethodLabels[step.method] || step.method}
                  {r?.plate ? ` · ${r.plate}` : ""}
                </p>
              </div>
            </article>
          );
        })}
      </div>
    </>
  );
}
