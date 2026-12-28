import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { useTrafficLens } from "../hooks/useTrafficLens";
import { service } from "../services";
import { activeRun, databaseFrames, queue } from "../services/selectors";
import { searchCamera } from "../services/searchNavigation";
import { useFeedback } from "../app/Feedback";
import { useCameraDialogs } from "../components/camera/CameraDialogs";
import { useSearchHistory } from "../components/search/HistoryDrawer";
import { CameraBadge } from "../components/camera/CameraControls";
import { Scene } from "../components/Scene";
import {
  Button,
  Icon,
  PageHead,
  Panel,
  Progress,
} from "../components/ui/primitives";
import type { IconName } from "../components/ui/primitives";
import { date, time } from "../utils/format";
export default function OverviewPage() {
  const s = useTrafficLens(),
    navigate = useNavigate(),
    d = useCameraDialogs(),
    ui = useFeedback(),
    history = useSearchHistory(),
    [question, setQuestion] = useState("");
  const upload = () => {
      navigate("/manage/videos");
      d.upload();
    },
    quick = () =>
      void ui.attempt(
        async () => {
          await service.command({
            type: "search.update",
            patch: { mode: "text", query: question.trim() || "xe tải màu trắng" },
          });
          await service.command({ type: "search.execute", history: true });
          navigate("/search");
        },
        undefined,
        false,
      );
  const stats: [string, React.ReactNode, IconName, string][] = [
    [
      "Camera đang phát",
      <>
        {s.cameras.filter((c) => c.state === "playing").length}
        <small>/ {s.cameras.length}</small>
      </>,
      "camera",
      "Các nguồn mô phỏng độc lập",
    ],
    [
      "Video trong kho",
      s.sources.length,
      "video",
      "Tải lên để tạo nguồn dữ liệu",
    ],
    [
      "Khung hình đã xử lý",
      databaseFrames(s).toLocaleString("vi-VN"),
      "grid",
      s.monitor ? "Khung hình đã xác nhận xử lý" : "Tiến độ xử lý mẫu trong phiên",
    ],
    ["Kết quả đã lưu", s.saved.length, "bookmark", "Các đoạn bạn muốn xem lại"],
  ];
  return (
    <>
      <PageHead
        title="Mọi góc quay, một nơi tra cứu."
        subtitle="Quản lý video, theo dõi camera giả lập và tìm lại những cảnh bạn cần."
        eyebrow="TỔNG QUAN"
        actions={
          <>
            <Button onClick={upload}>
              <Icon name="upload" />
              Thêm video nguồn
            </Button>
            <Button variant="primary" onClick={() => navigate("/search")}>
              <Icon name="search" />
              Tra cứu video
            </Button>
          </>
        }
      />
      <div className="stats-grid">
        {stats.map(([label, value, icon, meta]) => (
          <div className="stat-card" key={label}>
            <div className="stat-label">
              <span>{label}</span>
              <Icon name={icon} />
            </div>
            <div className="stat-number">{value}</div>
            <div className="stat-meta">{meta}</div>
          </div>
        ))}
      </div>
      <section className="overview-quick">
        <div>
          <span className="eyebrow">TÌM KIẾM BẰNG MÔ TẢ</span>
          <h2>Bạn đang tìm cảnh nào?</h2>
          <p>Thử mô tả phương tiện hoặc khung cảnh trong video.</p>
        </div>
        <form
          className="quick-input"
          onSubmit={(e) => {
            e.preventDefault();
            quick();
          }}
        >
          <Icon name="search" />
          <input
            type="text"
            className="quick-query"
            aria-label="Mô tả cảnh cần tìm"
            placeholder="Xe tải màu trắng đi qua giao lộ"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
          />
          <Button variant="primary" type="submit">
            Thử tìm kiếm
          </Button>
        </form>
      </section>
      <div className="section-head">
        <div>
          <h2>Camera giả lập</h2>
          <p className="muted">
            Cùng lúc nhiều camera, mỗi camera một video đang phát.
          </p>
        </div>
        <Button variant="ghost" onClick={() => navigate("/manage/cameras")}>
          Xem tất cả camera
        </Button>
      </div>
      <div className="grid cards-3">
        {s.cameras.slice(0, 3).map((c) => {
          const p = activeRun(c) || queue(c)[0] || c.playlist.at(-1),
            src = p && s.sources.find((v) => v.id === p.sourceId);
          return (
            <article className="camera-overview-card" key={c.id}>
              <div className="camera-card-head">
                <div>
                  <span className="small muted">{c.id}</span>
                  <h3>{c.name}</h3>
                </div>
                <CameraBadge camera={c} />
              </div>
              <div className="overview-camera-media">
                <Scene scene={src?.scene} />
                <span className="media-overlay">
                  {src?.name || "Chưa có video"}
                </span>
              </div>
              <div className="camera-card-body">
                <div className="row space-between">
                  <span className="small muted">
                    Đã phát {time(p?.elapsed)}
                  </span>
                  <span className="small muted">
                    {queue(c).length} video chờ
                  </span>
                </div>
                <Progress
                  value={src && p ? (p.elapsed / src.duration) * 100 : 0}
                />
                <div className="actions">
                  <Button
                    variant="secondary small"
                    onClick={() => navigate(`/camera/${c.id}`)}
                  >
                    Xem camera
                  </Button>
                  <Button
                    variant="ghost small"
                    onClick={() =>
                      void ui.attempt(
                        async () => {
                          await searchCamera(c.id);
                          navigate("/search");
                        },
                        undefined,
                        false,
                      )
                    }
                  >
                    Tra cứu
                  </Button>
                </div>
              </div>
            </article>
          );
        })}
      </div>
      <div className="grid dashboard-grid section-gap">
        <Panel title="Bắt đầu với dữ liệu của bạn">
          {[
            [
              "Thêm video vào kho nguồn",
              "MP4 là dữ liệu đầu vào, chưa phải kết quả tìm kiếm.",
              "upload",
              upload,
            ],
            [
              "Gán video và bắt đầu camera",
              "Danh sách phát chạy tuần tự ở tốc độ mô phỏng 1×.",
              "camera",
              () => navigate("/manage/cameras"),
            ],
            [
              "Tra cứu dữ liệu đã xử lý",
              "Xem đúng thời điểm, rồi lưu những đoạn cần thiết.",
              "search",
              () => navigate("/search"),
            ],
          ].map(([title, text, icon, fn], i) => (
            <div className="onboarding-step" key={String(title)}>
              <span>{i + 1}</span>
              <div>
                <strong>{String(title)}</strong>
                <p>{String(text)}</p>
              </div>
              <Button
                variant="ghost icon-btn"
                aria-label={String(title)}
                onClick={fn as () => void}
              >
                <Icon name={icon as IconName} />
              </Button>
            </div>
          ))}
        </Panel>
        <Panel
          title="Tìm kiếm gần đây"
          actions={
            <Button
              variant="ghost small"
              onClick={() => {
                navigate("/search");
                history.open();
              }}
            >
              Xem lịch sử
            </Button>
          }
        >
          {s.history.slice(0, 3).map((h) => (
            <div className="list-row" key={h.id}>
              <span className="list-icon">
                <Icon name={h.mode === "image" ? "image" : "clock"} />
              </span>
              <div>
                <strong>
                  {h.mode === "image"
                    ? h.imageName || "Ảnh tham chiếu"
                    : h.query}
                </strong>
                <small className="muted">
                  {h.camera === "all" ? "Tất cả camera" : h.camera} ·{" "}
                  {date(h.time)}
                </small>
              </div>
              <Button variant="ghost small" onClick={() => history.use(h)}>
                Dùng lại
              </Button>
            </div>
          ))}
        </Panel>
      </div>
    </>
  );
}
