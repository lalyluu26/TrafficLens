import { useState } from "react";
import { useTrafficLens } from "../hooks/useTrafficLens";
import { demoMode, service } from "../services";
import { bytes, date, norm, time } from "../utils/format";
import { useCameraDialogs } from "../components/camera/CameraDialogs";
import { Button, Empty, Icon, Tag } from "../components/ui/primitives";
import { SourceThumbnail } from "../components/camera/SourceThumbnail";
export default function SourcesPage() {
  const s = useTrafficLens(),
    d = useCameraDialogs(),
    [filter, setFilter] = useState(""),
    list = s.sources.filter((v) => norm(v.name).includes(norm(filter)));
  return (
    <section className="panel">
      <div className="panel-head">
        <div>
          <h2>Kho video nguồn</h2>
          <p className="muted">
            Tải file lên một lần, chọn video và camera để phân tích.
          </p>
        </div>
        <Button variant="primary" onClick={d.upload}>
          Tải video lên
        </Button>
      </div>
      <div className="toolbar">
        <label className="search-input source-search">
          <Icon name="search" />
          <input
            type="search"
            placeholder="Tìm theo tên video"
            aria-label="Tìm theo tên video"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
          />
        </label>
        <span className="muted small">{list.length} video</span>
      </div>
      <div className="section-note">
        <span>
          <Icon name="info" />
        </span>
        <p>
          {s.streamingEnabled === false ? "Phân tích toàn bộ video đã lưu trước khi tra cứu kết quả." :
            "Một file nguồn dùng chung cho Offline và Streaming. Offline xử lý toàn bộ trước khi tra cứu; Streaming chỉ tra cứu phần đã lập chỉ mục."}
          {demoMode &&
            " Mọi tiến độ và kết quả AI trong bản mẫu đều là mô phỏng."}
        </p>
      </div>
      {list.length ? (
        <div className="table-wrap">
          <table className="data-table source-table">
            <thead>
              <tr>
                {[
                  "Video nguồn",
                  "Thời lượng",
                  "Dung lượng",
                  "Đã gán cho",
                  "Thao tác",
                ].map((x) => (
                  <th key={x}>{x}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {list.map((v) => {
                const cams = s.cameras.filter((c) =>
                    c.playlist.some((p) => p.sourceId === v.id),
                  ),
                  reason = cams.length
                    ? "Video còn được tham chiếu. Chỉ xóa video chưa sử dụng."
                    : "";
                return (
                  <tr key={v.id}>
                    <td>
                      <div className="source-cell">
                        <div className="source-thumb">
                          <SourceThumbnail source={v} />
                        </div>
                        <div className="source-meta">
                          <strong>{v.name}</strong>
                          <span className="small muted">
                            {v.local ? "Tệp bạn chọn" : "Video minh họa"} ·{" "}
                            {date(v.createdAt, true)}
                          </span>
                          {!v.available && (
                            <Tag tone="amber">Cần chọn lại file</Tag>
                          )}
                        </div>
                      </div>
                    </td>
                    <td className="nowrap">{time(v.duration)}</td>
                    <td className="nowrap">{bytes(v.size)}</td>
                    <td>
                      <span className="small">
                        {cams.map((c) => c.id).join(", ") || "Chưa gán"}
                      </span>
                    </td>
                    <td>
                      <div
                        className="source-actions"
                        role="group"
                        aria-label={`Thao tác với ${v.name}`}
                      >
                        <div className="source-action-group">
                          {!v.available && v.local ? (
                            <Button
                              className="source-reselect"
                              onClick={() => d.reselect(v)}
                            >
                              <Icon name="refresh" />
                              Chọn lại file
                            </Button>
                          ) : (
                            <>
                              <Button onClick={() => d.assign(v, "offline")}>
                                <Icon name="spark" />
                                Xử lý Offline
                              </Button>
                              {s.streamingEnabled !== false && <Button
                                title="Thêm vào hàng chờ Streaming"
                                aria-label="Thêm Streaming vào hàng chờ"
                                onClick={() => d.assign(v, "streaming")}
                              >
                                <Icon name="plus" />
                                Thêm Streaming
                              </Button>}
                            </>
                          )}
                        </div>
                        <div className="source-action-group source-action-secondary">
                          <Button
                            variant="ghost"
                            disabled={!v.available}
                            onClick={() => d.preview(v)}
                          >
                            <Icon name="eye" />
                            Xem trước
                          </Button>
                          <Button
                            variant="ghost danger-text"
                            disabled={!!reason}
                            title={reason}
                            onClick={() =>
                              d.confirm(
                                "Xóa video nguồn",
                                <>
                                  <p>
                                    Xóa <strong>{v.name}</strong> khỏi kho
                                    nguồn?
                                  </p>
                                  <p>
                                    Chỉ xóa dữ liệu bản mẫu; không xóa file trên
                                    máy.
                                  </p>
                                </>,
                                () =>
                                  service.command({
                                    type: "video.delete",
                                    id: v.id,
                                  }),
                                "Xóa video",
                              )
                            }
                          >
                            <Icon name="trash" />
                            Xóa video
                          </Button>
                        </div>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : (
        <Empty
          title={
            s.sources.length ? "Không có video phù hợp" : "Kho video đang trống"
          }
        >
          <p>Thử tên khác hoặc tải video MP4 để bắt đầu.</p>
          <Button variant="primary" onClick={d.upload}>
            Tải video lên
          </Button>
        </Empty>
      )}
    </section>
  );
}
