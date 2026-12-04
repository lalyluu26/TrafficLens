import type { Camera } from "../../types";
import { useTrafficLens } from "../../hooks/useTrafficLens";
import {
  historyRuns,
  isComplete,
  reprocessReason,
  resetReason,
} from "../../services/selectors";
import { date, time } from "../../utils/format";
import { Button, Empty, Icon, Progress, Tag } from "../ui/primitives";
import { CollapsiblePanel } from "../ui/CollapsiblePanel";
import { useCameraDialogs } from "./CameraDialogs";
export function HistoryTable({ camera: c }: { camera: Camera }) {
  const s = useTrafficLens(),
    d = useCameraDialogs(),
    list = historyRuns(s, c),
    completed = list.filter((p) => isComplete(s, p)).length;
  return (
    <CollapsiblePanel
      className="camera-history"
      title="Dữ liệu lịch sử (Offline)"
      description={`${completed} video hoàn tất · ${list.length - completed} đang xử lý Offline`}
      actions={
        <Button variant="primary" onClick={() => d.offline(c)}>
          Thêm video
        </Button>
      }
    >
      <div className="table-wrap">
        <table className="data-table history-table">
          <thead>
            <tr>
              {[
                "Tên video",
                "Thời lượng",
                "Nguồn xử lý",
                "Thời gian ghi nhận",
                "Trạng thái xử lý",
                "Khung hình đã lập chỉ mục",
                "Thao tác",
              ].map((x) => (
                <th key={x}>{x}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {list.length ? (
              list.map((p) => {
                const v = s.sources.find((v) => v.id === p.sourceId),
                  done = isComplete(s, p),
                  reason =
                    p.mode === "offline"
                      ? reprocessReason(s, p)
                      : resetReason(s, p),
                  percent = v ? (p.indexed / v.duration) * 100 : 0;
                return (
                  <tr key={p.id}>
                    <td>
                      <strong>{v?.name || "Thiếu nguồn"}</strong>
                      <div className="small muted">{p.id}</div>
                    </td>
                    <td>{time(v?.duration)}</td>
                    <td>
                      <Tag tone={p.mode === "offline" ? "blue" : "gray"}>
                        {p.mode === "offline" ? "Offline" : "Streaming"}
                      </Tag>
                    </td>
                    <td className="small">
                      {p.startAt ? date(p.startAt, true) : "—"}
                    </td>
                    <td>
                      <Tag tone={done ? "green" : "amber"}>
                        {done ? "Hoàn tất" : "Đang xử lý Offline"}
                      </Tag>
                      {!done && (
                        <>
                          <Progress value={percent} />
                          <span className="small">
                            {Math.floor(percent)}% · Mô phỏng
                          </span>
                        </>
                      )}
                    </td>
                    <td>
                      {Math.floor(p.indexed * c.fps).toLocaleString("vi-VN")}
                    </td>
                    <td>
                      <div className="queue-controls">
                        <Button
                          variant="ghost"
                          disabled={!v?.available}
                          onClick={() => v && d.preview(v)}
                        >
                          <Icon name="eye" />
                          Xem video
                        </Button>
                        {p.mode === "offline" && (
                          <>
                            <Button
                              variant="ghost danger-text"
                              disabled={!!reason}
                              title={
                                reason ||
                                "Xóa chỉ mục cũ và cho AI xử lý lại video từ đầu"
                              }
                              onClick={() => d.reprocess(c, p)}
                            >
                              <Icon name="refresh" />
                              Xử lý lại
                            </Button>
                            {reason && (
                              <span className="small muted reset-reason">
                                {reason}
                              </span>
                            )}
                          </>
                        )}
                        {p.mode === "streaming" && (
                          <>
                            <Button
                              variant="ghost danger-text"
                              disabled={!!reason}
                              title={reason}
                              onClick={() => d.reset(c, p)}
                            >
                              <Icon name="refresh" />
                              Reset và phát lại
                            </Button>
                            {reason && (
                              <span className="small muted reset-reason">
                                {reason}
                              </span>
                            )}
                          </>
                        )}
                      </div>
                    </td>
                  </tr>
                );
              })
            ) : (
              <tr>
                <td colSpan={7}>
                  <Empty title="Chưa có dữ liệu lịch sử">
                    <p>
                      Xử lý Offline hoặc hoàn tất một lượt Streaming để bổ sung
                      dữ liệu.
                    </p>
                  </Empty>
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </CollapsiblePanel>
  );
}
