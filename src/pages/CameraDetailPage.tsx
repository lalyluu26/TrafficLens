import { useNavigate, useParams } from "react-router-dom";
import { useTrafficLens } from "../hooks/useTrafficLens";
import { useCameraDialogs } from "../components/camera/CameraDialogs";
import { useFeedback } from "../app/Feedback";
import { service } from "../services";
import { searchCamera } from "../services/searchNavigation";
import { Button, Empty, PageHead } from "../components/ui/primitives";
import { HistoryTable } from "../components/camera/HistoryTable";
import { StreamingPanel } from "../components/camera/StreamingPanel";
import { QueueTable } from "../components/camera/QueueTable";
export default function CameraDetailPage() {
  const { id } = useParams(),
    s = useTrafficLens(),
    c = s.cameras.find((c) => c.id === id),
    navigate = useNavigate(),
    d = useCameraDialogs(),
    ui = useFeedback();
  if (!c)
    return (
      <Empty title="Không tìm thấy camera">
        <Button onClick={() => navigate("/manage/cameras")}>
          Về danh sách camera
        </Button>
      </Empty>
    );
  return (
    <>
      <div className="detail-back">
        <Button variant="ghost" onClick={() => navigate("/manage/cameras")}>
          Danh sách camera
        </Button>
      </div>
      <PageHead
        title={c.name}
        eyebrow={`${c.id} · Camera giả lập`}
        subtitle={c.location || "Chưa đặt vị trí mô phỏng"}
        actions={
          <>
            <Button onClick={() => d.camera(c)}>Sửa thông tin</Button>
            <Button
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
              Tra cứu camera này
            </Button>
          </>
        }
      />
      <HistoryTable camera={c} />
      {s.streamingEnabled !== false && <><div className="section-gap">
        <StreamingPanel camera={c} />
      </div>
      <QueueTable camera={c} /></>}
      <div className="camera-detail-footer">
        <p className="muted small">
          {s.streamingEnabled === false ? "Chọn Thêm video để phân tích dữ liệu đã lưu." :
            "Reset phục vụ kiểm thử pipeline. File gốc, dữ liệu Offline và các video khác luôn được giữ."}
        </p>
        <Button
          variant="ghost danger-text"
          disabled={c.playlist.length > 0}
          title="Chỉ xóa camera trống, chưa có dữ liệu."
          onClick={() =>
            d.confirm(
              "Xóa camera",
              <p>Xóa camera {c.name}? Kho nguồn vẫn được giữ.</p>,
              async () => {
                await service.command({ type: "camera.delete", id: c.id });
                navigate("/manage/cameras");
              },
              "Xóa camera",
            )
          }
        >
          Xóa camera
        </Button>
      </div>
    </>
  );
}
