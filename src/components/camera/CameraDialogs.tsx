import { useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import type {
  Camera,
  PlaybackRun,
  ProcessingMode,
  SourceVideo,
} from "../../types";
import { useTrafficLens } from "../../hooks/useTrafficLens";
import { service } from "../../services";
import { reprocessReason, resetReason } from "../../services/selectors";
import { useFeedback } from "../../app/Feedback";
import { Button, Empty, Field, Icon } from "../ui/primitives";
import { SourceThumbnail } from "./SourceThumbnail";
import { ReviewPlayer } from "./VideoPlayer";
import { bytes, time } from "../../utils/format";
const Cancel = () => {
  const ui = useFeedback();
  return <Button onClick={ui.close}>Hủy</Button>;
};
function CameraForm({ camera }: { camera?: Camera }) {
  const ui = useFeedback(),
    navigate = useNavigate();
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        const d = new FormData(e.currentTarget),
          input = {
            name: String(d.get("name")).trim(),
            location: String(d.get("location")).trim(),
          };
        void ui.attempt(async () => {
          await service.command(
            camera
              ? { type: "camera.update", id: camera.id, input }
              : { type: "camera.create", input },
          );
          if (!camera) {
            const c = service.getSnapshot().cameras.at(-1);
            if (c) navigate(`/camera/${c.id}`);
          }
        }, "Đã lưu thông tin camera.");
      }}
    >
      {camera ? (
        <p className="small muted">Mã {camera.id} được giữ nguyên.</p>
      ) : (
        <p className="muted">
          Tạo nguồn giả lập trước, rồi thêm video từ kho nguồn vào danh sách
          phát.
        </p>
      )}
      <Field label="Tên camera">
        <input
          name="name"
          defaultValue={camera?.name}
          required
          maxLength={80}
          placeholder="Ví dụ: Camera giao lộ A"
        />
      </Field>
      <Field
        label="Vị trí mô phỏng"
        hint="Có thể để trống. Đây là vị trí mô phỏng của nguồn video."
      >
        <input
          name="location"
          defaultValue={camera?.location}
          maxLength={120}
          placeholder="Ví dụ: Giao lộ A"
        />
      </Field>
      <p className="small muted">
        Cấu hình bản đầu: phát 1×, lấy mẫu 1 ảnh/giây. Bạn không cần camera
        thật.
      </p>
      <div className="actions">
        <Cancel />
        <Button type="submit" variant="primary">
          {camera ? "Lưu thay đổi" : "Tạo camera"}
        </Button>
      </div>
    </form>
  );
}
function UploadForm() {
  const ui = useFeedback(),
    ref = useRef<HTMLInputElement>(null),
    [files, setFiles] = useState<File[]>([]),
    [busy, setBusy] = useState(false);
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        setBusy(true);
        void ui
          .attempt(
            () => service.upload(files),
            "Đã thêm video nguồn. Chọn Xử lý Offline hoặc Thêm vào hàng chờ Streaming.",
          )
          .finally(() => setBusy(false));
      }}
    >
      <div className="file-dropzone">
        <Icon name="upload" />
        <h3>Thêm video MP4 từ máy</h3>
        <p>Chọn một hoặc nhiều file làm nguồn cho camera giả lập.</p>
        <Button onClick={() => ref.current?.click()}>Chọn file MP4</Button>
        <input
          type="file"
          ref={ref}
          accept="video/mp4,.mp4"
          multiple
          hidden
          onChange={(e) => {
            const chosen = Array.from(e.target.files || []);
            if (chosen.some((f) => !/\.mp4$/i.test(f.name)))
              ui.toast("Chỉ nhận file MP4.");
            setFiles((old) => [
              ...old,
              ...chosen.filter(
                (f) =>
                  /\.mp4$/i.test(f.name) &&
                  !old.some((x) => x.name === f.name && x.size === f.size),
              ),
            ]);
            e.target.value = "";
          }}
        />
      </div>
      <div className="file-list">
        {files.length ? (
          files.map((file, i) => (
            <div key={`${file.name}-${i}`} className="file-row">
              <div>
                <Icon name="video" />
                <div>
                  <strong>{file.name}</strong>
                  <span className="muted small">{bytes(file.size)}</span>
                </div>
              </div>
              <Button
                variant="ghost danger-text"
                onClick={() => setFiles(files.filter((_, n) => n !== i))}
              >
                Bỏ file
              </Button>
            </div>
          ))
        ) : (
          <p className="muted small upload-empty">Chưa chọn file nào.</p>
        )}
      </div>
      <p className="small muted">
        Trong bản mẫu, file chỉ mở ở trình duyệt này và không được tải lên máy
        chủ. Nếu tải lại trang, bạn cần chọn lại file để xem video.
      </p>
      <div className="actions">
        <Cancel />
        <Button
          variant="primary"
          type="submit"
          disabled={!files.length || busy}
        >
          {busy ? "Đang đọc thông tin video…" : "Thêm vào kho"}
        </Button>
      </div>
    </form>
  );
}
function AssignForm({
  video,
  mode,
}: {
  video: SourceVideo;
  mode: ProcessingMode;
}) {
  const s = useTrafficLens(),
    ui = useFeedback(),
    navigate = useNavigate(),
    offline = mode === "offline";
  const choices = s.cameras.filter(
    (c) =>
      !c.playlist.some(
        (p) =>
          p.sourceId === video.id &&
          (offline ? p.mode === "offline" : p.mode !== "offline"),
      ),
  );
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        const cameraId = String(new FormData(e.currentTarget).get("cameraId"));
        void ui.attempt(
          async () => {
            await service.command(
              offline
                ? { type: "offline.process", cameraId, sourceId: video.id }
                : { type: "queue.add", cameraId, sourceIds: [video.id] },
            );
            if (offline) navigate(`/camera/${cameraId}`);
          },
          offline
            ? "Đang xử lý Offline mô phỏng. Không chạy Streaming."
            : "Đã thêm vào cuối hàng chờ. Chưa bắt đầu phát.",
        );
      }}
    >
      <div className="source-cell modal-source-summary">
        <div className="source-thumb">
          <SourceThumbnail source={video} />
        </div>
        <div>
          <strong>{video.name}</strong>
          <p className="small muted">
            {time(video.duration)} · {bytes(video.size)}
          </p>
        </div>
      </div>
      {choices.length ? (
        <Field label="Chọn camera">
          <select name="cameraId" required>
            {choices.map((c) => (
              <option key={c.id} value={c.id}>
                {c.id} · {c.name}
              </option>
            ))}
          </select>
        </Field>
      ) : (
        <p className="section-note">
          {s.cameras.length
            ? "Video đã có lượt xử lý ở mọi camera. Với Streaming đã hoàn tất, dùng Reset và phát lại."
            : "Tạo camera trước để gán dữ liệu."}
        </p>
      )}
      <p className="small muted">
        {offline
          ? "Xử lý trước toàn bộ video bằng AI mô phỏng, không phát Streaming. Theo dõi tiến độ tại Dữ liệu lịch sử; tra cứu ngay khi hoàn tất."
          : "Chỉ thêm vào cuối hàng chờ; chưa chạy AI và không tự bắt đầu phát."}
      </p>
      <p className="section-note">
        Dùng tham chiếu nguồn, không tạo bản sao file video.
      </p>
      <div className="actions">
        <Cancel />
        <Button type="submit" variant="primary" disabled={!choices.length}>
          {offline ? "Bắt đầu xử lý Offline" : "Thêm vào hàng chờ"}
        </Button>
      </div>
    </form>
  );
}
function VideoPickerForm({
  cameraId,
  mode,
}: {
  cameraId: string;
  mode: ProcessingMode;
}) {
  const s = useTrafficLens(),
    ui = useFeedback(),
    fileInput = useRef<HTMLInputElement>(null),
    uploading = useRef(false),
    [selectedIds, setSelectedIds] = useState<string[]>([]),
    [busy, setBusy] = useState(false),
    [submitting, setSubmitting] = useState(false),
    cam = s.cameras.find((c) => c.id === cameraId),
    offline = mode === "offline";
  const submitLabel = offline
    ? "Bắt đầu xử lý Offline"
    : "Thêm vào danh sách chờ";
  const hasRun = (sourceId: string) =>
    cam?.playlist.some(
      (p) =>
        p.sourceId === sourceId &&
        (offline ? p.mode === "offline" : p.mode !== "offline"),
    );
  const selectable = s.sources.filter((v) => v.available && !hasRun(v.id));
  const selected = selectedIds.filter((id) =>
    selectable.some((v) => v.id === id),
  );
  const uploadFiles = async (chosen: File[]) => {
    if (uploading.current || !chosen.length) return;
    const files = chosen.filter(
      (file, index) =>
        /\.mp4$/i.test(file.name) &&
        chosen.findIndex(
          (other) => other.name === file.name && other.size === file.size,
        ) === index,
    );
    if (chosen.some((file) => !/\.mp4$/i.test(file.name)))
      ui.toast("Chỉ nhận file MP4.");
    if (!files.length) return;

    uploading.current = true;
    setBusy(true);
    try {
      await ui.attempt(
        async () => {
          const existingIds = new Set(
            service.getSnapshot().sources.map((v) => v.id),
          );
          await service.upload(files);
          const uploaded = service
            .getSnapshot()
            .sources.filter(
              (v) =>
                !existingIds.has(v.id) &&
                files.some(
                  (file) => file.name === v.name && file.size === v.size,
                ),
            );
          if (!uploaded.length)
            throw new Error(
              "Chưa tìm thấy video vừa thêm. Vui lòng chọn video trong kho nguồn.",
            );
          setSelectedIds((ids) => [
            ...new Set([...ids, ...uploaded.map((v) => v.id)]),
          ]);
          ui.toast(
            `Đã chọn ${uploaded.length} video từ máy. Bấm ${submitLabel} để hoàn tất.`,
          );
        },
        undefined,
        false,
      );
    } finally {
      uploading.current = false;
      setBusy(false);
    }
  };
  return (
    <form
      aria-busy={busy || submitting}
      onSubmit={(e) => {
        e.preventDefault();
        if (!cam || busy || submitting) return;
        const ids = selected;
        if (!ids.length) {
          ui.toast("Chọn ít nhất một video.");
          return;
        }
        setSubmitting(true);
        void ui
          .attempt(
            async () => {
              if (offline) {
                for (const sourceId of ids) {
                  await service.command({
                    type: "offline.process",
                    cameraId,
                    sourceId,
                  });
                }
              } else {
                await service.command({
                  type: "queue.add",
                  cameraId,
                  sourceIds: ids,
                });
              }
            },
            offline
              ? `Đã bắt đầu xử lý Offline ${ids.length} video.`
              : `Đã thêm ${ids.length} video vào hàng chờ.`,
          )
          .finally(() => setSubmitting(false));
      }}
    >
      <p className="muted">
        {offline
          ? "Chọn video để xử lý Offline. Theo dõi tiến độ tại Dữ liệu lịch sử và tra cứu khi hoàn tất."
          : "Video được nối vào cuối danh sách chờ. Camera đang dừng sẽ không tự bật."}
      </p>
      <div className="queue-local-upload">
        <div>
          <h3>Thêm video mới từ máy</h3>
          <p className="small muted">
            Chọn một hoặc nhiều file MP4. Video sẽ được lưu vào kho nguồn và{" "}
            {offline
              ? "chọn sẵn để xử lý Offline cho camera này."
              : "chọn sẵn để thêm vào hàng chờ này."}
          </p>
        </div>
        <Button
          onClick={() => fileInput.current?.click()}
          disabled={busy || submitting}
        >
          <Icon name="upload" />
          {busy ? "Đang đọc video…" : "Chọn video từ máy"}
        </Button>
        <input
          ref={fileInput}
          type="file"
          accept="video/mp4,.mp4"
          multiple
          hidden
          disabled={busy || submitting}
          aria-label="Chọn video MP4 từ máy"
          onChange={(e) => {
            const files = Array.from(e.target.files || []);
            e.target.value = "";
            void uploadFiles(files);
          }}
        />
      </div>
      <div className="queue-picker-heading">
        <h3>Video trong kho nguồn</h3>
        <span className="small muted" role="status">
          {busy
            ? "Đang đọc thông tin video…"
            : `Đã chọn ${selected.length} video`}
        </span>
      </div>
      <div className="source-picker">
        {s.sources.length ? (
          s.sources.map((v) => {
            const dup = hasRun(v.id);
            return (
              <label
                key={v.id}
                className={`source-option ${dup || !v.available ? "unavailable" : ""}`}
              >
                <input
                  type="checkbox"
                  name="sourceIds"
                  value={v.id}
                  checked={!dup && v.available && selectedIds.includes(v.id)}
                  disabled={dup || !v.available || busy || submitting}
                  onChange={(e) => {
                    const checked = e.target.checked;
                    setSelectedIds((ids) =>
                      checked
                        ? [...ids, v.id]
                        : ids.filter((id) => id !== v.id),
                    );
                  }}
                />
                <div className="source-thumb">
                  <SourceThumbnail source={v} />
                </div>
                <div>
                  <strong>{v.name}</strong>
                  <span className="small muted">
                    {time(v.duration)} ·{" "}
                    {dup
                      ? offline
                        ? "Đã có dữ liệu Offline"
                        : "Đã có lượt Streaming; nếu hoàn tất, dùng Reset và phát lại"
                      : v.available
                        ? bytes(v.size)
                        : "Cần chọn lại file nguồn"}
                  </span>
                </div>
              </label>
            );
          })
        ) : (
          <Empty title="Kho nguồn chưa có video">
            <p>
              {offline
                ? "Chọn video từ máy ở trên để xử lý Offline."
                : "Chọn video từ máy ở trên để thêm vào hàng chờ."}
            </p>
          </Empty>
        )}
      </div>
      <div className="actions">
        <Cancel />
        <Button
          variant="primary"
          type="submit"
          disabled={!cam || !selected.length || busy || submitting}
        >
          {submitting ? "Đang thêm…" : submitLabel}
        </Button>
      </div>
    </form>
  );
}
function ReselectForm({ video }: { video: SourceVideo }) {
  const ui = useFeedback();
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        const file = new FormData(e.currentTarget).get("video");
        if (file instanceof File)
          void ui.attempt(
            () =>
              service.command({ type: "video.reselect", id: video.id, file }),
            "Đã khôi phục nguồn video trong phiên này.",
          );
      }}
    >
      <p>
        Chọn lại file <strong>{video.name}</strong>. Tên và dung lượng phải
        trùng file gốc.
      </p>
      <Field label="File MP4">
        <input type="file" name="video" accept="video/mp4,.mp4" required />
      </Field>
      <div className="actions">
        <Cancel />
        <Button type="submit" variant="primary">
          Khôi phục nguồn
        </Button>
      </div>
    </form>
  );
}
export function useCameraDialogs() {
  const ui = useFeedback();
  return {
    upload: () =>
      ui.open({ title: "Tải video lên", wide: true, body: <UploadForm /> }),
    camera: (camera?: Camera) =>
      ui.open({
        title: camera ? "Sửa thông tin camera" : "Tạo camera",
        body: <CameraForm camera={camera} />,
      }),
    assign: (video: SourceVideo, mode: ProcessingMode) =>
      ui.open({
        title:
          mode === "offline" ? "Xử lý Offline" : "Thêm vào hàng chờ Streaming",
        body: <AssignForm video={video} mode={mode} />,
      }),
    queue: (camera: Camera) =>
      ui.open({
        title: `Thêm video vào ${camera.id}`,
        wide: true,
        body: <VideoPickerForm cameraId={camera.id} mode="streaming" />,
      }),
    offline: (camera: Camera) =>
      ui.open({
        title: `Thêm video Offline vào ${camera.id}`,
        wide: true,
        body: <VideoPickerForm cameraId={camera.id} mode="offline" />,
      }),
    reselect: (video: SourceVideo) =>
      ui.open({
        title: "Chọn lại file video",
        body: <ReselectForm video={video} />,
      }),
    preview: (video: SourceVideo) =>
      ui.open({
        title: "Xem lại video · Không chạy AI",
        wide: true,
        body: (
          <>
            <ReviewPlayer source={video} />
            <h3>{video.name}</h3>
            <p className="muted">
              {time(video.duration)} · {bytes(video.size)}
            </p>
            <p className="notice">
              Chỉ xem lại nguồn, không chạy AI hoặc thêm dữ liệu vào DB.{" "}
              {video.local
                ? "Video thật bạn chọn; kết quả AI vẫn là mô phỏng."
                : "Video mẫu dùng cảnh minh họa có trình phát mô phỏng."}
            </p>
          </>
        ),
        footer: <Button onClick={ui.close}>Đóng</Button>,
      }),
    confirm: (
      title: string,
      body: React.ReactNode,
      fn: () => Promise<void>,
      label = "Xác nhận",
    ) =>
      ui.open({
        title,
        body,
        footer: (
          <>
            <Cancel />
            <Button
              variant="danger"
              onClick={() => void ui.attempt(fn, "Đã thực hiện thao tác.")}
            >
              {label}
            </Button>
          </>
        ),
      }),
    reprocess: (camera: Camera, run: PlaybackRun) => {
      const s = service.getSnapshot(),
        reason = reprocessReason(s, run);
      if (reason) {
        ui.toast(reason);
        return;
      }
      const video = s.sources.find((v) => v.id === run.sourceId),
        stuck = run.status === "processing";
      ui.open({
        title: "Xử lý lại Offline",
        wide: true,
        body: (
          <>
            <p>
              Xử lý lại lượt Offline của <strong>{video?.name}</strong> tại{" "}
              {camera.id}?
            </p>
            <ul className="reset-explanation">
              <li>
                {stuck
                  ? "Lượt đang dừng ở trạng thái Đang xử lý sẽ được chạy lại từ đầu."
                  : `Xóa chỉ mục tìm kiếm (metadata, embedding, ảnh minh chứng) của riêng lượt này (${Math.floor(run.indexed * camera.fps)} khung hình).`}
              </li>
              <li>
                Video được giải mã lại và AI xử lý lại từ đầu với mô hình và quy
                tắc hiện tại (ví dụ: phát hiện người, trạng thái chuyển động).
              </li>
              <li>
                Giữ nguyên file video nguồn, vị trí trong lịch sử, các lượt
                Streaming và dữ liệu của những video khác.
              </li>
              <li>
                Chỉ tra cứu được dữ liệu của lượt này sau khi xử lý xong toàn
                bộ. Cần đủ Camera Simulator, Spark và AI Service đang chạy.
              </li>
              <li>
                Nếu có kết quả đã lưu trong Kho cá nhân hoặc Bộ sưu tập tham
                chiếu lượt này, thao tác bị khóa. Không tự xóa kết quả đã lưu.
              </li>
            </ul>
          </>
        ),
        footer: (
          <>
            <Cancel />
            <Button
              variant="danger"
              onClick={() =>
                void ui.attempt(
                  () =>
                    service.command({
                      type: "offline.reprocess",
                      cameraId: camera.id,
                      runId: run.id,
                    }),
                  "Đã bắt đầu xử lý lại video Offline.",
                )
              }
            >
              Xác nhận xử lý lại
            </Button>
          </>
        ),
      });
    },
    reset: (camera: Camera, run: PlaybackRun) => {
      const s = service.getSnapshot(),
        reason = resetReason(s, run);
      if (reason) {
        ui.toast(reason);
        return;
      }
      const video = s.sources.find((v) => v.id === run.sourceId);
      ui.open({
        title: "Reset và phát lại",
        wide: true,
        body: (
          <>
            <p>
              Reset lượt Streaming của <strong>{video?.name}</strong> tại{" "}
              {camera.id}?
            </p>
            <ul className="reset-explanation">
              <li>
                Xóa embedding và metadata phục vụ tìm kiếm của riêng lượt
                Streaming được chọn ({Math.floor(run.indexed * camera.fps)}{" "}
                khung hình mô phỏng).
              </li>
              <li>
                Giữ nguyên file video nguồn, toàn bộ dữ liệu Offline ban đầu và
                dữ liệu của những video khác.
              </li>
              <li>
                Đưa video về cuối hàng chờ, không bắt đầu phát ngay. Khi đến
                lượt, video được Streaming và AI xử lý lại từ đầu.
              </li>
              <li>
                Số lượng dữ liệu trong DB mô phỏng giảm ngay sau Reset và tăng
                dần khi Streaming lại.
              </li>
              <li>
                Nếu có kết quả đã lưu trong Kho cá nhân hoặc Bộ sưu tập tham
                chiếu lượt này, Reset bị khóa. Không tự xóa kết quả đã lưu.
              </li>
            </ul>
            <p className="section-note">
              Phục vụ kiểm thử, đánh giá và demo pipeline Big Data. Chưa kết nối
              DB hoặc AI thật.
            </p>
          </>
        ),
        footer: (
          <>
            <Cancel />
            <Button
              variant="danger"
              onClick={() =>
                void ui.attempt(
                  () =>
                    service.command({
                      type: "stream.reset",
                      cameraId: camera.id,
                      runId: run.id,
                    }),
                  "Đã Reset lượt chọn và đưa video vào cuối hàng chờ.",
                )
              }
            >
              Xác nhận Reset và đưa vào hàng chờ
            </Button>
          </>
        ),
      });
    },
  };
}
