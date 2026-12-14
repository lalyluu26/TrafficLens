import { useNavigate } from "react-router-dom";
import type { SearchHistory } from "../../types";
import { useTrafficLens } from "../../hooks/useTrafficLens";
import { service } from "../../services";
import { useFeedback } from "../../app/Feedback";
import { date } from "../../utils/format";
import { Button, Empty, Icon, Tag } from "../ui/primitives";
export function useSearchHistory() {
  const ui = useFeedback(),
    navigate = useNavigate();
  return {
    open: () =>
      ui.open({
        title: "Lịch sử tìm kiếm",
        drawer: true,
        body: <HistoryList />,
      }),
    use: (h: SearchHistory) => {
      void ui.attempt(async () => {
        await service.command({
          type: "search.update",
          patch: {
            mode: h.mode,
            query: h.query,
            options: h.options ?? {},
            camera: h.camera,
            date: h.date,
            start: h.start,
            end: h.end,
            referenceId: h.referenceId || null,
            imageName: h.imageName || "",
            executed: false,
          },
        });
        navigate("/search");
      }, "Đã điền lại yêu cầu. Bấm Tìm kiếm để thực hiện.");
    },
  };
}
function HistoryList() {
  const s = useTrafficLens(),
    ui = useFeedback(),
    history = useSearchHistory();
  return (
    <>
      <p className="muted">Lưu yêu cầu đã tìm, không lưu một bản video mới.</p>
      {s.history.length ? (
        s.history.map((h) => (
          <article className="history-item" key={h.id}>
            <div className="row space-between">
              <Tag tone={h.mode === "image" ? "blue" : "gray"}>
                {h.mode === "video"
                  ? "Clip"
                  : h.mode === "image"
                    ? "Hình ảnh"
                    : "Văn bản"}
              </Tag>
              <small className="muted">{date(h.time, true)}</small>
            </div>
            <h3>
              {h.mode !== "text" ? h.imageName || "Ảnh tham chiếu" : h.query}
            </h3>
            <p className="small muted">
              {h.camera === "all" ? "Tất cả camera" : h.camera}
              {h.date && ` · ${h.date}`}
              {h.start && ` · ${h.start}`}
              {h.end && `–${h.end}`}
            </p>
            <div className="actions">
              <Button variant="secondary small" onClick={() => history.use(h)}>
                Dùng lại
              </Button>
              <Button
                variant="ghost small"
                onClick={() =>
                  void ui.attempt(
                    () => service.command({ type: "history.delete", id: h.id }),
                    undefined,
                    false,
                  )
                }
              >
                <Icon name="trash" />
                Xóa lượt tìm
              </Button>
            </div>
          </article>
        ))
      ) : (
        <Empty title="Chưa có lịch sử" />
      )}
      {s.history.length > 0 && (
        <div className="section-gap">
          <Button
            variant="danger small"
            onClick={() =>
              ui.open({
                title: "Xóa lịch sử tìm kiếm",
                body: (
                  <p>
                    Xóa toàn bộ {s.history.length} lượt tìm? Kết quả đã lưu và
                    video nguồn vẫn được giữ.
                  </p>
                ),
                footer: (
                  <>
                    <Button onClick={ui.close}>Hủy</Button>
                    <Button
                      variant="danger"
                      onClick={() =>
                        void ui.attempt(
                          () => service.command({ type: "history.delete" }),
                          "Đã xóa lịch sử tìm kiếm.",
                        )
                      }
                    >
                      Xóa lịch sử
                    </Button>
                  </>
                ),
              })
            }
          >
            Xóa toàn bộ lịch sử
          </Button>
        </div>
      )}
    </>
  );
}
