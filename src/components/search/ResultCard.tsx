import { useNavigate } from "react-router-dom";
import type { SearchResult } from "../../types";
import { useTrafficLens } from "../../hooks/useTrafficLens";
import { service } from "../../services";
import { useFeedback } from "../../app/Feedback";
import { date, time } from "../../utils/format";
import { ResultMedia } from "./ResultMedia";
import { Button, Icon } from "../ui/primitives";
import { useBookmarkActions } from "./BookmarkActions";
export function ResultCard({
  result: r,
  saved = false,
  collection = "all",
}: {
  result: SearchResult;
  saved?: boolean;
  collection?: string;
}) {
  const s = useTrafficLens(),
    v = s.sources.find((v) => v.id === r.sourceId),
    m = s.saved.find((m) => m.id === r.id),
    actions = useBookmarkActions(),
    ui = useFeedback(),
    navigate = useNavigate();
  const open = () =>
    navigate(`/result/${r.id}`, {
      state: { returnTo: saved ? "/saved" : "/search" },
    });
  return (
    <article className="result-card">
      <button
        className="result-image"
        onClick={open}
        aria-label={`Xem video ${r.title} tại ${r.cameraId}`}
      >
        <ResultMedia result={r} scene={v?.scene} label="" />
        <span className="camera-chip">
          <Icon name="camera" />
          {r.cameraId}
        </span>
        <span className="time-chip">{time(r.offset)}</span>
        <span className="hover-play">
          <Icon name="play" />
        </span>
      </button>
      <div className="result-body">
        <div className="result-meta">
          <span>{date(r.time)}</span>
          <span className="score" title="Điểm khớp của truy vấn">
            {r.pixelMse !== undefined
              ? "MSE " + r.pixelMse.toFixed(1)
              : (r.videoScore ?? r.score).toFixed(3)}
          </span>
        </div>
        <h3>{r.title}</h3>
        {r.nextOffset !== undefined && (
          <p className="small">Cảnh tiếp theo lúc {time(r.nextOffset)}</p>
        )}
        {r.alignmentStart !== undefined && (
          <p className="small">
            Clip bắt đầu tại {r.alignmentStart.toFixed(2)} s · MSE{" "}
            {r.alignmentError?.toFixed(1)}
          </p>
        )}
        <p className="muted small source-filename">{v?.name}</p>
        {saved && m?.note && <p className="note">{m.note}</p>}
        <div className="result-actions">
          <Button variant="secondary small" onClick={open}>
            Xem video
          </Button>
          <Button
            variant="ghost small"
            aria-label={`${m ? "Bỏ lưu" : "Lưu"} kết quả ${r.title}`}
            onClick={() => actions.toggle(r.id)}
          >
            <Icon name={m ? "check" : "bookmark"} />
            {m ? "Đã lưu" : "Lưu"}
          </Button>
        </div>
        {saved && (
          <div className="saved-card-tools">
            <Button
              variant="ghost small"
              onClick={() => actions.collections(r.id)}
            >
              <Icon name="folder" />
              <span>Thêm vào bộ sưu tập</span>
            </Button>
            <Button variant="ghost small" onClick={() => actions.note(r.id)}>
              <Icon name="edit" />
              <span>Ghi chú</span>
            </Button>
            {collection !== "all" && m && (
              <Button
                variant="ghost small"
                onClick={() =>
                  void ui.attempt(
                    () =>
                      service.command({
                        type: "saved.collections",
                        id: r.id,
                        collectionIds: m.collectionIds.filter(
                          (id) => id !== collection,
                        ),
                      }),
                    "Đã bỏ khỏi nhóm. Kết quả vẫn ở Tất cả đã lưu.",
                    false,
                  )
                }
              >
                Bỏ khỏi bộ sưu tập
              </Button>
            )}
          </div>
        )}
      </div>
    </article>
  );
}
