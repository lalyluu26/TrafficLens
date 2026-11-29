import { useRef, useState } from "react";
import type { DragEvent } from "react";
import type { Camera } from "../../types";
import { queue } from "../../services/selectors";
import { useTrafficLens } from "../../hooks/useTrafficLens";
import { useFeedback } from "../../app/Feedback";
import { service } from "../../services";
import { reorderQueue } from "../../services/reorderQueue";
import type { QueueDropPosition } from "../../services/reorderQueue";
import { time } from "../../utils/format";
import { Button, Empty, Icon, Tag } from "../ui/primitives";
import { CollapsiblePanel } from "../ui/CollapsiblePanel";
import { useCameraDialogs } from "./CameraDialogs";
export function QueueTable({ camera: c }: { camera: Camera }) {
  const s = useTrafficLens(),
    d = useCameraDialogs(),
    ui = useFeedback(),
    list = queue(c);
  const dragSource = useRef<string | null>(null),
    saving = useRef(false),
    [dragId, setDragId] = useState<string | null>(null),
    [dropTarget, setDropTarget] = useState<{
      id: string;
      position: QueueDropPosition;
    } | null>(null),
    [reordering, setReordering] = useState(false);
  const clearDrag = () => {
    dragSource.current = null;
    setDragId(null);
    setDropTarget(null);
  };
  const moveVideo = async (
    runId: string,
    targetId: string,
    position: QueueDropPosition,
  ) => {
    if (saving.current || runId === targetId) return;
    saving.current = true;
    setReordering(true);
    try {
      await ui.attempt(
        () => reorderQueue(service, c.id, runId, targetId, position),
        "Đã cập nhật thứ tự hàng chờ.",
        false,
      );
    } finally {
      saving.current = false;
      setReordering(false);
    }
  };
  const dropPosition = (event: DragEvent<HTMLTableRowElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    return event.clientY < rect.top + rect.height / 2 ? "before" : "after";
  };
  return (
    <CollapsiblePanel
      className="playlist-panel section-gap"
      title="Chờ phát (Queue)"
      description={
        <>
          {list.length} video · Tham chiếu file nguồn, chưa xử lý AI.
          {list.length > 1 && (
            <span className="queue-sort-hint">
              Kéo thả video để đổi thứ tự phát.
            </span>
          )}
        </>
      }
      actions={
        <Button variant="primary" onClick={() => d.queue(c)}>
          Thêm video
        </Button>
      }
    >
      <div className="table-wrap">
        <table className="data-table queue-table" aria-busy={reordering}>
          <thead>
            <tr>
              {[
                "Thứ tự",
                "Tên video",
                "Thời lượng",
                "Trạng thái",
                "Thao tác",
              ].map((x) => (
                <th key={x}>{x}</th>
              ))}
            </tr>
          </thead>
          <tbody
            onDragLeave={(event) => {
              if (
                !event.currentTarget.contains(
                  event.relatedTarget as Node | null,
                )
              )
                setDropTarget(null);
            }}
          >
            {list.length ? (
              list.map((p, i) => {
                const v = s.sources.find((v) => v.id === p.sourceId);
                return (
                  <tr
                    key={p.id}
                    className={[
                      dragId === p.id ? "queue-row-dragging" : "",
                      dropTarget?.id === p.id
                        ? `queue-drop-${dropTarget.position}`
                        : "",
                    ].join(" ")}
                    draggable={list.length > 1 && !reordering}
                    onDragStart={(event) => {
                      if (saving.current) {
                        event.preventDefault();
                        return;
                      }
                      event.dataTransfer.effectAllowed = "move";
                      event.dataTransfer.setData("text/plain", p.id);
                      dragSource.current = p.id;
                      setDragId(p.id);
                    }}
                    onDragEnd={clearDrag}
                    onDragOver={(event) => {
                      if (!dragSource.current || saving.current) return;
                      event.preventDefault();
                      event.dataTransfer.dropEffect = "move";
                      setDropTarget(
                        dragSource.current === p.id
                          ? null
                          : { id: p.id, position: dropPosition(event) },
                      );
                    }}
                    onDrop={(event) => {
                      const runId = dragSource.current;
                      if (!runId) return;
                      event.preventDefault();
                      const position = dropPosition(event);
                      clearDrag();
                      void moveVideo(runId, p.id, position);
                    }}
                  >
                    <td>
                      <div className="queue-order">
                        <Button
                          variant="ghost"
                          className="queue-drag-handle"
                          disabled={list.length < 2 || reordering}
                          aria-label={`Đổi thứ tự video ${v?.name || i + 1}`}
                          aria-keyshortcuts="ArrowUp ArrowDown"
                          title="Kéo để đổi thứ tự hoặc dùng phím mũi tên lên/xuống"
                          onKeyDown={(event) => {
                            if (
                              event.key !== "ArrowUp" &&
                              event.key !== "ArrowDown"
                            )
                              return;
                            event.preventDefault();
                            const up = event.key === "ArrowUp",
                              target = list[i + (up ? -1 : 1)];
                            if (target)
                              void moveVideo(
                                p.id,
                                target.id,
                                up ? "before" : "after",
                              );
                          }}
                        >
                          <Icon name="grip" />
                        </Button>
                        <span>{i + 1}</span>
                      </div>
                    </td>
                    <td>
                      <strong>{v?.name || "Thiếu nguồn"}</strong>
                    </td>
                    <td>{time(v?.duration)}</td>
                    <td>
                      <Tag>Chờ phát</Tag>
                      <div className="small muted">Chưa xử lý AI</div>
                    </td>
                    <td>
                      <div className="queue-controls">
                        <Button
                          variant="ghost"
                          disabled={!v?.available}
                          onClick={() => v && d.preview(v)}
                        >
                          <Icon name="eye" />
                          Xem trước
                        </Button>
                        <Button
                          variant="ghost danger-text"
                          disabled={reordering}
                          onClick={() =>
                            d.confirm(
                              "Bỏ video khỏi danh sách chờ",
                              <>
                                <p>
                                  Bỏ <strong>{v?.name}</strong> khỏi {c.id}?
                                </p>
                                <p className="muted">
                                  File gốc vẫn nằm trong kho nguồn.
                                </p>
                              </>,
                              () =>
                                service.command({
                                  type: "queue.remove",
                                  cameraId: c.id,
                                  runId: p.id,
                                }),
                              "Bỏ khỏi hàng chờ",
                            )
                          }
                        >
                          <Icon name="trash" />
                          Bỏ khỏi hàng chờ
                        </Button>
                      </div>
                    </td>
                  </tr>
                );
              })
            ) : (
              <tr>
                <td colSpan={5}>
                  <Empty title="Chưa có video chờ phát">
                    <p>
                      Thêm video từ máy hoặc kho nguồn. Hàng chờ chưa được xử lý
                      AI.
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
