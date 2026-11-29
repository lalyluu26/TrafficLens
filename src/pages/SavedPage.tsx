import { useNavigate } from "react-router-dom";
import { useTrafficLens } from "../hooks/useTrafficLens";
import { service } from "../services";
import { getResults } from "../services/selectors";
import { norm } from "../utils/format";
import { useFeedback } from "../app/Feedback";
import { useCollectionDialogs } from "../components/search/CollectionDialogs";
import { ResultCard } from "../components/search/ResultCard";
import { Button, Icon, PageHead } from "../components/ui/primitives";
export default function SavedPage() {
  const s = useTrafficLens(),
    ui = useFeedback(),
    dialogs = useCollectionDialogs(),
    navigate = useNavigate(),
    col = s.collections.find((c) => c.id === s.ui.collection),
    selected = col?.id || "all";
  const choose = (collection: string) =>
    void ui.attempt(
      () => service.command({ type: "ui.update", patch: { collection } }),
      undefined,
      false,
    );
  const all = getResults(s);
  const results = s.saved
    .map((m) => ({ m, r: all.find((r) => r.id === m.id) }))
    .filter(
      ({ m, r }) =>
        r &&
        (selected === "all" || m.collectionIds.includes(selected)) &&
        norm(r.title + " " + m.note).includes(norm(s.ui.savedFilter)),
    )
    .map(({ r }) => r!);
  return (
    <>
      <PageHead
        title="Những cảnh bạn muốn giữ lại."
        subtitle="Kết quả đã lưu và bộ sưu tập dùng chung một kho. Video gốc chỉ được lưu một lần."
        eyebrow="KHO CÁ NHÂN"
        actions={
          <Button variant="primary" onClick={() => dialogs.edit()}>
            <Icon name="plus" />
            Tạo bộ sưu tập
          </Button>
        }
      />
      <div className="saved-layout">
        <aside className="panel collection-nav">
          <div className="panel-body">
            <h2>Bộ sưu tập</h2>
            <button
              className={`collection-link ${selected === "all" ? "active" : ""}`}
              onClick={() => choose("all")}
            >
              <Icon name="bookmark" />
              <span>Tất cả đã lưu</span>
              <small>{s.saved.length}</small>
            </button>
            {s.collections.map((c) => (
              <button
                key={c.id}
                className={`collection-link ${selected === c.id ? "active" : ""}`}
                onClick={() => choose(c.id)}
              >
                <Icon name="folder" />
                <span>{c.name}</span>
                <small>
                  {s.saved.filter((m) => m.collectionIds.includes(c.id)).length}
                </small>
              </button>
            ))}
            <p className="small muted section-gap">
              Một kết quả có thể thuộc nhiều bộ sưu tập.
            </p>
          </div>
        </aside>
        <div>
          <div className="section-head">
            <div>
              <h2>
                {col?.name || "Tất cả đã lưu"}{" "}
                <span className="count">{results.length}</span>
              </h2>
              <p className="muted small">
                {col?.description ||
                  "Những kết quả bạn đã chủ động lưu từ trang tra cứu."}
              </p>
            </div>
            {col && (
              <div className="actions">
                <Button
                  variant="secondary small"
                  onClick={() => dialogs.edit(col)}
                >
                  <Icon name="edit" />
                  Sửa bộ sưu tập
                </Button>
                <Button
                  variant="ghost small"
                  onClick={() => dialogs.remove(col)}
                >
                  <Icon name="trash" />
                  Xóa bộ sưu tập
                </Button>
              </div>
            )}
          </div>
          <div className="toolbar">
            <label className="input-icon">
              <Icon name="search" />
              <input
                type="search"
                placeholder="Tìm trong kết quả và ghi chú đã lưu"
                aria-label="Tìm trong kho cá nhân"
                value={s.ui.savedFilter}
                onChange={(e) =>
                  void ui.attempt(
                    () =>
                      service.command({
                        type: "ui.update",
                        patch: { savedFilter: e.target.value },
                      }),
                    undefined,
                    false,
                  )
                }
              />
            </label>
          </div>
          {results.length ? (
            <div className="grid cards-2">
              {results.map((r) => (
                <ResultCard result={r} key={r.id} saved collection={selected} />
              ))}
            </div>
          ) : (
            <section className="panel empty">
              <Icon name="bookmark" />
              <h2>
                {col
                  ? "Bộ sưu tập này chưa có kết quả"
                  : "Chưa có kết quả đã lưu phù hợp"}
              </h2>
              <p>
                {col
                  ? "Mở Tất cả đã lưu và chọn Bộ sưu tập ở kết quả muốn thêm."
                  : "Bấm Lưu ở kết quả tìm kiếm để giữ lại cảnh cần xem."}
              </p>
              <Button
                variant="primary"
                onClick={() => (col ? choose("all") : navigate("/search"))}
              >
                {col ? "Xem tất cả đã lưu" : "Đi đến tra cứu"}
              </Button>
            </section>
          )}
        </div>
      </div>
    </>
  );
}
