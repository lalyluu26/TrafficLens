import { useRef, type ClipboardEvent } from "react";
import { useNavigate } from "react-router-dom";
import { useTrafficLens } from "../hooks/useTrafficLens";
import { useDraft } from "../hooks/useDraft";
import { vehicleLabels } from "../data/labels";
import { service } from "../services";
import { candidates, getResults } from "../services/selectors";
import { getImageQuery, setImageQuery } from "../services/imageQuery";
import type { SearchState } from "../types";
import { useFeedback } from "../app/Feedback";
import { useSearchHistory } from "../components/search/HistoryDrawer";
import { ResultCard } from "../components/search/ResultCard";
import { QueryInsight } from "../components/search/QueryInsight";
import { AttributeBuilder } from "../components/search/AttributeBuilder";
import { ResultMedia } from "../components/search/ResultMedia";
import { Button, Field, Icon, PageHead } from "../components/ui/primitives";
export default function SearchPage() {
  const s = useTrafficLens(),
    q = s.search,
    ui = useFeedback(),
    history = useSearchHistory(),
    navigate = useNavigate(),
    ref = useRef<HTMLInputElement>(null),
    results = getResults(s),
    img = results.find((r) => r.id === q.referenceId);
  const imageTypes = Object.keys(q.stats?.byVehicleType ?? {});
  const update = (patch: Partial<SearchState>) =>
    void ui.attempt(
      () => service.command({ type: "search.update", patch }),
      undefined,
      false,
    );
  // Local buffer: Vietnamese input methods (Telex/VNI) break on a field that waits for the server.
  const query = useDraft(q.query, (value) =>
    service.command({ type: "search.update", patch: { query: value } }),
  );
  const run = (addHistory = true) =>
    void ui.attempt(
      async () => {
        await query.flush();
        await service.command({ type: "search.execute", history: addHistory });
      },
      undefined,
      false,
    );
  const clear = () =>
    update({ camera: "all", date: "", start: "", end: "", executed: false });
  const selectImage = (file: File) => {
    if (!file.type.startsWith("image/")) {
      ui.toast("Chọn một file ảnh.");
      return;
    }
    setImageQuery(file);
    update({
      imageName: file.name,
      referenceId: null,
      executed: false,
    });
  };
  const pasteImage = (event: ClipboardEvent<HTMLElement>) => {
    if (q.mode !== "image") return;
    const file =
      Array.from(event.clipboardData.items)
        .find((item) => item.kind === "file" && item.type.startsWith("image/"))
        ?.getAsFile() ??
      Array.from(event.clipboardData.files).find((file) =>
        file.type.startsWith("image/"),
      );
    if (!file) return;
    event.preventDefault();
    selectImage(file);
  };
  let list = q.snapshotIds
    .map((id) => results.find((r) => r.id === id))
    .filter((r): r is NonNullable<typeof r> => !!r);
  list.sort(
    q.sort === "newest"
      ? (a, b) => Date.parse(b.time) - Date.parse(a.time)
      : q.sort === "oldest"
        ? (a, b) => Date.parse(a.time) - Date.parse(b.time)
        : (a, b) => b.score - a.score,
  );
  const pages = Math.max(1, Math.ceil(list.length / 6)),
    page = Math.min(q.page, pages);
  return (
    <>
      <PageHead
        title="Tìm đúng cảnh bạn cần."
        eyebrow="TRA CỨU THÔNG MINH"
        subtitle="Nhập mô tả hoặc chọn ảnh. Bộ lọc giúp giới hạn camera và thời gian."
        actions={
          <Button onClick={history.open}>
            <Icon name="clock" />
            Lịch sử
          </Button>
        }
      />
      <section className="panel hero-search" onPaste={pasteImage}>
        <div className="search-mode" role="tablist" aria-label="Cách tìm kiếm">
          {(["text", "image"] as const).map((mode) => (
            <button
              key={mode}
              className={`tab ${q.mode === mode ? "active" : ""}`}
              role="tab"
              aria-selected={q.mode === mode}
              onClick={() => update({ mode, executed: false })}
            >
              <Icon name={mode === "text" ? "search" : "image"} />
              {mode === "text" ? "Bằng văn bản" : "Bằng hình ảnh"}
            </button>
          ))}
        </div>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            run();
          }}
        >
          <div className="query-area">
            {q.mode === "text" ? (
              <>
                <label className="screenreader-only" htmlFor="query">
                  Mô tả cảnh cần tìm
                </label>
                <textarea
                  id="query"
                  className="query-input"
                  rows={2}
                  placeholder="Ví dụ: Xe buýt dừng trạm, người đứng chờ xe buýt"
                  {...query.bind}
                />
              </>
            ) : (
              <div
                className="image-query"
                tabIndex={0}
                role="group"
                aria-label="Ảnh tìm kiếm"
                aria-describedby="image-query-hint"
              >
                {img ? (
                  <div className="image-query-thumb">
                    <ResultMedia result={img} scene={img.scene} label="" />
                  </div>
                ) : getImageQuery() ? (
                  <img
                    src={getImageQuery()?.url}
                    alt="Ảnh tham chiếu đã chọn"
                  />
                ) : (
                  <div className="image-query-placeholder">
                    <Icon name="image" />
                  </div>
                )}
                <div>
                  <strong>{q.imageName || "Chọn một ảnh giao thông"}</strong>
                  <p className="muted small" id="image-query-hint">
                    Chọn ảnh từ máy hoặc bấm vào đây rồi nhấn Ctrl+V (⌘V trên
                    Mac) để dán ảnh.
                  </p>
                  <input
                    ref={ref}
                    type="file"
                    accept="image/*"
                    hidden
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      e.target.value = "";
                      if (file) selectImage(file);
                    }}
                  />
                  <Button
                    variant="secondary small"
                    onClick={() => ref.current?.click()}
                  >
                    <Icon name="upload" />
                    {q.imageName ? "Đổi ảnh" : "Chọn ảnh"}
                  </Button>
                  {q.imageName && (
                    <Button
                      variant="ghost small"
                      onClick={() => {
                        setImageQuery();
                        update({
                          imageName: "",
                          imageTarget: null,
                          referenceId: null,
                          executed: false,
                        });
                      }}
                    >
                      Bỏ ảnh
                    </Button>
                  )}
                </div>
              </div>
            )}
            <Button variant="primary search-submit" type="submit">
              <Icon name="search" />
              Tìm kiếm
            </Button>
          </div>
          {q.mode === "text" ? (
            <div className="suggestions">
              <span>Thử tìm:</span>
              {[
                "Xe tải màu trắng",
                "Xe buýt dừng trạm",
                "Người đứng chờ xe buýt",
                "Xe máy đang chuyển động",
                "Người đi bộ",
              ].map((query) => (
                <Button
                  variant="suggestion-chip"
                  key={query}
                  onClick={() =>
                    void ui.attempt(
                      async () => {
                        await service.command({
                          type: "search.update",
                          patch: { query, mode: "text" },
                        });
                        await service.command({
                          type: "search.execute",
                          history: true,
                        });
                      },
                      undefined,
                      false,
                    )
                  }
                >
                  {query}
                </Button>
              ))}
            </div>
          ) : (
            <>
              {s.results && !q.referenceId && (
                <Field label="Loại đối tượng trong ảnh">
                  <select
                    value={q.imageTarget ?? ""}
                    onChange={(e) => update({
                      imageTarget: (e.target.value || null) as SearchState["imageTarget"],
                      executed: false,
                    })}
                  >
                    <option value="">Tự nhận diện</option>
                    <option value="motorcycle">Xe máy</option>
                    <option value="car">Ô tô</option>
                    <option value="bicycle">Xe đạp</option>
                    <option value="truck">Xe tải</option>
                    <option value="bus">Xe buýt</option>
                    <option value="person">Người</option>
                  </select>
                </Field>
              )}
              <p className="section-note">
                {s.results
                  ? q.executed && imageTypes.length === 1
                    ? "Đang tìm trong nhóm " + (vehicleLabels[imageTypes[0]] || imageTypes[0]) + "."
                    : q.referenceId ? "Tìm theo loại đối tượng của kết quả đã chọn."
                    : "Chọn loại nếu AI nhận nhầm. Khi không tách được đối tượng, AI sẽ dùng cả ảnh. Nên cắt sát xe cần tìm."
                  : "Đây là dữ liệu mẫu để xem thử giao diện."}
              </p>
            </>
          )}
          {q.mode === "text" && s.results && <AttributeBuilder apply={query.replace} />}
          <div className="search-filters">
            <Field label="Camera">
              <select
                value={q.camera}
                onChange={(e) => update({ camera: e.target.value })}
              >
                <option value="all">Tất cả camera</option>
                {s.cameras.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.id} · {c.name}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Ngày mô phỏng">
              <input
                type="date"
                value={q.date}
                onChange={(e) => update({ date: e.target.value })}
              />
            </Field>
            <Field label="Từ giờ">
              <input
                type="time"
                value={q.start}
                onChange={(e) => update({ start: e.target.value })}
              />
            </Field>
            <Field label="Đến giờ">
              <input
                type="time"
                value={q.end}
                onChange={(e) => update({ end: e.target.value })}
              />
            </Field>
            <Button variant="ghost small" onClick={clear}>
              Xóa bộ lọc
            </Button>
          </div>
          <div className="search-options">
            <label className="check-row">
              <input
                type="checkbox"
                checked={q.group}
                onChange={(e) => update({ group: e.target.checked })}
              />
              <span>Gộp các khung hình gần nhau</span>
            </label>
            <span className="small muted">
              {s.results && q.mode === "text" && q.group
                ? "Các xe cùng loại, màu và trạng thái có thể bị gộp. Bỏ chọn rồi tìm lại để xem từng xe."
                : "Chỉ tra cứu dữ liệu đã được xử lý."}
            </span>
          </div>
        </form>
      </section>
      {q.executed ? (
        <>
          <QueryInsight state={s} />
          <div className="results-toolbar">
            <div>
              <h2>
                {list.length} {s.results ? "kết quả" : "kết quả mẫu"}
              </h2>
              <span className="muted small">
                {s.results
                  ? "Điểm xếp hạng là độ tương đồng/độ tin cậy, không phải xác suất đúng."
                  : "Điểm xếp hạng là số minh họa, không phải phần trăm chính xác."}
              </span>
            </div>
            <div className="actions">
              <Button variant="secondary small" onClick={() => run(false)}>
                <Icon name="refresh" />
                Cập nhật kết quả
              </Button>
              <select
                className="sort-select"
                aria-label="Sắp xếp kết quả"
                value={q.sort}
                onChange={(e) =>
                  update({ sort: e.target.value as SearchState["sort"] })
                }
              >
                <option value="relevance">Độ liên quan</option>
                <option value="newest">Mới nhất</option>
                <option value="oldest">Cũ nhất</option>
              </select>
            </div>
          </div>
          <div className="new-results-hint">
            {(q.hasNewResults ??
            candidates(s).some((r) => !q.snapshotIds.includes(r.id)))
              ? "Có dữ liệu mới. Bấm Cập nhật kết quả để tìm lại."
              : ""}
          </div>
          {list.length ? (
            <>
              <div className="grid cards-3 results-grid">
                {list.slice((page - 1) * 6, page * 6).map((r) => (
                  <ResultCard result={r} key={r.id} />
                ))}
              </div>
              <div className="pagination">
                <span className="muted small">
                  Trang {page} / {pages}
                </span>
                <div className="actions">
                  <Button
                    variant="secondary small"
                    disabled={page <= 1}
                    onClick={() => update({ page: page - 1 })}
                  >
                    Trang trước
                  </Button>
                  <Button
                    variant="secondary small"
                    disabled={page >= pages}
                    onClick={() => update({ page: page + 1 })}
                  >
                    Trang sau
                  </Button>
                </div>
              </div>
            </>
          ) : (
            <section className="panel empty">
              <Icon name="search" />
              <h2>Chưa có kết quả phù hợp</h2>
              <p>
                Thử mô tả ngắn hơn, mở rộng bộ lọc hoặc phát thêm video từ
                camera.
              </p>
              <div className="actions">
                <Button onClick={clear}>Xóa bộ lọc</Button>
                <Button
                  variant="primary"
                  onClick={() => navigate("/manage/cameras")}
                >
                  Mở camera
                </Button>
              </div>
            </section>
          )}
        </>
      ) : (
        <section className="panel empty">
          <Icon name="search" />
          <h2>Sẵn sàng tra cứu</h2>
          <p>
            Nhập mô tả hoặc chọn ảnh, sau đó bấm Tìm kiếm. Các bộ lọc được áp
            dụng cùng lúc.
          </p>
        </section>
      )}
    </>
  );
}
