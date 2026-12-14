import { request } from "../services/http";
import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useTrafficLens } from "../hooks/useTrafficLens";
import { useDraft } from "../hooks/useDraft";
import { service } from "../services";
import { candidates, getResults } from "../services/selectors";
import { getImageQuery, setImageQuery } from "../services/imageQuery";
import type { SearchState, RetrievalOptions } from "../types";
import { useFeedback } from "../app/Feedback";
import { useSearchHistory } from "../components/search/HistoryDrawer";
import { ResultCard } from "../components/search/ResultCard";
import { QueryInsight } from "../components/search/QueryInsight";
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
  const update = (patch: Partial<SearchState>) =>
    void ui.attempt(
      () => service.command({ type: "search.update", patch }),
      undefined,
      false,
    );
  const [busy, setBusy] = useState(false);
  const [routes, setRoutes] = useState<{
    collections: string[];
    secondary_models: string[];
    translation_configured: boolean;
    expansion_configured: boolean;
  }>();
  useEffect(() => {
    if (import.meta.env.VITE_SERVICE_MODE === "mock") return;
    const controller = new AbortController();
    void request<NonNullable<typeof routes>>(
      import.meta.env.VITE_API_BASE_URL || "http://localhost:8000/api",
      "/search/capabilities",
      { signal: controller.signal },
    )
      .then(setRoutes)
      .catch(() => undefined);
    return () => controller.abort();
  }, []);
  const options = q.options ?? {};
  const selectedModels = options.models ?? ["clip"];
  const selectedCollections = options.collections ?? ["baseline"];
  const option = (patch: RetrievalOptions) =>
    update({ options: { ...options, ...patch }, executed: false });
  const choose = (file?: File) => {
    if (!file) return;
    const video = file.type.startsWith("video/");
    if (!video && !file.type.startsWith("image/"))
      return ui.toast("Dùng JPG, PNG, WebP, MP4, MOV hoặc WebM.");
    if (file.size > (video ? 50 : 10) * 1024 * 1024)
      return ui.toast("Ảnh tối đa 10 MB, clip tối đa 50 MB.");
    setImageQuery(file);
    update({
      mode: video ? "video" : "image",
      imageName: file.name,
      referenceId: null,
      executed: false,
    });
  };
  const second = useDraft(options.nextQuery ?? "", (value) =>
    service.command({
      type: "search.update",
      patch: { options: { ...options, nextQuery: value } },
    }),
  );
  // Local buffer: Vietnamese input methods (Telex/VNI) break on a field that waits for the server.
  const query = useDraft(q.query, (value) =>
    service.command({ type: "search.update", patch: { query: value } }),
  );
  const run = (addHistory = true) =>
    void ui.attempt(
      async () => {
        if (busy) return;
        setBusy(true);
        try {
          await query.flush();
          await second.flush();
          await service.command({
            type: "search.execute",
            history: addHistory,
          });
        } finally {
          setBusy(false);
        }
      },
      undefined,
      false,
    );
  const clear = () =>
    update({
      camera: "all",
      date: "",
      start: "",
      end: "",
      options: {},
      executed: false,
    });
  let list = q.snapshotIds
    .map((id) => results.find((r) => r.id === id))
    .filter((r): r is NonNullable<typeof r> => !!r);
  list.sort(
    q.sort === "newest"
      ? (a, b) => Date.parse(b.time) - Date.parse(a.time)
      : q.sort === "oldest"
        ? (a, b) => Date.parse(a.time) - Date.parse(b.time)
        : () => 0,
  );
  const pages = Math.max(1, Math.ceil(list.length / 6)),
    page = Math.min(q.page, pages);
  return (
    <>
      <PageHead
        title="Tìm đúng cảnh bạn cần."
        eyebrow="TRA CỨU THÔNG MINH"
        subtitle="Tìm một cảnh, hai cảnh nối tiếp, ảnh hoặc đoạn video."
        actions={
          <Button onClick={history.open}>
            <Icon name="clock" />
            Lịch sử
          </Button>
        }
      />
      <section className="panel hero-search">
        <div className="search-mode" role="tablist" aria-label="Cách tìm kiếm">
          {(["text", "image", "video"] as const).map((mode) => (
            <button
              key={mode}
              className={`tab ${q.mode === mode ? "active" : ""}`}
              role="tab"
              aria-selected={q.mode === mode}
              onClick={() => {
                if (mode !== q.mode) {
                  setImageQuery();
                  update({
                    mode,
                    imageName: "",
                    referenceId: null,
                    executed: false,
                  });
                }
              }}
            >
              <Icon name={mode === "text" ? "search" : "image"} />
              {mode === "text"
                ? "Bằng văn bản"
                : mode === "video"
                  ? "Bằng clip"
                  : "Bằng hình ảnh"}
            </button>
          ))}
        </div>
        <form
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            choose(e.dataTransfer.files[0]);
          }}
          onPaste={(e) => {
            if (e.clipboardData.files.length) {
              e.preventDefault();
              choose(e.clipboardData.files[0]);
            }
          }}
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
                  placeholder="Ví dụ: a crowded market at night"
                  {...query.bind}
                />
              </>
            ) : (
              <div className="image-query">
                {img ? (
                  <div className="image-query-thumb">
                    <ResultMedia result={img} scene={img.scene} label="" />
                  </div>
                ) : q.mode === "video" && getImageQuery() ? (
                  <video
                    src={getImageQuery()?.url}
                    muted
                    controls
                    width="150"
                  />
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
                  <strong>
                    {q.imageName ||
                      (q.mode === "video"
                        ? "Chọn clip tối đa 30 giây"
                        : "Chọn hoặc dán một ảnh")}
                  </strong>
                  <p className="muted small">
                    Tìm các cảnh có nội dung hình ảnh tương tự.
                  </p>
                  <input
                    ref={ref}
                    type="file"
                    accept={
                      q.mode === "video"
                        ? "video/mp4,video/webm,video/quicktime"
                        : "image/jpeg,image/png,image/webp"
                    }
                    hidden
                    onChange={(e) => {
                      choose(e.target.files?.[0]);
                      e.target.value = "";
                    }}
                  />
                  <Button
                    variant="secondary small"
                    onClick={() => ref.current?.click()}
                  >
                    <Icon name="upload" />
                    {q.mode === "video"
                      ? "Chọn clip"
                      : q.imageName
                        ? "Đổi ảnh"
                        : "Chọn ảnh"}
                  </Button>
                  {q.imageName && (
                    <Button
                      variant="ghost small"
                      onClick={() => {
                        setImageQuery();
                        update({
                          imageName: "",
                          referenceId: null,
                          executed: false,
                        });
                      }}
                    >
                      Bỏ tệp
                    </Button>
                  )}
                </div>
              </div>
            )}
            <Button
              variant="primary search-submit"
              type="submit"
              disabled={busy}
            >
              <Icon name="search" />
              {busy ? "Đang tìm…" : "Tìm kiếm"}
            </Button>
          </div>
          {q.mode === "text" && (
            <>
              <div className="suggestions">
                <span>Thử tìm</span>
                {[
                  "a busy street",
                  "a person speaking",
                  "a mountain landscape",
                ].map((value) => (
                  <Button
                    key={value}
                    variant="suggestion-chip"
                    onClick={() => update({ query: value, executed: false })}
                  >
                    {value}
                  </Button>
                ))}
              </div>
              <Field label="Cảnh tiếp theo (tùy chọn)">
                <input
                  placeholder="Để trống nếu chỉ tìm một cảnh"
                  {...second.bind}
                />
              </Field>
              {second.value && (
                <div className="search-filters">
                  {(
                    [
                      ["minGap", "Cách ít nhất (s)", 0.001, 3600],
                      ["maxGap", "Cách tối đa (s)", 60, 3600],
                      ["radius", "Vùng lân cận (s)", 2, 3600],
                      ["weight", "Trọng số lân cận", 0, 1],
                    ] as const
                  ).map(([key, label, value, max]) => (
                    <Field label={label} key={key}>
                      <input
                        type="number"
                        min="0"
                        max={max}
                        step="any"
                        defaultValue={options[key] ?? value}
                        onBlur={(e) =>
                          option({ [key]: Number(e.target.value) })
                        }
                      />
                    </Field>
                  ))}
                </div>
              )}
            </>
          )}
          {q.mode === "video" && (
            <div className="search-options">
              <label className="check-row">
                <input
                  type="checkbox"
                  checked={!!options.pixel}
                  onChange={(e) => option({ pixel: e.target.checked })}
                />
                Dò bản sao theo màu từng khung hình
              </label>
              <label className="check-row">
                <input
                  type="checkbox"
                  checked={!!options.verify}
                  onChange={(e) => option({ verify: e.target.checked })}
                />
                Xác minh chuỗi hình 10 fps
              </label>
            </div>
          )}
          <details className="section-gap">
            <summary>Tùy chọn truy vấn</summary>
            <div className="search-filters">
              <Field label="Video nguồn">
                <select
                  value={options.videoId ?? ""}
                  onChange={(e) => option({ videoId: e.target.value })}
                >
                  <option value="">Tất cả video</option>
                  {s.sources.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.name}
                    </option>
                  ))}
                </select>
              </Field>
              <Field label="Số kết quả">
                <input
                  type="number"
                  min="1"
                  max="100"
                  defaultValue={options.topK ?? 50}
                  onBlur={(e) => option({ topK: Number(e.target.value) })}
                />
              </Field>
              {q.mode === "text" && (
                <>
                  {(["ocr", "asr"] as const).map((key) => (
                    <Field
                      key={key}
                      label={
                        key === "ocr"
                          ? "Chữ trong ảnh (OCR)"
                          : "Lời thoại (ASR)"
                      }
                    >
                      <input
                        defaultValue={options[key] ?? ""}
                        onBlur={(e) => option({ [key]: e.target.value.trim() })}
                      />
                    </Field>
                  ))}
                  <Field label="Vật thể và số lượng">
                    <input
                      placeholder="person=2, dog=1"
                      defaultValue={Object.entries(options.objects ?? {})
                        .map(([k, v]) => k + "=" + v)
                        .join(", ")}
                      onBlur={(e) => {
                        const values = e.target.value
                          .split(",")
                          .map((v) => v.trim())
                          .filter(Boolean);
                        if (values.some((v) => !/^.+=[1-9]\d*$/.test(v))) {
                          ui.toast("Dùng dạng person=2, dog=1");
                          return;
                        }
                        option({
                          objects: Object.fromEntries(
                            values.map((v) => {
                              const [name, n] = v.split("=");
                              return [name.trim(), Number(n)];
                            }),
                          ),
                        });
                      }}
                    />
                  </Field>
                </>
              )}
            </div>
            {q.mode === "text" && (
              <>
                <p className="small muted">
                  Các bộ lọc nội dung cần catalog đã gắn nhãn. Dịch và mở rộng
                  sẽ gửi mô tả đến dịch vụ ngoài nếu máy chủ cho phép.
                </p>
                <div className="search-options">
                  <label className="check-row">
                    <input
                      type="checkbox"
                      disabled={
                        routes?.translation_configured === false &&
                        !options.translateVi
                      }
                      checked={!!options.translateVi}
                      onChange={(e) =>
                        option({ translateVi: e.target.checked })
                      }
                    />
                    Dịch tiếng Việt sang tiếng Anh
                    {routes?.translation_configured === false && " (chưa bật)"}
                  </label>
                  <label className="check-row">
                    <input
                      type="checkbox"
                      disabled={
                        routes?.expansion_configured === false &&
                        !options.expand
                      }
                      checked={!!options.expand}
                      onChange={(e) => option({ expand: e.target.checked })}
                    />
                    Mở rộng câu tìm kiếm
                    {routes?.expansion_configured === false &&
                      " (chưa cấu hình)"}
                  </label>
                </div>
                {routes && routes.secondary_models.length > 0 && (
                  <fieldset>
                    <legend>Mô hình và trọng số</legend>
                    {["clip", ...routes.secondary_models].map((name) => {
                      const active = selectedModels.includes(name);
                      return (
                        <div key={name} className="search-options">
                          <label className="check-row">
                            <input
                              type="checkbox"
                              checked={active}
                              disabled={
                                active
                                  ? selectedModels.length === 1
                                  : selectedModels.length >= 4
                              }
                              onChange={() => {
                                const models = active
                                  ? selectedModels.filter((m) => m !== name)
                                  : [...selectedModels, name];
                                option({
                                  models,
                                  collections: null,
                                  weights: null,
                                });
                              }}
                            />
                            {name === "clip" ? "OpenCLIP DFN5B" : name}
                          </label>
                          {active && (
                            <input
                              type="number"
                              aria-label={"Trọng số " + name}
                              min={0.01}
                              step="any"
                              placeholder="Mặc định"
                              defaultValue={options.weights?.[name] ?? ""}
                              onBlur={(e) => {
                                const weight = e.target.valueAsNumber;
                                if (!e.target.value)
                                  return option({ weights: null });
                                if (weight > 0 && Number.isFinite(weight))
                                  option({
                                    weights: Object.fromEntries(
                                      selectedModels.map((m) => [
                                        m,
                                        m === name
                                          ? weight
                                          : (options.weights?.[m] ?? 1),
                                      ]),
                                    ),
                                  });
                              }}
                            />
                          )}
                        </div>
                      );
                    })}
                  </fieldset>
                )}
                {routes &&
                  routes.collections.length > 1 &&
                  selectedModels.length === 1 &&
                  selectedModels[0] === "clip" && (
                    <fieldset>
                      <legend>Chỉ mục DFN5B</legend>
                      {routes.collections.map((name) => {
                        const active = selectedCollections.includes(name);
                        return (
                          <label className="check-row" key={name}>
                            <input
                              type="checkbox"
                              checked={active}
                              disabled={
                                active
                                  ? selectedCollections.length === 1
                                  : selectedCollections.length >= 8
                              }
                              onChange={() =>
                                option({
                                  collections: active
                                    ? selectedCollections.filter(
                                        (c) => c !== name,
                                      )
                                    : [...selectedCollections, name],
                                })
                              }
                            />
                            {name}
                          </label>
                        );
                      })}
                    </fieldset>
                  )}
              </>
            )}
          </details>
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
              Chỉ tra cứu dữ liệu đã được xử lý.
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
                  ? "Điểm tương đồng càng cao càng tốt. Với đối chiếu pixel, MSE càng nhỏ càng khớp."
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
            Nhập mô tả, thả ảnh hoặc clip rồi bấm Tìm kiếm. Các bộ lọc được áp
            dụng cùng lúc.
          </p>
        </section>
      )}
    </>
  );
}
