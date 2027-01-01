import { useEffect, useState } from "react";
import { colorLabels } from "../../data/labels";
import { request } from "../../services/http";
import type { SearchResult } from "../../types";
import "./ColorEvidence.css";

type View = {
  offsetMs: number;
  png?: string;
  base?: boolean;
  segment?: boolean;
  geometric?: boolean;
  excluded?: number;
  box?: number[];
  crop?: string;
  foreground?: string;
  method?: string;
  color?: string | null;
};

const seconds = (v: View) =>
  (v.offsetMs / 1000).toLocaleString("vi-VN", {
    minimumFractionDigits: 1,
    maximumFractionDigits: 3,
  }) + " s";

export function ColorEvidence({
  result,
  seek,
}: {
  result: SearchResult;
  seek: (seconds: number) => void;
}) {
  const [views, setViews] = useState<View[]>();
  const [failed, setFailed] = useState(false);
  const [index, setIndex] = useState(0);
  const evidence = result.colorEvidence;
  const url = result.boxesUrl?.replace(/\/boxes$/, "/color-views");
  useEffect(() => {
    if (!url) return;
    const controller = new AbortController();
    void request<{ views: View[] }>("", url, { signal: controller.signal })
      .then(({ views }) => {
        if (!controller.signal.aborted) setViews(views);
      })
      .catch(() => {
        if (!controller.signal.aborted) setFailed(true);
      });
    return () => controller.abort();
  }, [url]);
  const view = views?.[index];
  const learned = evidence?.method?.startsWith("segmented-");
  const name = learned
    ? "Mô hình màu 467"
    : evidence?.region === "foreground"
      ? "GrabCut + " + (evidence.method === "foreground_hsv" ? "HSV" : "CLIP")
      : "CLIP";
  return (
    <section className="panel paint-inspector" aria-label="Vùng đo màu xe">
      <div className="paint-head">
        <h3>Vùng đo màu xe</h3>
        {evidence && (
          <span>
            {name} · {evidence.samples ?? 1} mẫu
          </span>
        )}
      </div>
      {result.color && (
        <p>
          <strong>{colorLabels[result.color] || result.color}</strong>
          {result.colorConfidence != null &&
            " · Điểm màu " + result.colorConfidence.toFixed(2)}
          {learned &&
            evidence?.topColors?.[1] &&
            " · Màu kế tiếp " +
              (colorLabels[evidence.topColors[1].color] ||
                evidence.topColors[1].color) +
              " (" +
              evidence.topColors[1].score.toFixed(2) +
              ")"}
        </p>
      )}
      {failed ? (
        <p role="alert">Không tải được ảnh đo màu.</p>
      ) : !views ? (
        <p>Đang tải vùng đo…</p>
      ) : !view ? (
        <p>
          Lượt này không lưu vùng đo màu. Ảnh minh chứng chỉ cho biết khung xe.
          Xử lý lại video để ghi vùng đo cho các mẫu đủ điều kiện.
        </p>
      ) : (
        <>
          <div className="paint-times" aria-label="Các thời điểm lấy mẫu">
            {views.map((v, i) => (
              <button
                type="button"
                key={v.offsetMs + "-" + i}
                aria-pressed={index === i}
                onClick={() => {
                  setIndex(i);
                  seek(v.offsetMs / 1000);
                }}
              >
                {seconds(v)}
              </button>
            ))}
          </div>
          {view.png ? (
            <>
              <div className="paint-strip">
                <img
                  src={"data:image/png;base64," + view.png}
                  alt="Ảnh đã cân màu, vùng chính và vùng ưu tiên. Nền ô vuông là phần bị loại."
                />
                <div>
                  <span>{view.excluded ? "Ảnh sau loại trừ" : "Ảnh đã cân màu"}</span>
                  <span>Vùng chính</span>
                  <span>Vùng ưu tiên</span>
                </div>
              </div>
              {!!view.excluded && <p>Đã loại {Math.round(view.excluded * 100)}% ảnh cắt có khả năng thuộc người hoặc đồ mang theo. Phần bị loại hiện nền ô vuông.</p>}
              {view.base && (
                <details className="paint-windows">
                  <summary>Xem hai phần ảnh được đo thêm</summary>
                  <div>
                    <svg
                      viewBox="0 0 40 28"
                      aria-label="Phần trên của khung xe"
                    >
                      <image
                        href={"data:image/png;base64," + view.png}
                        width="144"
                        height="48"
                        x="-4"
                        y="-2"
                      />
                    </svg>
                    <svg
                      viewBox="0 0 38 23"
                      aria-label="Phần dưới của khung xe"
                    >
                      <image
                        href={"data:image/png;base64," + view.png}
                        width="144"
                        height="48"
                        x="-5"
                        y="-19"
                      />
                    </svg>
                  </div>
                </details>
              )}
              <p>
                {view.base && view.segment
                  ? "Mẫu này đóng góp cả màu toàn khung và hai vùng bên phải."
                  : view.base
                    ? "Mẫu này chỉ đóng góp màu toàn khung. Hai vùng bên phải không được chọn."
                    : "Chỉ hai vùng bên phải được chọn cho mẫu này."}
                {view.base &&
                  " Mô hình xét toàn ảnh 48 × 48 và hai phần trên, dưới của ảnh."}
                {view.segment &&
                  " Ô vuông đánh dấu phần bị loại khỏi từng vùng."}
              </p>
              {view.geometric && view.segment && (
                <p className="paint-warning">
                  Vùng tách được quá nhỏ. AI đã dùng vùng theo vị trí, có thể
                  lẫn người hoặc nền.
                </p>
              )}
              {view.box && (
                <small>
                  Khung cắt gốc từ ({view.box[0]}, {view.box[1]}) đến (
                  {view.box[2]}, {view.box[3]}) px
                </small>
              )}
            </>
          ) : (
            <>
              <div className="paint-pair">
                <figure>
                  <img
                    src={"data:image/jpeg;base64," + view.crop}
                    alt="Ảnh cắt"
                  />
                  <figcaption>Ảnh cắt</figcaption>
                </figure>
                {view.foreground && (
                  <figure>
                    <img
                      src={"data:image/jpeg;base64," + view.foreground}
                      alt="Sau GrabCut"
                    />
                    <figcaption>Sau tách nền</figcaption>
                  </figure>
                )}
              </div>
              <p>
                {view.foreground
                  ? "Vùng xám là phần được GrabCut che đi."
                  : "AI xét cả ảnh cắt."}
                {view.color
                  ? " Mẫu này bỏ phiếu cho màu " +
                    (colorLabels[view.color] || view.color) +
                    "."
                  : " Mẫu này không bỏ phiếu."}
              </p>
            </>
          )}
        </>
      )}
    </section>
  );
}
