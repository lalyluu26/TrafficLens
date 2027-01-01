import type { SearchResult } from "../../types";
import { colorLabels, helmetLabels, roleLabels } from "../../data/labels";

function confidence(score?: number) {
  return score == null ? "" : ` · tin cậy ${score.toFixed(2)}`;
}

export function RiderDetails({ result }: { result: SearchResult }) {
  const status = result.riderStatus;
  const count =
    status === "not_applicable"
      ? "Không áp dụng"
      : !status
        ? "Chưa xử lý thuộc tính"
        : result.riderCount == null
          ? "Không xác định"
          : result.riderCount + confidence(result.riderCountConf);
  return (
    <>
      <dl className="meta-list">
        <div>
          <dt>Số người trên xe</dt>
          <dd>{count}</dd>
        </div>
      </dl>
      {result.riders?.map((p, i) => (
        <section key={i} className="rider-facts">
          <strong>
            {p.riderIndex
              ? `Người ${p.riderIndex}`
              : `Người ${String.fromCharCode(65 + i)}`}
          </strong>
          <span className="small muted"> · {p.observations} khung hình</span>
          <dl className="meta-list">
            <div>
              <dt>Vai trò</dt>
              <dd>
                {roleLabels[p.role]}
                {confidence(p.roleConf)}
              </dd>
            </div>
            <div>
              <dt>Màu áo</dt>
              <dd>
                {colorLabels[p.shirtColor ?? "unknown"]}
                {confidence(p.shirtColorConf)}
              </dd>
            </div>
            <div>
              <dt>Mũ bảo hiểm</dt>
              <dd>
                {helmetLabels[p.helmetStatus]}
                {confidence(p.helmetStatusConf)}
              </dd>
            </div>
            <div>
              <dt>Màu mũ</dt>
              <dd>
                {p.helmetStatus === "no_helmet"
                  ? "Không áp dụng"
                  : colorLabels[p.helmetColor ?? "unknown"]}
                {confidence(p.helmetColorConf)}
              </dd>
            </div>
          </dl>
        </section>
      ))}
    </>
  );
}
