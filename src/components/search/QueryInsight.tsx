import { useNavigate } from "react-router-dom";
import type { AppState } from "../../types";
import {
  activityLabels,
  colorLabels,
  roleLabels,
  helmetLabels,
  directionLabels,
  intentLabels,
  motionLabels,
  vehicleLabels,
} from "../../data/labels";
import { date } from "../../utils/format";
import { Button, Icon, Tag } from "../ui/primitives";
/** Backend mode only: shows how the question was understood, statistics and the trace shortcut. */
export function QueryInsight({ state: s }: { state: AppState }) {
  const navigate = useNavigate(),
    parsed = s.search.parsed;
  if (!parsed || !s.search.executed || s.search.mode !== "text") return null;
  const f = parsed.filters,
    chips: [string, string][] = [
      ["Ý định", intentLabels[parsed.intent] || parsed.intent],
      ...(f.riderCount
        ? [
            [
              "Số người",
              f.riderCount === "unknown"
                ? "Không xác định"
                : String(f.riderCount),
            ] as [string, string],
          ]
        : []),
      ...(f.riders ?? []).map((p): [string, string] => [
        p.role
          ? roleLabels[p.role]
          : p.riderIndex
            ? "Người " + p.riderIndex
            : "Người trên xe",
        [
          p.shirtColor.length
            ? "áo " + p.shirtColor.map((c) => colorLabels[c]).join(" / ")
            : "",
          p.helmetStatus && helmetLabels[p.helmetStatus],
          p.helmetColor.map((c) => colorLabels[c]).join(" / "),
        ]
          .filter(Boolean)
          .join(" · ") || "Có mặt",
      ]),
      ...f.vehicleType.map((v): [string, string] => [
        "Đối tượng",
        vehicleLabels[v] || v,
      ]),
      ...(f.color.length
        ? [
            ["Màu", f.color.map((c) => colorLabels[c] || c).join(" / ")] as [
              string,
              string,
            ],
          ]
        : []),
      ...(f.plate ? [["Biển số", f.plate] as [string, string]] : []),
      ...f.cameras.map((c): [string, string] => [
        "Camera",
        `${c} · ${s.cameras.find((x) => x.id === c)?.name || ""}`,
      ]),
      ...(f.timeRange
        ? [
            [
              "Thời gian",
              `${date(f.timeRange[0], true)} → ${date(f.timeRange[1], true)}`,
            ] as [string, string],
          ]
        : []),
      ...(f.direction
        ? [
            ["Hướng", directionLabels[f.direction] || f.direction] as [
              string,
              string,
            ],
          ]
        : []),
      ...(f.motion
        ? [
            ["Chuyển động", motionLabels[f.motion] || f.motion] as [
              string,
              string,
            ],
          ]
        : []),
      ...(f.activity
        ? [
            ["Hành vi", activityLabels[f.activity] || f.activity] as [
              string,
              string,
            ],
          ]
        : []),
      ...(parsed.semanticText
        ? [["Mô tả ngữ nghĩa", parsed.semanticText] as [string, string]]
        : []),
    ];
  const stats = s.search.stats;
  return (
    <section className="panel section-gap">
      <div className="panel-body">
        <div className="row space-between">
          <strong>Hệ thống hiểu câu hỏi của bạn là</strong>
          <span className="small muted">
            {parsed.parser === "llm"
              ? "Phân tích bằng mô hình ngôn ngữ"
              : "Phân tích theo luật"}
            {s.search.latencyMs !== undefined && ` · ${s.search.latencyMs} ms`}
          </span>
        </div>
        <div className="actions section-gap">
          {chips.map(([label, value], i) => (
            <Tag key={`${label}-${i}`} tone={i ? "gray" : "blue"}>
              {label}: {value}
            </Tag>
          ))}
        </div>
        {parsed.notes.map((note) => (
          <p className="small muted" key={note}>
            {note}
          </p>
        ))}
        {parsed.intent === "count" && stats && (
          <dl className="camera-facts section-gap">
            <div>
              <dt>Tổng số đối tượng</dt>
              <dd>{stats.total.toLocaleString("vi-VN")}</dd>
            </div>
            {Object.entries(stats.byCamera).map(([camera, n]) => (
              <div key={camera}>
                <dt>{camera}</dt>
                <dd>{n.toLocaleString("vi-VN")}</dd>
              </div>
            ))}
            {Object.entries(stats.byVehicleType).map(([type, n]) => (
              <div key={type}>
                <dt>{vehicleLabels[type] || type}</dt>
                <dd>{n.toLocaleString("vi-VN")}</dd>
              </div>
            ))}
          </dl>
        )}
        {parsed.intent === "trace" && (
          <div className="actions section-gap">
            {s.trace ? (
              <Button variant="primary" onClick={() => navigate("/trace")}>
                <Icon name="route" />
                Xem lộ trình ({s.trace.steps.length} lần xuất hiện)
              </Button>
            ) : (
              <span className="small muted">
                Chưa có đối tượng phù hợp để truy vết.
              </span>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
