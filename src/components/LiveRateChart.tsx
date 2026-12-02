/** Measured ingest/processing rate (frames per second, 10-second buckets) from the backend. */
export function LiveRateChart({
  labels,
  ingest,
  processed,
}: {
  labels: string[];
  ingest: number[];
  processed: number[];
}) {
  const width = 620,
    height = 190,
    left = 42,
    right = 604,
    top = 28,
    bottom = 148,
    max = Math.max(1, ...ingest, ...processed),
    step = labels.length > 1 ? (right - left) / (labels.length - 1) : 0,
    y = (v: number) => bottom - (v / max) * (bottom - top),
    path = (values: number[]) =>
      values
        .map((v, i) => `${i ? "L" : "M"}${left + i * step} ${y(v)}`)
        .join("");
  const ticks = [0, max / 3, (2 * max) / 3, max];
  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label="Biểu đồ tốc độ tiếp nhận và xử lý đo từ pipeline"
    >
      <g stroke="#e1e8e7" strokeWidth="1">
        {ticks.map((t) => (
          <path key={t} d={`M${left} ${y(t)}H${right}`} />
        ))}
      </g>
      <g fill="#6d8184" fontSize="13" fontFamily="sans-serif">
        {ticks.map((t) => (
          <text key={t} x="6" y={y(t) + 4}>
            {t.toFixed(1)}
          </text>
        ))}
        {labels.map((label, i) =>
          i % 4 === 0 ? (
            <text key={label} x={left + i * step - 24} y="179">
              {label}
            </text>
          ) : null,
        )}
      </g>
      <path
        d={path(ingest)}
        fill="none"
        stroke="#0d756b"
        strokeWidth="3"
        strokeLinejoin="round"
      />
      <path
        d={path(processed)}
        fill="none"
        stroke="#86aead"
        strokeWidth="2"
        strokeDasharray="6 5"
        strokeLinejoin="round"
      />
    </svg>
  );
}
