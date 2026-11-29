export function PipelineChart() {
  return (
    <svg
      viewBox="0 0 620 190"
      role="img"
      aria-label="Biểu đồ minh họa tốc độ tiếp nhận và xử lý"
    >
      <g stroke="#e1e8e7" strokeWidth="1">
        <path d="M42 28H604M42 68H604M42 108H604M42 148H604" />
      </g>
      <g fill="#6d8184" fontSize="13" fontFamily="sans-serif">
        <text x="14" y="152">
          0
        </text>
        <text x="14" y="112">
          1
        </text>
        <text x="14" y="72">
          2
        </text>
        <text x="14" y="32">
          3
        </text>
        <text x="42" y="179">
          08:00
        </text>
        <text x="206" y="179">
          08:02
        </text>
        <text x="377" y="179">
          08:04
        </text>
        <text x="563" y="179">
          08:06
        </text>
      </g>
      <path
        d="M42 108L88 108L134 68L180 68L226 68L272 28L318 28L364 68L410 68L456 68L502 28L548 28L604 68"
        fill="none"
        stroke="#0d756b"
        strokeWidth="3"
        strokeLinejoin="round"
      />
      <path
        d="M42 148L88 108L134 108L180 68L226 68L272 68L318 28L364 28L410 68L456 68L502 68L548 28L604 28"
        fill="none"
        stroke="#86aead"
        strokeWidth="2"
        strokeDasharray="6 5"
        strokeLinejoin="round"
      />
    </svg>
  );
}
