import type { VideoBox } from "../../utils/videoBoxes";

/** Outlines the one object a result is about, over a frame of ``width`` × ``height`` pixels. */
export function ObjectBox({
  box,
  width,
  height,
  strokeWidth = 2.5,
}: {
  box: VideoBox;
  width: number;
  height: number;
  strokeWidth?: number;
}) {
  return (
    <svg
      className="video-object-overlay"
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="xMidYMid meet"
      role="img"
      aria-label="Khung khoanh đối tượng tìm được"
    >
      <rect
        x={box[0] * width}
        y={box[1] * height}
        width={(box[2] - box[0]) * width}
        height={(box[3] - box[1]) * height}
        fill="none"
        stroke="#65ff91"
        strokeWidth={strokeWidth}
        vectorEffect="non-scaling-stroke"
      />
    </svg>
  );
}
