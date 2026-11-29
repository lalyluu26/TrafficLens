import { sceneSvg } from "../utils/sceneSvg";
/** Only trusted, generated SVG is inserted; user text is rendered by React. */
export function Scene({
  scene = 0,
  time = 0,
  label = "Cảnh minh họa",
}: {
  scene?: number;
  time?: number;
  label?: string;
}) {
  return (
    <div className="media">
      <div
        className="scene-svg"
        dangerouslySetInnerHTML={{ __html: sceneSvg(scene, time) }}
      />
      {label && <span className="scene-label">{label}</span>}
    </div>
  );
}
