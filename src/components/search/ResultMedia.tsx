import type { SearchResult } from "../../types";
import { Scene } from "../Scene";
/** Real evidence image from the backend when available; otherwise the prototype's illustrative scene. */
export function ResultMedia({
  result,
  scene,
  label,
}: {
  result?: Pick<SearchResult, "thumbnailUrl" | "title">;
  scene?: number;
  label?: string;
}) {
  if (result?.thumbnailUrl)
    return (
      <div className="media">
        <img src={result.thumbnailUrl} alt={result.title} loading="lazy" />
        {label && <span className="scene-label">{label}</span>}
      </div>
    );
  return <Scene scene={scene} label={label} />;
}
