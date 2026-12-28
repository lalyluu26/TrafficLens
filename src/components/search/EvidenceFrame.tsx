import { useState } from "react";
import { growBox } from "../../utils/videoBoxes";
import type { VideoBox } from "../../utils/videoBoxes";
import { ObjectBox } from "./ObjectBox";

/** Smallest outline, as a fraction of the frame width: a distant motorbike is 3 px wide in a tile. */
const MIN_OUTLINE = 0.07;

/** A paused frame decoded from the original, seekable video. */
export function EvidenceFrame({
  url,
  offset,
  box = null,
}: {
  url: string;
  offset: number;
  box?: VideoBox | null;
}) {
  const [failed, setFailed] = useState(false);
  // Set once the wanted frame is on screen: the box does not belong to the first frame of the file.
  const [size, setSize] = useState<{ width: number; height: number } | null>(
    null,
  );
  const shown = (video: HTMLVideoElement) =>
    setSize({ width: video.videoWidth, height: video.videoHeight });
  return (
    <div className="media">
      {failed ? (
        <span>Không tải được khung hình</span>
      ) : (
        <video
          src={url}
          muted
          playsInline
          preload="auto"
          aria-label={`Khung hình tại ${offset} giây`}
          onLoadedData={(event) => {
            const video = event.currentTarget;
            const target = Math.max(
              0,
              Math.min(offset, video.duration - 0.001),
            );
            if (target === video.currentTime) shown(video);
            else video.currentTime = target;
          }}
          onSeeked={(event) => shown(event.currentTarget)}
          onError={() => setFailed(true)}
        />
      )}
      {!failed && box && size && size.width > 0 && size.height > 0 && (
        <ObjectBox
          box={growBox(
            box,
            MIN_OUTLINE,
            (MIN_OUTLINE * size.width) / size.height,
          )}
          width={size.width}
          height={size.height}
          strokeWidth={1.5}
        />
      )}
    </div>
  );
}
