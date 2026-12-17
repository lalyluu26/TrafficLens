import { useState } from "react";

/** A paused frame decoded from the original, seekable video. */
export function EvidenceFrame({
  url,
  offset,
}: {
  url: string;
  offset: number;
}) {
  const [failed, setFailed] = useState(false);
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
            video.currentTime = Math.max(
              0,
              Math.min(offset, video.duration - 0.001),
            );
          }}
          onError={() => setFailed(true)}
        />
      )}
    </div>
  );
}
