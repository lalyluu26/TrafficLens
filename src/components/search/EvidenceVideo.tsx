import { useEffect, useRef } from "react";
/** Plays the original video around a backend result; the page's slider and buttons drive the position. */
export function EvidenceVideo({
  url,
  position,
  playing,
  end,
  onPosition,
  onStop,
  seekRequest = 0,
}: {
  url: string;
  position: number;
  playing: boolean;
  end: number;
  onPosition: (seconds: number) => void;
  onStop: () => void;
  seekRequest?: number;
}) {
  const ref = useRef<HTMLVideoElement>(null);
  const lastSeekRequest = useRef(seekRequest);
  useEffect(() => {
    const v = ref.current;
    const force = lastSeekRequest.current !== seekRequest;
    lastSeekRequest.current = seekRequest;
    if (v && (force || Math.abs(v.currentTime - position) > 0.6))
      v.currentTime = position;
  }, [position, seekRequest]);
  useEffect(() => {
    const v = ref.current;
    if (!v) return;
    if (playing) void v.play().catch(onStop);
    else v.pause();
  }, [playing, onStop]);
  return (
    <div className="media">
      <video
        ref={ref}
        src={url}
        muted
        playsInline
        preload="metadata"
        onLoadedMetadata={(e) => {
          e.currentTarget.currentTime = position;
        }}
        onTimeUpdate={(e) => {
          const t = e.currentTarget.currentTime;
          if (t >= end) {
            e.currentTarget.pause();
            onStop();
          }
          onPosition(Math.min(end, Math.floor(t)));
        }}
      />
    </div>
  );
}
