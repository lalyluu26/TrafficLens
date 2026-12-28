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
  const target = useRef(position);
  const initialSeekPending = useRef(true);

  const applySeek = (video: HTMLVideoElement, seconds: number) => {
    if (video.readyState < 1) return;
    const duration = Number.isFinite(video.duration)
      ? Math.max(0, video.duration - 0.05)
      : seconds;
    initialSeekPending.current = true;
    video.currentTime = Math.max(0, Math.min(seconds, duration));
  };

  useEffect(() => {
    target.current = position;
    const v = ref.current;
    const force = lastSeekRequest.current !== seekRequest;
    lastSeekRequest.current = seekRequest;
    if (v && (force || Math.abs(v.currentTime - position) > 0.6))
      applySeek(v, position);
  }, [position, seekRequest]);

  useEffect(() => {
    initialSeekPending.current = true;
  }, [url]);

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
          // Seek tới đúng timestamp kết quả trước khi nhận timeupdate (tránh nhảy về 0s).
          applySeek(e.currentTarget, target.current);
        }}
        onEnded={onStop}
        onTimeUpdate={(e) => {
          const t = e.currentTarget.currentTime;
          if (initialSeekPending.current) {
            if (Math.abs(t - target.current) > 0.5) return;
            initialSeekPending.current = false;
          }
          if (t >= end) {
            e.currentTarget.pause();
            onStop();
          }
          onPosition(Math.min(end, t));
        }}
      />
    </div>
  );
}
