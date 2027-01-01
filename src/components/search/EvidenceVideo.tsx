import { useEffect, useRef, useState } from "react";
import { request } from "../../services/http";
import { prepareBoxSamples, videoBoxAt } from "../../utils/videoBoxes";
import type { BoxSample } from "../../utils/videoBoxes";
/** Plays the original video around a backend result; the page's slider and buttons drive the position. */
export function EvidenceVideo({
  url,
  position,
  playing,
  end,
  onPosition,
  onStop,
  seekRequest = 0,
  boxesUrl,
  showBoxes = true,
  onTrackRange,
}: {
  url: string;
  position: number;
  playing: boolean;
  end: number;
  onPosition: (seconds: number) => void;
  onStop: () => void;
  seekRequest?: number;
  boxesUrl?: string;
  showBoxes?: boolean;
  onTrackRange?: (first: number, last: number) => void;
}) {
  const ref = useRef<HTMLVideoElement>(null);
  const lastSeekRequest = useRef(seekRequest);
  const [frameTime, setFrameTime] = useState(position);
  const [size, setSize] = useState({ width: 0, height: 0 });
  const [seeking, setSeeking] = useState(false);
  const [evidence, setEvidence] = useState<{
    url?: string;
    samples: BoxSample[];
    status: "loading" | "ready" | "error";
  }>({ samples: [], status: "loading" });
  useEffect(() => {
    if (!boxesUrl) return;
    const controller = new AbortController();
    void request<{ samples: BoxSample[] }>("", boxesUrl, {
      signal: controller.signal,
    })
      .then(({ samples }) => {
        if (!controller.signal.aborted) {
          const prepared = prepareBoxSamples(samples);
          setEvidence({
            url: boxesUrl,
            samples: prepared,
            status: "ready",
          });
          if (prepared.length)
            onTrackRange?.(
              prepared[0][0] / 1000,
              prepared[prepared.length - 1][0] / 1000,
            );
        }
      })
      .catch(() => {
        if (!controller.signal.aborted)
          setEvidence({ url: boxesUrl, samples: [], status: "error" });
      });
    return () => controller.abort();
  }, [boxesUrl, onTrackRange]);
  const loaded = !!boxesUrl && evidence.url === boxesUrl;
  const waiting = showBoxes && !!boxesUrl && !loaded;
  const playVideo = playing && !waiting;
  // Use decoded frame timestamps: timeupdate alone is too infrequent for a moving box.
  useEffect(() => {
    const video = ref.current;
    if (!video || !playVideo || !showBoxes) return;
    if (typeof video.requestVideoFrameCallback === "function") {
      let handle: number;
      const update: VideoFrameRequestCallback = (_now, metadata) => {
        setFrameTime(metadata.mediaTime);
        handle = video.requestVideoFrameCallback(update);
      };
      handle = video.requestVideoFrameCallback(update);
      return () => video.cancelVideoFrameCallback(handle);
    }
    let handle: number;
    const update = () => {
      setFrameTime(video.currentTime);
      handle = requestAnimationFrame(update);
    };
    handle = requestAnimationFrame(update);
    return () => cancelAnimationFrame(handle);
  }, [url, playVideo, showBoxes]);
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
    if (playVideo) void v.play().catch(onStop);
    else v.pause();
  }, [playVideo, onStop]);
  const samples = loaded ? evidence.samples : [];
  const box = !seeking && showBoxes ? videoBoxAt(samples, frameTime) : null;
  const estimated = box && samples.some((sample, i) => i > 0
    && sample[0] - samples[i - 1][0] >= 300
    && samples[i - 1][0] < frameTime * 1000 && sample[0] > frameTime * 1000);
  return (
    <div className="media">
      <video
        ref={ref}
        src={url}
        muted
        playsInline
        preload="metadata"
        onLoadedMetadata={(e) => {
          setSize({
            width: e.currentTarget.videoWidth,
            height: e.currentTarget.videoHeight,
          });
          e.currentTarget.currentTime = position;
        }}
        onLoadedData={(e) => setFrameTime(e.currentTarget.currentTime)}
        onSeeking={() => setSeeking(true)}
        onSeeked={(e) => {
          setFrameTime(e.currentTarget.currentTime);
          setSeeking(false);
        }}
        onEnded={onStop}
        onTimeUpdate={(e) => {
          const t = e.currentTarget.currentTime;
          // During playback only the decoded frame callback drives the overlay.
          if (!playVideo || !showBoxes) setFrameTime(t);
          if (t >= end) {
            e.currentTarget.pause();
            onStop();
          }
          onPosition(Math.min(end, t));
        }}
      />
      {box && size.width > 0 && size.height > 0 && (
        <svg
          className="video-object-overlay"
          viewBox={`0 0 ${size.width} ${size.height}`}
          preserveAspectRatio="xMidYMid meet"
          role="img"
          aria-label="Khung khoanh đối tượng tìm được"
        >
          <rect
            x={box[0] * size.width}
            y={box[1] * size.height}
            width={(box[2] - box[0]) * size.width}
            height={(box[3] - box[1]) * size.height}
            fill="none"
            stroke={estimated ? "#ffd96b" : "#65ff91"}
            strokeDasharray={estimated ? "7 5" : undefined}
            strokeWidth={2.5}
            vectorEffect="non-scaling-stroke"
          />
        </svg>
      )}
      {estimated && <span className="video-box-status">Vị trí ước tính giữa hai lần quan sát</span>}
      {showBoxes && !box && !seeking && (
        <span className="video-box-status" role="status">
          {!boxesUrl
            ? "Kết quả cũ chưa có tọa độ. Xử lý lại video để khoanh đối tượng."
            : !loaded
              ? "Đang tải khung đối tượng…"
              : evidence.status === "error"
                ? "Không tải được tọa độ đối tượng. Mở lại kết quả để thử lại."
                : !samples.length
                  ? "Chưa có tọa độ. Xử lý lại video để khoanh đối tượng."
                  : frameTime * 1000 < samples[0][0]
                    ? "Đối tượng chưa xuất hiện trong đoạn theo dõi."
                    : frameTime * 1000 > samples[samples.length - 1][0]
                      ? "Đã hết đoạn theo dõi của đối tượng."
                      : "Không đủ tọa độ để theo dõi tại thời điểm này."}
        </span>
      )}
    </div>
  );
}
