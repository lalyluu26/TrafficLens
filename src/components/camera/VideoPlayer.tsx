import { useEffect, useRef, useState } from "react";
import type { Camera, SourceVideo } from "../../types";
import { Scene } from "../Scene";
import { Button, Field } from "../ui/primitives";
import { time } from "../../utils/format";
import { activeRun } from "../../services/selectors";
import { useVideoSeekKeys } from "../../hooks/useVideoSeekKeys";
export function CameraVideo({
  camera,
  source,
}: {
  camera: Camera;
  source?: SourceVideo;
}) {
  const ref = useRef<HTMLVideoElement>(null),
    run = activeRun(camera);
  useEffect(() => {
    const v = ref.current;
    if (!v || !run) return;
    const sync = () => {
      if (Math.abs(v.currentTime - run.elapsed) > 1.5)
        v.currentTime = run.elapsed;
      if (camera.state === "playing" && run.elapsed < (source?.duration || 0))
        void v.play().catch(() => {});
      else v.pause();
    };
    if (v.readyState) sync();
    v.addEventListener("loadedmetadata", sync);
    return () => v.removeEventListener("loadedmetadata", sync);
  }, [run?.elapsed, camera.state, source?.duration, source?.objectUrl, run]);
  return source?.local && source.available && source.objectUrl ? (
    <video
      ref={ref}
      src={source.objectUrl}
      className="camera-local-video"
      playsInline
      muted
      aria-label={`Video camera mô phỏng ${camera.name}`}
    />
  ) : (
    <Scene scene={source?.scene} time={run?.elapsed || 0} />
  );
}
export function ReviewPlayer({
  source,
  start = 0,
  end = source.duration,
}: {
  source: SourceVideo;
  start?: number;
  end?: number;
}) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [position, setPosition] = useState(start),
    [playing, setPlaying] = useState(false);
  useVideoSeekKeys((delta) => {
    if (source.local) {
      const video = videoRef.current;
      if (video) {
        const duration = Number.isFinite(video.duration) ? video.duration : end;
        video.currentTime = Math.max(start, Math.min(duration, video.currentTime + delta));
      }
    } else {
      setPosition((current) => Math.max(start, Math.min(end, current + delta)));
    }
  }, true);
  useEffect(() => {
    if (!playing) return;
    const timer = setInterval(
      () =>
        setPosition((p) => {
          if (p + 1 >= end) {
            setPlaying(false);
            return end;
          }
          return p + 1;
        }),
      1000,
    );
    return () => clearInterval(timer);
  }, [playing, end]);
  if (source.local)
    return source.objectUrl && source.available ? (
      <>
        <video
          ref={videoRef}
          className="review-video"
          controls
          playsInline
          src={source.objectUrl}
        />
        <p className="small muted">Phím ← / →: lùi hoặc tua 5 giây.</p>
      </>
    ) : (
      <p>Cần chọn lại file nguồn sau khi tải lại trang.</p>
    );
  return (
    <>
      <div className="preview-frame review-frame">
        <Scene
          scene={source.scene}
          time={position}
          label="Xem lại minh họa · Không chạy AI"
        />
      </div>
      <div className="actions section-gap">
        <Button
          variant="primary"
          onClick={() => {
            if (position >= end) setPosition(start);
            setPlaying(!playing);
          }}
        >
          {playing ? "Tạm dừng" : "Phát"}
        </Button>
        <span className="mono small">
          {time(position)} / {time(end)}
        </span>
      </div>
      <Field label="Vị trí xem lại">
        <input
          aria-label="Vị trí xem lại"
          type="range"
          min={start}
          max={end}
          value={position}
          onChange={(e) => setPosition(Number(e.target.value))}
        />
      </Field>
      <p className="small muted">Phím ← / →: lùi hoặc tua 5 giây.</p>
    </>
  );
}
