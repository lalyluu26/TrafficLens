import { useEffect, useState } from "react";
import type { SourceVideo } from "../../types";
import { Scene } from "../Scene";

export function SourceThumbnail({ source }: { source: SourceVideo }) {
  const url = source.available ? source.objectUrl : undefined;
  const [thumbnail, setThumbnail] = useState<{ url: string; image: string }>();

  useEffect(() => {
    if (!url) return;

    const video = document.createElement("video");
    let disposed = false;
    video.crossOrigin = "anonymous";
    video.preload = "auto";
    video.muted = true;
    video.playsInline = true;

    const dispose = () => {
      disposed = true;
      clearTimeout(timeout);
      video.removeEventListener("loadeddata", seek);
      video.removeEventListener("seeked", capture);
      video.removeEventListener("error", dispose);
      video.removeAttribute("src");
      video.load();
    };
    const capture = () => {
      if (disposed || !video.videoWidth || !video.videoHeight) return;
      const canvas = document.createElement("canvas");
      canvas.width = Math.min(384, video.videoWidth);
      canvas.height = Math.max(
        1,
        Math.round((canvas.width * video.videoHeight) / video.videoWidth),
      );
      const context = canvas.getContext("2d");
      try {
        if (context) {
          context.drawImage(video, 0, 0, canvas.width, canvas.height);
          setThumbnail({ url, image: canvas.toDataURL("image/jpeg", 0.85) });
        }
      } catch {
        // Keep the illustrative fallback if this video cannot be captured.
      } finally {
        dispose();
      }
    };
    const seek = () => {
      // Short clips use a frame inside their duration instead of seeking past it.
      const position = Number.isFinite(video.duration)
        ? Math.min(1, video.duration / 2)
        : 1;
      if (position === video.currentTime) capture();
      else video.currentTime = position;
    };
    const timeout = window.setTimeout(dispose, 15000);
    video.addEventListener("loadeddata", seek, { once: true });
    video.addEventListener("seeked", capture, { once: true });
    video.addEventListener("error", dispose, { once: true });
    video.src = url;

    return dispose;
  }, [url]);

  return thumbnail && thumbnail.url === url ? (
    <img src={thumbnail.image} alt={`Ảnh xem trước ${source.name}`} />
  ) : (
    <Scene scene={source.scene} />
  );
}
