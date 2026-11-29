import { useEffect } from "react";

export const VIDEO_SEEK_SECONDS = 5;

export function useVideoSeekKeys(
  seek: (delta: number) => void,
  allowInDialog = false,
) {
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (
        event.defaultPrevented ||
        event.altKey ||
        event.ctrlKey ||
        event.metaKey ||
        (event.key !== "ArrowLeft" && event.key !== "ArrowRight") ||
        (!allowInDialog && document.querySelector('[role="dialog"]'))
      )
        return;

      const target = event.target;
      if (target instanceof HTMLElement) {
        if (
          target.isContentEditable ||
          target.closest('[contenteditable="true"]') ||
          target.matches('input:not([type="range"]), textarea, select')
        )
          return;
      }

      event.preventDefault();
      seek(event.key === "ArrowLeft" ? -VIDEO_SEEK_SECONDS : VIDEO_SEEK_SECONDS);
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [seek, allowInDialog]);
}
